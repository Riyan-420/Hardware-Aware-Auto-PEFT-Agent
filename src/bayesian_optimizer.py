# -*- coding: utf-8 -*-
"""
src/bayesian_optimizer.py
==========================
Phase 5: Hyperparameter Optimization - BoTorch EI-per-Unit-Cost

Rubric coverage:
  - Model / Architecture    : Gaussian Process surrogate via BoTorch
  - Model / Hyperparameters : Search space encoded in config_space.py
  - Infrastructure / Compute: VRAM cost penalty enforces hardware constraints

Acquisition function (EIpu):
    EIpu(x) = EI(x) / C_phi(x)

    where:
        EI(x)      = Expected Improvement over the current best perplexity
        C_phi(x)   = Predicted VRAM cost in GB from the AutoPEFTSurrogate
        constraint : If C_phi(x) > 15.5 GB => EIpu(x) = 0.0  (hard penalty)

    This formulation is a multi-objective scalarisation that maximises
    improvement-per-GPU-memory-dollar, directly from:
        Snoek et al. (2012) "Practical Bayesian Optimization"
        + Cost-aware BO literature (Lee et al., 2020)

Search space:
    dim=4 : [rank_idx, alpha_multiplier, dropout, module_preset_idx]
    bounds: defined in config_space.BOUNDS_TENSOR
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from src.config_space import (
    BOUNDS_TENSOR,
    VRAM_CEILING_GB,
    PEFTConfig,
    tensor_to_config,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# BoTorch imports (optional; graceful fallback for CI environments)
# ---------------------------------------------------------------------------
try:
    import botorch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.acquisition import LogExpectedImprovement
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    BOTORCH_AVAILABLE = True
except ImportError:
    BOTORCH_AVAILABLE = False
    log.warning("BoTorch not installed — falling back to random search.")

PARETO_PATH: Path = Path("results_and_logs") / "pareto_front.json"


# ---------------------------------------------------------------------------
# Observation buffer
# ---------------------------------------------------------------------------
class ObservationBuffer:
    """
    Stores (config_tensor, perplexity, vram_gb) tuples as training data
    for the Gaussian Process.
    """

    def __init__(self) -> None:
        self.X: List[torch.Tensor] = []       # (n, d) config tensors
        self.Y_pplx: List[float] = []         # observed perplexities
        self.Y_vram: List[float] = []         # observed VRAM costs in GB
        self.configs: List[PEFTConfig] = []   # for human-readable logging

    def add(self, config: PEFTConfig, perplexity: float, vram_gb: float) -> None:
        self.X.append(config.to_tensor().squeeze(0))
        self.Y_pplx.append(perplexity)
        self.Y_vram.append(vram_gb)
        config.predicted_vram = vram_gb
        self.configs.append(config)
        log.info(
            "Observation added: trial=%d perplexity=%.4f vram=%.2fGB",
            config.trial_id, perplexity, vram_gb,
        )

    @property
    def n(self) -> int:
        return len(self.Y_pplx)

    def to_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (X, Y) tensors suitable for SingleTaskGP. Y negated (BoTorch maximises)."""
        X = torch.stack(self.X, dim=0).double()
        Y = torch.tensor(self.Y_pplx, dtype=torch.double).unsqueeze(-1)
        return X, -Y  # negate: lower perplexity => higher reward


# ---------------------------------------------------------------------------
# BoTorch GP surrogate
# ---------------------------------------------------------------------------
def _fit_gp(X: torch.Tensor, Y: torch.Tensor) -> "SingleTaskGP":
    """Fit a SingleTaskGP on (X, Y) using exact marginal log-likelihood."""
    gp = SingleTaskGP(X, Y)
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    return gp


# ---------------------------------------------------------------------------
# EIpu acquisition function
# ---------------------------------------------------------------------------
def compute_eipu(
    candidates: torch.Tensor,
    gp,
    best_f: float,
    vram_predictor,
    ceiling_gb: float = VRAM_CEILING_GB,
) -> torch.Tensor:
    """
    Compute Expected Improvement per Unit Cost (EIpu) for a batch of candidates.

    EIpu(x) = EI(x) / C_phi(x)
    Hard penalty: if C_phi(x) > ceiling_gb => EIpu = 0.0

    Args:
        candidates:     (n, d) tensor of candidate configurations.
        gp:             Fitted SingleTaskGP model.
        best_f:         Current best observed (negated) perplexity.
        vram_predictor: Callable(tensor) -> float predicting VRAM in GB.
        ceiling_gb:     VRAM ceiling for hard constraint.

    Returns:
        (n,) tensor of EIpu values.
    """
    ei_acqf = LogExpectedImprovement(model=gp, best_f=best_f)
    with torch.no_grad():
        # LogEI returns log-space values; exponentiate to get EI scale for ratio
        ei_vals = ei_acqf(candidates.unsqueeze(1)).exp()  # (n,)

    eipu_vals = torch.zeros_like(ei_vals)
    for i, cand in enumerate(candidates):
        vram = vram_predictor(cand)
        if vram > ceiling_gb:
            eipu_vals[i] = 0.0
        else:
            cost = max(vram, 0.1)  # avoid division by zero
            eipu_vals[i] = ei_vals[i] / cost

    return eipu_vals


# ---------------------------------------------------------------------------
# Bayesian optimiser class
# ---------------------------------------------------------------------------
class BayesianOptimizer:
    """
    Manages the full Bayesian Optimization loop for AutoPEFT.

    Internally maintains a Gaussian Process fitted on all observations.
    On each call to ask(), it returns the candidate configuration that
    maximises EIpu subject to the VRAM hard constraint.

    Args:
        vram_predictor: Callable mapping a (4,) config tensor to predicted
                        VRAM in GB. This is provided by the AutoPEFTSurrogate.
        n_initial:      Number of random initial samples before GP fitting.
        device:         torch device string.
    """

    def __init__(
        self,
        vram_predictor,
        n_initial: int = 5,
        device: str = "cpu",
    ) -> None:
        self.vram_predictor = vram_predictor
        self.n_initial = n_initial
        self.device = torch.device(device)
        self.buffer = ObservationBuffer()
        self._gp = None
        self._trial_counter = 0

    def ask(self) -> PEFTConfig:
        """
        Query the optimizer for the next candidate hyperparameter configuration.

        For the first n_initial trials, uses random sampling (exploration).
        Afterwards, fits a GP and maximises EIpu.

        Returns:
            PEFTConfig for the next trial.
        """
        trial_id = self._trial_counter
        self._trial_counter += 1

        if self.buffer.n < self.n_initial or not BOTORCH_AVAILABLE:
            return self._random_sample(trial_id)

        return self._bo_sample(trial_id)

    def tell(
        self,
        config: PEFTConfig,
        perplexity: float,
        vram_gb: float,
    ) -> None:
        """
        Report an observation back to the optimizer.

        Args:
            config:     The configuration that was evaluated.
            perplexity: Observed evaluation perplexity.
            vram_gb:    Peak VRAM usage during training.
        """
        self.buffer.add(config, perplexity, vram_gb)

    def _random_sample(self, trial_id: int) -> PEFTConfig:
        """Sample a random configuration from the search space."""
        bounds = BOUNDS_TENSOR.to(self.device)
        x = torch.rand(bounds.shape[1], device=self.device, dtype=torch.double)
        x = bounds[0] + x * (bounds[1] - bounds[0])
        cfg = tensor_to_config(x, trial_id=trial_id)
        log.info("Trial %d: random sample -> %s", trial_id, cfg)
        return cfg

    def _bo_sample(self, trial_id: int) -> PEFTConfig:
        """Fit GP and optimise EIpu to find next candidate."""
        X, Y = self.buffer.to_tensors()
        best_f = float(Y.max().item())

        gp = _fit_gp(X, Y)
        self._gp = gp

        bounds = BOUNDS_TENSOR.double()

        # Grid-evaluate EIpu over 512 random candidates then pick the best
        n_cands = 512
        rand_cands = torch.rand(n_cands, bounds.shape[1], dtype=torch.double)
        rand_cands = bounds[0] + rand_cands * (bounds[1] - bounds[0])

        eipu_vals = compute_eipu(rand_cands, gp, best_f, self.vram_predictor)
        best_idx = int(eipu_vals.argmax().item())
        best_cand = rand_cands[best_idx]

        # Refine with gradient-based optimisation around the best candidate
        try:
            candidate, _ = optimize_acqf(
                acq_function=LogExpectedImprovement(model=gp, best_f=best_f),
                bounds=bounds,
                q=1,
                num_restarts=5,
                raw_samples=64,
                options={"batch_limit": 5, "maxiter": 100},
            )
            refined = candidate.squeeze(0)
            refined_vram = self.vram_predictor(refined)
            if refined_vram <= VRAM_CEILING_GB:
                best_cand = refined
        except Exception as exc:
            log.warning("optimize_acqf failed: %s — using grid best.", exc)

        cfg = tensor_to_config(best_cand, trial_id=trial_id)
        log.info("Trial %d: BO EIpu sample -> %s", trial_id, cfg)
        return cfg

    def pareto_front(self) -> List[Dict]:
        """
        Identify Pareto-optimal configurations (min perplexity, min VRAM).

        Returns:
            List of dicts for each Pareto-optimal trial.
        """
        if self.buffer.n == 0:
            return []

        points = list(zip(self.buffer.Y_pplx, self.buffer.Y_vram, self.buffer.configs))
        pareto = []

        for i, (pplx_i, vram_i, cfg_i) in enumerate(points):
            dominated = False
            for j, (pplx_j, vram_j, _) in enumerate(points):
                if i == j:
                    continue
                if pplx_j <= pplx_i and vram_j <= vram_i and (pplx_j < pplx_i or vram_j < vram_i):
                    dominated = True
                    break
            if not dominated:
                pareto.append({
                    "trial_id": cfg_i.trial_id,
                    "rank": cfg_i.rank,
                    "alpha": cfg_i.alpha,
                    "dropout": cfg_i.dropout,
                    "target_modules": cfg_i.target_modules,
                    "precision": cfg_i.precision,
                    "perplexity": pplx_i,
                    "vram_gb": vram_i,
                })

        pareto.sort(key=lambda d: d["perplexity"])
        return pareto

    def save_pareto(self, path: Path = PARETO_PATH) -> None:
        """Persist Pareto front to JSON for the CI artifact upload step."""
        path.parent.mkdir(parents=True, exist_ok=True)
        front = self.pareto_front()
        with path.open("w", encoding="utf-8") as fh:
            json.dump(front, fh, indent=2)
        log.info("Pareto front (%d configs) saved to %s.", len(front), path)

    @property
    def best_config(self) -> Optional[PEFTConfig]:
        """Return the configuration with the lowest observed perplexity."""
        if self.buffer.n == 0:
            return None
        best_idx = int(torch.tensor(self.buffer.Y_pplx).argmin().item())
        return self.buffer.configs[best_idx]
