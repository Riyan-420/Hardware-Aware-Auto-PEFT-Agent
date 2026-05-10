# -*- coding: utf-8 -*-
"""
src/config_space.py
====================
Phase 5 (partial): PEFT Hyperparameter Search Space Definitions

Defines the discrete and continuous bounds used by the Bayesian optimizer
and Unsloth trainer.  All numeric ranges are calibrated against the 16 GB
VRAM ceiling of the RTX 5080 laptop GPU.

Mathematical notation:
    r in {4, 8, 16, 32, 64, 128}          -- LoRA rank (log2 uniform)
    alpha = r * alpha_mult, alpha_mult in [0.5, 4.0]
    dropout in [0.0, 0.15]
    target_modules subset of QWEN_CANDIDATE_MODULES
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import torch

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hardware constants
# ---------------------------------------------------------------------------
VRAM_CEILING_GB: float = 15.5     # Hard enforcement threshold (< 16 GB total)
VRAM_TOTAL_GB: float = 16.0       # RTX 5080 laptop VRAM
DDR5_RAM_GB: float = 32.0         # System RAM available for CPU offloading

# ---------------------------------------------------------------------------
# LoRA rank candidates (powers of 2 for hardware alignment)
# ---------------------------------------------------------------------------
LORA_RANK_CHOICES: List[int] = [4, 8, 16, 32, 64, 128]

# ---------------------------------------------------------------------------
# Qwen2.5-7B-Instruct attention projection module names
# Subset targeting is a key PEFT design dimension
# ---------------------------------------------------------------------------
QWEN_ALL_MODULES: List[str] = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

QWEN_ATTENTION_ONLY: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
QWEN_MLP_ONLY: List[str] = ["gate_proj", "up_proj", "down_proj"]

# Named presets for the optimizer's categorical module dimension
MODULE_PRESETS: Dict[str, List[str]] = {
    "all":         QWEN_ALL_MODULES,
    "attention":   QWEN_ATTENTION_ONLY,
    "mlp":         QWEN_MLP_ONLY,
    "qv_only":     ["q_proj", "v_proj"],
}
MODULE_PRESET_NAMES: List[str] = list(MODULE_PRESETS.keys())

# ---------------------------------------------------------------------------
# Continuous search space bounds (for BoTorch TensorType)
# ---------------------------------------------------------------------------
# Layout: [rank_idx, alpha_mult, dropout, module_preset_idx]
# rank_idx is mapped to LORA_RANK_CHOICES[int(round(x))]
BOUNDS: Dict[str, Tuple[float, float]] = {
    "rank_idx":          (0.0, float(len(LORA_RANK_CHOICES) - 1)),
    "alpha_multiplier":  (0.5, 4.0),
    "dropout":           (0.0, 0.15),
    "module_preset_idx": (0.0, float(len(MODULE_PRESET_NAMES) - 1)),
}

# BoTorch-compatible bounds tensor shape: (2, d)
BOUNDS_TENSOR: torch.Tensor = torch.tensor(
    [[v[0] for v in BOUNDS.values()],
     [v[1] for v in BOUNDS.values()]],
    dtype=torch.double,
)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------
@dataclass
class PEFTConfig:
    """
    A single PEFT configuration sampled from the search space.

    Attributes:
        rank          : LoRA rank r in {4, 8, 16, 32, 64, 128}
        alpha         : Scaling factor alpha = rank * alpha_multiplier
        dropout       : LoRA dropout probability
        target_modules: List of Qwen2.5 projection module names to adapt
        precision     : Quantisation precision string ('4bit' only currently)
        predicted_vram: Predicted VRAM cost in GB from surrogate (set after query)
        trial_id      : Bayesian optimisation trial index
    """

    rank: int
    alpha: float
    dropout: float
    target_modules: List[str]
    precision: str = "4bit_nf4"
    predicted_vram: Optional[float] = None
    trial_id: int = -1

    # Derived fields
    alpha_multiplier: float = field(init=False)
    num_params_millions: float = field(init=False)

    def __post_init__(self) -> None:
        self.alpha_multiplier = self.alpha / self.rank if self.rank > 0 else 1.0
        self.num_params_millions = self._estimate_trainable_params()

    def _estimate_trainable_params(self) -> float:
        """
        Rough estimate of trainable parameters added by LoRA.

        For Qwen2.5-7B with hidden_dim=3584:
            each LoRA adapter adds 2 * hidden_dim * rank parameters per module.
        Returns value in millions.
        """
        hidden_dim = 3584  # Qwen2.5-7B-Instruct hidden dimension
        params_per_module = 2 * hidden_dim * self.rank
        total = params_per_module * len(self.target_modules)
        return total / 1e6

    def to_tensor(self) -> torch.Tensor:
        """
        Encode this config as a normalised float tensor for the surrogate model.

        Normalisation maps each dimension to [0, 1] using BOUNDS.
        Returns shape: (1, 4)
        """
        rank_idx = float(LORA_RANK_CHOICES.index(self.rank))
        preset_name = next(
            (k for k, v in MODULE_PRESETS.items() if v == self.target_modules),
            "all"
        )
        preset_idx = float(MODULE_PRESET_NAMES.index(preset_name))

        raw = torch.tensor(
            [rank_idx, self.alpha_multiplier, self.dropout, preset_idx],
            dtype=torch.float32,
        )
        lo = BOUNDS_TENSOR[0].float()
        hi = BOUNDS_TENSOR[1].float()
        normed = (raw - lo) / (hi - lo + 1e-8)
        return normed.unsqueeze(0)

    def __repr__(self) -> str:
        return (
            f"PEFTConfig(rank={self.rank}, alpha={self.alpha:.1f}, "
            f"dropout={self.dropout:.3f}, modules={self.target_modules}, "
            f"precision={self.precision}, vram={self.predicted_vram}GB, "
            f"trial={self.trial_id})"
        )


# ---------------------------------------------------------------------------
# Decode tensor -> PEFTConfig
# ---------------------------------------------------------------------------
def tensor_to_config(x: torch.Tensor, trial_id: int = -1) -> PEFTConfig:
    """
    Decode a raw BoTorch candidate tensor into a PEFTConfig.

    Args:
        x:        Shape (1, 4) or (4,) tensor from BoTorch optimise_acqf.
        trial_id: Trial index for bookkeeping.

    Returns:
        PEFTConfig with decoded hyperparameters.
    """
    if x.dim() > 1:
        x = x.squeeze(0)

    bounds = BOUNDS_TENSOR
    lo = bounds[0]
    hi = bounds[1]
    # De-normalise to raw bounds
    raw = x.float() * (hi.float() - lo.float()) + lo.float()

    rank_idx = int(round(raw[0].item()))
    rank_idx = max(0, min(rank_idx, len(LORA_RANK_CHOICES) - 1))
    rank = LORA_RANK_CHOICES[rank_idx]

    alpha_mult = float(raw[1].item())
    alpha_mult = max(0.5, min(alpha_mult, 4.0))
    alpha = rank * alpha_mult

    dropout = float(raw[2].item())
    dropout = max(0.0, min(dropout, 0.15))

    preset_idx = int(round(raw[3].item()))
    preset_idx = max(0, min(preset_idx, len(MODULE_PRESET_NAMES) - 1))
    target_modules = MODULE_PRESETS[MODULE_PRESET_NAMES[preset_idx]]

    cfg = PEFTConfig(
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
        trial_id=trial_id,
    )
    log.debug("Decoded config: %s", cfg)
    return cfg
