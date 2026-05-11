# -*- coding: utf-8 -*-
"""
run_optimization.py
====================
Main entry point for the AutoPEFT Bayesian Optimization loop.

Each trial is launched as a **fresh subprocess** (src/run_single_trial.py)
so that the CUDA context is completely destroyed between trials — the only
reliable way to reclaim fragmented VRAM on Windows without rebooting.

Usage:
    .venv/Scripts/python.exe run_optimization.py [--trials 30] [--smoke]
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("AutoPEFT")

ROOT       = Path(__file__).parent
PYTHON_EXE = str(ROOT / ".venv" / "Scripts" / "python.exe")
RESULTS    = ROOT / "results_and_logs"

# Point model loading to local directory
MODEL_LOCAL = ROOT / "models" / "Qwen2.5-7B-Instruct"
if MODEL_LOCAL.exists():
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

sys.path.insert(0, str(ROOT))


def _run_trial_subprocess(
    cfg_dict: dict,
    n_steps:  int,
    max_rows: int | None,
    timeout:  int = 1800,
) -> dict:
    """
    Spawn a fresh Python process for one trial.
    Returns the result dict (or an abort dict on failure).
    """
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=RESULTS
    ) as cfg_f:
        json.dump(cfg_dict, cfg_f)
        cfg_path = cfg_f.name

    out_path = cfg_path.replace(".json", "_result.json")

    cmd = [
        PYTHON_EXE, "-m", "src.run_single_trial",
        "--config",   cfg_path,
        "--out",      out_path,
        "--n-steps",  str(n_steps),
    ]
    if max_rows is not None:
        cmd += ["--max-rows", str(max_rows)]

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    log.info("Spawning subprocess for trial %d …", cfg_dict["trial_id"])
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=str(ROOT), env=env,
        timeout=timeout,
        capture_output=False,   # let stdout/stderr stream to terminal
    )
    elapsed = time.time() - t0
    log.info("Subprocess exited (code=%d) in %.1f s", proc.returncode, elapsed)

    # Clean up config temp file
    try:
        Path(cfg_path).unlink(missing_ok=True)
    except Exception:
        pass

    if proc.returncode != 0 or not Path(out_path).exists():
        log.error("Trial %d subprocess FAILED (returncode=%d)", cfg_dict["trial_id"], proc.returncode)
        try:
            Path(out_path).unlink(missing_ok=True)
        except Exception:
            pass
        return {
            "trial_id":     cfg_dict["trial_id"],
            "rank":         cfg_dict["rank"],
            "alpha":        cfg_dict["alpha"],
            "dropout":      cfg_dict["dropout"],
            "modules":      cfg_dict["target_modules"],
            "eval_pplx":    999.0,
            "peak_vram_gb": 0.0,
            "aborted":      True,
            "checkpoint":   "",
            "loss_curve":   [],
        }

    result = json.loads(Path(out_path).read_text())
    try:
        Path(out_path).unlink(missing_ok=True)
    except Exception:
        pass
    return result


def vram_predictor_fn(surrogate):
    """Wrap surrogate to predict VRAM from config tensor."""
    import torch
    def _predict(x: torch.Tensor) -> float:
        with torch.no_grad():
            xs = x.unsqueeze(0).float()
            xl = torch.zeros(1, 50)
            v  = float(surrogate(xs, xl).item())
            return max(4.0, min(v, 20.0))
    return _predict


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoPEFT Optimization Loop")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--smoke",  action="store_true", help="3 trials, 10 steps")
    parser.add_argument("--rows",   type=int, default=None, help="Limit rows per trial")
    args = parser.parse_args()

    n_trials = 3   if args.smoke else args.trials
    n_steps  = 10  if args.smoke else 50
    max_rows = 200 if args.smoke else args.rows

    log.info("=" * 60)
    log.info("AutoPEFT Optimization: %d trials × %d steps (subprocess mode)",
             n_trials, n_steps)
    log.info("Each trial runs in a fresh subprocess — VRAM fully released on exit.")
    log.info("=" * 60)

    RESULTS.mkdir(exist_ok=True)

    # ── surrogate + BO (run only in parent process) ────────────────────────
    from src.surrogate_model import AutoPEFTSurrogate, SurrogateTrainer
    from src.bayesian_optimizer import BayesianOptimizer

    surrogate   = AutoPEFTSurrogate()
    sur_trainer = SurrogateTrainer(model=surrogate, device="cpu")
    optimizer   = BayesianOptimizer(
        vram_predictor = vram_predictor_fn(surrogate),
        n_initial      = min(5, n_trials),
    )

    all_results = []

    for trial_idx in range(n_trials):
        log.info("-" * 50)
        log.info("Trial %d / %d", trial_idx + 1, n_trials)

        config = optimizer.ask()
        config.trial_id = trial_idx

        log.info("Config: rank=%d  alpha=%.1f  dropout=%.4f  modules=%s",
                 config.rank, config.alpha, config.dropout, config.target_modules)

        cfg_dict = {
            "trial_id":      trial_idx,
            "rank":          config.rank,
            "alpha":         float(config.alpha),
            "dropout":       float(config.dropout),
            "target_modules": config.target_modules,
        }

        # ── run trial in isolated subprocess ──────────────────────────────
        result = _run_trial_subprocess(cfg_dict, n_steps=n_steps, max_rows=max_rows)

        perplexity = result["eval_pplx"] if not result["aborted"] else 999.0
        peak_vram  = result["peak_vram_gb"]

        if result["aborted"]:
            log.warning("Trial %d ABORTED — penalised observation.", trial_idx)
        else:
            log.info("Trial %d: pplx=%.4f  vram=%.2f GB",
                     trial_idx, perplexity, peak_vram)

        # ── tell BO ───────────────────────────────────────────────────────
        optimizer.tell(config, perplexity=perplexity, vram_gb=peak_vram)

        # ── update surrogate ──────────────────────────────────────────────
        if result["loss_curve"] and not result["aborted"]:
            import torch
            xs    = config.to_tensor().float()
            curve = result["loss_curve"][:50]
            if len(curve) < 50:
                curve = curve + [curve[-1]] * (50 - len(curve))
            xl    = torch.tensor(curve, dtype=torch.float32).unsqueeze(0)
            y     = torch.tensor([[perplexity]], dtype=torch.float32)
            sloss = sur_trainer.update(xs, xl, y)
            log.info("Surrogate updated: loss=%.4f", sloss)

        all_results.append({
            "trial_id":     trial_idx,
            "rank":         config.rank,
            "alpha":        config.alpha,
            "dropout":      config.dropout,
            "modules":      config.target_modules,
            "perplexity":   perplexity,
            "peak_vram_gb": peak_vram,
            "aborted":      result["aborted"],
            "checkpoint":   result.get("checkpoint", ""),
        })

        # Save Pareto after every trial
        optimizer.save_pareto()

        # Save incremental results (so dashboard can read partial runs)
        _trials_path = RESULTS / "all_trials.json"
        _trials_path.write_text(json.dumps(all_results, indent=2))

        # Brief cooldown so CUDA driver settles (subprocess already freed memory)
        time.sleep(5)

    # ── final report ──────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("OPTIMIZATION COMPLETE — %d trials", n_trials)

    best = optimizer.best_config
    if best:
        log.info("Best config: rank=%d  alpha=%.1f  pplx=%.4f",
                 best.rank, best.alpha, min(optimizer.buffer.Y_pplx))

    pareto = optimizer.pareto_front()
    log.info("Pareto front: %d configs", len(pareto))
    for p in pareto:
        log.info("  trial=%d  rank=%d  pplx=%.4f  vram=%.2f GB",
                 p["trial_id"], p["rank"], p["perplexity"], p["vram_gb"])

    # Final saves
    sur_trainer.save()
    log.info("Surrogate model saved.")
    log.info("=" * 60)
    log.info("All results in %s", RESULTS / "all_trials.json")
    log.info("DONE.")


if __name__ == "__main__":
    main()
