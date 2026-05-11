# -*- coding: utf-8 -*-
"""
src/run_single_trial.py
========================
Isolated single-trial worker.  Launched as a fresh subprocess by
run_optimization.py so that every trial starts with a clean CUDA context
(no VRAM fragmentation carry-over from previous trials).

Usage (called internally by run_optimization.py):
    python -m src.run_single_trial --config <config.json> --out <result.json>
                                   [--n-steps 50] [--max-rows None]
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Trial")

# ── ensure project root is on path ───────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   required=True, help="Path to config JSON")
    parser.add_argument("--out",      required=True, help="Path to write result JSON")
    parser.add_argument("--n-steps",  type=int, default=50)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    # ── load config from JSON ──────────────────────────────────────────────
    cfg_dict = json.loads(Path(args.config).read_text())
    from src.config_space import PEFTConfig
    config = PEFTConfig(
        trial_id       = cfg_dict["trial_id"],
        rank           = cfg_dict["rank"],
        alpha          = cfg_dict["alpha"],
        dropout        = cfg_dict["dropout"],
        target_modules = cfg_dict["target_modules"],
    )
    log.info("Trial %d: rank=%d alpha=%.1f dropout=%.4f modules=%s",
             config.trial_id, config.rank, config.alpha,
             config.dropout, config.target_modules)

    # ── telemetry ─────────────────────────────────────────────────────────
    from src.telemetry_manager import TelemetryMonitor
    monitor = TelemetryMonitor(trial_id=config.trial_id, poll_interval_s=2.0)
    monitor.start()

    # ── training ──────────────────────────────────────────────────────────
    from src.unsloth_trainer import train
    result = train(
        config   = config,
        n_steps  = args.n_steps,
        monitor  = monitor,
        max_rows = args.max_rows,
    )
    peak_vram = monitor.stop()

    # ── write result ──────────────────────────────────────────────────────
    out = {
        "trial_id":     config.trial_id,
        "rank":         config.rank,
        "alpha":        config.alpha,
        "dropout":      config.dropout,
        "modules":      config.target_modules,
        "eval_pplx":    result.get("eval_pplx", 999.0),
        "peak_vram_gb": peak_vram,
        "aborted":      result.get("aborted", False),
        "checkpoint":   str(result.get("checkpoint", "")),
        "loss_curve":   result.get("loss_curve", []),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    log.info("Trial %d done: pplx=%.4f vram=%.2f GB aborted=%s",
             config.trial_id, out["eval_pplx"], peak_vram, out["aborted"])

    # ── cleanup before process exit (best-effort) ─────────────────────────
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    except Exception:
        pass


if __name__ == "__main__":
    main()
