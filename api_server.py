# -*- coding: utf-8 -*-
"""
api_server.py  —  AutoPEFT Dashboard Backend
FastAPI server exposing optimization results + live training control.
Run with: .venv/Scripts/uvicorn api_server:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pynvml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

ROOT          = Path(__file__).parent
RESULTS_DIR   = ROOT / "results_and_logs"
TRIALS_FILE   = RESULTS_DIR / "all_trials.json"
PARETO_FILE   = RESULTS_DIR / "pareto_front.json"
VRAM_FILE     = RESULTS_DIR / "vram_telemetry.csv"
VENV_PYTHON   = str(ROOT / ".venv" / "Scripts" / "python.exe")
OPTIMIZER_LOG = RESULTS_DIR / "optimizer_stdout.log"

app = FastAPI(title="AutoPEFT API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_training_proc: Optional[subprocess.Popen] = None


# ── helpers ──────────────────────────────────────────────────────────────────

def _read_json(path: Path, default: Any = None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _gpu_live() -> Dict[str, float]:
    """Return live GPU info via pynvml."""
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        name = pynvml.nvmlDeviceGetName(h)
        return {
            "name": name,
            "vram_used_gb": round(mem.used / 1e9, 3),
            "vram_total_gb": round(mem.total / 1e9, 3),
            "vram_free_gb": round(mem.free / 1e9, 3),
            "utilization_pct": util.gpu,
            "temperature_c": temp,
        }
    except Exception:
        return {
            "name": "RTX 5080 Laptop GPU",
            "vram_used_gb": 0,
            "vram_total_gb": 17.1,
            "vram_free_gb": 17.1,
            "utilization_pct": 0,
            "temperature_c": 0,
        }


# ── routes ───────────────────────────────────────────────────────────────────

@app.get("/api/status")
def get_status():
    global _training_proc
    running = _training_proc is not None and _training_proc.poll() is None
    trials  = _read_json(TRIALS_FILE, [])
    pareto  = _read_json(PARETO_FILE, [])
    valid   = [t for t in trials if not t.get("aborted")]
    best    = min((t["perplexity"] for t in valid), default=None)
    gpu     = _gpu_live()
    return {
        "running": running,
        "pid": _training_proc.pid if running else None,
        "total_trials": 30,
        "completed_trials": len(trials),
        "best_perplexity": round(best, 4) if best else None,
        "pareto_size": len(pareto),
        "gpu": gpu,
    }


@app.get("/api/trials")
def get_trials() -> List[Dict]:
    trials = _read_json(TRIALS_FILE, [])
    pareto = {p["trial_id"] for p in _read_json(PARETO_FILE, [])}
    for t in trials:
        t["is_pareto"] = t["trial_id"] in pareto
    return trials


@app.get("/api/pareto")
def get_pareto() -> List[Dict]:
    return _read_json(PARETO_FILE, [])


@app.get("/api/gpu")
def get_gpu():
    return _gpu_live()


@app.get("/api/vram/history")
def get_vram_history(n: int = 120):
    if not VRAM_FILE.exists():
        return []
    rows: List[Dict] = []
    with VRAM_FILE.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                rows.append({
                    "ts": row["timestamp"][-8:],        # HH:MM:SS
                    "vram": float(row["vram_used_gb"]),
                    "trial_id": int(row["trial_id"]),
                })
            except Exception:
                pass
    return rows[-n:]


@app.get("/api/log")
def get_log(lines: int = 40):
    """Return last N lines of the optimizer stdout log."""
    if not OPTIMIZER_LOG.exists():
        return {"lines": []}
    text = OPTIMIZER_LOG.read_text(encoding="utf-8", errors="replace")
    all_lines = [l for l in text.splitlines() if l.strip()]
    return {"lines": all_lines[-lines:]}


@app.post("/api/run")
def run_optimization(trials: int = 30):
    global _training_proc
    if _training_proc and _training_proc.poll() is None:
        return {"status": "already_running", "pid": _training_proc.pid}

    RESULTS_DIR.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    log_fh = open(OPTIMIZER_LOG, "w", encoding="utf-8")
    _training_proc = subprocess.Popen(
        [VENV_PYTHON, str(ROOT / "run_optimization.py"), "--trials", str(trials)],
        cwd=str(ROOT),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    return {"status": "started", "pid": _training_proc.pid}


@app.get("/api/benchmarks")
def get_benchmarks():
    """Return precomputed benchmark report (auto-regenerates if stale)."""
    bench_file = RESULTS_DIR / "benchmarks.json"
    # Auto-regenerate if missing or any checkpoint is newer
    should_regen = not bench_file.exists()
    if not should_regen and (ROOT / "checkpoints").exists():
        bench_mtime = bench_file.stat().st_mtime
        for p in (ROOT / "checkpoints").rglob("trainer_state.json"):
            if p.stat().st_mtime > bench_mtime:
                should_regen = True
                break
    if should_regen:
        try:
            import subprocess as _sp
            _sp.run([str(ROOT / ".venv" / "Scripts" / "python.exe"),
                     str(ROOT / "generate_benchmarks.py")],
                    cwd=str(ROOT), timeout=20)
        except Exception:
            pass
    return _read_json(bench_file, {})


@app.get("/api/losshistory")
def get_loss_history():
    """Return per-trial loss curves from trainer_state.json files."""
    ckpt_dir = ROOT / "checkpoints"
    result = []
    if not ckpt_dir.exists():
        return result
    for td in sorted(ckpt_dir.iterdir()):
        if not td.is_dir() or not td.name.startswith("trial_"):
            continue
        ckpts = sorted(
            [d for d in td.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda d: int(d.name.split("-")[1]),
        )
        if not ckpts:
            continue
        sp = ckpts[-1] / "trainer_state.json"
        if not sp.exists():
            continue
        state = _read_json(sp, {})
        logs  = state.get("log_history", [])
        curve = [{"step": r["step"], "loss": r["loss"]} for r in logs if "loss" in r]
        if curve:
            cfg = _read_json(ckpts[-1] / "adapter_config.json", {})
            result.append({
                "trial_id": int(td.name.split("_")[1]),
                "n_steps":  len(curve),
                "curve":    curve,
                "rank":     cfg.get("r", "?"),
                "alpha":    cfg.get("lora_alpha", "?"),
            })
    return result


@app.post("/api/stop")
def stop_optimization():
    global _training_proc
    if _training_proc and _training_proc.poll() is None:
        _training_proc.terminate()
        return {"status": "stopped"}
    return {"status": "not_running"}


# ── SSE live stream ───────────────────────────────────────────────────────────

@app.get("/api/stream")
async def sse_stream():
    """Server-Sent Events: push status + gpu data every 2 seconds."""
    async def generator():
        while True:
            status = get_status()
            data   = json.dumps(status)
            yield f"data: {data}\n\n"
            await asyncio.sleep(2)
    return StreamingResponse(generator(), media_type="text/event-stream")
