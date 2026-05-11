# AutoPEFT Agent — How to Run Everything

**Hardware target:** NVIDIA RTX 5080 (Blackwell sm_120) · Intel Core Ultra 9 · 32 GB RAM  
**Model:** Qwen2.5-7B-Instruct · QLoRA NF4 4-bit + Bayesian Optimization  

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Launch the Full Dashboard (Website)](#2-launch-the-full-dashboard-website)
3. [Run the Optimization (Train 30 Trials)](#3-run-the-optimization-train-30-trials)
4. [View Results Without Training](#4-view-results-without-training)
5. [Open the Analysis Notebook](#5-open-the-analysis-notebook)
6. [Regenerate Benchmarks JSON](#6-regenerate-benchmarks-json)
7. [Environment Sanity Check](#7-environment-sanity-check)
8. [Quick Reference (All Commands)](#8-quick-reference-all-commands)

---

## 1. Prerequisites

All commands assume you are in the `AutoPEFT_Qwen_Agent\` directory:

```powershell
cd "C:\Users\demon\Desktop\SEM 6\DNN\Project\AutoPEFT_Qwen_Agent"
```

The `.venv` virtual environment must be activated (or use full paths as shown below).  
Node.js must be installed for the dashboard frontend.

---

## 2. Launch the Full Dashboard (Website)

The dashboard is a React frontend + FastAPI backend. You need **both** running simultaneously.

### Option A — One-click launcher (recommended)

Opens two new PowerShell windows automatically:

```powershell
.\start_dashboard.ps1
```

- **API Backend** → `http://localhost:8000`
- **React Dashboard** → `http://localhost:5173`
- **API Docs (Swagger)** → `http://localhost:8000/docs`

### Option B — Manual (two separate terminals)

**Terminal 1 — Backend API:**
```powershell
.\.venv\Scripts\uvicorn.exe api_server:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — Frontend:**
```powershell
cd dashboard
npm run dev
```

Then open `http://localhost:5173` in your browser.

### Option C — Frontend only (no live data, uses static JSON)

If you just want to view the dashboard with existing results (no API needed):

```powershell
cd dashboard
npm run dev
```

The dashboard will show the pre-saved results from `results_and_logs/` via the API.  
Charts and trial cards work even without training running.

---

## 3. Run the Optimization (Train 30 Trials)

> **Warning:** This will use your GPU at ~92% utilization for 30–90 minutes depending on trial VRAM settings. Close other GPU workloads first.

### Full 30-trial run (recommended)

```powershell
.\.venv\Scripts\python.exe run_optimization.py --trials 30
```

### Smoke test — 3 trials, 10 steps each (~5 minutes, validates the pipeline)

```powershell
.\.venv\Scripts\python.exe run_optimization.py --smoke
```

### Custom number of trials

```powershell
.\.venv\Scripts\python.exe run_optimization.py --trials 10
```

### Via the dashboard UI

1. Start both dashboard + API (see §2)
2. Open `http://localhost:5173`
3. Click the **"Run 30 Trials"** button in the top navigation bar
4. Watch trials appear live in the "Optimization History" section
5. Click **"Stop"** to abort early (saves results so far)

### Via the orchestration notebook

Open `AutoPEFT_Agent_UI.ipynb` — Cell 3 runs the full optimization loop inline.  
(Slower than the subprocess approach but lets you inspect intermediate state.)

### What gets written

| File | Description |
|------|-------------|
| `results_and_logs/all_trials.json` | Every trial's config, perplexity, VRAM, abort status |
| `results_and_logs/pareto_front.json` | Pareto-optimal subset |
| `results_and_logs/vram_telemetry.csv` | Per-second VRAM readings during training |
| `results_and_logs/optimizer_stdout.log` | Full training log |
| `checkpoints/trial_NNN/adapter/` | Saved LoRA adapter weights per trial |

---

## 4. View Results Without Training

You already have results from the completed 30-trial run. No GPU or training needed.

### Option A — Open the dashboard (static data)

```powershell
# Terminal 1 (backend needed to serve the JSON files via API):
.\.venv\Scripts\uvicorn.exe api_server:app --host 0.0.0.0 --port 8000

# Terminal 2:
cd dashboard
npm run dev
```

Then open `http://localhost:5173`.

### Option B — Run the analysis notebook

See §5 below — produces all charts as PNG files without any web server.

### Option C — Quick Python one-liner

```powershell
.\.venv\Scripts\python.exe -c "
import json
from pathlib import Path
trials = json.loads(Path('results_and_logs/all_trials.json').read_text())
ok = [t for t in trials if not t['aborted']]
best = min(ok, key=lambda t: t['perplexity'])
print(f'Completed: {len(ok)}/{len(trials)} trials')
print(f'Best perplexity: {best[\"perplexity\"]:.4f}  (Trial {best[\"trial_id\"]})')
print(f'Best config: r={best[\"rank\"]}, alpha={best[\"alpha\"]:.0f}, dropout={best[\"dropout\"]:.3f}')
print(f'Modules: {best[\"modules\"]}')
"
```

---

## 5. Open the Analysis Notebook

There are **two notebooks**:

### `AutoPEFT_Results_Analysis.ipynb` — Charts & results (no training required)

Reproduces every dashboard chart in Jupyter. Reads the saved JSON results.

```powershell
.\.venv\Scripts\jupyter.exe notebook AutoPEFT_Results_Analysis.ipynb
```

Or with Jupyter Lab:
```powershell
.\.venv\Scripts\jupyter.exe lab AutoPEFT_Results_Analysis.ipynb
```

**What it produces:**
- `results_and_logs/key_metrics.png`
- `results_and_logs/loss_convergence.png`
- `results_and_logs/perplexity_distribution.png`
- `results_and_logs/pareto_front.png`
- `results_and_logs/peft_comparison.png`
- `results_and_logs/config_analysis.png`
- `results_and_logs/convergence.png`
- `results_and_logs/final_summary.png`

### `AutoPEFT_Agent_UI.ipynb` — Full pipeline orchestration

Runs the entire pipeline (data download → optimization → export) inline.

```powershell
.\.venv\Scripts\jupyter.exe notebook AutoPEFT_Agent_UI.ipynb
```

---

## 6. Regenerate Benchmarks JSON

If you run more trials and want to update `benchmarks.json` (which powers the dashboard's Benchmarks section):

```powershell
.\.venv\Scripts\python.exe generate_benchmarks.py
```

This reads all `checkpoints/trial_*/` directories and recomputes:
- Loss curves per trial
- Perplexity statistics
- PEFT comparison table
- Pareto front analysis

Run this after any new optimization run before refreshing the dashboard.

---

## 7. Environment Sanity Check

Validates GPU, CUDA, all required packages, and version compatibility:

```powershell
.\.venv\Scripts\python.exe sanity_check.py
```

Expected output: all `[PASS]` lines. `[WARN]` for optional packages (IPEX-LLM), `[FAIL]` means something needs fixing.

### Download model weights (first time only)

If the `models/Qwen2.5-7B-Instruct/` directory is empty or missing:

```powershell
.\.venv\Scripts\python.exe download_assets.py
```

This downloads ~15 GB from HuggingFace. Needs internet + enough disk space.

---

## 8. Quick Reference (All Commands)

```powershell
# ── Navigate to project ──────────────────────────────────────────────────
cd "C:\Users\demon\Desktop\SEM 6\DNN\Project\AutoPEFT_Qwen_Agent"


# ── DASHBOARD ────────────────────────────────────────────────────────────
.\start_dashboard.ps1                                         # one-click launch
.\.venv\Scripts\uvicorn.exe api_server:app --port 8000        # API only
cd dashboard && npm run dev                                    # frontend only
# → open http://localhost:5173


# ── OPTIMIZATION ─────────────────────────────────────────────────────────
.\.venv\Scripts\python.exe run_optimization.py --smoke        # quick test (3 trials)
.\.venv\Scripts\python.exe run_optimization.py --trials 30    # full run
.\.venv\Scripts\python.exe run_optimization.py --trials 10    # custom


# ── RESULTS & ANALYSIS ───────────────────────────────────────────────────
.\.venv\Scripts\jupyter.exe notebook AutoPEFT_Results_Analysis.ipynb  # charts notebook
.\.venv\Scripts\jupyter.exe notebook AutoPEFT_Agent_UI.ipynb           # orchestration notebook
.\.venv\Scripts\python.exe generate_benchmarks.py                      # refresh benchmarks.json


# ── UTILITIES ────────────────────────────────────────────────────────────
.\.venv\Scripts\python.exe sanity_check.py                    # environment check
.\.venv\Scripts\python.exe download_assets.py                 # download model weights
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `npm: not recognized` | Install Node.js from nodejs.org |
| Dashboard shows no data | Make sure API is running on port 8000 |
| `uvicorn: not found` | Run from `.venv` or use full path `.\.venv\Scripts\uvicorn.exe` |
| CUDA out of memory during training | The optimizer auto-aborts at 15.5 GB ceiling. If crash happens before that, reduce `--rows 2000` |
| `model not found` | Run `download_assets.py` first |
| `benchmarks.json` is stale | Run `generate_benchmarks.py` after new trials |
| Dashboard shows 0 trials | API may be down — check Terminal 1 for errors |

---

*AutoPEFT Agent · Hardware-Aware Bayesian LLM Fine-Tuning · NVIDIA RTX 5080 + Blackwell sm_120*
