#!/usr/bin/env bash
# ============================================================
# setup_blackwell.sh
# RTX 5080 (Blackwell sm_120) + Intel Core Ultra 9 NPU
# One-shot environment bootstrap for AutoPEFT_Qwen_Agent
#
# WSL2 .wslconfig prerequisite (edit %USERPROFILE%\.wslconfig on Windows):
#   [wsl2]
#   memory=16GB
#   processors=4
#   swap=2GB
#   gpuSupport=true
#
# Run: bash setup_blackwell.sh
# ============================================================

set -euo pipefail

# ---------- Colour helpers ----------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ---------- 1. Verify CUDA 12.8+ ---
info "Checking CUDA version..."
if ! command -v nvcc &>/dev/null; then
    warn "nvcc not found — ensure CUDA 12.8 toolkit is installed and on PATH."
else
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
    info "CUDA version detected: ${CUDA_VER}"
fi

# ---------- 2. Python virtual environment ----------
VENV_DIR="$(dirname "$0")/.venv"
info "Creating Python virtual environment at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

# ---------- 3. Upgrade pip / setuptools ----------
pip install --upgrade pip setuptools wheel build

# ---------- 4. Export Blackwell CUDA architecture list ----------
export TORCH_CUDA_ARCH_LIST="12.0"
info "TORCH_CUDA_ARCH_LIST set to: ${TORCH_CUDA_ARCH_LIST}"

# ---------- 5. Install PyTorch with CUDA 12.8 ----------
info "Installing PyTorch (CUDA 12.8 build)..."
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

# ---------- 6. Install Triton (>= 3.3.1 for Blackwell NVFP4) ----------
info "Installing Triton >= 3.3.1..."
pip install "triton>=3.3.1"

# ---------- 7. Build Xformers from source with --no-build-isolation ----------
info "Building Xformers from source (Blackwell sm_120 support)..."
TORCH_CUDA_ARCH_LIST="12.0" pip install xformers \
    --no-build-isolation \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    || warn "Xformers build failed — continuing without it (Unsloth has fallback kernels)."

# ---------- 8. Install core dependencies ----------
info "Installing core requirements..."
pip install -r "$(dirname "$0")/requirements.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu128

# ---------- 9. Install Unsloth (Blackwell edition) ----------
info "Installing Unsloth..."
pip install "unsloth[cu128-torch260] @ git+https://github.com/unslothai/unsloth.git" \
    || pip install "unsloth>=2025.3.0"

# ---------- 10. Install Intel IPEX-LLM for NPU inference ----------
info "Installing Intel IPEX-LLM (CPU/NPU backend)..."
pip install ipex-llm[cpp] \
    --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/cpu/us/ \
    || warn "IPEX-LLM install failed — NPU inference will be unavailable. Install manually."

# ---------- 11. Initialize DVC (Data Version Control) ----------
info "Initialising DVC for storage orchestration..."
cd "$(dirname "$0")"
if [ ! -d ".dvc" ]; then
    dvc init
    dvc config core.autostage true
    info "DVC initialised. Add a remote with: dvc remote add -d myremote s3://bucket/path"
else
    info "DVC already initialised."
fi

# ---------- 12. Verify GPU is visible ----------
info "Verifying GPU access..."
python3 -c "
import torch, sys
if not torch.cuda.is_available():
    print('[WARN] CUDA not available — training will use CPU (not recommended).')
    sys.exit(0)
props = torch.cuda.get_device_properties(0)
print(f'GPU: {props.name}')
print(f'VRAM: {props.total_memory / 1e9:.1f} GB')
print(f'SM Compute Capability: {props.major}.{props.minor}')
"

# ---------- 13. Verify pynvml ----------
info "Verifying pynvml telemetry..."
python3 -c "
import pynvml
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
name = pynvml.nvmlDeviceGetName(h).decode() if isinstance(pynvml.nvmlDeviceGetName(h), bytes) else pynvml.nvmlDeviceGetName(h)
mem = pynvml.nvmlDeviceGetMemoryInfo(h)
print(f'pynvml OK: {name}, VRAM total={mem.total/1e9:.1f}GB free={mem.free/1e9:.1f}GB')
pynvml.nvmlShutdown()
" || warn "pynvml check failed — GPU may not be accessible yet."

info "============================================================"
info " Setup complete. Activate with: source .venv/bin/activate"
info " Then run: jupyter notebook AutoPEFT_Agent_UI.ipynb"
info "============================================================"
