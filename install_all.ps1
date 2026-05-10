# install_all.ps1 - AutoPEFT_Qwen_Agent full environment setup
# Run: powershell -ExecutionPolicy Bypass -File .\install_all.ps1

$ErrorActionPreference = "Continue"
$PYTHON = "$PSScriptRoot\.venv\Scripts\python.exe"

function Step($n, $label) {
    Write-Host ""
    Write-Host "[$n/8] $label" -ForegroundColor Cyan
    Write-Host ("-" * 60) -ForegroundColor DarkGray
}

Clear-Host
Write-Host "============================================================" -ForegroundColor Magenta
Write-Host "  AutoPEFT_Qwen_Agent -- Full Environment Setup" -ForegroundColor Magenta
Write-Host "  RTX 5080 (Blackwell) + Intel Core Ultra 9 NPU" -ForegroundColor Magenta
Write-Host "============================================================" -ForegroundColor Magenta
Write-Host "  Python : $(& $PYTHON --version 2>&1)"
Write-Host "  uv     : $(uv --version 2>&1)"
Write-Host "============================================================" -ForegroundColor Magenta

Step 1 "PyTorch 2.x + CUDA 12.8  (~2.5 GB download)"
Write-Host "  Source: https://download.pytorch.org/whl/cu128" -ForegroundColor DarkGray
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 --python $PYTHON
if ($LASTEXITCODE -ne 0) { Write-Host "FATAL: PyTorch failed" -ForegroundColor Red; Read-Host "Press Enter to exit"; exit 1 }
Write-Host "  OK: PyTorch" -ForegroundColor Green

Step 2 "Triton >= 3.3.1  (Blackwell NVFP4 kernels)"
uv pip install "triton>=3.3.1" --python $PYTHON
Write-Host "  OK: Triton" -ForegroundColor Green

Step 3 "Transformers / PEFT / Accelerate / BitsAndBytes / datasets / TRL"
uv pip install "transformers>=4.49.0" "peft>=0.14.0" "accelerate>=1.4.0" "bitsandbytes>=0.45.3" "datasets>=3.3.0" "tokenizers>=0.21.0" "sentencepiece>=0.2.0" "trl>=0.13.0" "huggingface_hub>=0.28.0" "hf_transfer>=0.1.8" --python $PYTHON
Write-Host "  OK: Core ML stack" -ForegroundColor Green

Step 4 "Unsloth (Blackwell 4-bit support) from GitHub"
uv pip install "git+https://github.com/unslothai/unsloth.git" unsloth_zoo --python $PYTHON
Write-Host "  OK: Unsloth" -ForegroundColor Green

Step 5 "BoTorch / gpytorch / pynvml"
uv pip install "botorch>=0.12.0" "gpytorch>=1.13.0" "pynvml>=11.5.0" --python $PYTHON
Write-Host "  OK: BoTorch + pynvml" -ForegroundColor Green

Step 6 "DVC / MLflow / Weights-and-Biases"
uv pip install "dvc>=3.59.0" "mlflow>=2.20.0" "wandb>=0.19.0" --python $PYTHON
Write-Host "  OK: MLOps stack" -ForegroundColor Green

Step 7 "Intel IPEX-LLM (Core Ultra 9 NPU)"
uv pip install "intel-extension-for-pytorch" --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/cpu/us/ --python $PYTHON
uv pip install "ipex-llm[cpp]" --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/cpu/us/ --python $PYTHON
Write-Host "  OK: IPEX-LLM (failures non-fatal)" -ForegroundColor Yellow

Step 8 "Utilities: pydantic / numpy / pandas / matplotlib / jupyter / pytest"
uv pip install "pydantic>=2.10.0" "numpy>=2.2.0" "pandas>=2.2.0" "matplotlib>=3.10.0" "scipy>=1.15.0" "scikit-learn>=1.6.0" "tqdm>=4.67.0" "requests>=2.32.0" "gguf>=0.10.0" "jupyter>=1.1.0" "ipywidgets>=8.1.0" "flake8>=7.2.0" "black>=25.1.0" "pytest>=8.3.0" --python $PYTHON
Write-Host "  OK: Utilities" -ForegroundColor Green

Write-Host ""
Write-Host "============================================================" -ForegroundColor Magenta
Write-Host "  VERIFICATION" -ForegroundColor Magenta
Write-Host "============================================================" -ForegroundColor Magenta

& $PYTHON -c "import torch; print('  torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
& $PYTHON -c "import transformers; print('  transformers', transformers.__version__)"
& $PYTHON -c "import peft; print('  peft', peft.__version__)"
& $PYTHON -c "import unsloth; print('  unsloth OK')"
& $PYTHON -c "import botorch; print('  botorch', botorch.__version__)"
& $PYTHON -c "import pynvml; pynvml.nvmlInit(); h=pynvml.nvmlDeviceGetHandleByIndex(0); m=pynvml.nvmlDeviceGetMemoryInfo(h); print('  pynvml OK VRAM=' + str(round(m.total/1e9,1)) + 'GB')"
& $PYTHON -c "import datasets; print('  datasets', datasets.__version__)"
& $PYTHON -c "import dvc; print('  dvc', dvc.__version__)"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Magenta
Write-Host "  DONE! Next steps:" -ForegroundColor Magenta
Write-Host "    Activate : .\.venv\Scripts\activate" -ForegroundColor White
Write-Host "    Download : python download_assets.py --all --workers 32" -ForegroundColor White
Write-Host "    Notebook : jupyter notebook AutoPEFT_Agent_UI.ipynb" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Magenta
Read-Host "Press Enter to close"