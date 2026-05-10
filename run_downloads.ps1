# download_assets.py launcher
# Waits for venv to be ready then downloads all assets with 32 workers

$PYTHON = "$PSScriptRoot\.venv\Scripts\python.exe"

Clear-Host
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  AutoPEFT Asset Downloader" -ForegroundColor Cyan
Write-Host "  32 parallel workers + hf_transfer (Rust backend)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Wait for python to be ready
$waited = 0
while (-not (Test-Path $PYTHON)) {
    Write-Host "  Waiting for .venv to be ready... ($waited s)" -ForegroundColor Yellow
    Start-Sleep 5
    $waited += 5
    if ($waited -gt 300) { Write-Host "Timeout waiting for venv. Run install_all.ps1 first." -ForegroundColor Red; Read-Host; exit 1 }
}

Write-Host "  venv ready. Starting downloads..." -ForegroundColor Green
Write-Host ""

Write-Host "[1] Stanford Alpaca dataset (32 workers)..." -ForegroundColor Cyan
& $PYTHON "$PSScriptRoot\download_assets.py" --data --workers 32

Write-Host ""
Write-Host "[2] Qwen2.5-7B-Instruct weights (hf_transfer)..." -ForegroundColor Cyan
Write-Host "  Note: ~15 GB download. Estimated time at 200Mbps: ~10 min" -ForegroundColor DarkGray
& $PYTHON "$PSScriptRoot\download_assets.py" --models --workers 32

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  All downloads complete!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Read-Host "Press Enter to close"