# start_dashboard.ps1
# Launches the AutoPEFT FastAPI backend + React frontend in two terminal windows.
# Run from: AutoPEFT_Qwen_Agent\ directory

$Root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python  = Join-Path $Root ".venv\Scripts\python.exe"
$Uvicorn = Join-Path $Root ".venv\Scripts\uvicorn.exe"

Write-Host ""
Write-Host "  AutoPEFT Dashboard Launcher" -ForegroundColor Cyan
Write-Host "  =============================" -ForegroundColor Cyan
Write-Host ""

# --- Backend ---
Write-Host "  [1/2] Starting FastAPI backend on http://localhost:8000 ..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$Root'; Write-Host 'AutoPEFT API Server' -ForegroundColor Cyan; & '$Uvicorn' api_server:app --host 0.0.0.0 --port 8000 --reload"
)

Start-Sleep -Seconds 2

# --- Frontend ---
Write-Host "  [2/2] Starting React frontend on http://localhost:5173 ..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$Root\dashboard'; Write-Host 'AutoPEFT Dashboard' -ForegroundColor Cyan; npm run dev"
)

Start-Sleep -Seconds 3

Write-Host ""
Write-Host "  Dashboard:  http://localhost:5173" -ForegroundColor Green
Write-Host "  API:        http://localhost:8000/docs" -ForegroundColor Green
Write-Host ""
Write-Host "  Both servers are starting in new windows." -ForegroundColor Gray
Write-Host "  Press Ctrl+C in each window to stop." -ForegroundColor Gray
