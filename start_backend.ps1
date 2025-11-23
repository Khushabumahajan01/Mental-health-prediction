# Start FastAPI Backend
Write-Host "Starting FastAPI Backend on http://127.0.0.1:8000" -ForegroundColor Green
Set-Location $PSScriptRoot
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

