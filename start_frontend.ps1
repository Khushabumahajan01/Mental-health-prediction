# Start Streamlit Frontend
Write-Host "Starting Streamlit Frontend on http://localhost:8501" -ForegroundColor Green
Set-Location $PSScriptRoot
$env:MENTAL_HEALTH_API_URL = "http://127.0.0.1:8000"
streamlit run app/app.py --server.port 8501

