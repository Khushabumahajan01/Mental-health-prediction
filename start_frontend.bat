@echo off
echo Starting Streamlit Frontend on http://localhost:8501
cd /d "%~dp0"
set MENTAL_HEALTH_API_URL=http://127.0.0.1:8000
streamlit run app/app.py --server.port 8501
pause

