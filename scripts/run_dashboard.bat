@echo off
cd /d "%~dp0\.."
echo Starting Predictive Maintenance Monitoring Dashboard...
echo.
echo The dashboard will open in your browser automatically.
echo If it doesn't, navigate to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.
python -m streamlit run dashboard.py

