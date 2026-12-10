@echo off
cd /d "%~dp0"
echo Working directory: %CD%

set PY=python
where python >nul 2>&1
if errorlevel 1 (
    where py >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python was not found in PATH.
        pause
        exit /b 1
    )
    set PY=py
)

echo Stopping any old server on port 8501...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8501 ^| findstr LISTENING') do taskkill /F /PID %%a >nul 2>&1

if not exist "models\best_model.joblib" (
    echo Training ML models on APL_Logistics.csv...
    %PY% -m src.train
    if errorlevel 1 (
        echo ERROR: Model training failed.
        pause
        exit /b 1
    )
)

echo Launching APL Logistics Unified Dashboard on http://localhost:8501 ...
%PY% -m streamlit run app.py --server.port 8501
pause
