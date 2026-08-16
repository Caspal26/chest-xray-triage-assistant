@echo off
REM Chest X-Ray Triage Assistant — double-click launcher
REM NOT A MEDICAL DEVICE. Educational demonstration only.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    "C:\Users\Caspal\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)

if not exist "artifacts\metrics.json" (
    echo Downloading data and training the model ^(about 2 minutes^)...
    .venv\Scripts\python.exe -m src.train
)

echo.
echo Starting the app at http://localhost:8508
echo Press Ctrl+C in this window to stop it.
echo.
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8508

pause
