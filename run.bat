@echo off
setlocal

cd /d "%~dp0"

echo ============================================================
echo   Lecture Study Guide and MCQ Generator - One-Click Launcher
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure to check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

if not exist ".venv\.deps_installed" (
    echo [2/3] Installing required packages (first run only, ~30-60s)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. Check your internet connection.
        pause
        exit /b 1
    )
    type nul > ".venv\.deps_installed"
) else (
    echo [2/3] Dependencies already installed.
)

echo [3/3] Starting Streamlit app at http://localhost:8501 ...
echo Close this window or press Ctrl+C to stop the server.
echo.

start /b "" ".venv\Scripts\python.exe" -c "import time, webbrowser; time.sleep(2.5); webbrowser.open('http://localhost:8501')"
".venv\Scripts\streamlit.exe" run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit exited with an error.
    pause
)
endlocal
