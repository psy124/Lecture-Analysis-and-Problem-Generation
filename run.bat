@echo off
setlocal

cd /d "%~dp0"

echo ============================================================
echo   Lecture Study Guide and MCQ Generator - One-Click Launcher
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" goto :find_system_python
".venv\Scripts\python.exe" -V >nul 2>&1
if not errorlevel 1 goto :check_deps

:find_system_python
where python >nul 2>&1
if errorlevel 1 goto :check_py_launcher
python -V >nul 2>&1
if errorlevel 1 goto :check_py_launcher
echo [1/4] Creating virtual environment in .venv...
python -m venv --clear .venv
if errorlevel 1 goto :venv_fail
goto :check_deps

:check_py_launcher
where py >nul 2>&1
if errorlevel 1 goto :no_python
py -3 -V >nul 2>&1
if errorlevel 1 goto :no_python
echo [1/4] Creating virtual environment in .venv...
py -3 -m venv --clear .venv
if errorlevel 1 goto :venv_fail

:check_deps
if not exist ".venv\.deps_installed" goto :install_deps
if not exist "requirements.txt" goto :deps_ok
fc /b "requirements.txt" ".venv\.deps_installed" >nul 2>&1
if not errorlevel 1 goto :deps_ok

:install_deps
echo [2/4] Installing required packages - first run only, ~30-60s...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :pip_fail
copy /y "requirements.txt" ".venv\.deps_installed" >nul 2>&1
goto :start_ollama

:deps_ok
echo [2/4] Dependencies already installed.

:start_ollama
echo [3/4] Checking Ollama local AI server...
".venv\Scripts\python.exe" -m src.local_server

:start_app
echo [4/4] Starting Streamlit app at http://localhost:8501 ...
echo Close this window or press Ctrl+C to stop the server.
echo.

start /b "" ".venv\Scripts\python.exe" -c "import time, webbrowser; time.sleep(2.5); webbrowser.open('http://localhost:8501')"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 goto :app_fail
goto :eof

:no_python
echo [ERROR] Python is not installed or not in PATH.
echo Please install Python 3.10+ from https://www.python.org/downloads/
echo Make sure to check "Add python.exe to PATH" during installation.
echo.
pause
exit /b 1

:venv_fail
echo [ERROR] Failed to create virtual environment.
pause
exit /b 1

:pip_fail
echo [ERROR] Package installation failed. Check your internet connection.
pause
exit /b 1

:app_fail
echo.
echo [ERROR] Streamlit exited with an error.
pause
exit /b 1
