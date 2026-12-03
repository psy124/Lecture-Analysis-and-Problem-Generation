@echo off
setlocal

cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHON_EXE="
set "DEPS_STAMP="
set "USING_BUNDLED_PYTHON=0"

echo ============================================================
echo   Lecture Study Guide and MCQ Generator - One-Click Launcher
echo ============================================================
echo.

if not exist "runtime\python\python.exe" goto :check_venv
"runtime\python\python.exe" -V >nul 2>&1
if errorlevel 1 goto :check_venv
set "PYTHON_EXE=runtime\python\python.exe"
set "DEPS_STAMP=runtime\python\.deps_installed"
set "USING_BUNDLED_PYTHON=1"
echo [1/4] Using bundled portable Python runtime - no Python install required.
goto :check_deps

:check_venv
if not exist ".venv\Scripts\python.exe" goto :find_system_python
".venv\Scripts\python.exe" -V >nul 2>&1
if errorlevel 1 goto :find_system_python
set "PYTHON_EXE=.venv\Scripts\python.exe"
set "DEPS_STAMP=.venv\.deps_installed"
echo [1/4] Using existing virtual environment in .venv.
goto :check_deps

:find_system_python
where python >nul 2>&1
if errorlevel 1 goto :check_py_launcher
python -V >nul 2>&1
if errorlevel 1 goto :check_py_launcher
echo [1/4] Creating virtual environment in .venv...
python -m venv --clear .venv
if errorlevel 1 goto :venv_fail
set "PYTHON_EXE=.venv\Scripts\python.exe"
set "DEPS_STAMP=.venv\.deps_installed"
goto :check_deps

:check_py_launcher
where py >nul 2>&1
if errorlevel 1 goto :no_python
py -3 -V >nul 2>&1
if errorlevel 1 goto :no_python
echo [1/4] Creating virtual environment in .venv...
py -3 -m venv --clear .venv
if errorlevel 1 goto :venv_fail
set "PYTHON_EXE=.venv\Scripts\python.exe"
set "DEPS_STAMP=.venv\.deps_installed"

:check_deps
if not exist "%DEPS_STAMP%" goto :install_deps
if not exist "requirements.txt" goto :deps_ok
fc /b "requirements.txt" "%DEPS_STAMP%" >nul 2>&1
if not errorlevel 1 goto :deps_ok

:install_deps
echo [2/4] Installing required packages - first run only, ~30-60s...
"%PYTHON_EXE%" -m pip --version >nul 2>&1
if errorlevel 1 "%PYTHON_EXE%" -m ensurepip --upgrade >nul 2>&1
if "%USING_BUNDLED_PYTHON%"=="0" "%PYTHON_EXE%" -m pip install --upgrade pip >nul 2>&1
"%PYTHON_EXE%" -m pip install --no-warn-script-location -r requirements.txt
if errorlevel 1 goto :pip_fail
copy /y "requirements.txt" "%DEPS_STAMP%" >nul 2>&1
goto :start_ollama

:deps_ok
if "%USING_BUNDLED_PYTHON%"=="1" (
    echo [2/4] Dependencies already bundled - ready to launch offline.
) else (
    echo [2/4] Dependencies already installed.
)

:start_ollama
echo [3/4] Checking Ollama local AI server...
"%PYTHON_EXE%" -m src.local_server

:start_app
echo [4/4] Starting Streamlit app at http://localhost:8501 ...
echo Close this window or press Ctrl+C to stop the server.
echo.

start /b "" "%PYTHON_EXE%" -c "import time, webbrowser; time.sleep(2.5); webbrowser.open('http://localhost:8501')"
"%PYTHON_EXE%" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 goto :app_fail
goto :eof

:no_python
echo [ERROR] Python is not installed or not in PATH, and no bundled runtime\python was found.
echo Please download the full portable ZIP release or install Python 3.10+ from https://www.python.org/downloads/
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
