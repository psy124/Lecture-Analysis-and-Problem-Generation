@echo off
setlocal

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\build_release.py %*
    if errorlevel 1 goto :fail
    goto :done
)

if exist "runtime\python\python.exe" (
    "runtime\python\python.exe" scripts\build_release.py %*
    if errorlevel 1 goto :fail
    goto :done
)

where python >nul 2>&1
if not errorlevel 1 (
    python scripts\build_release.py %*
    if errorlevel 1 goto :fail
    goto :done
)

where py >nul 2>&1
if not errorlevel 1 (
    py -3 scripts\build_release.py %*
    if errorlevel 1 goto :fail
    goto :done
)

echo [ERROR] Python interpreter not found.
exit /b 1

:fail
echo [ERROR] Release package build failed.
exit /b 1

:done
echo.
echo Release archive is ready under .\dist\
exit /b 0
