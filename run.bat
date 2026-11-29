@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"

echo ============================================================
echo   전공 강의 요점정리 ^& 객관식 예상문제 생성기 - 원클릭 실행
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [오류] Python이 설치되어 있지 않습니다.
    echo https://www.python.org/downloads/ 에서 Python 3.10 이상을 설치한 뒤 다시 실행해 주세요.
    echo (설치 시 "Add python.exe to PATH" 옵션을 꼭 체크하세요.)
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 가상환경(.venv)을 처음 생성하는 중입니다...
    python -m venv .venv
    if errorlevel 1 (
        echo [오류] 가상환경 생성에 실패했습니다.
        pause
        exit /b 1
    )
)

if not exist ".venv\.deps_installed" (
    echo [2/3] 필수 패키지를 설치하는 중입니다 (최초 1회만 약 30초~1분 소요)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [오류] 패키지 설치에 실패했습니다. 인터넷 연결을 확인해 주세요.
        pause
        exit /b 1
    )
    type nul > ".venv\.deps_installed"
) else (
    echo [2/3] 패키지 설치 완료됨 (바로 실행합니다)
)

echo [3/3] Streamlit 앱을 실행합니다...
echo 브라우저가 자동으로 열리지 않으면 http://localhost:8501 로 접속하세요.
echo (종료하려면 이 창을 닫거나 Ctrl+C 를 누르세요.)
echo.

".venv\Scripts\streamlit.exe" run app.py

if errorlevel 1 (
    echo.
    echo [오류] 앱 실행 중 문제가 발생했습니다.
    pause
)
endlocal
