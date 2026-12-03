#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  전공 강의 요점정리 & 객관식 예상문제 생성기 - 원클릭 실행"
echo "============================================================"

if [ ! -x ".venv/bin/python" ]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[오류] python3가 설치되어 있지 않습니다. Python 3.10 이상을 설치해 주세요."
    exit 1
  fi
  echo "[1/4] 가상환경(.venv) 생성 중..."
  python3 -m venv .venv
fi

if [ ! -f ".venv/.deps_installed" ] || ! cmp -s requirements.txt ".venv/.deps_installed"; then
  echo "[2/4] 필수 패키지 설치 중 (최초 1회 또는 업데이트 시 소요)..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt ".venv/.deps_installed"
else
  echo "[2/4] 패키지 설치 완료됨 (바로 실행합니다)"
fi

echo "[3/4] 로컬 Ollama AI 서버 확인 및 자동 실행 중..."
.venv/bin/python -m src.local_server || true

echo "[4/4] Streamlit 앱 실행 중... (http://localhost:8501)"
exec .venv/bin/streamlit run app.py
