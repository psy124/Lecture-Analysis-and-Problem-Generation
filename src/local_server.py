"""로컬 AI 서버(Ollama) 상태 점검 및 자동 실행 유틸리티."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from src.config import allow_local_base_url, is_external_deployment

OLLAMA_DEFAULT_HOST = "127.0.0.1"
OLLAMA_DEFAULT_PORT = 11434
OLLAMA_HEALTH_URL = f"http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}/api/tags"

OllamaStartStatus = Literal[
    "already_running",
    "started",
    "starting",
    "not_installed",
    "skipped_policy",
    "failed",
]


@dataclass(frozen=True)
class OllamaEnsureResult:
    """Ollama 자동 실행 점검 결과."""

    status: OllamaStartStatus
    message: str
    executable: str = ""

    @property
    def is_ready(self) -> bool:
        return self.status in ("already_running", "started")


def is_ollama_default_url(base_url: str) -> bool:
    """주어진 Base URL이 로컬 기본 Ollama 엔드포인트(localhost/127.0.0.1:11434)인지 판별한다."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host not in ("localhost", "127.0.0.1", "::1"):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    return port == OLLAMA_DEFAULT_PORT


def find_ollama_executable() -> str | None:
    """PATH 및 운영체제 기본 설치 경로에서 ollama 실행 파일을 찾는다."""
    found = shutil.which("ollama")
    if found:
        return found

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        candidates = []
        if local_app_data:
            candidates.append(Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe")
        user_profile = os.environ.get("USERPROFILE", "").strip()
        if user_profile:
            candidates.append(
                Path(user_profile) / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
            )
        for path in candidates:
            if path.is_file():
                return str(path)
    else:
        for candidate in ("/usr/local/bin/ollama", "/opt/homebrew/bin/ollama", "/usr/bin/ollama"):
            if Path(candidate).is_file():
                return candidate

    return None


def is_ollama_running(
    health_url: str = OLLAMA_HEALTH_URL,
    timeout_sec: float = 1.0,
) -> bool:
    """로컬 Ollama HTTP 서버가 응답하는지 프록시 우회 방식으로 확인한다."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(health_url, method="GET")
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            return 200 <= getattr(resp, "status", 200) < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def ensure_ollama_running(
    *,
    wait_timeout_sec: float = 10.0,
    poll_interval_sec: float = 0.4,
    health_url: str = OLLAMA_HEALTH_URL,
) -> OllamaEnsureResult:
    """Ollama 서버가 꺼져 있으면 백그라운드로 자동 실행하고 준비될 때까지 대기한다."""
    if is_external_deployment() or not allow_local_base_url():
        return OllamaEnsureResult(
            status="skipped_policy",
            message="외부 배포 정책에 따라 로컬 Ollama 자동 실행을 건너뜁니다.",
        )

    if is_ollama_running(health_url=health_url, timeout_sec=1.0):
        return OllamaEnsureResult(
            status="already_running",
            message=f"Ollama 서버가 이미 실행 중입니다 (http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}).",
        )

    ollama_exe = find_ollama_executable()
    if not ollama_exe:
        return OllamaEnsureResult(
            status="not_installed",
            message="Ollama가 설치되어 있지 않아 자동 실행을 건너뜁니다 (API/Mock 모드는 정상 사용 가능).",
        )

    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        popen_kwargs["creationflags"] = creation_flags
    else:
        popen_kwargs["start_new_session"] = True

    try:
        subprocess.Popen([ollama_exe, "serve"], **popen_kwargs)  # type: ignore[arg-type]
    except Exception as exc:
        return OllamaEnsureResult(
            status="failed",
            message=f"Ollama 서버 자동 실행에 실패했습니다: {exc}",
            executable=ollama_exe,
        )

    deadline = time.monotonic() + max(0.0, wait_timeout_sec)
    while time.monotonic() < deadline:
        if is_ollama_running(health_url=health_url, timeout_sec=1.0):
            return OllamaEnsureResult(
                status="started",
                message=f"Ollama 서버를 자동으로 시작했습니다 (http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}).",
                executable=ollama_exe,
            )
        time.sleep(max(0.05, poll_interval_sec))

    return OllamaEnsureResult(
        status="starting",
        message="Ollama 서버 시작을 요청했습니다 (백그라운드에서 초기화 중).",
        executable=ollama_exe,
    )


def main() -> int:
    """런처(run.bat / run.sh)에서 호출하는 CLI 엔트리포인트."""
    result = ensure_ollama_running()
    status_prefix = {
        "already_running": "[Ollama] Already running at http://127.0.0.1:11434",
        "started": "[Ollama] Started local server at http://127.0.0.1:11434",
        "starting": "[Ollama] Server startup initiated (warming up in background)...",
        "not_installed": "[Ollama] Not installed - skipping auto-start (Mock/API mode still works).",
        "skipped_policy": "[Ollama] Auto-start skipped by external deployment policy.",
        "failed": f"[Ollama] Auto-start failed: {result.message}",
    }.get(result.status, f"[Ollama] {result.message}")
    print(status_prefix, flush=True)
    # Ollama 자동 실행 실패가 Streamlit 앱 실행 자체를 막지 않도록 항상 0 반환
    return 0


if __name__ == "__main__":
    sys.exit(main())
