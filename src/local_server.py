"""로컬 AI 서버(Ollama) 상태 점검 및 자동 실행 유틸리티."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from src.config import LOCAL_RECOMMENDED_MODELS, allow_local_base_url, is_external_deployment

OLLAMA_DEFAULT_HOST = "127.0.0.1"
OLLAMA_DEFAULT_PORT = 11434
OLLAMA_DEFAULT_BASE_URL = f"http://localhost:{OLLAMA_DEFAULT_PORT}/v1"
OLLAMA_HEALTH_URL = f"http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}/api/tags"
LM_STUDIO_DEFAULT_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_MODELS_URL = "http://127.0.0.1:1234/v1/models"
_EMBED_SKIP_KEYWORDS = ("embed", "rerank", "whisper", "tts", "clip")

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

    spawn_env = os.environ.copy()
    spawn_env.setdefault("OLLAMA_CONTEXT_LENGTH", "16384")

    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": spawn_env,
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


@dataclass(frozen=True)
class OptimalLocalConfig:
    """로컬 AI 모드용 자동 선택된 최적 서버·모델 설정."""

    runtime_label: str
    base_url: str
    model: str
    detected_models: tuple[str, ...] = field(default_factory=tuple)


def _fetch_json_no_proxy(url: str, timeout_sec: float = 1.5) -> dict | None:
    """프록시를 우회해 로컬 엔드포인트의 JSON 응답을 조회한다."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET")
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            if not (200 <= getattr(resp, "status", 200) < 300):
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _filter_chat_models(model_names: list[str]) -> list[str]:
    """임베딩·음성 등 비생성 모델을 제외한 채팅 모델 목록만 반환한다."""
    result: list[str] = []
    for name in model_names:
        clean = (name or "").strip()
        if not clean:
            continue
        lowered = clean.lower()
        if any(skip in lowered for skip in _EMBED_SKIP_KEYWORDS):
            continue
        if clean not in result:
            result.append(clean)
    return result


def pick_optimal_local_model(installed_models: list[str]) -> str:
    """설치된 로컬 모델 목록 중 한국어 요약·객관식 생성에 최적인 모델을 우선순위대로 고른다."""
    candidates = _filter_chat_models(installed_models)
    if not candidates:
        return LOCAL_RECOMMENDED_MODELS[0]

    for preferred in LOCAL_RECOMMENDED_MODELS:
        if preferred in candidates:
            return preferred
        pref_lower = preferred.lower()
        for cand in candidates:
            if cand.lower() == pref_lower or cand.lower().startswith(f"{pref_lower}-"):
                return cand

    return candidates[0]


def resolve_optimal_local_settings(*, probe_live: bool = True) -> OptimalLocalConfig:
    """로컬 AI 모드에서 사용할 최적의 런타임·URL·모델을 자동 결정한다."""
    default_model = LOCAL_RECOMMENDED_MODELS[0]
    default_cfg = OptimalLocalConfig(
        runtime_label="Ollama",
        base_url=OLLAMA_DEFAULT_BASE_URL,
        model=default_model,
    )
    if not probe_live or is_external_deployment() or not allow_local_base_url():
        return default_cfg

    # 1순위: Ollama (기본 localhost:11434)
    ollama_data = _fetch_json_no_proxy(OLLAMA_HEALTH_URL, timeout_sec=1.5)
    if ollama_data is not None:
        raw_models = [
            str(item.get("name", "")).strip()
            for item in ollama_data.get("models", [])
            if isinstance(item, dict)
        ]
        chat_models = _filter_chat_models(raw_models)
        if chat_models:
            return OptimalLocalConfig(
                runtime_label="Ollama",
                base_url=OLLAMA_DEFAULT_BASE_URL,
                model=pick_optimal_local_model(chat_models),
                detected_models=tuple(chat_models),
            )

    # 2순위: LM Studio (localhost:1234)
    lms_data = _fetch_json_no_proxy(LM_STUDIO_MODELS_URL, timeout_sec=1.0)
    if lms_data is not None:
        raw_models = [
            str(item.get("id", "")).strip()
            for item in lms_data.get("data", [])
            if isinstance(item, dict)
        ]
        chat_models = _filter_chat_models(raw_models)
        if chat_models:
            return OptimalLocalConfig(
                runtime_label="LM Studio",
                base_url=LM_STUDIO_DEFAULT_BASE_URL,
                model=pick_optimal_local_model(chat_models),
                detected_models=tuple(chat_models),
            )

    return default_cfg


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
