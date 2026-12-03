"""로컬 AI 서버(Ollama) 상태 점검 및 자동 실행 유틸리티."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlparse

from src.config import LOCAL_RECOMMENDED_MODELS, allow_local_base_url, is_external_deployment

OLLAMA_DEFAULT_HOST = "127.0.0.1"
OLLAMA_DEFAULT_PORT = 11434
OLLAMA_DEFAULT_BASE_URL = f"http://localhost:{OLLAMA_DEFAULT_PORT}/v1"
OLLAMA_HEALTH_URL = f"http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}/api/tags"
OLLAMA_PULL_URL = f"http://{OLLAMA_DEFAULT_HOST}:{OLLAMA_DEFAULT_PORT}/api/pull"
LM_STUDIO_DEFAULT_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_MODELS_URL = "http://127.0.0.1:1234/v1/models"
BUNDLED_OLLAMA_REL_DIR = Path("runtime") / "ollama"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_EMBED_SKIP_KEYWORDS = ("embed", "rerank", "whisper", "tts", "clip")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:]{0,199}$")

OllamaPullStatus = Literal[
    "already_installed",
    "pulled",
    "disabled",
    "skipped_policy",
    "server_unavailable",
    "invalid_model",
    "failed",
]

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


def find_bundled_ollama_executable(project_root: Path | None = None) -> str | None:
    """배포본 내부(runtime/ollama/)에 동봉된 포터블 Ollama 실행 파일을 찾는다."""
    root = (project_root or _PROJECT_ROOT).resolve()
    ollama_dir = root / BUNDLED_OLLAMA_REL_DIR
    candidates = (
        [ollama_dir / "ollama.exe", ollama_dir / "ollama"]
        if os.name == "nt"
        else [ollama_dir / "ollama"]
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _is_bundled_ollama_path(executable: str, project_root: Path | None = None) -> bool:
    """실행 파일 경로가 배포본 내부 runtime/ollama/인지 판별한다."""
    if not executable:
        return False
    try:
        bundled_dir = ((project_root or _PROJECT_ROOT).resolve() / BUNDLED_OLLAMA_REL_DIR).resolve()
        exe_path = Path(executable).resolve()
        return bundled_dir == exe_path.parent or bundled_dir in exe_path.parents
    except OSError:
        return False


def _has_vulkan_only_backends(executable: str) -> bool:
    """CUDA/ROCm 없이 Vulkan 백엔드만 동봉된 경량 런타임인지 판별한다."""
    lib_dir = Path(executable).parent / "lib" / "ollama"
    if not lib_dir.is_dir():
        return False
    has_vulkan = (lib_dir / "vulkan").is_dir()
    has_cuda_or_rocm = any(
        child.is_dir() and (child.name.lower().startswith("cuda") or child.name.lower().startswith("rocm"))
        for child in lib_dir.iterdir()
    )
    return has_vulkan and not has_cuda_or_rocm


def find_ollama_executable(project_root: Path | None = None) -> str | None:
    """PATH, 운영체제 기본 설치 경로, 배포본 동봉(runtime/ollama/) 순으로 ollama 실행 파일을 찾는다."""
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

    return find_bundled_ollama_executable(project_root=project_root)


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
    if _has_vulkan_only_backends(ollama_exe):
        spawn_env.setdefault("OLLAMA_VULKAN", "1")

    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": spawn_env,
    }
    exe_parent = Path(ollama_exe).parent
    if exe_parent.is_dir():
        popen_kwargs["cwd"] = str(exe_parent)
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
    server_reachable: bool = False

    @property
    def needs_model_download(self) -> bool:
        """Ollama 서버는 응답하지만 설치된 채팅 모델이 하나도 없는 상태인지 여부."""
        return self.runtime_label == "Ollama" and self.server_reachable and not self.detected_models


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
    ollama_reachable = ollama_data is not None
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
                server_reachable=True,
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
                server_reachable=True,
            )

    if ollama_reachable:
        # Ollama는 실행 중이지만 설치된 채팅 모델이 없음 -> 기본 모델 자동 다운로드 대상
        return OptimalLocalConfig(
            runtime_label="Ollama",
            base_url=OLLAMA_DEFAULT_BASE_URL,
            model=default_model,
            server_reachable=True,
        )
    return default_cfg


# ----------------------------------------------------------------------
# 로컬 모델 미설치 시 자동 다운로드 (ollama pull)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class OllamaPullProgress:
    """Ollama /api/pull 스트리밍 진행 상황."""

    status: str
    completed: int = 0
    total: int = 0

    @property
    def fraction(self) -> float | None:
        if self.total > 0:
            return max(0.0, min(1.0, self.completed / self.total))
        return None


@dataclass(frozen=True)
class OllamaPullResult:
    """로컬 모델 자동 설치 결과."""

    status: OllamaPullStatus
    message: str
    model: str = ""

    @property
    def is_ready(self) -> bool:
        return self.status in ("already_installed", "pulled")


def is_auto_pull_enabled() -> bool:
    """OLLAMA_AUTO_PULL 환경변수(기본 true)로 기본 모델 자동 다운로드 허용 여부를 반환한다."""
    return os.getenv("OLLAMA_AUTO_PULL", "true").strip().lower() not in ("0", "false", "no", "off")


def list_installed_ollama_models(
    health_url: str = OLLAMA_HEALTH_URL, timeout_sec: float = 2.0
) -> list[str] | None:
    """로컬 Ollama에 설치된 모델명 목록을 반환한다 (서버 미응답 시 None)."""
    data = _fetch_json_no_proxy(health_url, timeout_sec=timeout_sec)
    if data is None:
        return None
    names: list[str] = []
    for item in data.get("models", []):
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name and name not in names:
                names.append(name)
    return names


def _normalize_model_tag(name: str) -> str:
    clean = (name or "").strip().lower()
    return clean if ":" in clean.rsplit("/", 1)[-1] else f"{clean}:latest"


def is_ollama_model_installed(model: str, installed_models: list[str]) -> bool:
    """태그 생략(:latest) 표기 차이를 고려해 모델 설치 여부를 판별한다."""
    target = _normalize_model_tag(model)
    return any(_normalize_model_tag(name) == target for name in installed_models)


def pull_ollama_model(
    model: str,
    *,
    progress_cb: Callable[[OllamaPullProgress], None] | None = None,
    pull_url: str = OLLAMA_PULL_URL,
    read_timeout_sec: float = 120.0,
) -> OllamaPullResult:
    """Ollama /api/pull 스트리밍 API로 모델을 다운로드하고 진행 상황을 콜백으로 전달한다."""
    clean_model = (model or "").strip()
    if not _MODEL_NAME_RE.fullmatch(clean_model):
        return OllamaPullResult(
            status="invalid_model",
            message=f"유효하지 않은 모델 이름입니다: {clean_model!r}",
            model=clean_model,
        )

    payload = json.dumps({"model": clean_model, "stream": True}).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        pull_url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    last_status = ""
    try:
        with opener.open(req, timeout=read_timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    return OllamaPullResult(
                        status="failed",
                        message=f"모델 '{clean_model}' 다운로드 실패: {event['error']}",
                        model=clean_model,
                    )
                last_status = str(event.get("status", "")).strip()
                if progress_cb is not None:
                    progress_cb(
                        OllamaPullProgress(
                            status=last_status,
                            completed=int(event.get("completed") or 0),
                            total=int(event.get("total") or 0),
                        )
                    )
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return OllamaPullResult(
            status="failed",
            message=f"모델 '{clean_model}' 다운로드 실패 (HTTP {exc.code}): {detail}".rstrip(": "),
            model=clean_model,
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return OllamaPullResult(
            status="failed",
            message=f"모델 '{clean_model}' 다운로드 중 연결 오류가 발생했습니다: {exc}",
            model=clean_model,
        )

    if last_status.lower() != "success":
        return OllamaPullResult(
            status="failed",
            message=f"모델 '{clean_model}' 다운로드가 완료되지 않았습니다 (마지막 상태: {last_status or '없음'}).",
            model=clean_model,
        )
    return OllamaPullResult(
        status="pulled",
        message=f"로컬 모델 '{clean_model}' 다운로드를 완료했습니다.",
        model=clean_model,
    )


def ensure_ollama_model_available(
    model: str | None = None,
    *,
    progress_cb: Callable[[OllamaPullProgress], None] | None = None,
    health_url: str = OLLAMA_HEALTH_URL,
    pull_url: str = OLLAMA_PULL_URL,
) -> OllamaPullResult:
    """지정 모델(기본: 추천 기본 모델)이 로컬 Ollama에 없으면 자동으로 다운로드한다."""
    target = (model or LOCAL_RECOMMENDED_MODELS[0]).strip()
    if is_external_deployment() or not allow_local_base_url():
        return OllamaPullResult(
            status="skipped_policy",
            message="외부 배포 정책에 따라 로컬 모델 자동 다운로드를 건너뜁니다.",
            model=target,
        )

    installed = list_installed_ollama_models(health_url=health_url)
    if installed is None:
        return OllamaPullResult(
            status="server_unavailable",
            message="Ollama 서버에 연결할 수 없어 모델 설치 여부를 확인하지 못했습니다.",
            model=target,
        )
    if is_ollama_model_installed(target, installed):
        return OllamaPullResult(
            status="already_installed",
            message=f"로컬 모델 '{target}'이(가) 이미 설치되어 있습니다.",
            model=target,
        )
    if not is_auto_pull_enabled():
        return OllamaPullResult(
            status="disabled",
            message=(
                f"로컬 모델 '{target}'이(가) 설치되어 있지 않습니다. "
                f"터미널에서 `ollama pull {target}`을 실행하거나 OLLAMA_AUTO_PULL=true로 설정해 주세요."
            ),
            model=target,
        )
    return pull_ollama_model(target, progress_cb=progress_cb, pull_url=pull_url)


def ensure_default_model_if_none_installed(
    *,
    progress_cb: Callable[[OllamaPullProgress], None] | None = None,
    health_url: str = OLLAMA_HEALTH_URL,
    pull_url: str = OLLAMA_PULL_URL,
) -> OllamaPullResult:
    """설치된 로컬 채팅 모델이 하나도 없을 때만 추천 기본 모델을 자동 다운로드한다."""
    default_model = LOCAL_RECOMMENDED_MODELS[0]
    if is_external_deployment() or not allow_local_base_url():
        return OllamaPullResult(
            status="skipped_policy",
            message="외부 배포 정책에 따라 로컬 모델 자동 다운로드를 건너뜁니다.",
            model=default_model,
        )
    installed = list_installed_ollama_models(health_url=health_url)
    if installed is None:
        return OllamaPullResult(
            status="server_unavailable",
            message="Ollama 서버에 연결할 수 없어 모델 설치 여부를 확인하지 못했습니다.",
            model=default_model,
        )
    chat_models = _filter_chat_models(installed)
    if chat_models:
        chosen = pick_optimal_local_model(chat_models)
        return OllamaPullResult(
            status="already_installed",
            message=f"설치된 로컬 모델을 사용합니다: {chosen}",
            model=chosen,
        )
    return ensure_ollama_model_available(
        default_model, progress_cb=progress_cb, health_url=health_url, pull_url=pull_url
    )


def _console_pull_progress() -> Callable[[OllamaPullProgress], None]:
    """런처 콘솔용 한 줄 진행률 출력 콜백."""
    state = {"last_pct": -1, "last_status": ""}

    def _cb(progress: OllamaPullProgress) -> None:
        frac = progress.fraction
        if frac is not None:
            pct = int(frac * 100)
            if pct != state["last_pct"]:
                state["last_pct"] = pct
                done_mb = progress.completed / (1024 * 1024)
                total_mb = progress.total / (1024 * 1024)
                print(
                    f"\r[Ollama] Downloading model... {pct:3d}% ({done_mb:,.0f}/{total_mb:,.0f} MB)",
                    end="",
                    flush=True,
                )
        elif progress.status and progress.status != state["last_status"]:
            state["last_status"] = progress.status
            if state["last_pct"] >= 0:
                print("", flush=True)
                state["last_pct"] = -1
            print(f"[Ollama] {progress.status}", flush=True)

    return _cb


def main() -> int:
    """런처(run.bat / run.sh)에서 호출하는 CLI 엔트리포인트."""
    result = ensure_ollama_running()
    started_msg = (
        "[Ollama] Started bundled portable server at http://127.0.0.1:11434"
        if _is_bundled_ollama_path(result.executable)
        else "[Ollama] Started local server at http://127.0.0.1:11434"
    )
    status_prefix = {
        "already_running": "[Ollama] Already running at http://127.0.0.1:11434",
        "started": started_msg,
        "starting": "[Ollama] Server startup initiated (warming up in background)...",
        "not_installed": "[Ollama] Not installed - skipping auto-start (Mock/API mode still works).",
        "skipped_policy": "[Ollama] Auto-start skipped by external deployment policy.",
        "failed": f"[Ollama] Auto-start failed: {result.message}",
    }.get(result.status, f"[Ollama] {result.message}")
    print(status_prefix, flush=True)

    # 새 PC 최초 실행: Ollama만 있고 설치된 모델이 없으면 추천 기본 모델을 자동 다운로드
    if result.is_ready and is_auto_pull_enabled():
        try:
            installed = list_installed_ollama_models()
            if installed is not None and not _filter_chat_models(installed):
                default_model = LOCAL_RECOMMENDED_MODELS[0]
                print(
                    f"[Ollama] No local model installed. Downloading default model '{default_model}' "
                    "(first run only, ~4.7GB)...",
                    flush=True,
                )
                pull_res = ensure_default_model_if_none_installed(progress_cb=_console_pull_progress())
                print("", flush=True)
                if pull_res.is_ready:
                    print(f"[Ollama] Model ready: {pull_res.model}", flush=True)
                else:
                    print(
                        f"[Ollama] Model download skipped/failed ({pull_res.status}). "
                        f"You can run 'ollama pull {default_model}' manually or retry from the app.",
                        flush=True,
                    )
        except Exception as exc:  # 모델 다운로드 실패가 앱 실행을 막지 않도록 보호
            print(f"[Ollama] Model auto-download error: {exc}", flush=True)

    # Ollama 자동 실행 실패가 Streamlit 앱 실행 자체를 막지 않도록 항상 0 반환
    return 0


if __name__ == "__main__":
    sys.exit(main())
