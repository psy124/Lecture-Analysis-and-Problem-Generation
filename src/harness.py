"""운영 안정성 하네스: 예산 가드레일, 최소 권한 경로 화이트리스트, 체크포인트/재개, JSONL 관측성 로깅."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    CHECKPOINTS_DIR,
    INPUTS_DIR,
    LOGS_DIR,
    OUTPUTS_DIR,
    PipelineConfig,
    ensure_workspace_dirs,
    estimate_cost_usd,
)
from src.schemas import StepLogEntry

_SAFE_FILENAME_RE = re.compile(r"[^0-9A-Za-z가-힣._\- ]+")
_SENSITIVE_KEYS = {"api_key", "gemini_api_key", "token", "secret", "password"}


def utc_now_iso() -> str:
    """UTC ISO-8601 타임스탬프를 반환한다."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_filename(name: str, default: str = "document") -> str:
    """경로 순회(Path Traversal) 및 OS 금지 문자를 제거한 안전한 파일명을 반환한다."""
    base = Path(name).name  # 디렉터리 성분 제거
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    return cleaned or default


def resolve_input_path(target_path: str | Path) -> Path:
    """최소 권한 원칙: workspace/inputs 내부 경로만 읽기 허용(화이트리스트 검증)."""
    ensure_workspace_dirs()
    allowed_root = INPUTS_DIR.resolve()
    candidate = Path(target_path).resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError as exc:
        raise PermissionError(
            f"보안 정책 위반: 입력 경로는 workspace/inputs 내부만 허용됩니다 ({candidate})."
        ) from exc
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {candidate}")
    return candidate


def save_uploaded_input(run_id: str, filename: str, data: bytes) -> Path:
    """업로드된 파일을 workspace/inputs/<run_id>/ 하위에 안전하게 저장하고 검증된 경로를 반환한다."""
    ensure_workspace_dirs()
    safe_run_id = sanitize_filename(run_id, default="run")
    safe_name = sanitize_filename(filename, default="upload.txt")
    run_input_dir = (INPUTS_DIR / safe_run_id).resolve()

    # 디렉터리 탈출 방지
    run_input_dir.relative_to(INPUTS_DIR.resolve())
    run_input_dir.mkdir(parents=True, exist_ok=True)

    target = (run_input_dir / safe_name).resolve()
    target.relative_to(INPUTS_DIR.resolve())
    target.write_bytes(data)
    return resolve_input_path(target)


def resolve_output_txt_path(filename: str) -> Path:
    """최소 권한 원칙: workspace/outputs 내부의 .txt 파일만 쓰기 허용(화이트리스트 검증)."""
    ensure_workspace_dirs()
    raw_path = Path(filename)
    if raw_path.is_absolute() or ".." in raw_path.parts or len(raw_path.parts) > 1:
        raise PermissionError(
            f"보안 정책 위반: 출력 파일명에 상위 경로나 절대 경로를 포함할 수 없습니다 ({filename})."
        )

    safe_name = sanitize_filename(raw_path.name, default="study_guide.txt")
    if Path(safe_name).suffix.lower() != ".txt":
        raise PermissionError(
            f"보안 정책 위반: workspace/outputs에는 .txt 파일만 기록할 수 있습니다 ({safe_name})."
        )

    allowed_root = OUTPUTS_DIR.resolve()
    candidate = (allowed_root / safe_name).resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError as exc:
        raise PermissionError(
            f"보안 정책 위반: 출력 경로는 workspace/outputs 내부만 허용됩니다 ({candidate})."
        ) from exc
    return candidate


def _strip_sensitive_fields(payload: Any) -> Any:
    """체크포인트 및 로그에 API 키 등 민감정보가 절대 기록되지 않도록 재귀적으로 제거한다."""
    if isinstance(payload, dict):
        return {
            k: _strip_sensitive_fields(v)
            for k, v in payload.items()
            if k.lower() not in _SENSITIVE_KEYS
        }
    if isinstance(payload, list):
        return [_strip_sensitive_fields(item) for item in payload]
    return payload


class BudgetTracker:
    """누적 steps, tokens, estimated_cost_usd를 코드로 직접 추적하고 한도 초과를 판정한다."""

    def __init__(
        self,
        config: PipelineConfig,
        steps: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        self.config = config
        self.steps = steps
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.estimated_cost_usd = estimated_cost_usd

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_usage(
        self, model: str, input_tokens: int, output_tokens: int, step_increment: int = 1
    ) -> float:
        """단일 단계 사용량을 누적하고 해당 단계 추정 비용(USD)을 반환한다."""
        self.steps += step_increment
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)
        delta_cost = estimate_cost_usd(model, input_tokens, output_tokens)
        self.estimated_cost_usd = round(self.estimated_cost_usd + delta_cost, 6)
        return delta_cost

    def check_exceeded(self) -> tuple[bool, str]:
        """예산 가드레일(steps / tokens / cost) 초과 여부와 종료 사유를 반환한다."""
        if self.steps >= self.config.max_steps:
            return True, "budget_steps_exceeded"
        if self.total_tokens >= self.config.max_tokens:
            return True, "budget_tokens_exceeded"
        if self.estimated_cost_usd >= self.config.max_cost_usd:
            return True, "budget_cost_exceeded"
        return False, ""


class CheckpointManager:
    """단계별 중간 상태를 JSON 파일로 저장하고 중단된 run_id를 재개(Resume)한다."""

    def __init__(self, checkpoints_dir: Path | None = None) -> None:
        ensure_workspace_dirs()
        self.checkpoints_dir = (checkpoints_dir or CHECKPOINTS_DIR).resolve()
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self, run_id: str) -> Path:
        safe_id = sanitize_filename(run_id, default="run")
        path = (self.checkpoints_dir / f"{safe_id}.json").resolve()
        path.relative_to(self.checkpoints_dir)
        return path

    def save(self, run_id: str, state: dict[str, Any], status: str = "in_progress") -> Path:
        """민감 필드를 제거한 실행 상태를 JSON 체크포인트로 원자적 저장한다."""
        safe_state = _strip_sensitive_fields(state)
        payload = {
            "run_id": run_id,
            "status": status,
            "updated_at": utc_now_iso(),
            "lecture_title": safe_state.get("lecture_title", ""),
            "last_completed_node": safe_state.get("last_completed_node", ""),
            "round_num": safe_state.get("round_num", 0),
            "stop_reason": safe_state.get("stop_reason", ""),
            "state": safe_state,
        }
        target = self._checkpoint_path(run_id)
        tmp_path = target.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_path.replace(target)
        return target

    def load(self, run_id: str) -> dict[str, Any]:
        """저장된 체크포인트에서 실행 상태 딕셔너리를 복원한다."""
        target = self._checkpoint_path(run_id)
        if not target.exists():
            raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {run_id}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        return raw.get("state", {})

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """저장된 모든 체크포인트 메타데이터를 최신순으로 반환한다."""
        items: list[dict[str, Any]] = []
        if not self.checkpoints_dir.exists():
            return items
        for path in self.checkpoints_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "run_id": data.get("run_id", path.stem),
                        "lecture_title": data.get("lecture_title", "제목 없음"),
                        "status": data.get("status", "unknown"),
                        "last_completed_node": data.get("last_completed_node", ""),
                        "round_num": data.get("round_num", 0),
                        "stop_reason": data.get("stop_reason", ""),
                        "updated_at": data.get("updated_at", ""),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items


class RunObservabilityLogger:
    """실행별 단계 latency, 토큰, 비용, 평가 통과 여부, stop_reason을 JSONL로 기록한다."""

    def __init__(self, run_id: str, logs_dir: Path | None = None) -> None:
        ensure_workspace_dirs()
        self.run_id = sanitize_filename(run_id, default="run")
        self.logs_dir = (logs_dir or LOGS_DIR).resolve()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = (self.logs_dir / f"{self.run_id}.jsonl").resolve()
        self.log_path.relative_to(self.logs_dir)

    def log_step(self, entry: StepLogEntry) -> None:
        """단일 단계 실행 기록을 JSONL 파일에 한 줄로 추가한다."""
        clean_record = _strip_sensitive_fields(entry.model_dump())
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(clean_record, ensure_ascii=False) + "\n")
