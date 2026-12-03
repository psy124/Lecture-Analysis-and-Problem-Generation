"""운영 안정성 하네스: 예산 가드레일, 최소 권한 경로 화이트리스트, 체크포인트/재개, JSONL 관측성 로깅."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import src.config as app_config
from src.config import (
    PipelineConfig,
    ensure_workspace_dirs,
    estimate_cost_usd,
)
from src.schemas import StepLogEntry, StudyGuideDraft

_SAFE_FILENAME_RE = re.compile(r"[^0-9A-Za-z가-힣._\- ]+")
_FILE_EXT_RE = re.compile(r"^\.[A-Za-z][0-9A-Za-z]{0,9}$")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_SENSITIVE_KEYS = {
    "api_key",
    "gemini_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "openai_compatible_api_key",
    "authorization",
    "x-api-key",
    "token",
    "secret",
    "password",
}


def utc_now_iso() -> str:
    """UTC ISO-8601 타임스탬프를 반환한다."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _avoid_windows_reserved_name(stem: str) -> str:
    """Windows 예약 장치명(CON, PRN, AUX, NUL, COM1~9, LPT1~9) 충돌을 회피한다."""
    base_token = stem.split(".", 1)[0].strip().upper()
    if base_token in _WINDOWS_RESERVED_NAMES:
        return f"file_{stem}"
    return stem


def sanitize_filename(name: str, default: str = "document") -> str:
    """경로 순회(Path Traversal), OS 금지 문자, Windows 예약어를 제거하고 확장자를 보존한다."""
    normalized = (name or "").replace("\\", "/")
    base = Path(normalized).name  # 디렉터리 성분 제거

    raw_suffix = Path(base).suffix
    has_extension = bool(raw_suffix and _FILE_EXT_RE.fullmatch(raw_suffix))

    if has_extension:
        stem_raw = base[: -len(raw_suffix)]
        clean_stem = _SAFE_FILENAME_RE.sub("_", stem_raw).strip(" ._")
        clean_stem = clean_stem[:120].strip(" ._")
        if not clean_stem:
            default_base = Path(default.replace("\\", "/")).name
            default_suffix = Path(default_base).suffix
            fallback_stem = (
                default_base[: -len(default_suffix)]
                if default_suffix and _FILE_EXT_RE.fullmatch(default_suffix)
                else default_base
            )
            clean_stem = (
                _SAFE_FILENAME_RE.sub("_", fallback_stem).strip(" ._")[:120].strip(" ._")
                or "document"
            )
        clean_stem = _avoid_windows_reserved_name(clean_stem)
        return f"{clean_stem}{raw_suffix}"

    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    cleaned = cleaned[:120].strip(" ._")
    if not cleaned:
        fallback_clean = (
            _SAFE_FILENAME_RE.sub("_", Path(default.replace("\\", "/")).name)
            .strip(" ._")[:120]
            .strip(" ._")
            or "document"
        )
        return _avoid_windows_reserved_name(fallback_clean)
    return _avoid_windows_reserved_name(cleaned)


_SECRET_QUERY_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token)=)[^&\s'\"]+",
    re.IGNORECASE,
)
_SECRET_BEARER_RE = re.compile(r"(Bearer\s+)[^\s,'\";]+", re.IGNORECASE)
_SECRET_KEY_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{10,}|sk-(?:ant-|or-|proj-)?[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z\-_]{10,})\b"
)


def redact_sensitive_text(text: str, extra_secrets: tuple[str, ...] | list[str] = ()) -> str:
    """예외 메시지 등에서 API 키·Bearer 토큰·쿼리 파라미터 키를 마스킹한다."""
    sanitized = str(text or "")
    for secret in extra_secrets:
        s = (secret or "").strip()
        if len(s) >= 6:
            sanitized = sanitized.replace(s, "***REDACTED***")
    sanitized = _SECRET_QUERY_RE.sub(r"\1***REDACTED***", sanitized)
    sanitized = _SECRET_BEARER_RE.sub(r"\1***REDACTED***", sanitized)
    sanitized = _SECRET_KEY_TOKEN_RE.sub("***REDACTED***", sanitized)
    return sanitized


def resolve_input_path(target_path: str | Path) -> Path:
    """최소 권한 원칙: workspace/inputs 내부 경로만 읽기 허용(화이트리스트 검증)."""
    app_config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    allowed_root = app_config.INPUTS_DIR.resolve()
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


def save_uploaded_input(
    run_id: str,
    filename: str,
    data: bytes,
    *,
    max_file_bytes: int | None = None,
) -> Path:
    """업로드된 파일을 workspace/inputs/<run_id>/ 하위에 충돌 없이 안전하게 저장한다."""
    limit_bytes = (
        max_file_bytes
        if max_file_bytes is not None
        else app_config.MAX_UPLOAD_FILE_SIZE_MB * 1024 * 1024
    )
    if limit_bytes > 0 and len(data) > limit_bytes:
        limit_mb = round(limit_bytes / (1024 * 1024), 2)
        actual_mb = round(len(data) / (1024 * 1024), 2)
        raise ValueError(
            f"업로드 파일 '{filename}' 크기({actual_mb}MB)가 허용 상한({limit_mb}MB)을 초과했습니다."
        )

    app_config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    allowed_root = app_config.INPUTS_DIR.resolve()
    safe_run_id = sanitize_filename(run_id, default="run")
    safe_name = sanitize_filename(filename, default="upload.txt")
    run_input_dir = (allowed_root / safe_run_id).resolve()

    # 디렉터리 탈출 방지
    run_input_dir.relative_to(allowed_root)
    run_input_dir.mkdir(parents=True, exist_ok=True)

    target = (run_input_dir / safe_name).resolve()
    if target.exists():
        stem = target.stem
        suffix = target.suffix
        counter = 1
        while True:
            candidate = (run_input_dir / f"{stem}_{counter}{suffix}").resolve()
            if not candidate.exists():
                target = candidate
                break
            counter += 1

    target.relative_to(allowed_root)
    target.write_bytes(data)
    return resolve_input_path(target)


def resolve_output_txt_path(filename: str) -> Path:
    """최소 권한 원칙: workspace/outputs 내부의 .txt 파일만 쓰기 허용(화이트리스트 검증)."""
    app_config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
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

    allowed_root = app_config.OUTPUTS_DIR.resolve()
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
        if checkpoints_dir is None:
            ensure_workspace_dirs()
        self.checkpoints_dir = (checkpoints_dir or app_config.CHECKPOINTS_DIR).resolve()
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
            "budget_interrupted_node": safe_state.get("budget_interrupted_node", ""),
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
                        "budget_interrupted_node": data.get(
                            "budget_interrupted_node",
                            (data.get("state") or {}).get("budget_interrupted_node", ""),
                        ),
                        "round_num": data.get("round_num", 0),
                        "stop_reason": data.get("stop_reason", ""),
                        "updated_at": data.get("updated_at", ""),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items

    @staticmethod
    def _format_display_time(run_id: str, updated_at: str) -> str:
        """run_id(로컬 시각) 또는 updated_at(UTC ISO)에서 읽기 쉬운 로컬 시각 문자열을 만든다."""
        match = re.match(r"^run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_", run_id or "")
        if match:
            y, mo, d, h, mi, _ = match.groups()
            return f"{y}-{mo}-{d} {h}:{mi}"
        if updated_at:
            try:
                dt = datetime.fromisoformat(updated_at)
                if dt.tzinfo is not None:
                    dt = dt.astimezone()
                return dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                return updated_at[:16].replace("T", " ")
        return "-"

    def list_history(
        self,
        *,
        include_test_runs: bool = False,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """유효한 초안(draft)이 포함된 생성 완료 기록 목록을 최신순으로 반환한다."""
        entries: list[dict[str, Any]] = []
        if not self.checkpoints_dir.exists():
            return entries

        for path in self.checkpoints_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue

            run_id = str(data.get("run_id") or path.stem)
            if not include_test_runs and (
                run_id.startswith("test_") or run_id.endswith("_test")
            ):
                continue

            state = data.get("state")
            if not isinstance(state, dict):
                continue
            draft = state.get("draft")
            if not isinstance(draft, dict) or not draft.get("mcqs"):
                continue

            mcqs = draft.get("mcqs") or []
            first_choices = (
                mcqs[0].get("choices", [])
                if mcqs and isinstance(mcqs[0], dict)
                else []
            )
            step_logs = state.get("step_logs") or []
            used_model = ""
            for log in reversed(step_logs):
                if isinstance(log, dict):
                    cand_model = str(log.get("model") or "").strip()
                    if cand_model and cand_model != "programmatic-check":
                        used_model = cand_model
                        break

            raw_best_score = state.get("best_score")
            parsed_best_score: float | None = (
                float(raw_best_score)
                if isinstance(raw_best_score, (int, float))
                and not isinstance(raw_best_score, bool)
                and float(raw_best_score) >= 0.0
                else None
            )
            updated_at = str(data.get("updated_at") or "")
            entries.append(
                {
                    "run_id": run_id,
                    "lecture_title": str(
                        data.get("lecture_title")
                        or state.get("lecture_title")
                        or "제목 없음"
                    ),
                    "status": str(data.get("status") or "unknown"),
                    "updated_at": updated_at,
                    "display_time": self._format_display_time(run_id, updated_at),
                    "source_names": list(state.get("source_names") or []),
                    "num_questions": len(mcqs),
                    "num_choices": len(first_choices) if first_choices else 4,
                    "model": used_model,
                    "best_score": parsed_best_score,
                    "stop_reason": str(
                        data.get("stop_reason") or state.get("stop_reason") or ""
                    ),
                }
            )

        entries.sort(
            key=lambda x: (x.get("updated_at", ""), x.get("run_id", "")),
            reverse=True,
        )
        return entries[: max(1, limit)]

    def load_history_result(self, run_id: str) -> dict[str, Any]:
        """저장된 생성 기록(run_id)을 UI 결과 표시용 딕셔너리로 안전하게 복원한다."""
        state = dict(self.load(run_id))
        raw_draft = state.get("draft")
        if not isinstance(raw_draft, dict) or not raw_draft:
            raise ValueError(f"불러올 수 있는 요점정리·예상문제 데이터가 없습니다 ({run_id}).")

        validated_draft = StudyGuideDraft.model_validate(raw_draft)

        # output_txt가 비어 있는 경우 디스크 파일 또는 렌더러로 자동 복원
        if not state.get("output_txt"):
            output_path_str = str(state.get("output_path") or "").strip()
            loaded_txt = ""
            if output_path_str:
                try:
                    out_candidate = Path(output_path_str).resolve()
                    out_candidate.relative_to(app_config.OUTPUTS_DIR.resolve())
                    if out_candidate.is_file():
                        loaded_txt = out_candidate.read_text(encoding="utf-8")
                except Exception:
                    loaded_txt = ""
            if not loaded_txt:
                from src.exporter import render_study_guide_txt

                loaded_txt = render_study_guide_txt(
                    lecture_title=str(state.get("lecture_title") or "전공 강의 요약"),
                    source_files=state.get("source_names") or [],
                    draft=validated_draft,
                    run_id=str(state.get("run_id") or run_id),
                    context_strategy=str(state.get("context_strategy") or "long_context"),
                )
            state["output_txt"] = loaded_txt

        return state

    def delete_history(self, run_id: str) -> bool:
        """지정한 run_id의 체크포인트 기록 파일을 안전하게 삭제한다."""
        target = self._checkpoint_path(run_id)
        if not target.exists():
            return False
        target.unlink()
        return True

    def clear_all_history(self) -> int:
        """저장된 모든 체크포인트 기록(.json)을 초기화하고 삭제된 파일 수를 반환한다."""
        if not self.checkpoints_dir.exists():
            return 0
        removed = 0
        for path in self.checkpoints_dir.glob("*.json"):
            try:
                resolved = path.resolve()
                resolved.relative_to(self.checkpoints_dir)
                resolved.unlink()
                removed += 1
            except Exception:
                continue
        return removed


class RunObservabilityLogger:
    """실행별 단계 latency, 토큰, 비용, 평가 통과 여부, stop_reason을 JSONL로 기록한다."""

    def __init__(self, run_id: str, logs_dir: Path | None = None) -> None:
        if logs_dir is None:
            ensure_workspace_dirs()
        self.run_id = sanitize_filename(run_id, default="run")
        self.logs_dir = (logs_dir or app_config.LOGS_DIR).resolve()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = (self.logs_dir / f"{self.run_id}.jsonl").resolve()
        self.log_path.relative_to(self.logs_dir)

    def log_step(self, entry: StepLogEntry) -> None:
        """단일 단계 실행 기록을 JSONL 파일에 한 줄로 추가한다."""
        clean_record = _strip_sensitive_fields(entry.model_dump())
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(clean_record, ensure_ascii=False) + "\n")
