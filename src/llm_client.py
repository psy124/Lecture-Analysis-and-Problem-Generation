"""멀티 제공사(Google Gemini / OpenAI / Anthropic Claude / OpenAI 호환 API) Structured Output 클라이언트 및 Mock 엔진."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel, ValidationError

from src.config import (
    PROVIDER_LABELS,
    THINKING_LEVEL_TO_BUDGET,
    ProviderName,
    ThinkingLevel,
    allow_local_base_url,
    allow_private_base_url,
    is_external_deployment,
)
from src.preprocess import estimate_tokens, extract_keywords
from src.schemas import (
    Citation,
    EvaluationReport,
    GlossaryItem,
    KeyConceptItem,
    MCQItem,
    MisconceptionItem,
    RubricScores,
    SectionConceptResult,
    SectionSummary,
    StudyGuideDraft,
)

T = TypeVar("T", bound=BaseModel)

# 일시적 오류(재시도 대상) 판별 키워드, 예외 클래스명 및 상태 코드
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}
_TIMEOUT_EXC_NAMES = {
    "TimeoutError",
    "APITimeoutError",
    "TimeoutException",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
}
_TRANSIENT_EXC_NAMES = _TIMEOUT_EXC_NAMES | {
    "ConnectionError",
    "APIConnectionError",
    "RateLimitError",
    "InternalServerError",
    "ConnectError",
    "RemoteProtocolError",
    "NetworkError",
}
_NON_RETRYABLE_EXC_NAMES = {
    "AuthenticationError",
    "PermissionDeniedError",
    "BadRequestError",
    "NotFoundError",
    "UnprocessableEntityError",
    "LengthFinishReasonError",
    "ContentFilterFinishReasonError",
}
_RETRYABLE_STATUS_RE = re.compile(r"(?<![0-9a-z])(?:408|429|500|502|503|504|529)(?![0-9a-z])")
_NON_RETRYABLE_STATUS_RE = re.compile(r"(?<![0-9a-z])(?:400|401|403|404)(?![0-9a-z])")
_RETRYABLE_KEYWORDS = (
    "overloaded",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "timed out",
    "timeout",
    "rate limit",
    "rate_limit",
    "temporarily unavailable",
    "connection error",
    "connection reset",
    "connection refused",
    "connection aborted",
    "remote protocol error",
    "server disconnected",
    "broken pipe",
    "eof occurred",
)
# 즉시 중단해야 하는 비재시도 오류 키워드
_NON_RETRYABLE_KEYWORDS = (
    "not_found",
    "invalid_argument",
    "permission_denied",
    "unauthenticated",
    "authentication",
    "api_key_invalid",
    "invalid api key",
    "incorrect api key",
    "api key not valid",
)
_BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "instance-data.ec2.internal",
}
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|[0-9]+)$", re.IGNORECASE)

# 8GB VRAM GPU 환경에서 Ollama 기본 컨텍스트(4096)로 인한 앞부분 맥락 잘림 방지를 위한 고정 컨텍스트 크기
LOCAL_OLLAMA_NUM_CTX: int = 16384
_OLLAMA_DEFAULT_PORT: int = 11434


class _OllamaStatusError(RuntimeError):
    """Ollama 네이티브 API(/api/chat) HTTP 상태 코드 보존용 예외."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class LLMCallResult:
    """구조화 LLM 호출 결과 및 토큰 메타데이터."""

    parsed: BaseModel
    model: str
    input_tokens: int
    output_tokens: int
    latency_sec: float


def _exc_class_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def _extract_status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int):
        status_code = getattr(exc, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    class_names = _exc_class_names(exc)
    if class_names & _TIMEOUT_EXC_NAMES:
        return True
    # 4xx 클라이언트 오류나 ValueError/PermissionError가 메시지에 "timeout"을 포함해도 타임아웃으로 오판하지 않음
    if isinstance(exc, (ValueError, PermissionError, KeyError, TypeError)):
        return False
    if class_names & _NON_RETRYABLE_EXC_NAMES:
        return False
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code == 408:
            return True
        if 400 <= status_code < 500:
            return False
    err_lower = str(exc).lower()
    if _NON_RETRYABLE_STATUS_RE.search(err_lower) or any(
        kw in err_lower for kw in _NON_RETRYABLE_KEYWORDS
    ):
        return False
    return "timed out" in err_lower or "timeout" in err_lower or "deadline_exceeded" in err_lower


def is_transient_error(exc: Exception) -> bool:
    """408/429, 5xx, timeout, 네트워크 연결 오류 등 일시적 오류만 True를 반환하고 입력/권한 오류는 즉시 False를 반환한다."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, (ValueError, PermissionError, KeyError, TypeError)):
        return False

    class_names = _exc_class_names(exc)
    if class_names & _NON_RETRYABLE_EXC_NAMES:
        return False
    if class_names & _TRANSIENT_EXC_NAMES:
        return True

    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in _RETRYABLE_STATUS_CODES or 500 <= status_code < 600:
            return True
        if 400 <= status_code < 500:
            return False

    msg = str(exc).lower()
    if _NON_RETRYABLE_STATUS_RE.search(msg) or any(kw in msg for kw in _NON_RETRYABLE_KEYWORDS):
        return False
    return bool(_RETRYABLE_STATUS_RE.search(msg) or any(kw in msg for kw in _RETRYABLE_KEYWORDS))


def _unwrap_ip_address(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """IPv4-mapped IPv6(::ffff:a.b.c.d) 및 NAT64(64:ff9b::a.b.c.d)에서 내장 IPv4를 언래핑한다."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return ip_obj.ipv4_mapped
        if ip_obj in _NAT64_WELL_KNOWN:
            return ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
    return ip_obj


def _parse_ip_literal(
    host: str,
) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address | None, bool]:
    """표준 IPv4/IPv6 및 비정규(10진/8진/16진/축약) IPv4 표기를 파싱한다.

    Returns:
        (파싱된 IP 객체 또는 None, 비정규/난독화 IP 표기 여부)
    """
    clean_host = (host or "").strip()
    if not clean_host:
        return None, False

    # IPv6 zone ID(%eth0, %25eth0) 제거 후 파싱 시도
    zone_stripped = clean_host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(zone_stripped), ("%" in clean_host)
    except ValueError:
        pass

    # POSIX inet_aton 규칙에 따른 비정규 IPv4(예: 2130706433, 0xa9fea9fe, 0177.0.0.1, 127.1, 169.254.43518) 탐지
    parts = clean_host.split(".")
    if 1 <= len(parts) <= 4 and all(_NUMERIC_LABEL_RE.fullmatch(p) for p in parts):
        nums: list[int] = []
        for part in parts:
            lower = part.lower()
            if lower.startswith("0x"):
                nums.append(int(lower, 16))
            elif len(lower) > 1 and lower.startswith("0"):
                nums.append(int(lower, 8))
            else:
                nums.append(int(lower, 10))

        value: int | None = None
        if len(nums) == 1 and 0 <= nums[0] <= 0xFFFFFFFF:
            value = nums[0]
        elif len(nums) == 2 and 0 <= nums[0] <= 0xFF and 0 <= nums[1] <= 0xFFFFFF:
            value = (nums[0] << 24) | nums[1]
        elif (
            len(nums) == 3
            and 0 <= nums[0] <= 0xFF
            and 0 <= nums[1] <= 0xFF
            and 0 <= nums[2] <= 0xFFFF
        ):
            value = (nums[0] << 24) | (nums[1] << 16) | nums[2]
        elif len(nums) == 4 and all(0 <= n <= 0xFF for n in nums):
            value = (nums[0] << 24) | (nums[1] << 16) | (nums[2] << 8) | nums[3]

        if value is not None:
            return ipaddress.IPv4Address(value), True

    return None, False


def is_loopback_base_url(base_url: str) -> bool:
    """urlparse 기반으로 Base URL의 호스트가 실제 루프백(localhost/*.localhost/127.0.0.1/::1)인지 판별한다."""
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
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    ip_obj, is_obfuscated = _parse_ip_literal(host)
    if ip_obj is None or is_obfuscated:
        return False
    return _unwrap_ip_address(ip_obj).is_loopback


def _build_ollama_native_chat_url(base_url: str) -> str | None:
    """로컬 기본 Ollama 엔드포인트(loopback:11434[/v1])인 경우 네이티브 /api/chat URL을 반환한다."""
    if not is_loopback_base_url(base_url):
        return None
    try:
        parsed = urlparse(base_url.strip())
        port = parsed.port
    except ValueError:
        return None
    if port != _OLLAMA_DEFAULT_PORT:
        return None
    norm_path = parsed.path.rstrip("/")
    if norm_path not in ("", "/v1"):
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc}/api/chat"


def _validate_ip_for_ssrf(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    host_display: str,
    allow_local: bool,
    allow_private: bool,
) -> None:
    ip_obj = _unwrap_ip_address(ip_obj)
    if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast or ip_obj.is_reserved:
        raise PermissionError(
            f"보안 정책 위반(SSRF 차단): 링크로컬·메타데이터·예약 주소({host_display})는 허용되지 않습니다."
        )
    if ip_obj.is_loopback:
        if not allow_local:
            raise PermissionError(
                f"보안 정책 위반(SSRF 차단): 외부 배포 환경에서는 루프백 주소({host_display})가 차단됩니다."
            )
        return
    if ip_obj.is_private or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NETWORK):
        if not allow_private:
            raise PermissionError(
                f"보안 정책 위반(SSRF 차단): 사설 네트워크 주소({host_display})는 허용되지 않습니다."
            )
        return
    if not ip_obj.is_global:
        raise PermissionError(
            f"보안 정책 위반(SSRF 차단): 비공인 네트워크 주소({host_display})는 허용되지 않습니다."
        )


def validate_compatible_base_url(
    base_url: str,
    *,
    allow_local: bool | None = None,
    allow_private: bool | None = None,
    require_https_remote: bool | None = None,
) -> tuple[str, bool]:
    """OpenAI 호환 API Base URL의 스킴·호스트·SSRF 안전성을 검증하고 (정규화 URL, 루프백 여부)를 반환한다."""
    clean = (base_url or "").strip()
    if not clean:
        raise ValueError(
            "OpenAI 호환 API 모드를 사용하려면 Base URL(예: https://openrouter.ai/api/v1)을 입력해야 합니다."
        )

    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"허용되지 않는 URL 스킴입니다({parsed.scheme or '없음'}). http:// 또는 https://만 지원합니다."
        )
    if "@" in (parsed.netloc or "") or parsed.username or parsed.password:
        raise PermissionError("보안 정책 위반: Base URL에 인증 정보(user:pass@)를 포함할 수 없습니다.")

    # 포트 범위 사전 검증 (예: :99999, :abc)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"유효하지 않은 포트 번호가 포함된 Base URL입니다: {clean}") from exc

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"유효한 호스트명이 없는 Base URL입니다: {clean}")

    if host in _BLOCKED_METADATA_HOSTS:
        raise PermissionError(
            f"보안 정책 위반(SSRF 차단): 클라우드 메타데이터 호스트({host})는 허용되지 않습니다."
        )

    eff_allow_local = allow_local_base_url() if allow_local is None else allow_local
    eff_allow_private = allow_private_base_url() if allow_private is None else allow_private
    eff_require_https = is_external_deployment() if require_https_remote is None else require_https_remote

    is_loopback = False
    literal_ip, is_obfuscated_ip = _parse_ip_literal(host)

    if literal_ip is not None:
        if is_obfuscated_ip:
            raise PermissionError(
                f"보안 정책 위반(SSRF 차단): 비정규/난독화 IP 주소 표기({host} -> {literal_ip})는 허용되지 않습니다."
            )
        unwrapped_ip = _unwrap_ip_address(literal_ip)
        is_loopback = unwrapped_ip.is_loopback
        _validate_ip_for_ssrf(
            literal_ip,
            host_display=host,
            allow_local=eff_allow_local,
            allow_private=eff_allow_private,
        )
    elif host == "localhost" or host.endswith(".localhost"):
        is_loopback = True
        if not eff_allow_local:
            raise PermissionError(
                f"보안 정책 위반(SSRF 차단): 외부 배포 환경에서는 루프백 호스트({host})가 차단됩니다."
            )
    else:
        # 도메인명이 사설/메타데이터/루프백 IP로 해석되는 DNS 기반 SSRF 방어 (오프라인 환경에서는 통과)
        try:
            addr_infos = socket.getaddrinfo(host, port or (443 if scheme == "https" else 80))
            for _, _, _, _, sockaddr in addr_infos:
                resolved_ip = ipaddress.ip_address(sockaddr[0].split("%", 1)[0])
                _validate_ip_for_ssrf(
                    resolved_ip,
                    host_display=f"{host} -> {resolved_ip}",
                    allow_local=eff_allow_local,
                    allow_private=eff_allow_private,
                )
        except socket.gaierror:
            pass

    if not is_loopback and eff_require_https and scheme != "https":
        raise PermissionError(
            f"보안 정책 위반: 외부 배포 환경에서는 원격 Base URL에 https://만 허용됩니다 ({clean})."
        )

    return clean, is_loopback


def _build_ssrf_safe_http_client(timeout: float):
    """리다이렉트(30x) 포함 모든 아웃바운드 요청 URL에 SSRF 검증을 강제하는 httpx.Client를 생성한다."""
    import httpx  # type: ignore

    def _validate_outgoing_request(request: httpx.Request) -> None:
        validate_compatible_base_url(str(request.url))

    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        max_redirects=3,
        event_hooks={"request": [_validate_outgoing_request]},
    )


def extract_json_object_text(raw_text: str) -> str:
    """모델 응답 문자열에서 코드 펜스나 부가 설명을 걷어내고 순수 JSON 객체 문자열만 추출한다."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM으로부터 빈 응답을 수신했습니다.")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1]
    return text


_DIFFICULTY_ALIASES: dict[str, str] = {
    "하": "하",
    "easy": "하",
    "low": "하",
    "초급": "하",
    "쉬움": "하",
    "기초": "하",
    "중": "중",
    "medium": "중",
    "mid": "중",
    "normal": "중",
    "중급": "중",
    "보통": "중",
    "상": "상",
    "hard": "상",
    "high": "상",
    "고급": "상",
    "어려움": "상",
    "심화": "상",
}


def _normalize_structured_payload(payload: Any) -> Any:
    """로컬 모델의 사소한 표기 편차(난이도 영문 표기, page=0 등)만 안전하게 정규화한다."""
    if not isinstance(payload, dict):
        return payload

    def _fix_citation(cit: Any) -> None:
        if isinstance(cit, dict):
            page = cit.get("page")
            if isinstance(page, int) and page < 1:
                cit["page"] = 1

    mcqs = payload.get("mcqs")
    if isinstance(mcqs, list):
        for mcq in mcqs:
            if not isinstance(mcq, dict):
                continue
            raw_diff = str(mcq.get("difficulty", "")).strip().lower()
            if raw_diff in _DIFFICULTY_ALIASES:
                mcq["difficulty"] = _DIFFICULTY_ALIASES[raw_diff]
            _fix_citation(mcq.get("citation"))

    for key in ("glossary", "misconceptions"):
        items = payload.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    _fix_citation(item.get("citation"))

    sections = payload.get("section_summaries")
    if isinstance(sections, list):
        for sec in sections:
            if isinstance(sec, dict) and isinstance(sec.get("citations"), list):
                for cit in sec["citations"]:
                    _fix_citation(cit)

    return payload


def _format_validation_error_summary(exc: Exception, max_items: int = 8) -> str:
    """Pydantic ValidationError를 모델 재수정용 간결한 오류 요약 문자열로 변환한다."""
    if isinstance(exc, ValidationError):
        lines: list[str] = []
        for err in exc.errors()[:max_items]:
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "")
            inp = err.get("input")
            inp_preview = repr(inp)
            if len(inp_preview) > 80:
                inp_preview = inp_preview[:77] + "..."
            lines.append(f"- {loc}: {msg} (입력값={inp_preview})")
        total = len(exc.errors())
        if total > max_items:
            lines.append(f"- ... 외 {total - max_items}건 추가 스키마 오류")
        return "\n".join(lines)
    return str(exc)[:600]


def _build_gemini_thinking_config(
    types_module: Any, model: str, thinking_level: ThinkingLevel
):
    """Gemini 모델 계열에 맞춰 ThinkingConfig를 안전하게 구성한다."""
    thinking_cls = getattr(types_module, "ThinkingConfig", None)
    if thinking_cls is None:
        return None

    lowered = model.lower()
    if "gemini-2.5" in lowered:
        budget = THINKING_LEVEL_TO_BUDGET.get(thinking_level, 1024)
        try:
            return thinking_cls(thinking_budget=budget)
        except Exception:
            return None

    level_enum = getattr(types_module, "ThinkingLevel", None)
    level_value = (
        getattr(level_enum, thinking_level.upper(), thinking_level.upper())
        if level_enum is not None
        else thinking_level.upper()
    )
    try:
        return thinking_cls(thinking_level=level_value)
    except Exception:
        try:
            return thinking_cls(thinking_level=thinking_level)
        except Exception:
            return None


def fetch_available_models(
    provider: ProviderName,
    api_key: str,
    base_url: str = "",
) -> list[str]:
    """선택된 제공사와 사용자 API 키로 호출 가능한 모델 목록을 조회한다."""
    clean_key = (api_key or "").strip()
    if provider == "gemini":
        if not clean_key:
            return []
        from google import genai  # type: ignore

        client = genai.Client(api_key=clean_key)
        models: list[str] = []
        for item in client.models.list():
            name = getattr(item, "name", "") or ""
            short_name = name.removeprefix("models/")
            if not short_name.startswith("gemini-"):
                continue
            if any(
                skip in short_name
                for skip in (
                    "embedding",
                    "imagen",
                    "veo",
                    "tts",
                    "audio",
                    "live",
                    "robotics",
                    "computer-use",
                )
            ):
                continue
            supported = getattr(item, "supported_actions", None) or getattr(
                item, "supported_generation_methods", None
            )
            if supported and not any("generateContent" in str(m) for m in supported):
                continue
            models.append(short_name)
        return sorted(dict.fromkeys(models), reverse=True)

    if provider in ("openai", "openai_compatible"):
        import openai  # type: ignore

        kwargs: dict[str, Any] = {
            "api_key": clean_key or "not-needed",
            "timeout": 20.0,
            "max_retries": 0,
        }
        ssrf_http_client = None
        if provider == "openai_compatible":
            if not base_url.strip():
                return []
            validated_url, is_local = validate_compatible_base_url(base_url)
            if not clean_key and not is_local:
                return []
            kwargs["base_url"] = validated_url
            ssrf_http_client = _build_ssrf_safe_http_client(timeout=20.0)
            kwargs["http_client"] = ssrf_http_client
        elif not clean_key:
            return []

        try:
            client = openai.OpenAI(**kwargs)
            resp = client.models.list()
        finally:
            if ssrf_http_client is not None:
                ssrf_http_client.close()
        models = []
        for item in getattr(resp, "data", []):
            mid = getattr(item, "id", "") or ""
            if not mid:
                continue
            if provider == "openai":
                if not any(mid.startswith(p) for p in ("gpt-", "o1", "o3", "o4", "chatgpt-")):
                    continue
                if any(
                    skip in mid
                    for skip in ("realtime", "audio", "transcribe", "tts", "image", "search")
                ):
                    continue
            models.append(mid)
        return sorted(dict.fromkeys(models), reverse=True)

    if provider == "anthropic":
        if not clean_key:
            return []
        import anthropic  # type: ignore

        client = anthropic.Anthropic(api_key=clean_key, timeout=20.0, max_retries=0)
        resp = client.models.list()
        models = [getattr(item, "id", "") for item in getattr(resp, "data", []) if getattr(item, "id", "")]
        return sorted(dict.fromkeys(models), reverse=True)

    return []


def fetch_available_gemini_models(api_key: str) -> list[str]:
    """하위 호환용 래퍼: Gemini 사용 가능 모델 목록을 조회한다."""
    return fetch_available_models("gemini", api_key)


class MultiProviderStructuredClient:
    """Gemini / OpenAI / Anthropic Claude / OpenAI 호환 API 통합 Structured Output 클라이언트."""

    def __init__(
        self,
        api_key: str | None = None,
        mock_mode: bool = False,
        provider: ProviderName = "gemini",
        base_url: str = "",
        local_num_ctx: int = LOCAL_OLLAMA_NUM_CTX,
    ) -> None:
        self.mock_mode = mock_mode
        self.provider: ProviderName = provider
        self.base_url = (base_url or "").strip()
        # API 키는 인스턴스 메모리에만 유지하며 절대 로그/파일로 내보내지 않는다.
        self._api_key = (api_key or "").strip()
        self._client: Any = None
        self._http_client: Any = None
        self._is_local_compat: bool = (
            self.provider == "openai_compatible" and is_loopback_base_url(self.base_url)
        )
        self._local_num_ctx: int = max(2048, int(local_num_ctx))
        self._timeout_sec: float = 60.0

        if self.mock_mode:
            return

        if self.provider == "openai_compatible":
            validated_url, is_local = validate_compatible_base_url(self.base_url)
            self.base_url = validated_url
            self._is_local_compat = is_local
            self._timeout_sec = 240.0 if is_local else 60.0
            if not self._api_key and not is_local:
                raise PermissionError(
                    "OpenAI 호환 API를 사용하려면 API 키가 필요합니다 (로컬 Ollama 제외)."
                )
            import openai  # type: ignore

            self._http_client = _build_ssrf_safe_http_client(timeout=self._timeout_sec)
            self._client = openai.OpenAI(
                api_key=self._api_key or "ollama",
                base_url=self.base_url,
                timeout=self._timeout_sec,
                max_retries=0,
                http_client=self._http_client,
            )
            return

        if not self._api_key:
            provider_label = PROVIDER_LABELS.get(self.provider, self.provider)
            raise PermissionError(
                f"{provider_label} 모드를 사용하려면 API 키(.env 또는 사이드바 입력)가 필요합니다."
            )

        if self.provider == "gemini":
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            http_opts = types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=self._api_key, http_options=http_opts)
        elif self.provider == "openai":
            import openai  # type: ignore

            self._client = openai.OpenAI(
                api_key=self._api_key,
                timeout=60.0,
                max_retries=0,
            )
        elif self.provider == "anthropic":
            import anthropic  # type: ignore

            self._client = anthropic.Anthropic(
                api_key=self._api_key,
                timeout=60.0,
                max_retries=0,
            )
        else:
            raise ValueError(f"지원하지 않는 AI 제공사입니다: {self.provider}")

    def generate_structured(
        self,
        *,
        model: str,
        thinking_level: ThinkingLevel,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float = 0.2,
        mock_context: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        """동기 구조화 출력 호출 (60초 타임아웃 + 일시적 오류 시 1s -> 2s -> 4s Backoff)."""
        start_ts = time.perf_counter()

        if self.mock_mode:
            parsed = self._mock_generate(
                response_schema=response_schema,
                user_prompt=user_prompt,
                mock_context=mock_context or {},
            )
            elapsed = round(time.perf_counter() - start_ts, 4)
            in_tok = estimate_tokens(system_instruction + user_prompt)
            out_tok = estimate_tokens(parsed.model_dump_json())
            return LLMCallResult(
                parsed=parsed,
                model="mock-gemini",
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_sec=elapsed,
            )

        backoff_delays = [1, 2, 4]
        last_exc: Exception | None = None
        timeout_retries = 0

        for attempt in range(len(backoff_delays) + 1):
            try:
                if self.provider == "gemini":
                    parsed, in_tok, out_tok = self._call_gemini(
                        model=model,
                        thinking_level=thinking_level,
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        temperature=temperature,
                    )
                elif self.provider == "openai":
                    parsed, in_tok, out_tok = self._call_openai(
                        model=model,
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        temperature=temperature,
                        strict_parse=True,
                    )
                elif self.provider == "openai_compatible":
                    parsed, in_tok, out_tok = self._call_openai(
                        model=model,
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        temperature=temperature,
                        strict_parse=False,
                    )
                else:
                    parsed, in_tok, out_tok = self._call_anthropic(
                        model=model,
                        system_instruction=system_instruction,
                        user_prompt=user_prompt,
                        response_schema=response_schema,
                        temperature=temperature,
                    )

                elapsed = round(time.perf_counter() - start_ts, 4)
                return LLMCallResult(
                    parsed=parsed,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_sec=elapsed,
                )
            except Exception as exc:
                last_exc = exc
                if _is_timeout_exception(exc):
                    if timeout_retries < 1:
                        timeout_retries += 1
                        time.sleep(backoff_delays[0])
                        continue
                    raise TimeoutError(
                        f"모델 '{model}' 응답이 {int(self._timeout_sec)}초를 초과했습니다. "
                        f"사이드바에서 더 빠른 경량 모델 또는 '초고속/빠름' 모드를 선택해 다시 시도해 주세요."
                    ) from exc
                if attempt < len(backoff_delays) and is_transient_error(exc):
                    time.sleep(backoff_delays[attempt])
                    continue
                raise

        raise RuntimeError(f"LLM API 호출 실패({self.provider}/{model}): {last_exc}")

    # ------------------------------------------------------------------
    # Provider별 구조화 호출 구현
    # ------------------------------------------------------------------
    def _call_gemini(
        self,
        *,
        model: str,
        thinking_level: ThinkingLevel,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float,
    ) -> tuple[T, int, int]:
        from google.genai import types  # type: ignore

        thinking_cfg = _build_gemini_thinking_config(types, model, thinking_level)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        try:
            response = self._client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            if "thinking_config" in config_kwargs and "thinking" in str(exc).lower():
                config_kwargs.pop("thinking_config", None)
                response = self._client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
            else:
                raise

        parsed = self._parse_gemini_response(response, response_schema)
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) or 0
        candidates_tokens = getattr(usage, "candidates_token_count", None) or 0
        thoughts_tokens = getattr(usage, "thoughts_token_count", None) or 0
        in_tok = (
            int(prompt_tokens)
            if prompt_tokens > 0
            else estimate_tokens(system_instruction + user_prompt)
        )
        raw_out_tok = int(candidates_tokens) + int(thoughts_tokens)
        out_tok = (
            raw_out_tok
            if raw_out_tok > 0
            else estimate_tokens(parsed.model_dump_json())
        )
        return parsed, in_tok, out_tok

    def _call_openai(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float,
        strict_parse: bool,
    ) -> tuple[T, int, int]:
        is_reasoning_model = any(
            model.lower().startswith(prefix) for prefix in ("o1", "o3", "o4")
        )
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ]

        # 1) OpenAI 네이티브 Pydantic Structured Output 우선 시도
        if strict_parse:
            try:
                parse_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "response_format": response_schema,
                }
                if not is_reasoning_model:
                    parse_kwargs["temperature"] = temperature
                completion = self._client.chat.completions.parse(**parse_kwargs)
                choices = getattr(completion, "choices", None) or []
                if not choices:
                    raise RuntimeError(
                        f"OpenAI 응답에 choices가 비어 있습니다 (model={model})."
                    )
                first_choice = choices[0]
                finish_reason = getattr(first_choice, "finish_reason", None)
                if finish_reason == "length":
                    raise ValueError(
                        f"OpenAI 응답이 최대 출력 토큰 한도(finish_reason=length)로 잘렸습니다 "
                        f"(model={model}). 문항 수를 줄여 다시 시도해 주세요."
                    )
                if finish_reason == "content_filter":
                    raise ValueError(
                        f"OpenAI 안전 필터에 의해 응답이 중단되었습니다 "
                        f"(finish_reason=content_filter, model={model})."
                    )
                message = getattr(first_choice, "message", None)
                refusal = getattr(message, "refusal", None)
                if refusal:
                    raise ValueError(
                        f"OpenAI 모델이 응답을 거절했습니다 (refusal={refusal})."
                    )
                parsed_obj = getattr(message, "parsed", None)
                if parsed_obj is not None:
                    usage = getattr(completion, "usage", None)
                    in_tok = int(
                        getattr(usage, "prompt_tokens", 0)
                        or estimate_tokens(system_instruction + user_prompt)
                    )
                    out_tok = int(
                        getattr(usage, "completion_tokens", 0)
                        or estimate_tokens(parsed_obj.model_dump_json())
                    )
                    return parsed_obj, in_tok, out_tok
            except Exception as exc:
                # 실제 openai SDK는 parse()에서 length/content_filter 시 전용 예외를 발생시킴
                exc_names = _exc_class_names(exc)
                if "LengthFinishReasonError" in exc_names:
                    raise ValueError(
                        f"OpenAI 응답이 최대 출력 토큰 한도(finish_reason=length)로 잘렸습니다 "
                        f"(model={model}). 문항 수를 줄여 다시 시도해 주세요."
                    ) from exc
                if "ContentFilterFinishReasonError" in exc_names:
                    raise ValueError(
                        f"OpenAI 안전 필터에 의해 응답이 중단되었습니다 "
                        f"(finish_reason=content_filter, model={model})."
                    ) from exc
                # 잘림/거절(ValueError), 빈 choices, 권한/인증/404, 일시적 오류(5xx/429/연결/타임아웃),
                # 그리고 response_format/json_schema 미지원과 무관한 4xx 오류는 폴백으로 삼키지 않고 즉시 전파
                if (
                    isinstance(exc, (ValueError, PermissionError))
                    or _is_timeout_exception(exc)
                    or is_transient_error(exc)
                    or "choices가 비어" in str(exc)
                ):
                    raise
                err_lower = str(exc).lower()
                is_schema_compat_issue = any(
                    kw in err_lower
                    for kw in ("response_format", "json_schema", "structured", "not supported", "unsupported")
                )
                status_code = _extract_status_code(exc)
                if not is_schema_compat_issue and (
                    (exc_names & _NON_RETRYABLE_EXC_NAMES)
                    or (status_code is not None and 400 <= status_code < 500)
                    or _NON_RETRYABLE_STATUS_RE.search(err_lower)
                    or any(kw in err_lower for kw in ("api key", "authentication", "permission"))
                ):
                    raise

        # 2) OpenAI 호환 API / 폴백: JSON 모드 + 스키마 지시 + Pydantic 검증 (+ 스키마 오류 자동 복구 재시도)
        schema_json = json.dumps(
            response_schema.model_json_schema(), ensure_ascii=False
        )
        json_messages = [
            {"role": "system", "content": system_instruction},
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n\n"
                    f"[엄격한 JSON 스키마 규격]\n"
                    f"반드시 아래 JSON Schema에 정확히 일치하는 단일 JSON 객체만 출력하라.\n"
                    f"(객관식 문항이 포함된 경우 모든 choices 배열은 True/False·OX가 아닌 4개 또는 5개의 한국어 객관식 선지로 작성해야 한다):\n"
                    f"{schema_json}"
                ),
            },
        ]
        is_local_call = self._is_local_compat or (
            self.provider == "openai_compatible" and is_loopback_base_url(self.base_url)
        )
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(json_messages),
            "response_format": {"type": "json_object"},
        }
        if not is_reasoning_model:
            create_kwargs["temperature"] = temperature
        if is_local_call:
            create_kwargs["extra_body"] = {
                "options": {"num_ctx": self._local_num_ctx},
                "num_ctx": self._local_num_ctx,
            }

        max_repair_attempts = 2
        total_in_tok = 0
        total_out_tok = 0
        last_validation_exc: Exception | None = None

        for repair_attempt in range(max_repair_attempts + 1):
            completion = self._invoke_compatible_chat_completion(create_kwargs)

            choices = getattr(completion, "choices", None) or []
            if not choices:
                raise RuntimeError(
                    f"OpenAI 호환 API 응답에 choices가 비어 있습니다 (model={model})."
                )
            first_choice = choices[0]
            finish_reason = getattr(first_choice, "finish_reason", None)
            if finish_reason == "length":
                raise ValueError(
                    f"모델 응답이 최대 출력 토큰 한도(finish_reason=length)로 잘렸습니다 "
                    f"(model={model}). 문항 수를 줄여 다시 시도해 주세요."
                )
            if finish_reason == "content_filter":
                raise ValueError(
                    f"안전 필터에 의해 응답이 중단되었습니다 "
                    f"(finish_reason=content_filter, model={model})."
                )
            message = getattr(first_choice, "message", None)
            refusal = getattr(message, "refusal", None)
            if refusal:
                raise ValueError(f"모델이 응답을 거절했습니다 (refusal={refusal}).")

            content = getattr(message, "content", None) or ""
            usage = getattr(completion, "usage", None)
            call_in_tok = int(
                getattr(usage, "prompt_tokens", 0)
                or estimate_tokens(system_instruction + user_prompt)
            )
            call_out_tok = int(
                getattr(usage, "completion_tokens", 0)
                or estimate_tokens(content)
            )
            total_in_tok += call_in_tok
            total_out_tok += call_out_tok

            try:
                json_text = extract_json_object_text(content)
                raw_payload = json.loads(json_text)
                normalized_payload = _normalize_structured_payload(raw_payload)
                parsed_obj = response_schema.model_validate(normalized_payload)
                return parsed_obj, total_in_tok, total_out_tok
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_validation_exc = exc
                if repair_attempt >= max_repair_attempts:
                    raise
                err_summary = _format_validation_error_summary(exc)
                choices_hint = ""
                if "choices" in err_summary or "too_short" in err_summary:
                    choices_hint = (
                        "\n[핵심 수정 사항] 모든 객관식 문항(mcqs)의 `choices`는 절대 `['True', 'False']`나 "
                        "2지선다/OX로 작성하지 말고, 반드시 4개(또는 요구된 5개)의 서로 다른 한국어 객관식 선지 문장으로 "
                        "재작성하고 `answer_index`를 1~보기수 사이 정수로 맞춰라."
                    )
                prev_snippet = content if len(content) <= 14_000 else content[:14_000]
                repair_prompt = (
                    "방금 출력한 JSON이 필수 스키마 검증에 실패했습니다:\n"
                    f"{err_summary}"
                    f"{choices_hint}\n\n"
                    "기존에 정상 작성된 요약·용어·오개념 내용은 유지하면서, 위 오류를 모두 수정한 "
                    "완전한 단일 JSON 객체만 다시 출력하라."
                )
                create_kwargs["messages"] = [
                    *json_messages,
                    {"role": "assistant", "content": prev_snippet},
                    {"role": "user", "content": repair_prompt},
                ]

        assert last_validation_exc is not None
        raise last_validation_exc

    def _invoke_compatible_chat_completion(self, create_kwargs: dict[str, Any]) -> Any:
        """OpenAI 호환 엔드포인트 호출 (로컬 기본 Ollama는 options.num_ctx 보장을 위해 /api/chat 우선 호출)."""
        ollama_chat_url = (
            _build_ollama_native_chat_url(self.base_url)
            if self.provider == "openai_compatible"
            else None
        )
        if (
            ollama_chat_url
            and self._http_client is not None
            and type(self._client).__module__.startswith("openai")
        ):
            native_completion = self._call_ollama_native_chat(ollama_chat_url, create_kwargs)
            if native_completion is not None:
                return native_completion

        while True:
            try:
                return self._client.chat.completions.create(**create_kwargs)
            except Exception as exc:
                err_lower = str(exc).lower()
                # 일부 비-Ollama 로컬 서버(LM Studio/vLLM 등)가 extra_body(num_ctx/options) 미지원 시 제거 후 재시도
                if "extra_body" in create_kwargs and any(
                    kw in err_lower
                    for kw in (
                        "num_ctx",
                        "options",
                        "extra_forbidden",
                        "extra inputs",
                        "unknown field",
                        "unrecognized",
                        "additional properties",
                    )
                ):
                    create_kwargs.pop("extra_body", None)
                    continue
                # 일부 호환 엔드포인트가 response_format=json_object 미지원 시 제거 후 재시도
                if "response_format" in create_kwargs and "response_format" in err_lower:
                    create_kwargs.pop("response_format", None)
                    continue
                raise

    def _call_ollama_native_chat(
        self, ollama_chat_url: str, create_kwargs: dict[str, Any]
    ) -> Any | None:
        """Ollama 네이티브 /api/chat 엔드포인트로 options.num_ctx=16384를 명시 전달해 호출한다.

        Ollama의 OpenAI 호환 레이어(/v1/chat/completions)는 버전에 따라 num_ctx/options를 무시하고
        8GB VRAM 환경 기본값(4096)으로 잘라낼 수 있으므로 네이티브 /api/chat을 우선 사용한다.
        """
        options: dict[str, Any] = {"num_ctx": self._local_num_ctx}
        if "temperature" in create_kwargs:
            options["temperature"] = create_kwargs["temperature"]

        payload: dict[str, Any] = {
            "model": create_kwargs["model"],
            "messages": create_kwargs["messages"],
            "stream": False,
            "options": options,
        }
        if create_kwargs.get("response_format") == {"type": "json_object"}:
            payload["format"] = "json"

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        def _extract_err(resp_obj: Any) -> str:
            try:
                body = resp_obj.json()
                if isinstance(body, dict) and body.get("error"):
                    return str(body["error"])
            except Exception:
                pass
            return (getattr(resp_obj, "text", "") or "").strip()[:400]

        resp = self._http_client.post(ollama_chat_url, json=payload, headers=headers)
        if resp.status_code == 404:
            err_msg = _extract_err(resp)
            if "model" not in err_msg.lower():
                # 11434 포트에서 실행 중인 비-Ollama 호환 서버인 경우 /v1/chat/completions로 폴백
                return None
            raise _OllamaStatusError(
                404, f"Ollama 모델을 찾을 수 없습니다 (HTTP 404): {err_msg}"
            )

        if resp.status_code == 400 and "format" in payload:
            err_msg = _extract_err(resp)
            if "format" in err_msg.lower():
                payload.pop("format", None)
                create_kwargs.pop("response_format", None)
                resp = self._http_client.post(ollama_chat_url, json=payload, headers=headers)

        if resp.status_code >= 400:
            err_msg = _extract_err(resp)
            raise _OllamaStatusError(
                resp.status_code,
                f"Ollama API 호출 오류 (HTTP {resp.status_code}): {err_msg}",
            )

        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Ollama /api/chat 응답이 유효한 JSON 객체가 아닙니다.")
        if data.get("error"):
            raise _OllamaStatusError(500, f"Ollama 응답 오류: {data['error']}")

        msg = data.get("message")
        if not isinstance(msg, dict):
            msg = {}
        content = msg.get("content") or ""
        finish_reason = data.get("done_reason") or ("stop" if data.get("done") else None)
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    message=SimpleNamespace(content=content, refusal=None),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            ),
        )

    def _call_anthropic(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float,
    ) -> tuple[T, int, int]:
        """Anthropic Claude: Forced Tool Use로 Pydantic Structured Output을 100% 보장한다."""
        tool_name = "emit_structured_output"
        lowered_model = model.lower()
        if any(
            legacy in lowered_model
            for legacy in ("claude-3-opus", "claude-3-sonnet", "claude-3-haiku")
        ):
            anthropic_max_tokens = 4096
        elif "claude-3-5-" in lowered_model:
            anthropic_max_tokens = 8192
        else:
            anthropic_max_tokens = 16384

        response = self._client.messages.create(
            model=model,
            max_tokens=anthropic_max_tokens,
            temperature=temperature,
            system=system_instruction,
            messages=[{"role": "user", "content": user_prompt}],
            tools=[
                {
                    "name": tool_name,
                    "description": f"{response_schema.__name__} 스키마에 맞는 구조화 결과를 반환한다.",
                    "input_schema": response_schema.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
        )

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "max_tokens":
            raise ValueError(
                f"Anthropic Claude 응답이 max_tokens({anthropic_max_tokens}) 한도로 인해 잘렸습니다 "
                f"(model={model}). 문항 수를 줄여 다시 시도해 주세요."
            )
        if stop_reason == "refusal":
            raise ValueError(
                f"Anthropic Claude 모델이 안전 정책으로 응답을 거절했습니다 (model={model}, stop_reason=refusal)."
            )

        parsed_obj: T | None = None
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "tool_use" and getattr(block, "name", "") == tool_name:
                parsed_obj = response_schema.model_validate(getattr(block, "input", {}))
                break

        if parsed_obj is None:
            # 텍스트 블록 폴백 파싱
            text_parts = [
                getattr(block, "text", "")
                for block in getattr(response, "content", [])
                if getattr(block, "type", "") == "text"
            ]
            parsed_obj = response_schema.model_validate_json(
                extract_json_object_text("\n".join(text_parts))
            )

        usage = getattr(response, "usage", None)
        in_tok = int(
            getattr(usage, "input_tokens", 0)
            or estimate_tokens(system_instruction + user_prompt)
        )
        out_tok = int(
            getattr(usage, "output_tokens", 0)
            or estimate_tokens(parsed_obj.model_dump_json())
        )
        return parsed_obj, in_tok, out_tok

    async def generate_structured_async(
        self,
        *,
        model: str,
        thinking_level: ThinkingLevel,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[T],
        temperature: float = 0.2,
        mock_context: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        """asyncio.gather 병렬 Sectioning을 위한 비동기 래퍼."""
        return await asyncio.to_thread(
            self.generate_structured,
            model=model,
            thinking_level=thinking_level,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            response_schema=response_schema,
            temperature=temperature,
            mock_context=mock_context,
        )

    @staticmethod
    def _parse_gemini_response(response: Any, response_schema: type[T]) -> T:
        """Gemini SDK 응답의 차단·잘림 여부를 점검하고 Pydantic 모델을 추출·검증한다."""
        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(prompt_feedback, "block_reason", None)
        if block_reason and "UNSPECIFIED" not in str(block_reason).upper():
            raise ValueError(
                f"Gemini 안전 필터에 의해 요청이 차단되었습니다 (block_reason={block_reason})."
            )

        candidates = getattr(response, "candidates", None) or []
        finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        finish_str = str(finish_reason).upper() if finish_reason is not None else ""
        if "MAX_TOKENS" in finish_str:
            raise ValueError(
                "Gemini 응답이 최대 출력 토큰 한도(MAX_TOKENS)로 인해 잘렸습니다. "
                "문항 수를 줄이거나 더 큰 출력 한도의 모델을 선택해 주세요."
            )
        if any(
            reason in finish_str
            for reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII")
        ):
            raise ValueError(
                f"Gemini 응답이 안전/정책 필터로 중단되었습니다 (finish_reason={finish_reason})."
            )

        parsed_attr = getattr(response, "parsed", None)
        if isinstance(parsed_attr, response_schema):
            return parsed_attr
        if isinstance(parsed_attr, dict):
            return response_schema.model_validate(parsed_attr)

        try:
            raw_text = (getattr(response, "text", None) or "").strip()
        except ValueError as exc:
            raise ValueError(
                f"Gemini 응답 본문을 읽을 수 없습니다 "
                f"(block_reason={block_reason}, finish_reason={finish_reason}): {exc}"
            ) from exc
        return response_schema.model_validate_json(extract_json_object_text(raw_text))

    # ------------------------------------------------------------------
    # Mock 테스트 모드: 실제 업로드 문서에 근거한 결정론적 구조화 출력 생성
    # ------------------------------------------------------------------
    def _mock_generate(
        self,
        *,
        response_schema: type[T],
        user_prompt: str,
        mock_context: dict[str, Any],
    ) -> T:
        time.sleep(0.05)
        if response_schema is SectionConceptResult:
            return self._mock_section_concepts(mock_context)  # type: ignore[return-value]
        if response_schema is StudyGuideDraft:
            return self._mock_study_guide_draft(mock_context)  # type: ignore[return-value]
        if response_schema is EvaluationReport:
            return self._mock_evaluation(mock_context)  # type: ignore[return-value]
        raise ValueError(f"지원하지 않는 Mock 스키마입니다: {response_schema.__name__}")

    @staticmethod
    def _mock_section_concepts(ctx: dict[str, Any]) -> SectionConceptResult:
        section_title = ctx.get("section_title", "핵심 단원")
        pages = ctx.get("section_pages", [])

        citations: list[Citation] = []
        summary_points: list[str] = []
        key_concepts: list[KeyConceptItem] = []
        misconceptions: list[str] = []

        for page in pages[:4]:
            src = page.get("source", "lecture.txt")
            pg = int(page.get("page", 1))
            cit = Citation(source=src, page=pg)
            if cit not in citations:
                citations.append(cit)

            sents = page.get("sentences") or [page.get("clean_text", "")]
            for sent in sents[:2]:
                clean_s = sent.strip()
                if clean_s:
                    summary_points.append(f"{clean_s} {cit.format_tag()}")

            kws = page.get("keywords") or extract_keywords(page.get("clean_text", ""))
            for kw in kws[:2]:
                definition = next(
                    (s for s in sents if kw in s),
                    f"'{kw}'는 {section_title} 단원에서 다루는 핵심 개념이다.",
                )
                key_concepts.append(
                    KeyConceptItem(
                        term=kw,
                        definition=definition[:180],
                        importance=f"{section_title}의 핵심 원리와 적용 조건 구분이 빈출 출제 포인트임",
                        citation=cit,
                    )
                )

        if not citations:
            citations = [Citation(source="lecture.txt", page=1)]
        if not summary_points:
            summary_points = [
                f"{section_title}의 핵심 원리와 정의를 정확히 구분해야 한다 {citations[0].format_tag()}."
            ]
        if not key_concepts:
            key_concepts = [
                KeyConceptItem(
                    term=section_title,
                    definition=f"{section_title}에서 정의하는 핵심 이론 및 구조",
                    importance="개념 간 비교·대조 문항으로 출제 가능성이 높음",
                    citation=citations[0],
                )
            ]

        first_term = key_concepts[0].term
        misconceptions.append(
            f"'{first_term}'의 적용 조건을 예외 상황까지 무조건 일반화하여 해석하는 오개념에 주의해야 한다 {citations[0].format_tag()}."
        )
        if len(key_concepts) > 1:
            second_term = key_concepts[1].term
            misconceptions.append(
                f"'{first_term}'와 '{second_term}'의 역할과 동작 시점을 서로 혼동하는 경우가 많다 {citations[0].format_tag()}."
            )

        return SectionConceptResult(
            section_title=section_title,
            summary_points=summary_points[:6],
            key_concepts=key_concepts[:6],
            potential_misconceptions=misconceptions,
            citations=citations,
        )

    @staticmethod
    def _mock_study_guide_draft(ctx: dict[str, Any]) -> StudyGuideDraft:
        lecture_title = ctx.get("lecture_title", "전공 강의")
        num_questions = int(ctx.get("num_questions", 10))
        num_choices = int(ctx.get("num_choices", 4))
        round_num = int(ctx.get("round_num", 0))
        section_concepts: list[dict[str, Any]] = ctx.get("section_concepts", [])
        pages: list[dict[str, Any]] = ctx.get("pages", [])

        section_summaries: list[SectionSummary] = []
        glossary: list[GlossaryItem] = []
        misconceptions: list[MisconceptionItem] = []
        seen_terms: set[str] = set()

        for sec in section_concepts:
            cits = [Citation(**c) for c in sec.get("citations", [])] or [
                Citation(source="lecture.txt", page=1)
            ]
            bullets = list(sec.get("summary_points", []))
            if not bullets:
                bullets = [
                    f"{sec.get('section_title', '핵심 주제')}의 핵심 원리 정리 {cits[0].format_tag()}"
                ]
            summary_para = (
                f"이 부분에서는 '{sec.get('section_title', '핵심 주제')}'와 관련된 강의 자료의 핵심 개념과 원리를 다룬다. "
                + " ".join(bullets[:3])
            )
            section_summaries.append(
                SectionSummary(
                    section_title=sec.get("section_title", "핵심 주제"),
                    summary_paragraph=summary_para,
                    bullet_points=bullets,
                    citations=cits,
                )
            )
            for kc in sec.get("key_concepts", []):
                term = kc.get("term", "").strip()
                if term and term not in seen_terms:
                    seen_terms.add(term)
                    glossary.append(
                        GlossaryItem(
                            term=term,
                            definition=kc.get("definition", f"{term}의 핵심 정의"),
                            citation=Citation(**kc["citation"]),
                        )
                    )
            for mis in sec.get("potential_misconceptions", []):
                misconceptions.append(
                    MisconceptionItem(
                        misconception=mis,
                        correction=(
                            f"강의 자료의 정의와 적용 범위를 정확히 확인하고 유사 개념과 구분해야 한다 "
                            f"{cits[0].format_tag()}."
                        ),
                        citation=cits[0],
                    )
                )

        if not section_summaries:
            fallback_src = pages[0]["source"] if pages else "lecture.txt"
            fallback_pg = int(pages[0]["page"]) if pages else 1
            fcit = Citation(source=fallback_src, page=fallback_pg)
            section_summaries.append(
                SectionSummary(
                    section_title=lecture_title,
                    summary_paragraph=f"'{lecture_title}' 강의 자료의 핵심 흐름과 개념을 요약 정리한다 {fcit.format_tag()}.",
                    bullet_points=[f"{lecture_title}의 핵심 내용 요약 {fcit.format_tag()}"],
                    citations=[fcit],
                )
            )

        if not glossary:
            fcit = section_summaries[0].citations[0]
            glossary.append(
                GlossaryItem(
                    term=lecture_title,
                    definition="강의 자료 전반에서 다루는 중심 개념",
                    citation=fcit,
                )
            )

        if not misconceptions:
            fcit = section_summaries[0].citations[0]
            misconceptions.append(
                MisconceptionItem(
                    misconception="핵심 개념의 전제 조건을 무시하고 모든 상황에 동일하게 적용할 수 있다.",
                    correction=f"강의 자료에 명시된 조건과 제약사항을 반드시 확인해야 한다 {fcit.format_tag()}.",
                    citation=fcit,
                )
            )

        difficulties: list[str] = ["하", "중", "상"]
        mcqs: list[MCQItem] = []

        for q_idx in range(num_questions):
            sec = section_summaries[q_idx % len(section_summaries)]
            term_item = glossary[q_idx % len(glossary)]
            other_terms = [
                g.term for g in glossary if g.term != term_item.term
            ] or ["보조 개념 A", "비교 개념 B", "예외 개념 C", "대조 개념 D"]
            cit = term_item.citation
            bullet = sec.bullet_points[q_idx % len(sec.bullet_points)]
            clean_fact = re.sub(r"\[[^\]]+,\s*p\.\d+\]", "", bullet).strip().rstrip(".")

            if round_num == 0 and num_questions >= 4:
                target_ans = 1 if q_idx < max(3, int(num_questions * 0.7)) else ((q_idx % num_choices) + 1)
            else:
                target_ans = (q_idx % num_choices) + 1

            correct_statement = f"{clean_fact}에 관한 설명으로 강의 자료의 원리와 일치한다."
            distractors = [
                f"{term_item.term}는(은) {other_terms[0 % len(other_terms)]}와 완전히 동일한 기능만 수행하므로 구분할 필요가 없다.",
                f"{sec.section_title}에서는 예외 조건이나 제약사항 없이 단일 규칙만 항상 성립한다고 본다.",
                f"{term_item.term}은(는) 초기 설계 단계에서만 사용되며 실제 동작 과정에는 전혀 관여하지 않는다.",
                f"{other_terms[-1]}의 특성을 {term_item.term}의 정의로 대체해도 결과의 정확성이 항상 보장된다.",
            ]

            selected_distractors = distractors[: num_choices - 1]
            choices = list(selected_distractors)
            choices.insert(target_ans - 1, correct_statement)

            question_templates = [
                f"[{sec.section_title}] '{term_item.term}'에 대한 설명으로 가장 적절한 것은?",
                f"강의 자료의 '{sec.section_title}' 단원에서 설명하는 핵심 원리로 옳은 것은?",
                f"'{term_item.term}'의 특성과 관련하여 학생들이 흔히 혼동하는 오개념을 바로잡은 설명으로 가장 알맞은 것은?",
            ]
            question_text = question_templates[q_idx % len(question_templates)]

            wrong_nums = [str(i) for i in range(1, num_choices + 1) if i != target_ans]
            if round_num == 0 and q_idx == 0:
                explanation = (
                    f"정답은 {target_ans}번이다. 강의 자료 근거: {clean_fact} {cit.format_tag()}."
                )
            else:
                explanation = (
                    f"정답은 {target_ans}번이다. 강의 자료에 따르면 {clean_fact} {cit.format_tag()}. "
                    f"반면 {', '.join(wrong_nums)}번 선지는 '{term_item.term}'의 적용 조건을 과도하게 일반화하거나 "
                    f"유사 개념과 혼동한 대표적인 오개념이므로 오답이다."
                )

            mcqs.append(
                MCQItem(
                    id=q_idx + 1,
                    topic=sec.section_title,
                    difficulty=difficulties[q_idx % 3],  # type: ignore[arg-type]
                    question=question_text,
                    choices=choices,
                    answer_index=target_ans,
                    explanation=explanation,
                    citation=cit,
                )
            )

        overview = (
            f"'{lecture_title}' 강의 자료는 총 {len(section_summaries)}개 핵심 주제로 구성되어 있으며, "
            f"{', '.join(s.section_title for s in section_summaries[:4])}의 핵심 원리와 시험 대비 포인트를 다룬다."
        )

        return StudyGuideDraft(
            overview=overview,
            section_summaries=section_summaries,
            glossary=glossary,
            misconceptions=misconceptions,
            mcqs=mcqs,
        )

    @staticmethod
    def _mock_evaluation(ctx: dict[str, Any]) -> EvaluationReport:
        checks = ctx.get("programmatic_checks", {})
        round_num = int(ctx.get("round_num", 0))

        schema_valid = bool(checks.get("schema_valid", True))
        dist_ok = bool(checks.get("answer_distribution_ok", True))
        citation_ratio = float(checks.get("citation_coverage_ratio", 1.0))
        distractor_expl_ok = bool(checks.get("explanation_has_distractor_analysis", True))

        issues: list[str] = list(checks.get("issues", []))

        faithfulness = 9.3 if round_num >= 1 else 8.8
        citation_score = round(min(10.0, max(5.0, citation_ratio * 9.5)), 2)
        mcq_quality = 9.4 if (dist_ok and distractor_expl_ok) else 6.8
        coverage_score = 9.2 if schema_valid else 6.0

        overall = round(
            (faithfulness + citation_score + mcq_quality + coverage_score) / 4.0, 2
        )
        passed = (
            schema_valid
            and dist_ok
            and citation_score >= 7.5
            and mcq_quality >= 7.5
            and faithfulness >= 7.5
            and coverage_score >= 7.5
            and overall >= 8.0
        )

        if passed:
            feedback = (
                "모든 루브릭(Faithfulness, Citation, 객관식 출제 품질, 단원 커버리지 및 스키마)을 충족했습니다. "
                "최종 TXT 출력 단계로 진행합니다."
            )
        else:
            if not issues:
                issues.append("일부 문항의 오답 선지 해설 또는 정답 번호 분포 개선 필요")
            feedback = (
                "다음 결함을 수정하세요: "
                + "; ".join(issues)
                + ". 정답 번호를 모든 선지에 고르게 분산하고 각 문항 해설에 오답 배제 근거와 [파일명, p.XX] 출처를 명시하세요."
            )

        return EvaluationReport(
            passed=passed,
            overall_score=overall,
            scores=RubricScores(
                faithfulness=faithfulness,
                citation=citation_score,
                mcq_quality=mcq_quality,
                coverage_and_schema=coverage_score,
            ),
            issues=issues,
            feedback=feedback,
            answer_distribution_ok=dist_ok,
            schema_valid=schema_valid,
        )


# 하위 호환성 별칭
GeminiStructuredClient = MultiProviderStructuredClient
