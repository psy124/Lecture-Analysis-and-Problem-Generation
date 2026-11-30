"""애플리케이션 전역 설정, 멀티 제공사(Gemini/OpenAI/Claude/OpenAI 호환) 모델 라우팅 및 예산 가드레일."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# .env 파일 로드 (API 키는 환경변수 및 런타임 메모리에만 유지)
load_dotenv()

ThinkingLevel = Literal["minimal", "low", "medium", "high"]
ProviderName = Literal["gemini", "openai", "anthropic", "openai_compatible"]

# 프로젝트 루트 및 워크스페이스 디렉터리
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = PROJECT_ROOT / "workspace"
INPUTS_DIR: Path = WORKSPACE_ROOT / "inputs"
OUTPUTS_DIR: Path = WORKSPACE_ROOT / "outputs"
CHECKPOINTS_DIR: Path = WORKSPACE_ROOT / "checkpoints"
LOGS_DIR: Path = WORKSPACE_ROOT / "logs"

# 외부 네트워크 배포 및 리소스 고갈(DoS) 방어 설정
MAX_UPLOAD_FILE_SIZE_MB: int = max(1, int(os.getenv("MAX_UPLOAD_FILE_SIZE_MB", "25")))
MAX_TOTAL_UPLOAD_SIZE_MB: int = max(
    MAX_UPLOAD_FILE_SIZE_MB, int(os.getenv("MAX_TOTAL_UPLOAD_SIZE_MB", "50"))
)
MAX_PDF_PAGES: int = max(1, int(os.getenv("MAX_PDF_PAGES", "300")))


def is_external_deployment() -> bool:
    """외부 네트워크 배포 모드 여부를 환경변수에서 실시간 조회한다."""
    return os.getenv("EXTERNAL_DEPLOYMENT", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def allow_local_base_url() -> bool:
    """루프백(localhost/127.0.0.1/::1) 호환 API 엔드포인트 허용 여부를 반환한다."""
    explicit = os.getenv("ALLOW_LOCAL_BASE_URL")
    if explicit is not None and explicit.strip() != "":
        return explicit.strip().lower() in ("1", "true", "yes")
    return not is_external_deployment()


def allow_private_base_url() -> bool:
    """사설 대역(RFC1918 등) 호환 API 엔드포인트 허용 여부를 반환한다 (기본 차단)."""
    return os.getenv("ALLOW_PRIVATE_BASE_URL", "false").strip().lower() in (
        "1",
        "true",
        "yes",
    )

PROVIDER_LABELS: dict[ProviderName, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI (GPT)",
    "anthropic": "Anthropic (Claude)",
    "openai_compatible": "OpenAI 호환 API (OpenRouter / DeepSeek / Groq / Ollama)",
}

PROVIDER_ENV_KEYS: dict[ProviderName, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
}

OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str, str]] = {
    "OpenRouter": ("https://openrouter.ai/api/v1", "openai/gpt-4.1-mini"),
    "DeepSeek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "Groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "Upstage Solar": ("https://api.upstage.ai/v1/solar", "solar-pro2"),
    "Ollama (로컬)": ("http://localhost:11434/v1", "qwen2.5:7b"),
    "직접 입력": ("", ""),
}

LOCAL_LLM_PRESETS: dict[str, tuple[str, str]] = {
    "Ollama (기본)": ("http://localhost:11434/v1", "qwen2.5:7b"),
    "LM Studio": ("http://localhost:1234/v1", "qwen2.5:7b"),
    "직접 입력": ("http://localhost:11434/v1", "qwen2.5:7b"),
}

LOCAL_RECOMMENDED_MODELS: list[str] = [
    "qwen2.5:7b",
    "qwen2.5:14b",
    "gemma3:12b",
    "exaone3.5:7.8b",
    "qwen3:8b",
]

# 제공사별 지원 모델 프리셋
AVAILABLE_GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-flash-latest",
    "gemini-pro-latest",
]

PROVIDER_MODELS: dict[ProviderName, list[str]] = {
    "gemini": list(AVAILABLE_GEMINI_MODELS),
    "openai": [
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o-mini",
        "gpt-4o",
        "o4-mini",
    ],
    "anthropic": [
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5-20250929",
        "claude-3-7-sonnet-latest",
        "claude-3-5-haiku-latest",
    ],
    "openai_compatible": [
        "openai/gpt-4.1-mini",
        "deepseek-chat",
        "llama-3.3-70b-versatile",
        "solar-pro2",
        "qwen2.5:7b",
        "qwen2.5:14b",
    ],
}

# 제공사별 기본 (경량, 일반, 검증) 모델 라우팅
PROVIDER_DEFAULT_ROUTES: dict[ProviderName, tuple[str, str, str]] = {
    "gemini": ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
    "openai": ("gpt-4.1-mini", "gpt-4.1-mini", "gpt-4.1"),
    "anthropic": (
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5-20250929",
    ),
    "openai_compatible": ("openai/gpt-4.1-mini", "openai/gpt-4.1-mini", "openai/gpt-4.1-mini"),
}

THINKING_LEVELS: list[ThinkingLevel] = ["minimal", "low", "medium", "high"]

# 레거시 Gemini 2.5 계열 호환용 Thinking Budget 매핑
THINKING_LEVEL_TO_BUDGET: dict[ThinkingLevel, int] = {
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
}

# 모델별 100만 토큰당 예상 단가 (USD: input, output)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    # Gemini
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-flash-latest": (0.75, 3.75),
    "gemini-pro-latest": (2.00, 12.00),
    # OpenAI
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    # Anthropic Claude
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    # OpenAI-Compatible / Local
    "deepseek-chat": (0.27, 1.10),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "qwen2.5:7b": (0.00, 0.00),
    "qwen2.5:14b": (0.00, 0.00),
    "gemma3:12b": (0.00, 0.00),
    "exaone3.5:7.8b": (0.00, 0.00),
    "qwen3:8b": (0.00, 0.00),
    "mock-gemini": (0.00, 0.00),
}

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your_anthropic_api_key_here",
    "your_api_key_here",
    "YOUR_API_KEY",
}


def get_env_api_key(provider: ProviderName = "gemini") -> str:
    """환경변수(.env 포함)에서 해당 제공사의 API 키를 안전하게 조회한다."""
    env_var = PROVIDER_ENV_KEYS.get(provider, "GEMINI_API_KEY")
    key = os.getenv(env_var, "").strip()
    if key in _PLACEHOLDER_KEYS:
        return ""
    return key


def get_env_base_url() -> str:
    """OpenAI 호환 API용 기본 Base URL을 환경변수에서 조회한다."""
    return os.getenv("OPENAI_COMPATIBLE_BASE_URL", "").strip()


def detect_provider_from_api_key(api_key: str) -> ProviderName | None:
    """API 키 접두사를 분석해 제공사를 추정한다 (UI 안내 및 자동 감지용)."""
    clean = (api_key or "").strip()
    if not clean:
        return None
    if clean.startswith("AIza"):
        return "gemini"
    if clean.startswith("sk-ant-"):
        return "anthropic"
    if clean.startswith("sk-or-") or clean.startswith("gsk_"):
        return "openai_compatible"
    if clean.startswith("sk-"):
        return "openai"
    return None


def ensure_workspace_dirs() -> None:
    """로컬 작업 디렉터리 구조를 초기화한다."""
    for directory in (INPUTS_DIR, OUTPUTS_DIR, CHECKPOINTS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """모델명과 입출력 토큰 수로 추정 API 비용(USD)을 계산한다."""
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, (0.50, 3.00))
    cost = (max(0, input_tokens) / 1_000_000.0) * in_price + (
        max(0, output_tokens) / 1_000_000.0
    ) * out_price
    return round(cost, 6)


@dataclass(frozen=True)
class ModelRoute:
    """특정 워크플로우 단계에 바인딩된 모델명과 Thinking Level."""

    model_name: str
    thinking_level: ThinkingLevel


@dataclass
class PipelineConfig:
    """파이프라인 전체 실행 설정 및 가드레일 파라미터."""

    # 실행 모드 및 AI 제공사
    mock_mode: bool = True
    provider: ProviderName = "gemini"
    base_url: str = field(default_factory=get_env_base_url)
    fast_local_mode: bool = False
    local_context_char_budget: int = 10_000

    # 출제 옵션
    num_questions: int = 10
    num_choices: int = 4

    # 작업별 모델 라우팅
    light_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_LIGHT_MODEL", "gemini-3.5-flash-lite")
    )
    light_thinking: ThinkingLevel = "low"

    standard_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_STANDARD_MODEL", "gemini-3.5-flash-lite")
    )
    standard_thinking: ThinkingLevel = "medium"

    verifier_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_VERIFIER_MODEL", "gemini-3.5-flash-lite")
    )
    verifier_thinking: ThinkingLevel = "high"

    # 컨텍스트 전략 및 Hybrid RAG 설정
    long_context_token_threshold: int = field(
        default_factory=lambda: int(os.getenv("LONG_CONTEXT_TOKEN_THRESHOLD", "12000"))
    )
    chunk_size_tokens: int = 450
    chunk_overlap_ratio: float = 0.15  # 10~20%
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "nlpai-lab/KURE-v1")
    )
    rrf_k: int = 60
    rag_top_k_per_section: int = 4

    # Bounded Evaluator-Optimizer & 예산 가드레일 (프로그램 내부 기본 적용)
    max_rounds: int = 3
    recursion_limit: int = 20
    max_tokens: int = 120_000
    max_cost_usd: float = 1.00
    max_steps: int = 20
    pass_score_threshold: float = 8.0

    # 병렬 섹션 처리 동시성 제한
    max_concurrent_sections: int = 4

    def get_route(self, task: Literal["extract", "draft", "verify", "improve"]) -> ModelRoute:
        """작업 유형에 따라 모델명과 Thinking Level을 반환한다."""
        if task == "extract":
            return ModelRoute(self.light_model, self.light_thinking)
        if task in ("draft", "improve"):
            return ModelRoute(self.standard_model, self.standard_thinking)
        return ModelRoute(self.verifier_model, self.verifier_thinking)
