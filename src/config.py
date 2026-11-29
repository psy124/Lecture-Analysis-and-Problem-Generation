"""애플리케이션 전역 설정, 모델 라우팅, 예산 가드레일 및 경로 상수 관리."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# .env 파일 로드 (API 키는 환경변수 및 런타임 메모리에만 유지)
load_dotenv()

ThinkingLevel = Literal["minimal", "low", "medium", "high"]

# 프로젝트 루트 및 워크스페이스 디렉터리
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = PROJECT_ROOT / "workspace"
INPUTS_DIR: Path = WORKSPACE_ROOT / "inputs"
OUTPUTS_DIR: Path = WORKSPACE_ROOT / "outputs"
CHECKPOINTS_DIR: Path = WORKSPACE_ROOT / "checkpoints"
LOGS_DIR: Path = WORKSPACE_ROOT / "logs"

# 지원하는 Gemini 모델 프리셋 (2026년 최신 Gemini API 모델 기준)
AVAILABLE_GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-flash-latest",
    "gemini-pro-latest",
]

THINKING_LEVELS: list[ThinkingLevel] = ["minimal", "low", "medium", "high"]

# 레거시 Gemini 2.5 계열 호환용 Thinking Budget 매핑 (Gemini 3+/latest 계열은 thinking_level 직접 사용)
THINKING_LEVEL_TO_BUDGET: dict[ThinkingLevel, int] = {
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
}

# 모델별 100만 토큰당 예상 단가 (USD: input, output)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-flash-latest": (0.75, 3.75),
    "gemini-pro-latest": (2.00, 12.00),
    "mock-gemini": (0.00, 0.00),
}


def get_env_api_key() -> str:
    """환경변수(.env 포함)에서 GEMINI_API_KEY를 안전하게 조회한다."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key in ("", "your_gemini_api_key_here", "YOUR_API_KEY"):
        return ""
    return key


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

    # 실행 모드
    mock_mode: bool = True

    # 출제 옵션
    num_questions: int = 10
    num_choices: int = 4

    # 작업별 모델 라우팅 (신규 Gemini API 키 호환성 및 응답 속도 최적화)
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

    # Bounded Evaluator-Optimizer & 예산 가드레일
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
