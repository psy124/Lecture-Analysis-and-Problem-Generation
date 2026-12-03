"""문서, 핵심 개념, 객관식 예상문제, 루브릭 평가 및 실행 로그용 Pydantic 스키마."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    """출처 메타데이터."""

    source: str = Field(..., description="원본 파일명 (예: week03_os.pdf)")
    page: int = Field(..., ge=1, description="1부터 시작하는 페이지 또는 섹션 번호")

    def format_tag(self) -> str:
        """표준 출처 표기 문자열을 반환한다."""
        return f"[{self.source}, p.{self.page}]"


class DocumentPage(BaseModel):
    """전처리된 문서 페이지/섹션 단위 데이터."""

    source: str
    page: int = Field(..., ge=1)
    section: str = Field(default="본문")
    raw_text: str = Field(..., description="원본 그대로 보존된 텍스트")
    clean_text: str = Field(..., description="최소 정제(NFC/제어문자/연속줄바꿈) 텍스트")
    sentences: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    token_count: int = Field(default=0, ge=0)


class TextChunk(BaseModel):
    """Hybrid RAG용 구조·문장 경계 기반 청크."""

    chunk_id: str
    source: str
    page: int = Field(..., ge=1)
    section: str
    text: str
    token_count: int = Field(..., ge=0)
    keywords: list[str] = Field(default_factory=list)


class KeyConceptItem(BaseModel):
    """단원별 핵심 개념 항목."""

    term: str = Field(..., description="핵심 개념 또는 전공 용어")
    definition: str = Field(..., description="강의 자료 근거 기반 핵심 설명")
    importance: str = Field(..., description="시험 출제 포인트 또는 중요 이유")
    citation: Citation


class SectionConceptResult(BaseModel):
    """섹션 병렬 추출 노드의 출력 스키마."""

    section_title: str = Field(..., description="단원/섹션 제목")
    summary_points: list[str] = Field(
        ..., description="단원 핵심 요점 목록 (출처 [파일명, p.XX] 포함)"
    )
    key_concepts: list[KeyConceptItem] = Field(default_factory=list)
    potential_misconceptions: list[str] = Field(
        default_factory=list,
        description="학생들이 혼동하기 쉬운 개념 및 오개념 (객관식 오답 선지 설계 근거)",
    )
    citations: list[Citation] = Field(default_factory=list)


class SectionSummary(BaseModel):
    """강의 자료 흐름/주제별 핵심 요약 정리."""

    section_title: str = Field(..., description="강의 내용 흐름에 따른 주제명")
    summary_paragraph: str = Field(
        default="",
        description="해당 주제의 강의 자료 내용을 읽기 쉽게 풀어쓴 핵심 요약 문단 (3~5문장, 출처 [파일명, p.XX] 포함)",
    )
    bullet_points: list[str] = Field(
        ..., description="반드시 기억해야 할 세부 핵심 정리·원리·공식·비교 포인트 목록 (출처 표기 포함)"
    )
    citations: list[Citation] = Field(default_factory=list)


class GlossaryItem(BaseModel):
    """시험 대비 핵심 용어 정리 항목."""

    term: str
    definition: str
    citation: Citation


class MisconceptionItem(BaseModel):
    """흔한 오개념 및 정정 항목."""

    misconception: str = Field(..., description="학생들이 자주 범하는 오개념")
    correction: str = Field(..., description="강의 자료에 근거한 정확한 개념 설명")
    citation: Citation


class MCQItem(BaseModel):
    """100% 객관식 예상문제 단일 문항 스키마."""

    id: int = Field(..., ge=1, description="문항 번호 (1부터 시작)")
    topic: str = Field(..., description="출제 단원 또는 핵심 주제")
    difficulty: Literal["하", "중", "상"] = Field(..., description="난이도 (하/중/상)")
    question: str = Field(..., description="명확하고 단일 정답을 유도하는 객관식 질문")
    choices: list[str] = Field(
        ..., min_length=4, max_length=5, description="4지선다 또는 5지선다 보기 리스트"
    )
    answer_index: int = Field(
        ..., ge=1, le=5, description="1부터 시작하는 정답 번호"
    )
    explanation: str = Field(
        ..., description="정답 근거 + 주요 오답 선지가 틀린 이유 해설 + 출처 [파일명, p.XX]"
    )
    citation: Citation

    @field_validator("answer_index")
    @classmethod
    def validate_answer_index_within_choices(cls, value: int, info) -> int:
        choices = info.data.get("choices")
        if choices is not None and not (1 <= value <= len(choices)):
            raise ValueError(
                f"answer_index({value})는 1부터 보기 수({len(choices)}) 사이여야 합니다."
            )
        return value


class StudyGuideDraft(BaseModel):
    """요점정리 및 객관식 예상문제 통합 초안 스키마."""

    overview: str = Field(..., description="강의 전체 개관 및 학습 목표 요약")
    section_summaries: list[SectionSummary] = Field(
        ..., description="단원별 핵심 요점정리 목록"
    )
    glossary: list[GlossaryItem] = Field(
        ..., description="시험 대비 핵심 용어 정리 목록"
    )
    misconceptions: list[MisconceptionItem] = Field(
        ..., description="흔한 오개념 요약 목록"
    )
    mcqs: list[MCQItem] = Field(..., description="100% 객관식 예상문제 목록")


class RubricScores(BaseModel):
    """독립 Verifier 루브릭 세부 점수 (각 0~10점)."""

    faithfulness: float = Field(..., ge=0.0, le=10.0, description="외부 환각 부재 및 근거 충실도")
    citation: float = Field(..., ge=0.0, le=10.0, description="출처([파일명, p.XX]) 표기 완전성")
    mcq_quality: float = Field(
        ..., ge=0.0, le=10.0, description="단일 정답 명확성, 오개념 기반 오답 선지, 정답 분포 균형"
    )
    coverage_and_schema: float = Field(
        ..., ge=0.0, le=10.0, description="단원 고른 출제 및 Pydantic 스키마 준수"
    )


class EvaluationReport(BaseModel):
    """독립 Verifier 평가 리포트 스키마."""

    passed: bool = Field(..., description="루브릭 통과 여부")
    overall_score: float = Field(..., ge=0.0, le=10.0, description="종합 점수 (0~10)")
    scores: RubricScores
    issues: list[str] = Field(default_factory=list, description="발견된 구체적 결함 목록")
    feedback: str = Field(..., description="improve_draft 노드에 전달할 구체적 개선 지침")
    answer_distribution_ok: bool = Field(
        default=True, description="정답 번호 편향 여부 검증 통과 여부"
    )
    schema_valid: bool = Field(default=True, description="문항 수/보기 수/스키마 정합성 통과 여부")


class UnverifiedRubricScores(BaseModel):
    """원문 대조 AI 검증 생략 시 미평가(None) 상태를 나타내는 루브릭 점수 스키마."""

    faithfulness: None = Field(default=None, description="원문 충실도 미평가")
    citation: None = Field(default=None, description="출처 정확성 미평가")
    mcq_quality: None = Field(default=None, description="객관식 내용 품질 미평가")
    coverage_and_schema: None = Field(default=None, description="단원 내용 커버리지 미평가")


class ProgrammaticEvaluationReport(BaseModel):
    """로컬 초고속 모드 전용: 자동 확인 항목은 통과 여부만 기록하고 원문 대조 항목은 미평가(None)로 유지하는 리포트."""

    evaluation_mode: Literal["programmatic_only"] = "programmatic_only"
    passed: None = Field(default=None, description="AI 원문 대조 루브릭 통과 여부 미평가")
    programmatic_passed: bool = Field(..., description="코드 기반 자동 형식 검사 전체 통과 여부")
    overall_score: None = Field(default=None, description="AI 루브릭 종합 점수 미평가")
    scores: UnverifiedRubricScores = Field(default_factory=UnverifiedRubricScores)
    issues: list[str] = Field(default_factory=list, description="발견된 자동 형식 검사 경고 목록")
    feedback: str = Field(..., description="자동 형식 검사 요약 및 원문 미평가 안내")
    schema_valid: bool = Field(..., description="문항 수/보기 형식/스키마 통과 여부")
    answer_distribution_ok: bool = Field(..., description="정답 번호 분포 균형 통과 여부")
    citation_tag_ok: bool = Field(..., description="출처 태그([파일명, p.XX]) 표기 통과 여부")
    explanation_has_distractor_analysis: bool = Field(
        ..., description="해설 내 오답 선지 배제 근거 포함 여부"
    )
    citation_coverage_ratio: float = Field(default=1.0, ge=0.0, le=1.0)


class StepLogEntry(BaseModel):
    """단계별 실행 관측 로그 엔트리."""

    timestamp: str
    run_id: str
    step_name: str
    round_num: int = 0
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    status: str = "ok"
    passed: bool | None = None
    stop_reason: str = ""
    detail: str = ""
