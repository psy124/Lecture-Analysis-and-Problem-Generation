"""Google Gemini API(google-genai SDK) Structured Output 클라이언트, Exponential Backoff Retry 및 Mock 테스트 엔진."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from src.config import THINKING_LEVEL_TO_BUDGET, ThinkingLevel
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

# 일시적 오류(재시도 대상) 판별 키워드 및 상태 코드
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_KEYWORDS = (
    "429",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "timed out",
    "timeout",
    "rate limit",
    "temporarily unavailable",
)
# 즉시 중단해야 하는 비재시도 오류 키워드
_NON_RETRYABLE_KEYWORDS = (
    "400",
    "401",
    "403",
    "404",
    "not_found",
    "invalid_argument",
    "permission_denied",
    "unauthenticated",
    "api_key_invalid",
    "api key not valid",
)


@dataclass
class LLMCallResult:
    """구조화 LLM 호출 결과 및 토큰 메타데이터."""

    parsed: BaseModel
    model: str
    input_tokens: int
    output_tokens: int
    latency_sec: float


def is_transient_error(exc: Exception) -> bool:
    """429, 503, timeout 등 일시적 오류만 True를 반환하고 입력/권한 오류는 즉시 False를 반환한다."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, (ValueError, PermissionError, KeyError, TypeError)):
        return False

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        if 400 <= status_code < 500:
            return False

    msg = str(exc).lower()
    if any(kw in msg for kw in _NON_RETRYABLE_KEYWORDS):
        return False
    return any(kw in msg for kw in _RETRYABLE_KEYWORDS)


def _build_thinking_config(types_module: Any, model: str, thinking_level: ThinkingLevel):
    """Gemini 모델 계열에 맞춰 ThinkingConfig를 안전하게 구성한다."""
    thinking_cls = getattr(types_module, "ThinkingConfig", None)
    if thinking_cls is None:
        return None

    lowered = model.lower()
    # 레거시 Gemini 2.5 계열만 thinking_budget 사용, Gemini 3+/4+/latest 계열은 thinking_level 사용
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


def fetch_available_gemini_models(api_key: str) -> list[str]:
    """사용자 API 키로 실제 generateContent 호출이 가능한 Gemini 모델 목록을 조회한다."""
    clean_key = (api_key or "").strip()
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
        if any(skip in short_name for skip in ("embedding", "imagen", "veo", "tts", "audio", "live", "robotics", "computer-use")):
            continue
        supported = getattr(item, "supported_actions", None) or getattr(
            item, "supported_generation_methods", None
        )
        if supported and not any("generateContent" in str(m) for m in supported):
            continue
        models.append(short_name)
    return sorted(dict.fromkeys(models), reverse=True)


class GeminiStructuredClient:
    """google-genai 공식 SDK 기반 Structured Output 클라이언트 (Mock 모드 완벽 지원)."""

    def __init__(self, api_key: str | None = None, mock_mode: bool = False) -> None:
        self.mock_mode = mock_mode
        # API 키는 인스턴스 메모리에만 유지하며 절대 로그/파일로 내보내지 않는다.
        self._api_key = (api_key or "").strip()
        self._client = None

        if not self.mock_mode:
            if not self._api_key:
                raise PermissionError(
                    "실제 Gemini API 모드를 사용하려면 GEMINI_API_KEY(.env 또는 사이드바 입력)가 필요합니다."
                )
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            # SDK 내부의 과도한 기본 재시도(attempts=5, max_delay=60s)와 무한 대기를 방지하고
            # 본 클라이언트의 제어된 Timeout(60초) + Exponential Backoff(1s->2s->4s)만 적용한다.
            http_opts = types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=self._api_key, http_options=http_opts)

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
        """동기 구조화 출력 호출 (일시적 오류 시 1s -> 2s -> 4s Exponential Backoff)."""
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

        from google.genai import types  # type: ignore

        thinking_cfg = _build_thinking_config(types, model, thinking_level)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        gen_config = types.GenerateContentConfig(**config_kwargs)

        backoff_delays = [1, 2, 4]
        last_exc: Exception | None = None
        thinking_stripped = False
        timeout_retries = 0

        for attempt in range(len(backoff_delays) + 1):
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=gen_config,
                )
                parsed = self._parse_response(response, response_schema)
                usage = getattr(response, "usage_metadata", None)
                in_tok = int(
                    getattr(usage, "prompt_token_count", 0)
                    or estimate_tokens(system_instruction + user_prompt)
                )
                out_tok = int(
                    getattr(usage, "candidates_token_count", 0)
                    or estimate_tokens(parsed.model_dump_json())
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
                err_lower = str(exc).lower()
                # 일부 프리뷰/경량 모델이 특정 thinking_level을 지원하지 않을 경우 thinking_config 제외 후 1회 재시도
                if (
                    not thinking_stripped
                    and "thinking_config" in config_kwargs
                    and "thinking" in err_lower
                ):
                    thinking_stripped = True
                    config_kwargs.pop("thinking_config", None)
                    gen_config = types.GenerateContentConfig(**config_kwargs)
                    continue
                is_timeout = isinstance(exc, TimeoutError) or "timed out" in err_lower or "timeout" in err_lower
                if is_timeout:
                    if timeout_retries < 1:
                        timeout_retries += 1
                        time.sleep(backoff_delays[0])
                        continue
                    raise TimeoutError(
                        f"모델 '{model}' 응답이 60초를 초과했습니다. "
                        f"사이드바에서 'gemini-3.5-flash-lite' 모델을 선택하거나 Thinking Level을 낮춰 다시 시도해 주세요."
                    ) from exc
                if attempt < len(backoff_delays) and is_transient_error(exc):
                    time.sleep(backoff_delays[attempt])
                    continue
                raise

        raise RuntimeError(f"Gemini API 호출 실패: {last_exc}")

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
    def _parse_response(response: Any, response_schema: type[T]) -> T:
        """SDK 응답에서 Pydantic 모델을 추출·검증한다."""
        parsed_attr = getattr(response, "parsed", None)
        if isinstance(parsed_attr, response_schema):
            return parsed_attr
        if isinstance(parsed_attr, dict):
            return response_schema.model_validate(parsed_attr)

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Gemini API로부터 빈 JSON 응답을 수신했습니다.")
        # 코드 펜스가 섞여 있을 경우 방어적으로 제거
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL)
        return response_schema.model_validate_json(raw_text)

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
        time.sleep(0.05)  # UI 진행 표시를 자연스럽게 관찰할 수 있는 최소 지연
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

        # 단원별 요약 구성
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

        # 객관식 문항 풀 생성 (실제 페이지 문장과 용어에 근거)
        difficulties: list[str] = ["하", "중", "상"]
        mcqs: list[MCQItem] = []

        # 라운드 0(초안)에서는 Mock 모드 Evaluator-Optimizer 루프 시연을 위해 의도적으로
        # 마지막 문항 정답 편향을 약간 만들고, 라운드 1(개선)에서 균형 분포 및 해설을 완벽 보강한다.
        for q_idx in range(num_questions):
            sec = section_summaries[q_idx % len(section_summaries)]
            term_item = glossary[q_idx % len(glossary)]
            other_terms = [
                g.term for g in glossary if g.term != term_item.term
            ] or ["보조 개념 A", "비교 개념 B", "예외 개념 C", "대조 개념 D"]
            cit = term_item.citation
            bullet = sec.bullet_points[q_idx % len(sec.bullet_points)]
            # 출처 태그를 제거한 순수 근거 문장
            clean_fact = re.sub(r"\[[^\]]+,\s*p\.\d+\]", "", bullet).strip().rstrip(".")

            if round_num == 0 and num_questions >= 4:
                # 1라운드 초안: 의도적 편향(1번 과다)으로 Verifier가 잡아내도록 구성
                target_ans = 1 if q_idx < max(3, int(num_questions * 0.7)) else ((q_idx % num_choices) + 1)
            else:
                # 개선 라운드: 1~num_choices 균등 분포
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
            f"'{lecture_title}' 강의 자료는 총 {len(section_summaries)}개 핵심 단원으로 구성되어 있으며, "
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
