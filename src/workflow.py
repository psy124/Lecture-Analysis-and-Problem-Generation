"""LangGraph StateGraph 기반 결정론적 워크플로우 오케스트레이션 (Sectioning 병렬 + Bounded Evaluator-Optimizer + Resume)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import PipelineConfig
from src.exporter import render_study_guide_txt, save_study_guide_txt
from src.harness import (
    BudgetTracker,
    CheckpointManager,
    RunObservabilityLogger,
    resolve_input_path,
    utc_now_iso,
)
from src.llm_client import GeminiStructuredClient, is_loopback_base_url
from src.preprocess import load_and_preprocess_files
from src.prompts import (
    build_draft_prompt,
    build_extract_concepts_prompt,
    build_improve_prompt,
    build_verify_prompt,
)
from src.retriever import (
    decide_context_strategy,
    format_pages_as_context,
    select_section_evidence_with_hybrid_rag,
)
from src.schemas import (
    Citation,
    DocumentPage,
    EvaluationReport,
    GlossaryItem,
    MCQItem,
    MisconceptionItem,
    ProgrammaticEvaluationReport,
    RubricScores,
    SectionConceptResult,
    SectionSummary,
    StepLogEntry,
    StudyGuideDraft,
    UnverifiedRubricScores,
)

ProgressCallback = Callable[[dict[str, Any]], None]

_CITATION_TAG_RE = re.compile(r"\[[^\]]+,\s*p\.\s*\d+(?:\s*[-~]\s*(?:p\.\s*)?\d+)?\]")

NODE_LABELS: dict[str, str] = {
    "ingest_and_preprocess": "1단계: 문서 전처리 및 컨텍스트 전략 분기",
    "extract_key_concepts": "2단계: 단원별 핵심 개념 병렬 추출 (Sectioning)",
    "draft_summary_and_mcqs": "3단계: 요점정리 통합 및 100% 객관식 초안 생성",
    "evaluate_quality": "4단계: 독립 Verifier 루브릭 검증",
    "improve_draft": "4-1단계: Verifier 피드백 기반 초안 개선",
    "export_txt": "5단계: UTF-8 TXT 생성 및 저장",
}


class WorkflowState(TypedDict, total=False):
    """LangGraph StateGraph 공유 상태 스키마."""

    run_id: str
    lecture_title: str
    input_files: list[str]
    source_names: list[str]

    pages: list[dict[str, Any]]
    preprocess_warnings: list[str]
    chunks: list[dict[str, Any]]
    section_evidence: dict[str, list[dict[str, Any]]]
    context_strategy: str
    total_input_tokens: int
    context_text: str

    section_concepts: list[dict[str, Any]]
    draft: dict[str, Any]
    best_draft: dict[str, Any]
    best_score: float | None
    best_rank: list[Any]

    evaluation: dict[str, Any]
    evaluation_history: list[dict[str, Any]]
    round_num: int

    steps: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    step_logs: list[dict[str, Any]]

    output_txt: str
    output_path: str
    log_path: str
    checkpoint_path: str

    last_completed_node: str
    budget_interrupted_node: str
    resume_draft: dict[str, Any]
    stop_reason: str
    error_message: str


def _compact_context_for_local(
    pages: list[DocumentPage],
    context_text: str,
    max_chars: int,
) -> str:
    """로컬 16K 컨텍스트 모델에서 프롬프트 잘림이 발생하지 않도록 전 구간을 균등 압축한다."""
    if max_chars <= 0 or len(context_text) <= max_chars:
        return context_text

    if pages:
        header_overhead = 60
        per_page_budget = max(120, (max_chars // max(1, len(pages))) - header_overhead)
        blocks: list[str] = []
        used = 0
        for pg in pages:
            header = f"### [{pg.source}, p.{pg.page}] 단원: {pg.section}\n"
            body = pg.clean_text.strip()
            if len(body) > per_page_budget:
                body = body[: per_page_budget].rstrip() + "..."
            block = header + body
            if used + len(block) + 2 > max_chars and blocks:
                break
            blocks.append(block)
            used += len(block) + 2
        if blocks:
            return "\n\n".join(blocks)

    return context_text[:max_chars].rstrip() + "\n...(로컬 컨텍스트 한도에 맞춰 요약 생략)"


def _run_coroutine_safely(coro):
    """이미 실행 중인 이벤트 루프(Streamlit 등) 유무와 무관하게 코루틴을 안전하게 실행한다."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _coerce_rank_score(score: Any) -> float:
    """순위 비교용 점수 정규화: 미평가(None) 또는 비정상 값은 -1.0으로 변환한다."""
    if score is None or isinstance(score, bool):
        return -1.0
    try:
        return float(score)
    except (TypeError, ValueError):
        return -1.0


def _compute_draft_rank(
    *,
    passed: bool | None,
    schema_valid: bool,
    answer_distribution_ok: bool,
    overall_score: float | None,
) -> tuple[int, int, int, float]:
    """초안 비교용 결정론적 우선순위 튜플 (통과 > 스키마 유효 > 정답 분포 균형 > 종합 점수)."""
    return (
        int(bool(passed)),
        int(bool(schema_valid)),
        int(bool(answer_distribution_ok)),
        _coerce_rank_score(overall_score),
    )


def _extract_prev_best_rank(state: WorkflowState) -> tuple[int, int, int, float]:
    """상태(또는 이전 체크포인트)에서 기존 최고 초안 순위 튜플을 복원한다."""
    raw_rank = state.get("best_rank")
    if isinstance(raw_rank, (list, tuple)) and len(raw_rank) == 4:
        return (
            int(raw_rank[0]),
            int(raw_rank[1]),
            int(raw_rank[2]),
            _coerce_rank_score(raw_rank[3]),
        )
    history = state.get("evaluation_history") or []
    if history:
        return max(
            _compute_draft_rank(
                passed=ev.get("passed"),
                schema_valid=bool(ev.get("schema_valid", False)),
                answer_distribution_ok=bool(ev.get("answer_distribution_ok", False)),
                overall_score=ev.get("overall_score"),
            )
            for ev in history
        )
    return (-1, -1, -1, -1.0)


def run_programmatic_draft_checks(
    draft_dict: dict[str, Any],
    *,
    expected_num_questions: int,
    expected_num_choices: int,
) -> dict[str, Any]:
    """Verifier LLM 호출 전 코드 수준에서 스키마·문항수·ID유일성·보기수·정답분포·출처 태그를 결정론적으로 검사한다."""
    issues: list[str] = []
    schema_valid = True
    try:
        draft = StudyGuideDraft.model_validate(draft_dict)
    except Exception as exc:
        return {
            "programmatic_passed": False,
            "schema_valid": False,
            "answer_distribution_ok": False,
            "citation_tag_ok": False,
            "citation_coverage_ratio": 0.0,
            "explanation_has_distractor_analysis": False,
            "answer_counts": {},
            "issues": [f"Pydantic 스키마 검증 실패: {exc}"],
        }

    if len(draft.mcqs) != expected_num_questions:
        schema_valid = False
        issues.append(
            f"문항 수 불일치: 요구={expected_num_questions}문항, 실제={len(draft.mcqs)}문항"
        )

    seen_ids: set[int] = set()
    duplicate_ids: set[int] = set()
    for mcq in draft.mcqs:
        if mcq.id in seen_ids:
            duplicate_ids.add(mcq.id)
        seen_ids.add(mcq.id)
        if len(mcq.choices) != expected_num_choices:
            schema_valid = False
            issues.append(
                f"문항 #{mcq.id} 보기 수 불일치: 요구={expected_num_choices}, 실제={len(mcq.choices)}"
            )
        if not (1 <= mcq.answer_index <= len(mcq.choices)):
            schema_valid = False
            issues.append(f"문항 #{mcq.id} 정답 번호({mcq.answer_index})가 보기 범위를 초과함")
        normalized_choices = [c.strip() for c in mcq.choices]
        if any(not c for c in normalized_choices):
            schema_valid = False
            issues.append(f"문항 #{mcq.id}에 빈 보기가 포함되어 있음")
        if len(set(normalized_choices)) != len(normalized_choices):
            schema_valid = False
            issues.append(f"문항 #{mcq.id}에 중복된 보기가 포함되어 있음")

    if duplicate_ids:
        schema_valid = False
        issues.append(f"중복된 문항 ID 감지: {sorted(duplicate_ids)}")
    expected_ids = list(range(1, len(draft.mcqs) + 1))
    actual_ids = [mcq.id for mcq in draft.mcqs]
    if actual_ids != expected_ids:
        schema_valid = False
        issues.append(
            f"문항 ID가 1..{len(draft.mcqs)} 연속 번호가 아님: {actual_ids}"
        )

    # 정답 번호 편향 검사
    answer_counts = Counter(mcq.answer_index for mcq in draft.mcqs)
    answer_distribution_ok = bool(draft.mcqs)
    if len(draft.mcqs) >= 4:
        max_share = max(answer_counts.values()) / len(draft.mcqs)
        if max_share > 0.50 or len(answer_counts) < min(3, expected_num_choices):
            answer_distribution_ok = False
            issues.append(
                f"정답 번호 분포 편향 감지(최대 비중 {max_share:.0%}, 분포={dict(answer_counts)})"
            )

    # 출처([파일명, p.XX]) 태그 표기 유무 검사 (원문 페이지 내용과의 실제 일치 여부는 원문 대조 필요)
    total_cit_targets = 0
    matched_cit_targets = 0
    for sec in draft.section_summaries:
        valid_sec_citations = any(bool(c.source.strip()) for c in sec.citations)
        sec_missing = False
        if sec.bullet_points:
            for bp in sec.bullet_points:
                total_cit_targets += 1
                if _CITATION_TAG_RE.search(bp) or valid_sec_citations:
                    matched_cit_targets += 1
                else:
                    sec_missing = True
        else:
            total_cit_targets += 1
            if _CITATION_TAG_RE.search(sec.summary_paragraph) or valid_sec_citations:
                matched_cit_targets += 1
            else:
                sec_missing = True
        if sec_missing:
            issues.append(
                f"단원 '{sec.section_title}' 요약에 출처 태그([파일명, p.XX])가 누락됨"
            )

    for mcq in draft.mcqs:
        total_cit_targets += 1
        if _CITATION_TAG_RE.search(mcq.explanation) and mcq.citation.source.strip():
            matched_cit_targets += 1
        else:
            issues.append(f"문항 #{mcq.id} 해설에 출처 태그([파일명, p.XX])가 누락됨")

    citation_tag_ok = (total_cit_targets > 0) and (
        matched_cit_targets == total_cit_targets
    )
    citation_ratio = (
        round(matched_cit_targets / total_cit_targets, 3) if total_cit_targets else 0.0
    )

    # 오답 선지 해설 포함 여부 휴리스틱 검사
    distractor_markers = ("오답", "틀린", "반면", "혼동", "오개념", "아니다", "잘못")
    with_distractor = sum(
        1 for mcq in draft.mcqs if any(m in mcq.explanation for m in distractor_markers)
    )
    explanation_has_distractor = (
        (with_distractor / len(draft.mcqs)) >= 0.8 if draft.mcqs else False
    )
    if not explanation_has_distractor:
        issues.append("일부 객관식 해설에 오답 선지 배제 근거(왜 틀렸는지)가 부족함")

    programmatic_passed = bool(
        schema_valid
        and answer_distribution_ok
        and citation_tag_ok
        and explanation_has_distractor
        and not issues
    )
    return {
        "programmatic_passed": programmatic_passed,
        "schema_valid": schema_valid,
        "answer_distribution_ok": answer_distribution_ok,
        "citation_tag_ok": citation_tag_ok,
        "citation_coverage_ratio": citation_ratio,
        "explanation_has_distractor_analysis": explanation_has_distractor,
        "answer_counts": dict(answer_counts),
        "issues": issues,
    }


def _build_fallback_draft(state: WorkflowState, config: PipelineConfig) -> dict[str, Any]:
    """예산 조기 초과 등으로 초안이 없을 때 안전하게 반환할 최소 유효 StudyGuideDraft를 생성한다."""
    lecture_title = state.get("lecture_title", "전공 강의")
    pages = state.get("pages", [])
    source = pages[0]["source"] if pages else "lecture.txt"
    page_no = int(pages[0]["page"]) if pages else 1
    cit = Citation(source=source, page=page_no)

    sec_summaries: list[SectionSummary] = []
    for sec in state.get("section_concepts", []):
        sec_summaries.append(
            SectionSummary(
                section_title=sec.get("section_title", lecture_title),
                bullet_points=sec.get("summary_points")
                or [f"{lecture_title} 핵심 요약 {cit.format_tag()}"],
                citations=[Citation(**c) for c in sec.get("citations", [])] or [cit],
            )
        )
    if not sec_summaries:
        sec_summaries = [
            SectionSummary(
                section_title=lecture_title,
                bullet_points=[
                    f"예산 가드레일 도달로 인해 전처리된 강의 자료 기반 요약만 생성되었습니다 {cit.format_tag()}."
                ],
                citations=[cit],
            )
        ]

    mcqs: list[MCQItem] = []
    for idx in range(1, config.num_questions + 1):
        ans = ((idx - 1) % config.num_choices) + 1
        choices = [f"보기 {c} (예산 한도 도달로 생성된 기본 선택지)" for c in range(1, config.num_choices + 1)]
        choices[ans - 1] = f"{lecture_title} 강의 자료의 핵심 개념에 부합하는 설명 {cit.format_tag()}"
        mcqs.append(
            MCQItem(
                id=idx,
                topic=sec_summaries[0].section_title,
                difficulty="중",
                question=f"[{lecture_title}] 예산 한도 도달 전 확보된 핵심 내용 확인 문항 {idx}",
                choices=choices,
                answer_index=ans,
                explanation=f"정답은 {ans}번입니다 {cit.format_tag()}. 예산 가드레일 도달로 안전 종료되었습니다.",
                citation=cit,
            )
        )

    fallback = StudyGuideDraft(
        overview=f"'{lecture_title}' 실행 중 예산 한도에 도달하여 확보된 최선의 결과를 안전하게 반환했습니다.",
        section_summaries=sec_summaries,
        glossary=[
            GlossaryItem(
                term=lecture_title,
                definition="강의 자료 기반 핵심 학습 주제",
                citation=cit,
            )
        ],
        misconceptions=[
            MisconceptionItem(
                misconception="예산 한도로 인해 상세 오개념 분석이 중단되었습니다.",
                correction=f"예산 한도를 늘려 체크포인트에서 재개할 수 있습니다 {cit.format_tag()}.",
                citation=cit,
            )
        ],
        mcqs=mcqs,
    )
    return fallback.model_dump()


class StudyGuideWorkflowRunner:
    """LangGraph StateGraph를 캡슐화한 실행기 (체크포인트·재개·관측성·진행 콜백 통합)."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        api_key: str | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.client = GeminiStructuredClient(
            api_key=api_key,
            mock_mode=config.mock_mode,
            provider=config.provider,
            base_url=config.base_url,
        )
        self.checkpoints = checkpoint_manager or CheckpointManager()
        self.progress_callback = progress_callback

    def _emit_progress(
        self,
        *,
        node: str,
        phase: str,
        state: WorkflowState,
        detail: str = "",
    ) -> None:
        if self.progress_callback is None:
            return
        label = (
            "4단계: 코드 자동 형식 검사 (원문 대조 생략)"
            if node == "evaluate_quality"
            and self.config.fast_local_mode
            and self.config.max_rounds == 0
            else NODE_LABELS.get(node, node)
        )
        self.progress_callback(
            {
                "node": node,
                "label": label,
                "phase": phase,
                "context_strategy": state.get("context_strategy", ""),
                "round_num": state.get("round_num", 0),
                "max_rounds": self.config.max_rounds,
                "steps": state.get("steps", 0),
                "total_tokens": state.get("input_tokens", 0) + state.get("output_tokens", 0),
                "estimated_cost_usd": state.get("estimated_cost_usd", 0.0),
                "stop_reason": state.get("stop_reason", ""),
                "preprocess_warnings": state.get("preprocess_warnings", []),
                "detail": detail,
            }
        )

    def _build_graph(self, obs_logger: RunObservabilityLogger):
        """LangGraph StateGraph 노드 및 조건부 엣지를 구성한다."""
        config = self.config
        client = self.client
        checkpoints = self.checkpoints
        is_local_endpoint = (
            (not config.mock_mode)
            and config.provider == "openai_compatible"
            and is_loopback_base_url(config.base_url)
        )

        def _budget_from_state(state: WorkflowState) -> BudgetTracker:
            return BudgetTracker(
                config=config,
                steps=int(state.get("steps", 0)),
                input_tokens=int(state.get("input_tokens", 0)),
                output_tokens=int(state.get("output_tokens", 0)),
                estimated_cost_usd=float(state.get("estimated_cost_usd", 0.0)),
            )

        def _record_and_checkpoint(
            state: WorkflowState,
            *,
            node_name: str,
            latency_sec: float,
            model: str = "",
            in_tok: int = 0,
            out_tok: int = 0,
            delta_cost: float = 0.0,
            passed: bool | None = None,
            detail: str = "",
            status: str = "in_progress",
            update_last_completed: bool = True,
        ) -> dict[str, Any]:
            entry = StepLogEntry(
                timestamp=utc_now_iso(),
                run_id=state["run_id"],
                step_name=node_name,
                round_num=int(state.get("round_num", 0)),
                latency_sec=round(latency_sec, 4),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=round(delta_cost, 6),
                model=model,
                status="ok",
                passed=passed,
                stop_reason=state.get("stop_reason", ""),
                detail=detail,
            )
            obs_logger.log_step(entry)
            logs = list(state.get("step_logs", []))
            logs.append(entry.model_dump())

            merged = dict(state)
            merged["step_logs"] = logs
            if update_last_completed:
                merged["last_completed_node"] = node_name
            merged["log_path"] = str(obs_logger.log_path)
            cp_path = checkpoints.save(state["run_id"], merged, status=status)
            merged["checkpoint_path"] = str(cp_path)
            return merged

        # --------------------------------------------------------------
        # Node 1: ingest_and_preprocess
        # --------------------------------------------------------------
        def ingest_and_preprocess(state: WorkflowState) -> WorkflowState:
            self._emit_progress(node="ingest_and_preprocess", phase="start", state=state)
            t0 = time.perf_counter()

            # 최소 권한 원칙: workspace/inputs 화이트리스트 검증
            verified_paths = [resolve_input_path(p) for p in state["input_files"]]
            preprocess_warnings: list[str] = []
            pages: list[DocumentPage] = load_and_preprocess_files(
                verified_paths, warnings_out=preprocess_warnings
            )
            strategy, total_tokens = decide_context_strategy(pages, config)

            chunks_dump: list[dict[str, Any]] = []
            sec_ev_dump: dict[str, list[dict[str, Any]]] = {}

            if strategy == "long_context":
                context_text = format_pages_as_context(pages)
            else:
                chunks, sec_evidence, context_text = select_section_evidence_with_hybrid_rag(
                    pages, config
                )
                chunks_dump = [c.model_dump() for c in chunks]
                sec_ev_dump = {
                    sec: [c.model_dump() for c in ch_list]
                    for sec, ch_list in sec_evidence.items()
                }

            if is_local_endpoint:
                context_text = _compact_context_for_local(
                    pages, context_text, config.local_context_char_budget
                )

            tracker = _budget_from_state(state)
            tracker.record_usage(model="mock-gemini", input_tokens=0, output_tokens=0, step_increment=1)

            updated: WorkflowState = {
                **state,
                "source_names": [p.name for p in verified_paths],
                "pages": [p.model_dump() for p in pages],
                "preprocess_warnings": preprocess_warnings,
                "chunks": chunks_dump,
                "section_evidence": sec_ev_dump,
                "context_strategy": strategy,
                "total_input_tokens": total_tokens,
                "context_text": context_text,
                "steps": tracker.steps,
                "input_tokens": tracker.input_tokens,
                "output_tokens": tracker.output_tokens,
                "estimated_cost_usd": tracker.estimated_cost_usd,
            }
            warn_note = (
                f", 경고 {len(preprocess_warnings)}건" if preprocess_warnings else ""
            )
            detail = (
                f"페이지 {len(pages)}개, 추정 입력 토큰 {total_tokens:,}, "
                f"전략={strategy}{warn_note}"
            )
            updated = _record_and_checkpoint(
                updated,
                node_name="ingest_and_preprocess",
                latency_sec=time.perf_counter() - t0,
                detail=detail,
            )
            self._emit_progress(
                node="ingest_and_preprocess", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # Node 2: extract_key_concepts (asyncio.gather Sectioning 병렬 처리)
        # --------------------------------------------------------------
        def extract_key_concepts(state: WorkflowState) -> WorkflowState:
            route = config.get_route("extract")
            self._emit_progress(
                node="extract_key_concepts",
                phase="start",
                state=state,
                detail=f"(model={route.model_name}, thinking={route.thinking_level})",
            )
            t0 = time.perf_counter()
            tracker = _budget_from_state(state)
            exceeded, reason = tracker.check_exceeded()
            if exceeded:
                detail = f"예산 초과로 스킵({reason})"
                updated = {
                    **state,
                    "draft": dict(state.get("resume_draft") or {}),
                    "stop_reason": reason,
                    "budget_interrupted_node": state.get("budget_interrupted_node")
                    or "extract_key_concepts",
                }
                updated = _record_and_checkpoint(
                    updated,
                    node_name="extract_key_concepts",
                    latency_sec=time.perf_counter() - t0,
                    detail=detail,
                    update_last_completed=False,
                )
                self._emit_progress(
                    node="extract_key_concepts", phase="done", state=updated, detail=detail
                )
                return updated

            if config.fast_local_mode:
                updated: WorkflowState = {
                    **state,
                    "section_concepts": [],
                    "draft": (
                        dict(state.get("resume_draft") or {})
                        if state.get("budget_interrupted_node")
                        else state.get("draft", {})
                    ),
                    "resume_draft": {},
                    "stop_reason": "",
                    "budget_interrupted_node": "",
                }
                detail = "빠른 로컬 모드: 단원 개별 추출 생략 (통합 초안 생성으로 바로 진행)"
                updated = _record_and_checkpoint(
                    updated,
                    node_name="extract_key_concepts",
                    latency_sec=time.perf_counter() - t0,
                    detail=detail,
                )
                self._emit_progress(
                    node="extract_key_concepts", phase="done", state=updated, detail=detail
                )
                return updated

            pages = state.get("pages", [])
            grouped_pages: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for pg in pages:
                grouped_pages[pg.get("section", "본문")].append(pg)

            section_evidence = state.get("section_evidence", {})
            effective_concurrency = 1 if is_local_endpoint else config.max_concurrent_sections

            async def _extract_all_sections() -> list[tuple[str, Any]]:
                sem = asyncio.Semaphore(effective_concurrency)

                async def _run_one(sec_title: str, sec_pages: list[dict[str, Any]]):
                    async with sem:
                        if state.get("context_strategy") == "hybrid_rag" and sec_title in section_evidence:
                            sec_ctx = "\n\n".join(
                                f"### [{ch['source']}, p.{ch['page']}] 단원: {ch['section']}\n{ch['text']}"
                                for ch in section_evidence[sec_title]
                            )
                        else:
                            sec_ctx = "\n\n".join(
                                f"### [{pg['source']}, p.{pg['page']}] 단원: {pg['section']}\n{pg['clean_text']}"
                                for pg in sec_pages
                            )

                        sys_inst, usr_prompt = build_extract_concepts_prompt(
                            lecture_title=state["lecture_title"],
                            section_title=sec_title,
                            section_context=sec_ctx,
                        )
                        res = await client.generate_structured_async(
                            model=route.model_name,
                            thinking_level=route.thinking_level,
                            system_instruction=sys_inst,
                            user_prompt=usr_prompt,
                            response_schema=SectionConceptResult,
                            temperature=0.15,
                            mock_context={
                                "section_title": sec_title,
                                "section_pages": sec_pages,
                            },
                        )
                        return sec_title, res

                tasks = [
                    _run_one(sec_title, sec_pages)
                    for sec_title, sec_pages in grouped_pages.items()
                ]
                return await asyncio.gather(*tasks)

            section_results = _run_coroutine_safely(_extract_all_sections())

            concepts_dump: list[dict[str, Any]] = []
            step_in_tok = 0
            step_out_tok = 0
            used_model = route.model_name
            for _, llm_res in section_results:
                concepts_dump.append(llm_res.parsed.model_dump())
                step_in_tok += llm_res.input_tokens
                step_out_tok += llm_res.output_tokens
                used_model = llm_res.model

            delta_cost = tracker.record_usage(
                model=used_model,
                input_tokens=step_in_tok,
                output_tokens=step_out_tok,
                step_increment=1,
            )

            updated: WorkflowState = {
                **state,
                "section_concepts": concepts_dump,
                "draft": (
                    dict(state.get("resume_draft") or {})
                    if state.get("budget_interrupted_node")
                    else state.get("draft", {})
                ),
                "resume_draft": {},
                "steps": tracker.steps,
                "input_tokens": tracker.input_tokens,
                "output_tokens": tracker.output_tokens,
                "estimated_cost_usd": tracker.estimated_cost_usd,
                "stop_reason": "",
                "budget_interrupted_node": "",
            }
            mode_label = "순차" if is_local_endpoint else "병렬"
            detail = f"총 {len(concepts_dump)}개 단원 {mode_label} 추출 완료 (model={used_model})"
            updated = _record_and_checkpoint(
                updated,
                node_name="extract_key_concepts",
                latency_sec=time.perf_counter() - t0,
                model=used_model,
                in_tok=step_in_tok,
                out_tok=step_out_tok,
                delta_cost=delta_cost,
                detail=detail,
            )
            self._emit_progress(
                node="extract_key_concepts", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # Node 3: draft_summary_and_mcqs
        # --------------------------------------------------------------
        def draft_summary_and_mcqs(state: WorkflowState) -> WorkflowState:
            route = config.get_route("draft")
            self._emit_progress(
                node="draft_summary_and_mcqs",
                phase="start",
                state=state,
                detail=f"(model={route.model_name}, thinking={route.thinking_level})",
            )
            t0 = time.perf_counter()
            tracker = _budget_from_state(state)
            exceeded, reason = tracker.check_exceeded()
            if exceeded:
                detail = f"예산 초과로 폴백 초안 반환({reason})"
                updated = {
                    **state,
                    "draft": dict(state.get("resume_draft") or {}),
                    "stop_reason": reason,
                    "budget_interrupted_node": state.get("budget_interrupted_node")
                    or "draft_summary_and_mcqs",
                }
                updated = _record_and_checkpoint(
                    updated,
                    node_name="draft_summary_and_mcqs",
                    latency_sec=time.perf_counter() - t0,
                    detail=detail,
                    update_last_completed=False,
                )
                self._emit_progress(
                    node="draft_summary_and_mcqs", phase="done", state=updated, detail=detail
                )
                return updated

            section_concepts = state.get("section_concepts", [])
            if section_concepts:
                concepts_json = json.dumps(
                    section_concepts, ensure_ascii=False, separators=(",", ":")
                )
            else:
                concepts_json = (
                    "(빠른 생성 모드: 위 원본 강의 자료 전체를 직접 분석해 단원별 핵심 요약과 객관식 예상문제를 작성하라.)"
                )
            draft_context = state.get("context_text", "")
            if is_local_endpoint and section_concepts:
                remaining_budget = max(
                    2_000, config.local_context_char_budget - len(concepts_json)
                )
                if len(draft_context) > remaining_budget:
                    draft_context = (
                        draft_context[:remaining_budget].rstrip()
                        + "\n...(로컬 컨텍스트 한도에 맞춰 원문 일부 생략, 하단 단원별 추출 요약 참고)"
                    )
            sys_inst, usr_prompt = build_draft_prompt(
                lecture_title=state["lecture_title"],
                full_context=draft_context,
                extracted_concepts_json=concepts_json,
                num_questions=config.num_questions,
                num_choices=config.num_choices,
            )
            res = client.generate_structured(
                model=route.model_name,
                thinking_level=route.thinking_level,
                system_instruction=sys_inst,
                user_prompt=usr_prompt,
                response_schema=StudyGuideDraft,
                temperature=0.25,
                mock_context={
                    "lecture_title": state["lecture_title"],
                    "num_questions": config.num_questions,
                    "num_choices": config.num_choices,
                    "round_num": int(state.get("round_num", 0)),
                    "section_concepts": state.get("section_concepts", []),
                    "pages": state.get("pages", []),
                },
            )
            delta_cost = tracker.record_usage(
                model=res.model,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                step_increment=1,
            )
            draft_dict = res.parsed.model_dump()

            prev_best_raw = state.get("best_score", -1.0)
            updated: WorkflowState = {
                **state,
                "draft": draft_dict,
                "resume_draft": {},
                "best_draft": state.get("best_draft") or draft_dict,
                "best_score": (
                    None
                    if prev_best_raw is None
                    else float(prev_best_raw)
                ),
                "steps": tracker.steps,
                "input_tokens": tracker.input_tokens,
                "output_tokens": tracker.output_tokens,
                "estimated_cost_usd": tracker.estimated_cost_usd,
                "stop_reason": "",
                "budget_interrupted_node": "",
            }
            detail = f"객관식 {len(draft_dict.get('mcqs', []))}문항({config.num_choices}지선다) 초안 생성"
            updated = _record_and_checkpoint(
                updated,
                node_name="draft_summary_and_mcqs",
                latency_sec=time.perf_counter() - t0,
                model=res.model,
                in_tok=res.input_tokens,
                out_tok=res.output_tokens,
                delta_cost=delta_cost,
                detail=detail,
            )
            self._emit_progress(
                node="draft_summary_and_mcqs", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # Node 4: evaluate_quality (독립 Verifier 루브릭 검증)
        # --------------------------------------------------------------
        def evaluate_quality(state: WorkflowState) -> WorkflowState:
            route = config.get_route("verify")
            is_programmatic_only = bool(config.fast_local_mode and config.max_rounds == 0)
            start_detail = (
                "(코드 자동 형식 검사 · 원문 대조 생략)"
                if is_programmatic_only
                else f"(model={route.model_name}, thinking={route.thinking_level})"
            )
            self._emit_progress(
                node="evaluate_quality",
                phase="start",
                state=state,
                detail=start_detail,
            )
            t0 = time.perf_counter()
            tracker = _budget_from_state(state)

            active_draft = (
                state.get("resume_draft") or state.get("draft")
                if state.get("budget_interrupted_node")
                else state.get("draft")
            )
            draft_dict = active_draft or state.get("best_draft") or _build_fallback_draft(state, config)

            # 예산 이미 초과 시 즉시 Graceful Degradation
            exceeded, reason = tracker.check_exceeded()
            if exceeded:
                detail = f"예산 초과로 검증 생략 후 안전 종료({reason})"
                updated = {
                    **state,
                    "draft": dict(active_draft or {}),
                    "stop_reason": reason,
                    "budget_interrupted_node": state.get("budget_interrupted_node")
                    or "evaluate_quality",
                }
                updated = _record_and_checkpoint(
                    updated,
                    node_name="evaluate_quality",
                    latency_sec=time.perf_counter() - t0,
                    detail=detail,
                    update_last_completed=False,
                )
                self._emit_progress(
                    node="evaluate_quality", phase="done", state=updated, detail=detail
                )
                return updated

            prog_checks = run_programmatic_draft_checks(
                draft_dict,
                expected_num_questions=config.num_questions,
                expected_num_choices=config.num_choices,
            )

            # 로컬 초고속 모드(max_rounds=0): AI Verifier 원문 대조 없이 코드 자동 확인 항목만 판정하고 원문 대조 항목은 미평가 처리
            if config.fast_local_mode and config.max_rounds == 0:
                prog_ok = bool(prog_checks["programmatic_passed"])
                final_report = ProgrammaticEvaluationReport(
                    passed=None,
                    programmatic_passed=prog_ok,
                    overall_score=None,
                    scores=UnverifiedRubricScores(),
                    issues=list(prog_checks["issues"]),
                    feedback=(
                        "로컬 초고속 모드: 문항 수·보기 형식·정답 분포·출처 태그·오답 해설 등 자동 형식 검사를 통과했습니다. "
                        "원문 충실도와 출처 정확성 등 원문 대조가 필요한 품질 항목은 미평가 상태입니다."
                        if prog_ok
                        else "로컬 초고속 모드: 일부 자동 형식 검사 경고가 감지되었으나 즉시 결과를 반환했습니다. "
                        "원문 충실도와 출처 정확성 등 원문 대조가 필요한 품질 항목은 미평가 상태입니다."
                    ),
                    schema_valid=prog_checks["schema_valid"],
                    answer_distribution_ok=prog_checks["answer_distribution_ok"],
                    citation_tag_ok=prog_checks["citation_tag_ok"],
                    explanation_has_distractor_analysis=prog_checks[
                        "explanation_has_distractor_analysis"
                    ],
                    citation_coverage_ratio=prog_checks["citation_coverage_ratio"],
                )
                eval_dict = final_report.model_dump()
                eval_dict["round_num"] = int(state.get("round_num", 0))

                prev_best_rank = _extract_prev_best_rank(state)
                current_rank = _compute_draft_rank(
                    passed=None,
                    schema_valid=final_report.schema_valid,
                    answer_distribution_ok=final_report.answer_distribution_ok,
                    overall_score=None,
                )
                prev_raw_score = state.get("best_score")
                best_score: float | None = (
                    float(prev_raw_score)
                    if isinstance(prev_raw_score, (int, float))
                    and not isinstance(prev_raw_score, bool)
                    and float(prev_raw_score) >= 0.0
                    else None
                )
                best_draft = state.get("best_draft") or draft_dict
                best_rank = list(prev_best_rank)
                if current_rank >= prev_best_rank:
                    best_rank = list(current_rank)
                    best_draft = draft_dict

                history = list(state.get("evaluation_history", []))
                history.append(eval_dict)
                stop_reason = (
                    "programmatic_check_passed"
                    if prog_ok
                    else "programmatic_check_warning"
                )
                updated = {
                    **state,
                    "draft": draft_dict,
                    "resume_draft": {},
                    "best_draft": best_draft,
                    "best_score": best_score,
                    "best_rank": best_rank,
                    "evaluation": eval_dict,
                    "evaluation_history": history,
                    "stop_reason": stop_reason,
                    "budget_interrupted_node": "",
                }
                detail = (
                    f"로컬 초고속 자동 검사 완료 (자동 검사={'통과' if prog_ok else '경고'}, 원문 대조=미평가)"
                )
                updated = _record_and_checkpoint(
                    updated,
                    node_name="evaluate_quality",
                    latency_sec=time.perf_counter() - t0,
                    model="programmatic-check",
                    passed=None,
                    detail=detail,
                )
                self._emit_progress(
                    node="evaluate_quality", phase="done", state=updated, detail=detail
                )
                return updated

            route = config.get_route("verify")
            sys_inst, usr_prompt = build_verify_prompt(
                lecture_title=state["lecture_title"],
                full_context=state.get("context_text", ""),
                draft_dict=draft_dict,
                num_questions=config.num_questions,
                num_choices=config.num_choices,
                programmatic_checks=prog_checks,
            )
            res = client.generate_structured(
                model=route.model_name,
                thinking_level=route.thinking_level,
                system_instruction=sys_inst,
                user_prompt=usr_prompt,
                response_schema=EvaluationReport,
                temperature=0.0,
                mock_context={
                    "programmatic_checks": prog_checks,
                    "round_num": int(state.get("round_num", 0)),
                },
            )
            delta_cost = tracker.record_usage(
                model=res.model,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                step_increment=1,
            )

            report: EvaluationReport = res.parsed  # type: ignore[assignment]
            # 코드 수준의 결정론적 가드레일 강제 적용
            hard_pass = (
                report.passed
                and prog_checks["schema_valid"]
                and prog_checks["answer_distribution_ok"]
                and prog_checks["citation_tag_ok"]
                and report.overall_score >= config.pass_score_threshold
            )
            merged_issues = list(dict.fromkeys(list(report.issues) + list(prog_checks["issues"])))
            final_report = report.model_copy(
                update={
                    "passed": hard_pass,
                    "issues": merged_issues,
                    "schema_valid": prog_checks["schema_valid"],
                    "answer_distribution_ok": prog_checks["answer_distribution_ok"],
                }
            )
            eval_dict = final_report.model_dump()
            eval_dict["evaluation_mode"] = "llm_verifier"
            eval_dict["programmatic_passed"] = bool(prog_checks["programmatic_passed"])
            eval_dict["citation_tag_ok"] = bool(prog_checks["citation_tag_ok"])
            eval_dict["explanation_has_distractor_analysis"] = bool(
                prog_checks["explanation_has_distractor_analysis"]
            )
            eval_dict["citation_coverage_ratio"] = float(prog_checks["citation_coverage_ratio"])
            eval_dict["round_num"] = int(state.get("round_num", 0))

            # 현재까지의 최선 결과 갱신 (통과 > 스키마 유효 > 정답 분포 > 점수 순위 비교)
            prev_best_rank = _extract_prev_best_rank(state)
            current_rank = _compute_draft_rank(
                passed=final_report.passed,
                schema_valid=final_report.schema_valid,
                answer_distribution_ok=final_report.answer_distribution_ok,
                overall_score=final_report.overall_score,
            )
            best_score = _coerce_rank_score(state.get("best_score"))
            best_draft = state.get("best_draft") or draft_dict
            best_rank = list(prev_best_rank)
            if current_rank >= prev_best_rank:
                best_rank = list(current_rank)
                best_score = final_report.overall_score
                best_draft = draft_dict

            history = list(state.get("evaluation_history", []))
            history.append(eval_dict)

            # 종료 사유 미리 판정
            stop_reason = ""
            budget_interrupted_node = ""
            post_exceeded, post_reason = tracker.check_exceeded()
            if final_report.passed:
                stop_reason = "passed_rubric"
            elif post_exceeded and int(state.get("round_num", 0)) < config.max_rounds:
                stop_reason = post_reason
                budget_interrupted_node = "improve_draft"
            elif int(state.get("round_num", 0)) >= config.max_rounds:
                stop_reason = "max_rounds_reached"

            updated: WorkflowState = {
                **state,
                "draft": draft_dict,
                "resume_draft": {},
                "best_draft": best_draft,
                "best_score": best_score,
                "best_rank": best_rank,
                "evaluation": eval_dict,
                "evaluation_history": history,
                "stop_reason": stop_reason,
                "budget_interrupted_node": budget_interrupted_node,
                "steps": tracker.steps,
                "input_tokens": tracker.input_tokens,
                "output_tokens": tracker.output_tokens,
                "estimated_cost_usd": tracker.estimated_cost_usd,
            }
            detail = (
                f"Round {state.get('round_num', 0)} 점수={final_report.overall_score:.2f}/10 "
                f"(통과={final_report.passed})"
            )
            updated = _record_and_checkpoint(
                updated,
                node_name="evaluate_quality",
                latency_sec=time.perf_counter() - t0,
                model=res.model,
                in_tok=res.input_tokens,
                out_tok=res.output_tokens,
                delta_cost=delta_cost,
                passed=final_report.passed,
                detail=detail,
            )
            self._emit_progress(
                node="evaluate_quality", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # Node 4-1: improve_draft (Bounded Evaluator-Optimizer 개선 순환)
        # --------------------------------------------------------------
        def improve_draft(state: WorkflowState) -> WorkflowState:
            previous_draft = (
                state.get("resume_draft") or state.get("draft") or {}
                if state.get("budget_interrupted_node")
                else state.get("draft", {})
            )
            if int(state.get("round_num", 0)) >= config.max_rounds:
                return {
                    **state,
                    "draft": dict(previous_draft),
                    "resume_draft": {},
                    "stop_reason": "max_rounds_reached",
                    "budget_interrupted_node": "",
                }

            next_round = int(state.get("round_num", 0)) + 1
            self._emit_progress(
                node="improve_draft",
                phase="start",
                state={**state, "round_num": next_round},
                detail=f"개선 라운드 {next_round}/{config.max_rounds}",
            )
            t0 = time.perf_counter()
            tracker = _budget_from_state(state)
            exceeded, reason = tracker.check_exceeded()
            if exceeded:
                detail = f"예산 초과로 개선 중단({reason})"
                updated = {
                    **state,
                    "draft": dict(previous_draft),
                    "stop_reason": reason,
                    "budget_interrupted_node": state.get("budget_interrupted_node")
                    or "improve_draft",
                }
                updated = _record_and_checkpoint(
                    updated,
                    node_name="improve_draft",
                    latency_sec=time.perf_counter() - t0,
                    detail=detail,
                    update_last_completed=False,
                )
                self._emit_progress(
                    node="improve_draft", phase="done", state=updated, detail=detail
                )
                return updated

            route = config.get_route("improve")
            sys_inst, usr_prompt = build_improve_prompt(
                lecture_title=state["lecture_title"],
                full_context=state.get("context_text", ""),
                previous_draft=previous_draft,
                evaluation=state.get("evaluation", {}),
                num_questions=config.num_questions,
                num_choices=config.num_choices,
            )
            res = client.generate_structured(
                model=route.model_name,
                thinking_level=route.thinking_level,
                system_instruction=sys_inst,
                user_prompt=usr_prompt,
                response_schema=StudyGuideDraft,
                temperature=0.2,
                mock_context={
                    "lecture_title": state["lecture_title"],
                    "num_questions": config.num_questions,
                    "num_choices": config.num_choices,
                    "round_num": next_round,
                    "section_concepts": state.get("section_concepts", []),
                    "pages": state.get("pages", []),
                },
            )
            delta_cost = tracker.record_usage(
                model=res.model,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                step_increment=1,
            )

            updated: WorkflowState = {
                **state,
                "draft": res.parsed.model_dump(),
                "resume_draft": {},
                "round_num": next_round,
                "steps": tracker.steps,
                "input_tokens": tracker.input_tokens,
                "output_tokens": tracker.output_tokens,
                "estimated_cost_usd": tracker.estimated_cost_usd,
                "stop_reason": "",
                "budget_interrupted_node": "",
            }
            detail = f"라운드 {next_round} 초안 개선 완료 (model={res.model})"
            updated = _record_and_checkpoint(
                updated,
                node_name="improve_draft",
                latency_sec=time.perf_counter() - t0,
                model=res.model,
                in_tok=res.input_tokens,
                out_tok=res.output_tokens,
                delta_cost=delta_cost,
                detail=detail,
            )
            self._emit_progress(
                node="improve_draft", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # Node 5: export_txt
        # --------------------------------------------------------------
        def export_txt(state: WorkflowState) -> WorkflowState:
            self._emit_progress(node="export_txt", phase="start", state=state)
            t0 = time.perf_counter()

            # Graceful Degradation: 미통과·예산초과 시 최고 점수 초안(best_draft) 사용
            pre_export_draft = dict(state.get("draft") or {})
            chosen_dict = (
                state.get("best_draft")
                or pre_export_draft
                or _build_fallback_draft(state, config)
            )
            draft_obj = StudyGuideDraft.model_validate(chosen_dict)

            txt_content = render_study_guide_txt(
                lecture_title=state["lecture_title"],
                source_files=state.get("source_names", []),
                draft=draft_obj,
                run_id=state["run_id"],
                context_strategy=state.get("context_strategy", "long_context"),
            )
            out_path = save_study_guide_txt(
                lecture_title=state["lecture_title"],
                run_id=state["run_id"],
                txt_content=txt_content,
            )

            stop_reason = state.get("stop_reason") or ""
            eval_info = state.get("evaluation") or {}
            if not stop_reason:
                if eval_info.get("evaluation_mode") == "programmatic_only":
                    stop_reason = (
                        "programmatic_check_passed"
                        if eval_info.get("programmatic_passed")
                        else "programmatic_check_warning"
                    )
                elif eval_info.get("passed"):
                    stop_reason = "passed_rubric"
                else:
                    exceeded, budget_reason = _budget_from_state(state).check_exceeded()
                    if exceeded:
                        stop_reason = budget_reason
                    elif int(state.get("round_num", 0)) >= config.max_rounds:
                        stop_reason = "max_rounds_reached"
                    else:
                        stop_reason = "completed_unverified"
            interrupted_node = state.get("budget_interrupted_node") or ""
            updated: WorkflowState = {
                **state,
                "draft": chosen_dict,
                "resume_draft": pre_export_draft if interrupted_node else {},
                "output_txt": txt_content,
                "output_path": str(out_path),
                "stop_reason": stop_reason,
                "budget_interrupted_node": interrupted_node,
            }
            detail = f"UTF-8 TXT 저장 완료: {out_path.name} (stop_reason={stop_reason})"
            logged_passed: bool | None = (
                None
                if not eval_info
                or eval_info.get("evaluation_mode") == "programmatic_only"
                or eval_info.get("passed") is None
                else bool(eval_info.get("passed"))
            )
            updated = _record_and_checkpoint(
                updated,
                node_name="export_txt",
                latency_sec=time.perf_counter() - t0,
                passed=logged_passed,
                detail=detail,
                status="completed",
            )
            self._emit_progress(
                node="export_txt", phase="done", state=updated, detail=detail
            )
            return updated

        # --------------------------------------------------------------
        # 조건부 엣지 라우터
        # --------------------------------------------------------------
        resumable_nodes = {
            "extract_key_concepts",
            "draft_summary_and_mcqs",
            "evaluate_quality",
            "improve_draft",
        }

        def route_entry(state: WorkflowState) -> str:
            """체크포인트 재개(Resume) 시 예산 중단 단계 또는 마지막 완료 노드 다음 단계로 바로 분기한다."""
            interrupted = state.get("budget_interrupted_node", "")
            if interrupted in resumable_nodes:
                return interrupted
            last = state.get("last_completed_node", "")
            if last == "ingest_and_preprocess":
                return "extract_key_concepts"
            if last == "extract_key_concepts":
                return "draft_summary_and_mcqs"
            if last in ("draft_summary_and_mcqs", "improve_draft"):
                return "evaluate_quality"
            if last == "evaluate_quality":
                return route_after_evaluation(state)
            if last == "export_txt":
                return "export_txt"
            return "ingest_and_preprocess"

        def route_after_extract(state: WorkflowState) -> str:
            if state.get("stop_reason"):
                return "export_txt"
            return "draft_summary_and_mcqs"

        def route_after_draft(state: WorkflowState) -> str:
            if state.get("stop_reason"):
                return "export_txt"
            return "evaluate_quality"

        def route_after_evaluation(state: WorkflowState) -> str:
            """Bounded Evaluator-Optimizer 조건부 엣지 (Hard Stop & Budget Guardrail 적용)."""
            if state.get("stop_reason"):
                return "export_txt"

            eval_info = state.get("evaluation") or {}
            if eval_info.get("passed"):
                return "export_txt"

            if int(state.get("round_num", 0)) >= config.max_rounds:
                return "export_txt"

            return "improve_draft"

        def route_after_improve(state: WorkflowState) -> str:
            if state.get("stop_reason"):
                return "export_txt"
            return "evaluate_quality"

        builder = StateGraph(WorkflowState)
        builder.add_node("ingest_and_preprocess", ingest_and_preprocess)
        builder.add_node("extract_key_concepts", extract_key_concepts)
        builder.add_node("draft_summary_and_mcqs", draft_summary_and_mcqs)
        builder.add_node("evaluate_quality", evaluate_quality)
        builder.add_node("improve_draft", improve_draft)
        builder.add_node("export_txt", export_txt)

        builder.add_conditional_edges(
            START,
            route_entry,
            {
                "ingest_and_preprocess": "ingest_and_preprocess",
                "extract_key_concepts": "extract_key_concepts",
                "draft_summary_and_mcqs": "draft_summary_and_mcqs",
                "evaluate_quality": "evaluate_quality",
                "improve_draft": "improve_draft",
                "export_txt": "export_txt",
            },
        )
        builder.add_edge("ingest_and_preprocess", "extract_key_concepts")
        builder.add_conditional_edges(
            "extract_key_concepts",
            route_after_extract,
            {
                "draft_summary_and_mcqs": "draft_summary_and_mcqs",
                "export_txt": "export_txt",
            },
        )
        builder.add_conditional_edges(
            "draft_summary_and_mcqs",
            route_after_draft,
            {
                "evaluate_quality": "evaluate_quality",
                "export_txt": "export_txt",
            },
        )
        builder.add_conditional_edges(
            "evaluate_quality",
            route_after_evaluation,
            {
                "export_txt": "export_txt",
                "improve_draft": "improve_draft",
            },
        )
        builder.add_conditional_edges(
            "improve_draft",
            route_after_improve,
            {
                "evaluate_quality": "evaluate_quality",
                "export_txt": "export_txt",
            },
        )
        builder.add_edge("export_txt", END)

        return builder.compile()

    def run(
        self,
        *,
        lecture_title: str,
        input_files: list[str | Path],
        run_id: str | None = None,
    ) -> WorkflowState:
        """신규 워크플로우를 실행하고 최종 상태를 반환한다."""
        active_run_id = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        obs_logger = RunObservabilityLogger(active_run_id)
        graph = self._build_graph(obs_logger)

        initial_state: WorkflowState = {
            "run_id": active_run_id,
            "lecture_title": lecture_title.strip() or "전공 강의 요약",
            "input_files": [str(Path(p)) for p in input_files],
            "source_names": [],
            "pages": [],
            "preprocess_warnings": [],
            "chunks": [],
            "section_evidence": {},
            "context_strategy": "",
            "total_input_tokens": 0,
            "context_text": "",
            "section_concepts": [],
            "draft": {},
            "best_draft": {},
            "best_score": -1.0,
            "best_rank": [-1, -1, -1, -1.0],
            "evaluation": {},
            "evaluation_history": [],
            "round_num": 0,
            "steps": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "step_logs": [],
            "output_txt": "",
            "output_path": "",
            "log_path": str(obs_logger.log_path),
            "checkpoint_path": "",
            "last_completed_node": "",
            "budget_interrupted_node": "",
            "resume_draft": {},
            "stop_reason": "",
            "error_message": "",
        }
        return graph.invoke(
            initial_state,
            config={"recursion_limit": self.config.recursion_limit},
        )

    def resume(self, run_id: str) -> WorkflowState:
        """중단·저장된 체크포인트(run_id)를 로드해 다음 단계부터 이어서 실행한다."""
        saved_state = self.checkpoints.load(run_id)
        obs_logger = RunObservabilityLogger(run_id)
        graph = self._build_graph(obs_logger)
        return graph.invoke(
            saved_state,
            config={"recursion_limit": self.config.recursion_limit},
        )
