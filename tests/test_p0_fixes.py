"""P0 버그 수정, 외부 배포 보안(SSRF·용량·페이지 제한) 및 스캔 PDF 경고 회귀 테스트."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import openai
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, PipelineConfig
from src.exporter import render_study_guide_txt
from src.harness import (
    CheckpointManager,
    redact_sensitive_text,
    sanitize_filename,
    save_uploaded_input,
)
from src.llm_client import (
    LLMCallResult,
    MultiProviderStructuredClient,
    _build_ssrf_safe_http_client,
    _is_timeout_exception,
    is_loopback_base_url,
    is_transient_error,
    validate_compatible_base_url,
)
from src.preprocess import (
    _detect_section_title,
    _read_pdf_pages_with_stats,
    load_and_preprocess_files,
)
from src.schemas import (
    Citation,
    EvaluationReport,
    GlossaryItem,
    MCQItem,
    MisconceptionItem,
    RubricScores,
    SectionConceptResult,
    SectionSummary,
    StudyGuideDraft,
)
from src.workflow import StudyGuideWorkflowRunner, run_programmatic_draft_checks


def _make_draft(
    *,
    overview: str,
    answer_indices: list[int],
    mcq_ids: list[int] | None = None,
    choices_override: list[list[str]] | None = None,
) -> StudyGuideDraft:
    cit = Citation(source="lecture.md", page=1)
    mcqs: list[MCQItem] = []
    for idx, ans in enumerate(answer_indices, start=1):
        qid = mcq_ids[idx - 1] if mcq_ids is not None else idx
        choices = (
            choices_override[idx - 1]
            if choices_override is not None
            else [f"문항 {idx} 보기 A", f"문항 {idx} 보기 B", f"문항 {idx} 보기 C", f"문항 {idx} 보기 D"]
        )
        mcqs.append(
            MCQItem(
                id=qid,
                topic="핵심 단원",
                difficulty="중",
                question=f"문항 {idx} 질문입니다.",
                choices=choices,
                answer_index=ans,
                explanation=f"정답은 {ans}번이며 나머지 선지는 오답이다 [lecture.md, p.1].",
                citation=cit,
            )
        )
    return StudyGuideDraft(
        overview=overview,
        section_summaries=[
            SectionSummary(
                section_title="핵심 단원",
                summary_paragraph="핵심 요약 문단입니다 [lecture.md, p.1].",
                bullet_points=["핵심 요점 [lecture.md, p.1]"],
                citations=[cit],
            )
        ],
        glossary=[GlossaryItem(term="트랜잭션", definition="ACID 단위", citation=cit)],
        misconceptions=[
            MisconceptionItem(
                misconception="오개념",
                correction="정정 [lecture.md, p.1]",
                citation=cit,
            )
        ],
        mcqs=mcqs,
    )


def _create_image_only_pdf(path: Path, *, num_pages: int = 2, text_on_first_page: str = "") -> None:
    """PyMuPDF로 텍스트 레이어가 없는 이미지(스캔) PDF 또는 혼합 PDF를 생성한다."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 32, 32), False)
    pix.set_rect(pix.irect, (200, 210, 220))
    img_bytes = pix.tobytes("png")

    for page_idx in range(num_pages):
        page = doc.new_page(width=300, height=300)
        if page_idx == 0 and text_on_first_page:
            page.insert_text((36, 72), text_on_first_page)
        else:
            page.insert_image(pymupdf.Rect(20, 20, 200, 200), stream=img_bytes)
    doc.save(str(path))
    doc.close()


# ======================================================================
# 1-1. PDF 파싱 (PyMuPDF 우선 + 페이지별 pypdf 폴백 + 단원 감지 + 스캔 경고)
# ======================================================================
def test_real_korean_pdf_extracts_all_52_pages_without_future_warning() -> None:
    """실제 52페이지 한국어 강의 PDF에서 전 페이지 추출, 다중 단원 분리, FutureWarning 미발생을 검증한다."""
    sample_pdfs = sorted((PROJECT_ROOT / "workspace" / "inputs").glob("*/*자연어처리*.pdf"))
    if not sample_pdfs:
        pytest.skip("샘플 52페이지 한국어 PDF가 workspace/inputs에 없습니다.")

    warn_out: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pages = load_and_preprocess_files([sample_pdfs[0]], warnings_out=warn_out)

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert not future_warnings
    assert len(pages) == 52
    assert sum(len(p.clean_text) for p in pages) > 14_000
    sections = Counter(p.section for p in pages)
    assert len(sections) >= 5
    assert not warn_out


def test_section_heading_patterns_and_repeated_banner_grouping() -> None:
    """PART/Week/1장 헤더를 인식하고 동일 PART 배너가 반복되는 슬라이드를 하나의 단원으로 유지한다."""
    s0 = _detect_section_title("WEEK 01\n지능시스템", "fallback")
    assert s0 == "WEEK 01"

    s1 = _detect_section_title("PART 1자연어처리\n개요", s0)
    assert s1 == "PART 1 자연어처리"

    # 다음 슬라이드가 'PART 1자연어는' / 'PART 1 ·' 배너를 반복해도 단원명 유지
    assert _detect_section_title("PART 1자연어는\n사람이 사용하는 언어", s1) == s1
    assert _detect_section_title("PART 1 ·\n① 형태소", s1) == s1

    # 새로운 PART 2에서는 단원 전환
    s2 = _detect_section_title("PART 2생성형\nAI의 발전", s1)
    assert s2 == "PART 2 생성형"

    # 한국어 '1장.' 패턴 인식
    assert _detect_section_title("1장. 프로세스와 스레드\n본문", "fallback") == "1장. 프로세스와 스레드"


def test_pdf_per_page_pypdf_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PyMuPDF에서 빈 문자열을 반환한 페이지만 pypdf로 페이지 단위 보완한다."""
    pdf_path = tmp_path / "fallback_test.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((36, 72), "Page one text from PyMuPDF")
    p2 = doc.new_page()
    p2.insert_text((36, 72), "Page two text recovered by pypdf")
    doc.save(str(pdf_path))
    doc.close()

    original_get_text = pymupdf.Page.get_text

    def _patched_get_text(self, *args, **kwargs):
        if self.number == 1:  # 0-indexed page 2 -> 의도적으로 빈 텍스트 반환
            return ""
        return original_get_text(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", _patched_get_text)
    pages, stats = _read_pdf_pages_with_stats(pdf_path)

    assert len(pages) == 2
    assert "Page one text" in pages[0][1]
    assert "Page two text recovered by pypdf" in pages[1][1]
    assert stats["pypdf_fallback_pages"] == 1
    assert stats["empty_pages"] == 0


def test_scanned_full_pdf_raises_ocr_guidance_error(tmp_path: Path) -> None:
    """텍스트 레이어가 없는 이미지 전용 스캔 PDF는 OCR 미지원 안내 메시지와 함께 명확히 거부한다."""
    pdf_path = tmp_path / "scanned_only.pdf"
    _create_image_only_pdf(pdf_path, num_pages=2, text_on_first_page="")

    warn_out: list[str] = []
    with pytest.raises(ValueError, match="스캔 PDF"):
        load_and_preprocess_files([pdf_path], warnings_out=warn_out)
    assert warn_out and "OCR" in warn_out[0]


def test_partially_scanned_pdf_emits_warning_and_keeps_extractable_pages(tmp_path: Path) -> None:
    """일부 페이지만 이미지 전용인 혼합 PDF는 텍스트 페이지를 보존하고 스캔 페이지 경고를 반환한다."""
    pdf_path = tmp_path / "partial_scan.pdf"
    _create_image_only_pdf(
        pdf_path,
        num_pages=2,
        text_on_first_page="Chapter 1 Operating Systems Overview and Process Management",
    )

    warn_out: list[str] = []
    pages = load_and_preprocess_files([pdf_path], warnings_out=warn_out)
    assert len(pages) == 1
    assert pages[0].page == 1
    assert len(warn_out) == 1
    assert "OCR" in warn_out[0]
    assert "이미지 전용 추정 1페이지" in warn_out[0]


def test_pdf_page_limit_enforced_for_dos_protection(tmp_path: Path) -> None:
    """PDF 페이지 상한(max_pdf_pages) 초과 시 파싱을 차단한다."""
    pdf_path = tmp_path / "many_pages.pdf"
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((36, 72), f"Page {i + 1}")
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(ValueError, match="허용 상한"):
        load_and_preprocess_files([pdf_path], max_pdf_pages=3)


# ======================================================================
# 1-2. best_draft 튜플 순위 비교 & export_txt 허위 passed_rubric 방지
# ======================================================================
def test_best_draft_selects_passed_draft_over_higher_score_failed_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 0(8.8점·FAIL·편향)보다 Round 1(8.5점·PASS·균형)이 최종 출력으로 선택됨을 검증한다."""
    input_path = save_uploaded_input(
        "test_best_rank",
        "lecture.md",
        "# 1장. 핵심\n\n트랜잭션은 ACID 속성을 보장한다.".encode("utf-8"),
    )
    config = PipelineConfig(mock_mode=True, num_questions=4, num_choices=4, max_rounds=3)
    runner = StudyGuideWorkflowRunner(config=config)

    draft_round0 = _make_draft(overview="ROUND_0_BIASED_DRAFT", answer_indices=[1, 1, 1, 1])
    draft_round1 = _make_draft(overview="ROUND_1_PASSED_DRAFT", answer_indices=[1, 2, 3, 4])

    eval_round0 = EvaluationReport(
        passed=False,
        overall_score=8.8,
        scores=RubricScores(
            faithfulness=9.0, citation=9.0, mcq_quality=8.2, coverage_and_schema=9.0
        ),
        issues=["정답 편향"],
        feedback="정답 번호 분산 필요",
        answer_distribution_ok=False,
        schema_valid=True,
    )
    eval_round1 = EvaluationReport(
        passed=True,
        overall_score=8.5,
        scores=RubricScores(
            faithfulness=8.5, citation=8.5, mcq_quality=8.5, coverage_and_schema=8.5
        ),
        issues=[],
        feedback="통과",
        answer_distribution_ok=True,
        schema_valid=True,
    )

    draft_calls = {"count": 0}
    eval_calls = {"count": 0}

    def _fake_generate_structured(**kwargs):
        schema = kwargs["response_schema"]
        if schema is SectionConceptResult:
            return LLMCallResult(
                parsed=SectionConceptResult(
                    section_title="핵심 단원",
                    summary_points=["핵심 요점 [lecture.md, p.1]"],
                    key_concepts=[],
                    potential_misconceptions=[],
                    citations=[Citation(source="lecture.md", page=1)],
                ),
                model="mock-gemini",
                input_tokens=10,
                output_tokens=10,
                latency_sec=0.01,
            )
        if schema is StudyGuideDraft:
            draft_calls["count"] += 1
            parsed = draft_round0 if draft_calls["count"] == 1 else draft_round1
            return LLMCallResult(
                parsed=parsed, model="mock-gemini", input_tokens=10, output_tokens=10, latency_sec=0.01
            )
        if schema is EvaluationReport:
            eval_calls["count"] += 1
            parsed = eval_round0 if eval_calls["count"] == 1 else eval_round1
            return LLMCallResult(
                parsed=parsed, model="mock-gemini", input_tokens=10, output_tokens=10, latency_sec=0.01
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(runner.client, "generate_structured", _fake_generate_structured)

    final_state = runner.run(
        lecture_title="순위 테스트",
        input_files=[input_path],
        run_id="test_best_rank",
    )

    assert final_state["stop_reason"] == "passed_rubric"
    assert final_state["evaluation"]["passed"] is True
    assert final_state["draft"]["overview"] == "ROUND_1_PASSED_DRAFT"
    assert [m["answer_index"] for m in final_state["draft"]["mcqs"]] == [1, 2, 3, 4]
    assert final_state["best_score"] == pytest.approx(8.5)


def test_export_txt_does_not_fabricate_passed_rubric_when_stop_reason_empty() -> None:
    """체크포인트 재개 후 미통과·라운드 한도 도달로 export_txt 진입 시 허위 passed_rubric을 기록하지 않는다."""
    run_id = "test_no_fake_pass"
    draft_dict = _make_draft(overview="UNPASSED_DRAFT", answer_indices=[1, 1, 1, 1]).model_dump()
    cp_mgr = CheckpointManager()
    cp_mgr.save(
        run_id,
        {
            "run_id": run_id,
            "lecture_title": "미통과 종료 테스트",
            "input_files": [],
            "source_names": ["lecture.md"],
            "pages": [],
            "preprocess_warnings": [],
            "chunks": [],
            "section_evidence": {},
            "context_strategy": "long_context",
            "total_input_tokens": 100,
            "context_text": "context",
            "section_concepts": [],
            "draft": draft_dict,
            "best_draft": draft_dict,
            "best_score": 7.0,
            "best_rank": [0, 1, 0, 7.0],
            "evaluation": {"passed": False, "overall_score": 7.0},
            "evaluation_history": [{"passed": False, "overall_score": 7.0}],
            "round_num": 3,
            "steps": 5,
            "input_tokens": 100,
            "output_tokens": 100,
            "estimated_cost_usd": 0.01,
            "step_logs": [],
            "output_txt": "",
            "output_path": "",
            "log_path": "",
            "checkpoint_path": "",
            "last_completed_node": "evaluate_quality",
            "stop_reason": "",
            "error_message": "",
        },
        status="in_progress",
    )
    config = PipelineConfig(mock_mode=True, num_questions=4, num_choices=4, max_rounds=3)
    runner = StudyGuideWorkflowRunner(config=config, checkpoint_manager=cp_mgr)
    resumed = runner.resume(run_id)
    assert resumed["stop_reason"] == "max_rounds_reached"


# ======================================================================
# 2-1. is_transient_error() SDK 네트워크 예외 & 상태 코드 경계 매칭
# ======================================================================
def test_is_transient_error_handles_sdk_connection_errors_and_status_boundaries() -> None:
    """OpenAI/Anthropic/httpx 연결 오류를 재시도 가능으로 분류하고 400/404 부분 오탐을 방지한다."""
    dummy_req = httpx.Request("POST", "https://api.example.com/v1/chat")
    assert is_transient_error(openai.APIConnectionError(request=dummy_req)) is True
    assert is_transient_error(anthropic.APIConnectionError(request=dummy_req)) is True
    assert is_transient_error(httpx.ConnectError("connection reset", request=dummy_req)) is True
    assert is_transient_error(httpx.RemoteProtocolError("server disconnected")) is True
    assert is_transient_error(httpx.ReadTimeout("read timed out", request=dummy_req)) is True

    # 숫자 부분 문자열 오탐 방지 ("40000", "abc404")
    assert is_transient_error(RuntimeError("Rate limit exceeded: 40000 tokens/min")) is True
    assert is_transient_error(RuntimeError("503 Service Unavailable (req_id=abc404)")) is True

    # 실제 4xx 클라이언트/인증 오류는 여전히 비재시도
    assert is_transient_error(RuntimeError("HTTP 400 Bad Request")) is False
    assert is_transient_error(RuntimeError("HTTP 404 Not Found")) is False
    assert is_transient_error(RuntimeError("status=401 unauthorized")) is False


# ======================================================================
# 2-2 & 2-5. Gemini thoughts_token_count & 전 제공사 잘림/거절/빈 choices
# ======================================================================
def test_gemini_includes_thoughts_token_count_and_detects_truncation_and_safety() -> None:
    """Gemini thoughts_token_count 합산, MAX_TOKENS 잘림, 안전 필터 차단을 검증한다."""
    client = MultiProviderStructuredClient(mock_mode=True, provider="gemini")
    client.mock_mode = False
    client._client = MagicMock()

    sample_parsed = EvaluationReport(
        passed=True,
        overall_score=9.0,
        scores=RubricScores(faithfulness=9, citation=9, mcq_quality=9, coverage_and_schema=9),
        issues=[],
        feedback="ok",
    )

    # 1) thoughts_token_count 합산 확인
    client._client.models.generate_content.return_value = SimpleNamespace(
        parsed=sample_parsed,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        prompt_feedback=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=230,
            thoughts_token_count=450,
        ),
    )
    parsed, in_tok, out_tok = client._call_gemini(
        model="gemini-3.5-flash-lite",
        thinking_level="high",
        system_instruction="sys",
        user_prompt="usr",
        response_schema=EvaluationReport,
        temperature=0.0,
    )
    assert parsed.passed is True
    assert in_tok == 120
    assert out_tok == 680  # 230 + 450

    # 2) MAX_TOKENS 잘림 감지
    client._client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        text="{truncated",
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        prompt_feedback=None,
        usage_metadata=None,
    )
    with pytest.raises(ValueError, match="MAX_TOKENS"):
        client._call_gemini(
            model="gemini-3.5-flash-lite",
            thinking_level="medium",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
        )

    # 3) 안전 필터 차단 감지
    client._client.models.generate_content.return_value = SimpleNamespace(
        parsed=None,
        candidates=[],
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
        usage_metadata=None,
    )
    with pytest.raises(ValueError, match="block_reason=SAFETY"):
        client._call_gemini(
            model="gemini-3.5-flash-lite",
            thinking_level="medium",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
        )


def test_openai_handles_empty_choices_truncation_refusal_and_transient_no_fallback() -> None:
    """OpenAI 빈 choices, length 잘림, refusal, 5xx 오류 시 json_object 폴백 없이 명확히 처리한다."""
    client = MultiProviderStructuredClient(mock_mode=True, provider="openai")
    client.mock_mode = False
    client._client = MagicMock()

    # 1) refusal -> 즉시 ValueError, create 폴백 미호출
    client._client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(parsed=None, refusal="policy violation"),
            )
        ]
    )
    with pytest.raises(ValueError, match="refusal"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0

    # 2) finish_reason="length" -> 즉시 ValueError, create 폴백 미호출
    client._client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(parsed=None, refusal=None),
            )
        ]
    )
    with pytest.raises(ValueError, match="finish_reason=length"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0

    # 3) 빈 choices (strict_parse=True 경로) -> IndexError 대신 RuntimeError, create 폴백 미호출
    client._client.chat.completions.parse.return_value = SimpleNamespace(choices=[])
    with pytest.raises(RuntimeError, match="choices"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0

    # 4) 503 일시적 오류 (strict_parse=True 경로) -> create 폴백 미호출
    client._client.chat.completions.parse.side_effect = RuntimeError("503 Service Unavailable")
    with pytest.raises(RuntimeError, match="503"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0

    # 5) 빈 choices (json_object 경로) -> IndexError 대신 RuntimeError
    client._client.chat.completions.create.return_value = SimpleNamespace(choices=[])
    with pytest.raises(RuntimeError, match="choices"):
        client._call_openai(
            model="deepseek-chat",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=False,
        )


def test_anthropic_dynamic_max_tokens_and_stop_reason_checks() -> None:
    """Anthropic Claude 4.5는 max_tokens=16384를 사용하고 stop_reason=max_tokens/refusal을 차단한다."""
    client = MultiProviderStructuredClient(mock_mode=True, provider="anthropic")
    client.mock_mode = False
    client._client = MagicMock()

    client._client.messages.create.return_value = SimpleNamespace(
        stop_reason="max_tokens",
        content=[],
        usage=SimpleNamespace(input_tokens=100, output_tokens=16384),
    )
    with pytest.raises(ValueError, match="max_tokens\\(16384\\)"):
        client._call_anthropic(
            model="claude-sonnet-4-5-20250929",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
        )
    assert client._client.messages.create.call_args.kwargs["max_tokens"] == 16384

    # 레거시 Claude 3.5 모델은 8192 유지
    client._client.messages.create.return_value = SimpleNamespace(
        stop_reason="refusal",
        content=[],
        usage=SimpleNamespace(input_tokens=50, output_tokens=10),
    )
    with pytest.raises(ValueError, match="stop_reason=refusal"):
        client._call_anthropic(
            model="claude-3-5-haiku-latest",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
        )
    assert client._client.messages.create.call_args.kwargs["max_tokens"] == 8192


# ======================================================================
# 2-3. 중복 mcq.id 검증 및 Streamlit UI 키 격리
# ======================================================================
def test_programmatic_checks_reject_duplicate_mcq_ids_and_duplicate_choices() -> None:
    """중복 mcq.id, 비연속 ID, 중복 보기가 schema_valid=False로 차단되는지 검증한다."""
    dup_id_draft = _make_draft(
        overview="dup",
        answer_indices=[1, 2, 3, 4],
        mcq_ids=[1, 1, 3, 4],
    ).model_dump()
    res = run_programmatic_draft_checks(
        dup_id_draft, expected_num_questions=4, expected_num_choices=4
    )
    assert res["schema_valid"] is False
    assert any("중복된 문항 ID" in issue for issue in res["issues"])

    dup_choice_draft = _make_draft(
        overview="dup_choice",
        answer_indices=[1, 2, 3, 4],
        choices_override=[
            ["같은 보기", "같은 보기", "보기 C", "보기 D"],
            ["A", "B", "C", "D"],
            ["A", "B", "C", "D"],
            ["A", "B", "C", "D"],
        ],
    ).model_dump()
    res2 = run_programmatic_draft_checks(
        dup_choice_draft, expected_num_questions=4, expected_num_choices=4
    )
    assert res2["schema_valid"] is False
    assert any("중복된 보기" in issue for issue in res2["issues"])


def test_apptest_duplicate_mcq_ids_render_and_grade_without_crash() -> None:
    """중복 mcq.id가 포함된 초안도 StreamlitDuplicateElementKey 없이 렌더링 및 독립 채점된다."""
    draft = _make_draft(
        overview="중복 ID 테스트",
        answer_indices=[1, 2, 3, 4],
        mcq_ids=[1, 1, 1, 1],
    )
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.session_state["last_result"] = {
        "run_id": "dup_ui_run",
        "draft": draft.model_dump(),
        "output_txt": "preview",
        "output_path": "",
        "stop_reason": "passed_rubric",
        "best_score": 9.0,
        "input_tokens": 100,
        "output_tokens": 200,
        "estimated_cost_usd": 0.001,
        "evaluation_history": [],
        "step_logs": [],
        "preprocess_warnings": ["테스트 스캔 PDF 경고"],
    }
    at.run(timeout=15)

    assert not at.exception
    # 스캔 PDF 경고 노출 확인
    assert any("테스트 스캔 PDF 경고" in w.value for w in at.warning)
    # 4개 문항 라디오가 enumerate 기반 고유 키로 렌더링되고 독립 선택·채점됨 (정답: 1, 2, 3, 4)
    for q_idx in range(1, 5):
        radio = at.radio(key=f"mcq_dup_ui_run_{q_idx}")
        # 1~3번은 정답 선택, 4번은 오답(1번 보기) 선택 -> 3 / 4 정답
        pick_idx = (q_idx - 1) if q_idx <= 3 else 0
        radio.set_value(radio.options[pick_idx])
    at.run(timeout=15)
    assert not at.exception

    grade_btn = next(b for b in at.button if "채점하기" in b.label)
    grade_btn.click().run(timeout=15)
    assert not at.exception
    assert any("3 / 4 문항 정답" in s.value for s in at.success)

    reset_btn = next(b for b in at.button if "선택 초기화" in b.label)
    reset_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["user_answers"] == {}
    assert at.session_state["graded"] is False


# ======================================================================
# 2-4. Streamlit 사이드바 상태 오염 방지 (제공사별 키 + 프리셋별 모델/캐시 분리)
# ======================================================================
def test_apptest_sidebar_isolates_api_keys_and_compatible_presets() -> None:
    """제공사 전환 시 API 키가 공유되지 않고 호환 API 프리셋 전환 시 모델과 캐시가 분리됨을 검증한다."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception

    # 실제 AI API 모드로 전환
    at.sidebar.radio[0].set_value("실제 AI API 모드").run(timeout=15)
    assert not at.exception

    # Gemini API 키 입력
    at.sidebar.text_input(key="api_key_input_gemini").set_value("AIzaTestGeminiKey").run(timeout=15)
    assert at.sidebar.text_input(key="api_key_input_gemini").value == "AIzaTestGeminiKey"

    # OpenAI로 제공사 변경 -> Gemini 키가 넘어오면 안 됨
    at.sidebar.selectbox[0].set_value("openai").run(timeout=15)
    assert not at.exception
    assert at.sidebar.text_input(key="api_key_input_openai").value == ""

    # OpenAI 호환 API로 전환 -> 기본 프리셋 OpenRouter
    at.sidebar.selectbox[0].set_value("openai_compatible").run(timeout=15)
    assert not at.exception
    assert at.sidebar.selectbox(key="compat_preset_name").value == "OpenRouter"
    openrouter_url = "https://openrouter.ai/api/v1"
    openrouter_scope = f"openai_compatible_OpenRouter_{openrouter_url}"
    assert at.sidebar.selectbox(key=f"light_model_{openrouter_scope}").value == "openai/gpt-4.1-mini"

    # OpenRouter 전용 조회 캐시 오염 시뮬레이션
    at.session_state["available_models_by_provider"][
        f"openai_compatible::OpenRouter::{openrouter_url}"
    ] = ["openrouter/custom-only-model"]
    at.run(timeout=15)

    # DeepSeek 프리셋으로 전환 -> 모델이 deepseek-chat으로 변경되고 OpenRouter 캐시 미오염
    at.sidebar.selectbox(key="compat_preset_name").set_value("DeepSeek").run(timeout=15)
    assert not at.exception
    deepseek_url = "https://api.deepseek.com/v1"
    deepseek_scope = f"openai_compatible_DeepSeek_{deepseek_url}"
    deepseek_select = at.sidebar.selectbox(key=f"light_model_{deepseek_scope}")
    assert deepseek_select.value == "deepseek-chat"
    assert "openrouter/custom-only-model" not in deepseek_select.options

    # Ollama (로컬) 프리셋으로 전환 -> 모델이 qwen2.5:7b로 변경
    at.sidebar.selectbox(key="compat_preset_name").set_value("Ollama (로컬)").run(timeout=15)
    assert not at.exception
    ollama_url = "http://localhost:11434/v1"
    ollama_scope = f"openai_compatible_Ollama (로컬)_{ollama_url}"
    assert at.sidebar.selectbox(key=f"light_model_{ollama_scope}").value == "qwen2.5:7b"


# ======================================================================
# 2-6 & 외부 배포 보안: 파일명 정규화·충돌 방지·업로드 상한·SSRF 차단
# ======================================================================
def test_sanitize_filename_preserves_extensions_and_blocks_windows_reserved() -> None:
    """비ASCII 파일명의 확장자를 보존하고 Windows 예약 장치명 및 경로 순회를 차단한다."""
    assert sanitize_filename("日本語.pdf", default="upload.txt") == "upload.pdf"
    assert sanitize_filename("αβγ.md") == "document.md"
    assert sanitize_filename("CON.txt") == "file_CON.txt"
    assert sanitize_filename("nul.pdf") == "file_nul.pdf"
    assert sanitize_filename("COM1.md") == "file_COM1.md"
    assert sanitize_filename("LPT9") == "file_LPT9"
    assert sanitize_filename("..\\..\\evil.txt") == "evil.txt"
    # 숫자 버전 문자열은 확장자로 오인하지 않음
    assert sanitize_filename("파이썬 3.12", default="lecture") == "파이썬 3.12"


def test_save_uploaded_input_prevents_collision_overwrite_and_enforces_size_limit() -> None:
    """정규화 후 이름이 충돌하는 다중 업로드를 덮어쓰지 않고 고유 접미사를 부여하며 크기 상한을 강제한다."""
    p1 = save_uploaded_input("run_col", "강의(1).pdf", b"first-pdf-bytes")
    p2 = save_uploaded_input("run_col", "강의[1].pdf", b"second-pdf-bytes")

    assert p1 != p2
    assert p1.suffix == ".pdf" and p2.suffix == ".pdf"
    assert p1.read_bytes() == b"first-pdf-bytes"
    assert p2.read_bytes() == b"second-pdf-bytes"

    with pytest.raises(ValueError, match="허용 상한"):
        save_uploaded_input("run_size", "huge.pdf", b"0" * 1024, max_file_bytes=512)


def test_base_url_ssrf_and_loopback_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """urlparse 기반 루프백 판별 및 외부 배포 SSRF(메타데이터·사설IP·비HTTPS·루프백) 차단을 검증한다."""
    # 취약한 부분 문자열 오탐/미탐 수정 확인
    assert is_loopback_base_url("https://evil.com/localhost/v1") is False
    assert is_loopback_base_url("http://[::1]:11434/v1") is True
    assert is_loopback_base_url("http://127.0.0.1:11434/v1") is True

    # 클라우드 메타데이터·사설망·위험 스킴·URL 인증정보는 기본 모드에서도 즉시 차단
    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1",
        "http://10.0.0.5:8080/v1",
        "http://192.168.1.10/v1",
        "http://100.100.100.200/latest/meta-data",
        "http://[::ffff:100.100.100.200]/latest/meta-data",
        "http://[::ffff:169.254.169.254]/latest/meta-data",
        "http://0.0.0.0:11434/v1",
        "https://user:pass@openrouter.ai/api/v1",
    ):
        with pytest.raises(PermissionError):
            validate_compatible_base_url(bad_url)

    with pytest.raises(ValueError):
        validate_compatible_base_url("file:///etc/passwd")

    # 외부 네트워크 배포 모드 활성화 시 루프백 및 비HTTPS 원격 URL 차단
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "true")
    monkeypatch.delenv("ALLOW_LOCAL_BASE_URL", raising=False)

    with pytest.raises(PermissionError):
        validate_compatible_base_url("http://localhost:11434/v1")
    with pytest.raises(PermissionError):
        validate_compatible_base_url("http://[::1]:11434/v1")
    with pytest.raises(PermissionError):
        validate_compatible_base_url("http://openrouter.ai/api/v1")

    url, is_local = validate_compatible_base_url("https://openrouter.ai/api/v1")
    assert url == "https://openrouter.ai/api/v1"
    assert is_local is False


# ======================================================================
# 추가 보안/안정성 회귀 테스트 (리뷰 라운드 2 발견 결함 검증)
# ======================================================================
def test_ssrf_blocks_obfuscated_ipv4_empty_userinfo_invalid_port_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """10진/8진/16진/축약 IPv4, 빈 userinfo(@), 잘못된 포트, HTTP 30x 리다이렉트 SSRF를 모두 차단한다."""
    assert is_loopback_base_url("http://ollama.localhost:11434/v1") is True
    assert is_loopback_base_url("http://[::ffff:127.0.0.1]:11434/v1") is True

    # 비정규/난독화 IPv4 및 빈 userinfo는 기본 모드와 외부 배포 모드 모두 차단
    obfuscated_urls = (
        "https://2130706433/v1",
        "https://2852039166/latest/meta-data/",
        "http://2852039166/latest/meta-data/",
        "http://0xa9fea9fe/latest/meta-data/",
        "http://169.254.43518/latest/meta-data/",
        "http://012.0.0.5:8080/v1",
        "http://167772165:8080/v1",
        "https://0177.0.0.1/v1",
        "https://127.1/v1",
        "https://[64:ff9b::a9fe:a9fe]/v1",
        "https://:@openrouter.ai/api/v1",
    )
    for bad_url in obfuscated_urls:
        with pytest.raises(PermissionError):
            validate_compatible_base_url(bad_url)

    with pytest.raises(ValueError):
        validate_compatible_base_url("http://127.0.0.1:99999/v1")

    # HTTP 302 리다이렉트를 통한 메타데이터 SSRF 차단 검증
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "true")
    seen_targets: list[str] = []

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_targets.append(str(request.url))
        if request.url.host == "attacker.example":
            return httpx.Response(
                302, headers={"Location": "http://169.254.169.254/latest/meta-data/"}
            )
        return httpx.Response(200, json={"data": []})

    base_client = _build_ssrf_safe_http_client(timeout=5.0)
    # MockTransport로 교체하되 event_hooks는 그대로 유지해 리다이렉트 시점 SSRF 차단을 검증
    test_client = httpx.Client(
        transport=httpx.MockTransport(_redirect_handler),
        follow_redirects=True,
        max_redirects=3,
        event_hooks=base_client.event_hooks,
    )
    base_client.close()
    try:
        oai = openai.OpenAI(
            api_key="test-key",
            base_url="https://attacker.example/v1",
            http_client=test_client,
            max_retries=0,
        )
        with pytest.raises(PermissionError, match="SSRF 차단"):
            oai.models.list()
        # 실제 메타데이터 호스트로 전송되기 전에 request hook에서 차단되어야 함
        assert all("169.254.169.254" not in url for url in seen_targets)
    finally:
        test_client.close()


def test_openai_sdk_length_and_content_filter_exceptions_never_fallback() -> None:
    """실제 OpenAI SDK의 LengthFinishReasonError/ContentFilterFinishReasonError가 json_object 폴백으로 삼켜지지 않는다."""
    client = MultiProviderStructuredClient(mock_mode=True, provider="openai")
    client.mock_mode = False
    client._client = MagicMock()

    dummy_comp = SimpleNamespace(choices=[], usage=None)
    client._client.chat.completions.parse.side_effect = openai.LengthFinishReasonError(
        completion=dummy_comp
    )
    with pytest.raises(ValueError, match="finish_reason=length"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0

    client._client.chat.completions.parse.side_effect = openai.ContentFilterFinishReasonError()
    with pytest.raises(ValueError, match="content_filter"):
        client._call_openai(
            model="gpt-4.1-mini",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
            temperature=0.0,
            strict_parse=True,
        )
    assert client._client.chat.completions.create.call_count == 0


def test_timeout_detection_does_not_misclassify_4xx_or_value_error() -> None:
    """메시지에 'timeout'이 포함된 400 BadRequestError/ValueError를 타임아웃 재시도로 오판하지 않는다."""
    req = httpx.Request("POST", "https://api.example.com/v1/chat")
    resp_400 = httpx.Response(400, request=req)
    oai_400 = openai.BadRequestError("invalid timeout parameter", response=resp_400, body=None)
    ant_400 = anthropic.BadRequestError("invalid timeout value", response=resp_400, body=None)
    val_err = ValueError("timeout config invalid")

    assert _is_timeout_exception(oai_400) is False
    assert _is_timeout_exception(ant_400) is False
    assert _is_timeout_exception(val_err) is False
    assert is_transient_error(oai_400) is False

    # generate_structured()에서도 재시도/TimeoutError 변환 없이 원본 400 예외를 즉시 전파
    client = MultiProviderStructuredClient(mock_mode=True, provider="openai")
    client.mock_mode = False
    client._client = MagicMock()
    client._client.chat.completions.parse.side_effect = oai_400
    with pytest.raises(openai.BadRequestError):
        client.generate_structured(
            model="gpt-4.1-mini",
            thinking_level="low",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
        )
    assert client._client.chat.completions.parse.call_count == 1


def test_anthropic_claude_3_0_uses_4096_max_tokens() -> None:
    """Claude 3.0 계열(haiku/opus/sonnet)은 API 상한 4096을 준수한다."""
    client = MultiProviderStructuredClient(mock_mode=True, provider="anthropic")
    client.mock_mode = False
    client._client = MagicMock()

    sample_eval = EvaluationReport(
        passed=True,
        overall_score=9.0,
        scores=RubricScores(faithfulness=9, citation=9, mcq_quality=9, coverage_and_schema=9),
        issues=[],
        feedback="ok",
    )
    client._client.messages.create.return_value = SimpleNamespace(
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", name="emit_structured_output", input=sample_eval.model_dump())],
        usage=SimpleNamespace(input_tokens=50, output_tokens=50),
    )
    client._call_anthropic(
        model="claude-3-haiku-20240307",
        system_instruction="sys",
        user_prompt="usr",
        response_schema=EvaluationReport,
        temperature=0.0,
    )
    assert client._client.messages.create.call_args.kwargs["max_tokens"] == 4096


def test_multi_pdf_cumulative_page_limit_and_control_char_empty_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """다중 PDF 누적 페이지 상한과 제어문자만 있는 빈 페이지의 pypdf 폴백/스캔 경고를 검증한다."""
    pdf1 = tmp_path / "part1.pdf"
    pdf2 = tmp_path / "part2.pdf"
    for p in (pdf1, pdf2):
        doc = pymupdf.open()
        for i in range(2):
            pg = doc.new_page()
            pg.insert_text((36, 72), f"{p.stem} page {i + 1}")
        doc.save(str(p))
        doc.close()

    with pytest.raises(ValueError, match="누적 페이지 수"):
        load_and_preprocess_files([pdf1, pdf2], max_pdf_pages=3)

    # 제어문자(\x00)만 추출된 이미지 페이지도 빈 페이지로 인식되어 스캔 경고가 발생해야 함
    scan_pdf = tmp_path / "ctrl_scan.pdf"
    _create_image_only_pdf(scan_pdf, num_pages=2, text_on_first_page="Chapter 1 Valid Text")
    original_get_text = pymupdf.Page.get_text

    def _ctrl_get_text(self, *args, **kwargs):
        if self.number == 1:
            return "\x00\x07"
        return original_get_text(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", _ctrl_get_text)
    warns: list[str] = []
    pages = load_and_preprocess_files([scan_pdf], warnings_out=warns)
    assert len(pages) == 1
    assert len(warns) == 1 and "이미지 전용 추정 1페이지" in warns[0]


def test_sanitize_filename_truncation_redact_secrets_and_exporter_numbering() -> None:
    """120자 절단 후 말미 점/공백 제거, default 예약어 방어, 시크릿 마스킹, TXT 순차 번호 출력을 검증한다."""
    no_dot = sanitize_filename("a" * 119 + ".12345")
    assert not no_dot.endswith(".") and not no_dot.endswith(" ")
    no_space_ext = sanitize_filename("a" * 119 + " b.pdf")
    assert no_space_ext.endswith(".pdf") and not no_space_ext[:-4].endswith(" ")
    assert sanitize_filename("!!!", default="CON") == "file_CON"

    raw_err = "GET https://api.example.com?key=AIzaSecret1234567890 failed with Bearer sk-proj-abcdef123456"
    redacted = redact_sensitive_text(raw_err, ["my-custom-secret-key"])
    assert "AIzaSecret1234567890" not in redacted
    assert "sk-proj-abcdef123456" not in redacted
    assert "***REDACTED***" in redacted

    dup_draft = _make_draft(overview="dup", answer_indices=[1, 2, 3, 4], mcq_ids=[1, 1, 1, 1])
    txt = render_study_guide_txt(
        lecture_title="테스트",
        source_files=["lecture.md"],
        draft=dup_draft,
        run_id="run_exp",
    )
    assert "문제 01." in txt and "문제 02." in txt and "문제 03." in txt and "문제 04." in txt
    assert "04번:" in txt


def test_apptest_requires_lecture_title_before_generation() -> None:
    """강의명이 비어 있거나 공백뿐이면 생성을 차단하고, 입력 시 정상 실행됨을 검증한다."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception

    title_input = next(t for t in at.text_input if "강의명" in t.label)
    assert title_input.value == ""

    # 빈 강의명으로 실행 시도 -> 경고 출력 및 미실행
    run_btn = next(b for b in at.button if "요점정리 및 예상문제 생성" in b.label)
    run_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert any("강의명을 입력해야" in w.value for w in at.warning)

    # 공백만 입력해도 차단
    title_input = next(t for t in at.text_input if "강의명" in t.label)
    title_input.set_value("   ")
    run_btn = next(b for b in at.button if "요점정리 및 예상문제 생성" in b.label)
    run_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert any("강의명을 입력해야" in w.value for w in at.warning)

    # 강의명 입력 후 실행 -> Mock 워크플로우 정상 완료
    title_input = next(t for t in at.text_input if "강의명" in t.label)
    title_input.set_value("운영체제 1~3장")
    run_btn = next(b for b in at.button if "요점정리 및 예상문제 생성" in b.label)
    run_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["last_result"] is not None
    assert at.session_state["last_result"]["lecture_title"] == "운영체제 1~3장"


def test_apptest_local_ai_model_mode() -> None:
    """로컬 AI 모델 모드에서는 런타임/URL/모델 선택 창 없이 최적 옵션이 자동 적용되고 생성 속도 창만 유지된다."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception

    # 로컬 AI 모델 모드로 전환
    at.sidebar.radio[0].set_value("로컬 AI 모델 모드").run(timeout=15)
    assert not at.exception

    # API 키 입력칸 및 런타임/서버 URL/로컬 모델 선택 창이 모두 제거됨
    assert not any("API_KEY" in t.label for t in at.sidebar.text_input)
    assert not any("로컬 서버 URL" in t.label for t in at.sidebar.text_input)
    assert len(at.sidebar.selectbox) == 0

    # 로컬 생성 속도 창은 유지되며, 최적 기본값(localhost:11434/v1, qwen2.5:7b)이 자동 적용됨
    speed_radio = at.sidebar.radio(key="local_speed_profile")
    assert speed_radio.value.startswith("초고속")
    assert any(
        "로컬 AI 모델 모드" in info.value
        and "http://localhost:11434/v1" in info.value
        and "qwen2.5:7b" in info.value
        and "초고속" in info.value
        for info in at.info
    )

    # 로컬 생성 속도 변경 시 상단 안내 배너가 동기화됨
    speed_radio.set_value("균형 (AI 검증 1회, 약 1.5~2분)").run(timeout=15)
    assert not at.exception
    assert any("균형" in info.value for info in at.info)


def test_local_fast_mode_timeout_and_context_compaction(tmp_path: Path) -> None:
    """로컬 서버 240초 타임아웃, 초고속 모드(extract/LLM verify 생략), 컨텍스트 압축을 검증한다."""
    from src.schemas import DocumentPage
    from src.workflow import _compact_context_for_local

    # 1) 로컬 루프백 클라이언트는 240초 타임아웃, 외부 호환 클라이언트는 60초 타임아웃
    local_client = MultiProviderStructuredClient(
        provider="openai_compatible",
        api_key="",
        base_url="http://localhost:11434/v1",
        mock_mode=False,
    )
    assert local_client._timeout_sec == 240.0
    assert local_client._is_local_compat is True

    # 2) 대용량 페이지 컨텍스트가 local_context_char_budget 이내로 전 구간 압축됨
    pages = [
        DocumentPage(
            source="big.pdf",
            page=i,
            section=f"Chapter {i}",
            raw_text=f"페이지 {i} 핵심 내용 " * 80,
            clean_text=f"페이지 {i} 핵심 내용 " * 80,
            token_count=300,
        )
        for i in range(1, 21)
    ]
    raw_big = "\n\n".join(f"### [big.pdf, p.{p.page}] 단원: {p.section}\n{p.clean_text}" for p in pages)
    compacted = _compact_context_for_local(pages, raw_big, max_chars=4_000)
    assert len(compacted) <= 4_100
    assert "[big.pdf, p.1]" in compacted
    assert "[big.pdf, p.20]" in compacted

    # 3) 초고속 로컬 모드(fast_local_mode=True, max_rounds=0)는 단원 추출·AI 검증을 생략하고 1회 초안 생성으로 완료
    md_path = save_uploaded_input(
        "fast_local_test",
        "lecture.md",
        b"# Ch1\nOS manages CPU and memory.\n# Ch2\nThreads share code, data, and heap.",
    )
    cfg = PipelineConfig(
        mock_mode=True,
        fast_local_mode=True,
        max_rounds=0,
        num_questions=5,
        num_choices=4,
    )
    runner = StudyGuideWorkflowRunner(config=cfg, api_key="")
    res = runner.run(lecture_title="로컬 초고속 테스트", input_files=[md_path], run_id="fast_local_test")
    assert res["draft"] is not None
    step_by_name = {log["step_name"]: log for log in res["step_logs"]}
    assert "생략" in step_by_name["extract_key_concepts"]["detail"]
    assert step_by_name["evaluate_quality"]["model"] == "programmatic-check"
    assert len(res["evaluation_history"]) == 1
    assert res["stop_reason"] in (
        "programmatic_check_passed",
        "programmatic_check_warning",
    )
    assert res["best_score"] is None
    assert res["evaluation"]["overall_score"] is None
    assert all(v is None for v in res["evaluation"]["scores"].values())


def test_local_fast_mode_never_fabricates_scores_and_flags_missing_citation_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """로컬 초고속 모드는 원문 대조 항목을 미평가(None/'미평가')로 두고, 출처 태그 누락 시 통과로 표시하지 않는다."""
    md_path = save_uploaded_input(
        "fast_local_eval_honesty",
        "lecture.md",
        b"# Ch1\nProcess vs Thread.\n# Ch2\nCPU Scheduling.",
    )
    cfg = PipelineConfig(
        mock_mode=True,
        fast_local_mode=True,
        max_rounds=0,
        num_questions=4,
        num_choices=4,
    )

    # 1) 모든 자동 검사 항목(문항 수, 보기 형식, 정답 분포, 출처 태그, 오답 해설) 통과 시:
    #    자동 검사만 통과로 기록되고, 원문 충실도·출처 정확성 등 루브릭 점수는 모두 None('미평가')이어야 함
    clean_draft = _make_draft(overview="CLEAN_FAST_DRAFT", answer_indices=[1, 2, 3, 4])
    runner_ok = StudyGuideWorkflowRunner(
        config=cfg,
        api_key="",
        checkpoint_manager=CheckpointManager(checkpoints_dir=tmp_path),
    )
    monkeypatch.setattr(
        runner_ok.client,
        "generate_structured",
        lambda **_: LLMCallResult(
            parsed=clean_draft,
            model="qwen2.5:7b",
            input_tokens=50,
            output_tokens=100,
            latency_sec=0.01,
        ),
    )
    res_ok = runner_ok.run(
        lecture_title="초고속 정상 초안",
        input_files=[md_path],
        run_id="run_20261203_130000_fastok",
    )
    ev_ok = res_ok["evaluation"]
    assert ev_ok["evaluation_mode"] == "programmatic_only"
    assert ev_ok["programmatic_passed"] is True
    assert ev_ok["passed"] is None
    assert ev_ok["overall_score"] is None
    assert ev_ok["scores"] == {
        "faithfulness": None,
        "citation": None,
        "mcq_quality": None,
        "coverage_and_schema": None,
    }
    assert res_ok["best_score"] is None
    assert res_ok["stop_reason"] == "programmatic_check_passed"

    # 히스토리 조회 시 best_score=None 이어도 예외 없이 조회됨
    hist = CheckpointManager(checkpoints_dir=tmp_path).list_history()
    assert len(hist) == 1
    assert hist[0]["best_score"] is None

    # 2) 문항 수·보기 형식·정답 분포는 정상이지만 출처 태그([파일명, p.XX])가 누락된 경우:
    #    절대 '통과'나 '출처 9점'으로 표시되면 안 되며, 자동 검사 '경고' 및 출처 정확성 '미평가'로 기록되어야 함
    missing_cit_draft = _make_draft(
        overview="MISSING_CITATION_DRAFT", answer_indices=[1, 2, 3, 4]
    )
    missing_cit_draft.mcqs[0].explanation = (
        "정답은 1번이며 나머지 선지는 오답이다 (출처 태그 없음)."
    )
    runner_warn = StudyGuideWorkflowRunner(
        config=cfg,
        api_key="",
        checkpoint_manager=CheckpointManager(checkpoints_dir=tmp_path),
    )
    monkeypatch.setattr(
        runner_warn.client,
        "generate_structured",
        lambda **_: LLMCallResult(
            parsed=missing_cit_draft,
            model="qwen2.5:7b",
            input_tokens=50,
            output_tokens=100,
            latency_sec=0.01,
        ),
    )
    res_warn = runner_warn.run(
        lecture_title="초고속 출처누락 초안",
        input_files=[md_path],
        run_id="run_20261203_130100_fastwarn",
    )
    ev_warn = res_warn["evaluation"]
    assert ev_warn["schema_valid"] is True
    assert ev_warn["answer_distribution_ok"] is True
    assert ev_warn["citation_tag_ok"] is False
    assert ev_warn["programmatic_passed"] is False
    assert ev_warn["passed"] is None
    assert ev_warn["overall_score"] is None
    assert ev_warn["scores"]["citation"] is None
    assert res_warn["stop_reason"] == "programmatic_check_warning"
    assert any("출처 태그" in iss for iss in ev_warn["issues"])
    eval_log = next(
        log for log in res_warn["step_logs"] if log["step_name"] == "evaluate_quality"
    )
    assert "자동 검사=경고" in eval_log["detail"]
    assert "원문 대조=미평가" in eval_log["detail"]

    # 3) Streamlit UI 렌더링 검증: 자동 확인 항목 통과/경고 분리 표시 및 원문 대조 항목 '미평가' 표시
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.session_state["last_result"] = res_ok
    at.run(timeout=15)
    assert not at.exception

    best_metric = next(m for m in at.metric if m.label == "최고 루브릭 점수")
    assert best_metric.value == "미평가"

    # at.table[0]=핵심 용어, at.table[1]=자동 확인 항목, at.table[2]=원문 대조 품질 항목
    auto_df_ok = at.table[1].value
    rubric_df_ok = at.table[2].value
    assert auto_df_ok.loc[0, "자동 검사 종합"] == "통과"
    assert auto_df_ok.loc[0, "출처 태그 표기"] == "통과"
    for col in ("루브릭 판정", "종합 점수", "원문 충실도", "출처 정확성", "객관식 품질", "단원 커버리지"):
        assert rubric_df_ok.loc[0, col] == "미평가"

    # 출처 태그 누락 결과 렌더링 시: 자동 검사 종합='경고', 출처 태그 표기='누락', 출처 정확성='미평가'
    at.session_state["last_result"] = res_warn
    at.run(timeout=15)
    assert not at.exception

    auto_df_warn = at.table[1].value
    rubric_df_warn = at.table[2].value
    assert auto_df_warn.loc[0, "자동 검사 종합"] == "경고"
    assert auto_df_warn.loc[0, "출처 태그 표기"] == "누락"
    assert rubric_df_warn.loc[0, "출처 정확성"] == "미평가"
    assert rubric_df_warn.loc[0, "원문 충실도"] == "미평가"


def _render_text_png_bytes(lines: list[str], *, width: int = 900, height: int = 420) -> bytes:
    """PyMuPDF로 텍스트를 그린 뒤 PNG 이미지 바이트로 래스터화한다 (텍스트 레이어 없는 슬라이드/삽입 이미지 생성용)."""
    tmp_doc = pymupdf.open()
    pg = tmp_doc.new_page(width=width, height=height)
    y = 70
    for line in lines:
        pg.insert_text((48, y), line, fontsize=28)
        y += 52
    png_bytes = pg.get_pixmap(alpha=False).tobytes("png")
    tmp_doc.close()
    return png_bytes


def test_pdf_image_slide_mixed_embedded_image_and_standalone_image_ocr(
    tmp_path: Path,
) -> None:
    """이미지 전용 슬라이드 PDF, 혼합 슬라이드 내 삽입 이미지, 단일 PNG 이미지에서 OCR로 텍스트를 추출한다."""
    from src.ocr import is_ocr_available

    if not is_ocr_available():
        pytest.skip("현재 환경에 사용 가능한 로컬 OCR 백엔드가 없습니다.")

    # 1) 1페이지는 이미지 전용 슬라이드(텍스트 레이어 0자), 2페이지는 제목 텍스트 + 대형 삽입 이미지인 혼합 PDF 생성
    slide1_png = _render_text_png_bytes(
        [
            "Chapter 1 Tokenization Basics",
            "Subword BPE merges frequent symbol pairs.",
        ]
    )
    embedded_png = _render_text_png_bytes(
        [
            "WordPiece maximizes likelihood score.",
            "Morphological analyzer extracts Korean nouns.",
        ]
    )

    mixed_pdf = tmp_path / "image_and_mixed_slides.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=900, height=500)
    p1.insert_image(pymupdf.Rect(0, 0, 900, 500), stream=slide1_png)

    p2 = doc.new_page(width=900, height=600)
    p2.insert_text((40, 50), "Chapter 2 Subword Comparison", fontsize=24)
    p2.insert_image(pymupdf.Rect(40, 90, 860, 520), stream=embedded_png)
    doc.save(str(mixed_pdf))
    doc.close()

    # 2) 단일 이미지 파일(.png) 생성
    standalone_png = tmp_path / "slide_extra.png"
    standalone_png.write_bytes(
        _render_text_png_bytes(["Standalone Slide Image", "Unicode NFC normalization keeps math."])
    )

    warns: list[str] = []
    pages = load_and_preprocess_files([mixed_pdf, standalone_png], warnings_out=warns)

    assert not warns
    assert len(pages) == 3
    assert "BPE" in pages[0].clean_text
    assert "Chapter 2 Subword Comparison" in pages[1].clean_text
    assert "WordPiece" in pages[1].clean_text
    assert pages[2].source == "slide_extra.png"
    assert "NFC" in pages[2].clean_text


def test_real_week02_mixed_image_pdf_extracts_all_44_pages() -> None:
    """실제 44페이지 혼합 이미지 강의 PDF(02_텍스트 전처리와 토큰화.pdf)가 있으면 44페이지 전량 추출을 검증한다."""
    from src.ocr import is_ocr_available

    sample_pdfs = sorted((PROJECT_ROOT / "workspace" / "inputs").glob("*/*02_*토큰화*.pdf"))
    if not sample_pdfs or not is_ocr_available():
        pytest.skip("샘플 44페이지 혼합 이미지 PDF 또는 OCR 백엔드가 없습니다.")

    warns: list[str] = []
    pages = load_and_preprocess_files([sample_pdfs[0]], warnings_out=warns)
    assert len(pages) == 44
    assert not warns
    merged_text = "\n".join(p.clean_text for p in pages)
    assert "Raw Data" in merged_text
    assert "BPE" in merged_text
    assert "WordPiece" in merged_text
