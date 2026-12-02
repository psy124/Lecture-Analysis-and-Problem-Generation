"""백엔드 전처리, Hybrid RAG(RRF), 보안 화이트리스트, LangGraph 워크플로우, Budget/HardStop/Resume 단위·통합 테스트."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from src.config import PipelineConfig, detect_provider_from_api_key
from src.harness import (
    CheckpointManager,
    resolve_input_path,
    resolve_output_txt_path,
    save_uploaded_input,
)
from src.llm_client import (
    MultiProviderStructuredClient,
    extract_json_object_text,
    is_transient_error,
)
from src.preprocess import (
    extract_keywords,
    load_and_preprocess_files,
    minimal_clean_text,
    split_korean_sentences,
)
from src.retriever import (
    build_chunks,
    decide_context_strategy,
    reciprocal_rank_fusion,
    select_section_evidence_with_hybrid_rag,
)
from src.schemas import StudyGuideDraft
from src.workflow import StudyGuideWorkflowRunner


SAMPLE_MD_CONTENT = """# 1장. 데이터베이스 트랜잭션

트랜잭션은 원자성(Atomicity), 일관성(Consistency), 고립성(Isolation), 지속성(Durability)의 ACID 속성을 보장해야 한다.
원자성은 트랜잭션 연산이 모두 반영되거나 전혀 반영되지 않는 All-or-Nothing 원칙을 의미한다.

# 2장. 동시성 제어와 2PL

2단계 잠금 규약(2PL)은 확장 단계와 축소 단계를 분리해 충돌 직렬 가능성(Conflict Serializability)을 보장한다.
단, 2PL을 적용하더라도 교착상태(Deadlock)는 발생할 수 있으므로 대기 그래프(Wait-for Graph) 탐지나 타임스탬프 기법이 필요하다.
"""


def test_minimal_clean_preserves_math_code_and_normalizes_nfc() -> None:
    """NFC 정규화, 제어문자 제거, 3회 이상 연속 줄바꿈 축소 및 수식·코드 보존을 검증한다."""
    decomposed = unicodedata.normalize("NFD", "알고리즘")
    raw = f"{decomposed}\x00\x07 복잡도: O(n log n)\r\n\r\n\r\n\r\ndef fib(n): return n <= 1"
    cleaned = minimal_clean_text(raw)

    assert unicodedata.is_normalized("NFC", cleaned)
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "O(n log n)" in cleaned
    assert "def fib(n): return n <= 1" in cleaned


def test_sentence_split_and_keyword_extraction() -> None:
    """한국어 문장 분리와 명사/전문용어 키워드 추출 동작을 검증한다."""
    text = "트랜잭션은 ACID 속성을 보장한다. 동시성 제어에는 2PL 규약이 사용된다."
    sents = split_korean_sentences(text)
    keywords = extract_keywords(text)

    assert len(sents) >= 2
    assert any("ACID" in kw or "트랜잭션" in kw for kw in keywords)


def test_security_path_whitelisting() -> None:
    """최소 권한 원칙: workspace/inputs 읽기 전용 및 workspace/outputs .txt 쓰기 전용 화이트리스트 검증."""
    with pytest.raises(PermissionError):
        resolve_input_path(Path("C:/Windows/System32/drivers/etc/hosts"))

    with pytest.raises(PermissionError):
        resolve_output_txt_path("../escape.txt")

    with pytest.raises(PermissionError):
        resolve_output_txt_path("malicious.py")

    valid_out = resolve_output_txt_path("valid_study_guide.txt")
    assert valid_out.suffix == ".txt"
    assert valid_out.parent.name == "outputs"


def test_context_strategy_routing_and_hybrid_rag() -> None:
    """토큰 임계치 기준 Long Context vs Hybrid RAG 자동 분기 및 RRF 결합을 검증한다."""
    input_path = save_uploaded_input(
        "test_rag_run", "db_lecture.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    pages = load_and_preprocess_files([input_path])

    # 1) 임계치가 충분하면 Long Context 선택
    cfg_long = PipelineConfig(mock_mode=True, long_context_token_threshold=10_000)
    strategy_long, _ = decide_context_strategy(pages, cfg_long)
    assert strategy_long == "long_context"

    # 2) 임계치를 낮추면 Hybrid RAG 자동 분기
    cfg_rag = PipelineConfig(
        mock_mode=True,
        long_context_token_threshold=10,
        chunk_size_tokens=80,
        chunk_overlap_ratio=0.15,
    )
    strategy_rag, _ = decide_context_strategy(pages, cfg_rag)
    assert strategy_rag == "hybrid_rag"

    chunks = build_chunks(pages, chunk_size_tokens=80, overlap_ratio=0.15)
    assert len(chunks) >= 2

    fused = reciprocal_rank_fusion([0, 1, 2], [2, 0, 1], k=60)
    assert fused[0][0] == 0  # 두 순위 모두 상위인 문서 0이 1위

    rag_chunks, sec_evidence, ctx_text = select_section_evidence_with_hybrid_rag(
        pages, cfg_rag
    )
    assert len(rag_chunks) >= 2
    assert len(sec_evidence) >= 2
    assert "[db_lecture.md, p." in ctx_text


def test_retry_policy_classification() -> None:
    """429/503/timeout만 일시적 오류로 분류하고 400/401/403/ValueError는 즉시 중단함을 검증한다."""
    assert is_transient_error(TimeoutError("request timed out")) is True
    assert is_transient_error(RuntimeError("HTTP 429 RESOURCE_EXHAUSTED")) is True
    assert is_transient_error(RuntimeError("503 Service Unavailable")) is True
    assert is_transient_error(ValueError("invalid schema")) is False
    assert is_transient_error(PermissionError("403 PERMISSION_DENIED")) is False
    assert is_transient_error(RuntimeError("401 API_KEY_INVALID")) is False


def test_full_mock_workflow_end_to_end() -> None:
    """Mock 모드에서 전체 LangGraph(Sectioning + Evaluator-Optimizer + TXT 출력 + JSONL 로그)를 검증한다."""
    run_id = "test_e2e_mock_001"
    input_path = save_uploaded_input(
        run_id, "db_week05.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    config = PipelineConfig(
        mock_mode=True,
        num_questions=6,
        num_choices=4,
        max_rounds=3,
        recursion_limit=20,
    )
    runner = StudyGuideWorkflowRunner(config=config)
    final_state = runner.run(
        lecture_title="데이터베이스 트랜잭션",
        input_files=[input_path],
        run_id=run_id,
    )

    # Evaluator-Optimizer 루프 검증 (Round 0 편향 -> improve_draft -> Round 1 통과)
    assert final_state["stop_reason"] == "passed_rubric"
    assert final_state["round_num"] >= 1
    assert len(final_state["evaluation_history"]) >= 2
    assert final_state["evaluation"]["passed"] is True

    # 100% 객관식 스키마 검증
    draft = StudyGuideDraft.model_validate(final_state["draft"])
    assert len(draft.mcqs) == 6
    for mcq in draft.mcqs:
        assert len(mcq.choices) == 4
        assert 1 <= mcq.answer_index <= 4
        assert mcq.citation.source == "db_week05.md"

    # UTF-8 .txt 출력 및 레이아웃 5단 구조 검증
    out_path = Path(final_state["output_path"])
    assert out_path.exists()
    txt = out_path.read_text(encoding="utf-8")
    assert "[1. 강의 자료 요약 정리]" in txt
    assert all(s.summary_paragraph.strip() for s in draft.section_summaries)
    assert "[2. 시험 대비 핵심 용어 정리]" in txt
    assert "[3. 객관식 예상문제 (자가 테스트용)]" in txt
    assert "[4. 정답 및 상세 해설]" in txt

    # JSONL 관측성 로그 및 민감정보 미노출 검증
    log_path = Path(final_state["log_path"])
    assert log_path.exists()
    log_lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(log_lines) >= 5
    assert all("api_key" not in row for row in log_lines)


def test_budget_guardrail_graceful_degradation() -> None:
    """토큰 예산 한도 초과 시 크래시 없이 Graceful Degradation으로 최선 결과를 안전 반환하는지 검증한다."""
    run_id = "test_budget_guard_001"
    input_path = save_uploaded_input(
        run_id, "db_budget.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    config = PipelineConfig(
        mock_mode=True,
        num_questions=5,
        num_choices=4,
        max_tokens=100,  # 의도적으로 매우 낮은 토큰 한도 설정
        max_rounds=3,
    )
    runner = StudyGuideWorkflowRunner(config=config)
    final_state = runner.run(
        lecture_title="예산 가드레일 테스트",
        input_files=[input_path],
        run_id=run_id,
    )

    assert final_state["stop_reason"] == "budget_tokens_exceeded"
    assert Path(final_state["output_path"]).exists()
    draft = StudyGuideDraft.model_validate(final_state["draft"])
    assert len(draft.mcqs) == 5


def test_checkpoint_resume_from_middle_node() -> None:
    """중간 노드(extract_key_concepts)에서 중단된 체크포인트를 이어서 끝까지 완료하는지 검증한다."""
    run_id = "test_resume_001"
    input_path = save_uploaded_input(
        run_id, "db_resume.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    pages = load_and_preprocess_files([input_path])

    cp_manager = CheckpointManager()
    partial_state = {
        "run_id": run_id,
        "lecture_title": "재개 테스트 강의",
        "input_files": [str(input_path)],
        "source_names": ["db_resume.md"],
        "pages": [p.model_dump() for p in pages],
        "chunks": [],
        "section_evidence": {},
        "context_strategy": "long_context",
        "total_input_tokens": sum(p.token_count for p in pages),
        "context_text": "\n".join(f"### [{p.source}, p.{p.page}]\n{p.clean_text}" for p in pages),
        "section_concepts": [],
        "draft": {},
        "best_draft": {},
        "best_score": -1.0,
        "evaluation": {},
        "evaluation_history": [],
        "round_num": 0,
        "steps": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost_usd": 0.0,
        "step_logs": [],
        "output_txt": "",
        "output_path": "",
        "log_path": "",
        "checkpoint_path": "",
        "last_completed_node": "ingest_and_preprocess",
        "stop_reason": "",
        "error_message": "",
    }
    cp_manager.save(run_id, partial_state, status="in_progress")

    config = PipelineConfig(mock_mode=True, num_questions=5, num_choices=5, max_rounds=3)
    runner = StudyGuideWorkflowRunner(config=config, checkpoint_manager=cp_manager)
    resumed = runner.resume(run_id)

    assert resumed["stop_reason"] == "passed_rubric"
    assert resumed["last_completed_node"] == "export_txt"
    draft = StudyGuideDraft.model_validate(resumed["draft"])
    assert len(draft.mcqs) == 5
    assert all(len(mcq.choices) == 5 for mcq in draft.mcqs)


def test_resume_after_pre_draft_budget_exhaustion_continues_generation() -> None:
    """초안 생성 전 예산 소진으로 폴백 문항이 export_txt까지 저장된 뒤에도 예산을 늘려 재개하면 중단 단계부터 이어서 생성한다."""
    run_id = "test_resume_budget_pre_draft"
    input_path = save_uploaded_input(
        run_id, "db_budget_resume.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    cp_manager = CheckpointManager()

    # 1) 낮은 토큰 예산으로 실행 -> extract_key_concepts 완료 후 draft_summary_and_mcqs에서 예산 소진
    low_budget_cfg = PipelineConfig(
        mock_mode=True,
        num_questions=5,
        num_choices=4,
        max_tokens=100,
        max_rounds=3,
    )
    first_state = StudyGuideWorkflowRunner(
        config=low_budget_cfg, checkpoint_manager=cp_manager
    ).run(
        lecture_title="예산 재개 테스트",
        input_files=[input_path],
        run_id=run_id,
    )

    assert first_state["stop_reason"] == "budget_tokens_exceeded"
    assert first_state["last_completed_node"] == "export_txt"
    assert first_state["budget_interrupted_node"] == "draft_summary_and_mcqs"
    assert any(
        "기본 선택지" in ch
        for mcq in first_state["draft"]["mcqs"]
        for ch in mcq["choices"]
    )
    cp_meta = next(c for c in cp_manager.list_checkpoints() if c["run_id"] == run_id)
    assert cp_meta["budget_interrupted_node"] == "draft_summary_and_mcqs"

    # 2) 예산을 늘리지 않고 재개해도 중단 단계(draft_summary_and_mcqs)가 유실되지 않음
    still_low_state = StudyGuideWorkflowRunner(
        config=low_budget_cfg, checkpoint_manager=cp_manager
    ).resume(run_id)
    assert still_low_state["stop_reason"] == "budget_tokens_exceeded"
    assert still_low_state["budget_interrupted_node"] == "draft_summary_and_mcqs"

    # 3) 예산을 늘려 재개 -> 전처리/단원추출 재실행 없이 draft_summary_and_mcqs부터 이어서 생성·검증 완료
    prev_log_len = len(still_low_state["step_logs"])
    expanded_cfg = PipelineConfig(
        mock_mode=True,
        num_questions=5,
        num_choices=4,
        max_tokens=120_000,
        max_rounds=3,
    )
    resumed = StudyGuideWorkflowRunner(
        config=expanded_cfg, checkpoint_manager=cp_manager
    ).resume(run_id)

    new_steps = [entry["step_name"] for entry in resumed["step_logs"][prev_log_len:]]
    assert new_steps[0] == "draft_summary_and_mcqs"
    assert "ingest_and_preprocess" not in new_steps
    assert "extract_key_concepts" not in new_steps
    assert resumed["stop_reason"] == "passed_rubric"
    assert resumed["budget_interrupted_node"] == ""
    assert resumed["last_completed_node"] == "export_txt"

    final_draft = StudyGuideDraft.model_validate(resumed["draft"])
    assert len(final_draft.mcqs) == 5
    assert not any(
        "기본 선택지" in ch for mcq in final_draft.mcqs for ch in mcq.choices
    )
    exported_txt = Path(resumed["output_path"]).read_text(encoding="utf-8")
    assert "기본 선택지" not in exported_txt

    # 4) 정상 완료된 뒤 다시 resume 호출 시에는 기존 결과만 다시 내보냄
    post_complete_len = len(resumed["step_logs"])
    re_exported = StudyGuideWorkflowRunner(
        config=expanded_cfg, checkpoint_manager=cp_manager
    ).resume(run_id)
    assert [
        e["step_name"] for e in re_exported["step_logs"][post_complete_len:]
    ] == ["export_txt"]


def test_stepwise_budget_resume_across_extract_evaluate_and_improve() -> None:
    """단원 추출·품질 검증·초안 개선 각 단계에서 예산 중단 후 단계별로 예산을 늘려 재개할 수 있음을 검증한다."""
    run_id = "test_resume_budget_all_stages"
    input_path = save_uploaded_input(
        run_id, "db_stages.md", SAMPLE_MD_CONTENT.encode("utf-8")
    )
    cp_manager = CheckpointManager()

    def _cfg(max_steps: int) -> PipelineConfig:
        return PipelineConfig(
            mock_mode=True,
            num_questions=5,
            num_choices=4,
            max_steps=max_steps,
            max_rounds=3,
        )

    # max_steps=1: ingest_and_preprocess(1) 완료 후 extract_key_concepts에서 중단
    s1 = StudyGuideWorkflowRunner(config=_cfg(1), checkpoint_manager=cp_manager).run(
        lecture_title="단계별 예산 재개",
        input_files=[input_path],
        run_id=run_id,
    )
    assert s1["stop_reason"] == "budget_steps_exceeded"
    assert s1["last_completed_node"] == "export_txt"
    assert s1["budget_interrupted_node"] == "extract_key_concepts"
    assert s1["section_concepts"] == []

    # max_steps=2: extract_key_concepts(2) 실행 완료 후 draft_summary_and_mcqs에서 중단
    s2 = StudyGuideWorkflowRunner(config=_cfg(2), checkpoint_manager=cp_manager).resume(run_id)
    assert s2["stop_reason"] == "budget_steps_exceeded"
    assert s2["budget_interrupted_node"] == "draft_summary_and_mcqs"
    assert len(s2["section_concepts"]) >= 2

    # max_steps=3: draft_summary_and_mcqs(3) 실행 완료 후 evaluate_quality에서 중단
    s3 = StudyGuideWorkflowRunner(config=_cfg(3), checkpoint_manager=cp_manager).resume(run_id)
    assert s3["stop_reason"] == "budget_steps_exceeded"
    assert s3["budget_interrupted_node"] == "evaluate_quality"
    assert not any(
        "기본 선택지" in ch for mcq in s3["draft"]["mcqs"] for ch in mcq["choices"]
    )

    # max_steps=4: Round 0 evaluate_quality(4, 미통과) 완료 후 improve_draft 진입 전 중단
    s4 = StudyGuideWorkflowRunner(config=_cfg(4), checkpoint_manager=cp_manager).resume(run_id)
    assert s4["stop_reason"] == "budget_steps_exceeded"
    assert s4["budget_interrupted_node"] == "improve_draft"
    assert len(s4["evaluation_history"]) == 1
    assert s4["evaluation_history"][0]["passed"] is False

    # max_steps=5: Round 1 improve_draft(5) 완료 후 Round 1 evaluate_quality에서 중단
    # (export_txt는 기존 best_draft(Round 0)를 내보내지만, 미검증 개선본 D1은 resume_draft로 보존되어야 함)
    s5 = StudyGuideWorkflowRunner(config=_cfg(5), checkpoint_manager=cp_manager).resume(run_id)
    assert s5["stop_reason"] == "budget_steps_exceeded"
    assert s5["budget_interrupted_node"] == "evaluate_quality"
    assert s5["round_num"] == 1

    # max_steps=10: 보존된 Round 1 개선 초안(D1)을 evaluate_quality(6)에서 검증해 최종 통과
    prev_len = len(s5["step_logs"])
    s6 = StudyGuideWorkflowRunner(config=_cfg(10), checkpoint_manager=cp_manager).resume(run_id)
    tail_steps = [e["step_name"] for e in s6["step_logs"][prev_len:]]
    assert tail_steps == ["evaluate_quality", "export_txt"]
    assert s6["stop_reason"] == "passed_rubric"
    assert s6["budget_interrupted_node"] == ""
    assert s6["evaluation"]["passed"] is True
    assert len(s6["evaluation_history"]) == 2


def test_multi_provider_key_detection_and_validation() -> None:
    """멀티 제공사(Gemini/OpenAI/Claude/OpenAI 호환) 키 자동 감지, JSON 추출 및 초기화 검증을 확인한다."""
    assert detect_provider_from_api_key("AIzaSyTestKey123") == "gemini"
    assert detect_provider_from_api_key("sk-ant-api03-test") == "anthropic"
    assert detect_provider_from_api_key("sk-or-v1-test") == "openai_compatible"
    assert detect_provider_from_api_key("gsk_test123") == "openai_compatible"
    assert detect_provider_from_api_key("sk-proj-test123") == "openai"

    # 코드 펜스/설명 포함 응답에서 순수 JSON 추출 검증
    wrapped = '설명 텍스트\n```json\n{"key": "value", "num": 1}\n```\n끝'
    assert json.loads(extract_json_object_text(wrapped)) == {"key": "value", "num": 1}

    # 제공사별 필수 인증/URL 검증
    with pytest.raises(PermissionError):
        MultiProviderStructuredClient(api_key="", mock_mode=False, provider="openai")

    with pytest.raises(PermissionError):
        MultiProviderStructuredClient(api_key="", mock_mode=False, provider="anthropic")

    with pytest.raises(ValueError):
        MultiProviderStructuredClient(
            api_key="sk-or-test", mock_mode=False, provider="openai_compatible", base_url=""
        )

    # 로컬 Ollama(localhost)는 API 키 없이 초기화 가능
    local_client = MultiProviderStructuredClient(
        api_key="",
        mock_mode=False,
        provider="openai_compatible",
        base_url="http://localhost:11434/v1",
    )
    assert local_client.provider == "openai_compatible"
    assert local_client.base_url == "http://localhost:11434/v1"
