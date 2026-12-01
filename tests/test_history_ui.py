"""이전 생성 기록(히스토리) 조회·불러오기·삭제 및 Streamlit UI 연동 테스트."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.config as app_config
from src.harness import CheckpointManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_state(run_id: str, title: str, *, include_txt: bool = True) -> dict:
    return {
        "run_id": run_id,
        "lecture_title": title,
        "source_names": ["week01_nlp.pdf"],
        "context_strategy": "long_context",
        "best_score": 9.1,
        "stop_reason": "passed_rubric",
        "step_logs": [
            {
                "timestamp": "2026-12-01T12:00:00+00:00",
                "run_id": run_id,
                "step_name": "draft_summary_and_mcqs",
                "round_num": 0,
                "latency_sec": 1.2,
                "input_tokens": 500,
                "output_tokens": 800,
                "cost_usd": 0.0,
                "model": "qwen2.5:7b",
                "status": "ok",
                "detail": "초안 생성 완료",
            }
        ],
        "draft": {
            "overview": f"{title} 핵심 개관입니다.",
            "section_summaries": [
                {
                    "section_title": "1장 개요",
                    "summary_paragraph": "자연어처리와 생성형 AI 발전 흐름 요약 [week01_nlp.pdf, p.1].",
                    "bullet_points": ["핵심 요점 1 [week01_nlp.pdf, p.1]"],
                    "citations": [{"source": "week01_nlp.pdf", "page": 1}],
                }
            ],
            "glossary": [
                {
                    "term": "트랜스포머",
                    "definition": "자기주의 기반 신경망 구조",
                    "citation": {"source": "week01_nlp.pdf", "page": 2},
                }
            ],
            "misconceptions": [
                {
                    "misconception": "RNN이 병렬화에 더 유리하다.",
                    "correction": "트랜스포머가 시퀀스 병렬 처리에 유리하다.",
                    "citation": {"source": "week01_nlp.pdf", "page": 3},
                }
            ],
            "mcqs": [
                {
                    "id": 1,
                    "topic": "트랜스포머",
                    "difficulty": "중",
                    "question": "트랜스포머의 핵심 메커니즘으로 가장 적절한 것은?",
                    "choices": [
                        "순환 은닉 상태 전달",
                        "합성곱 커널 풀링",
                        "셀프 어텐션(Self-Attention)",
                        "최대 마진 초평면 분리",
                    ],
                    "answer_index": 3,
                    "explanation": "정답은 3번 셀프 어텐션이다 [week01_nlp.pdf, p.2]. 나머지는 오답이다.",
                    "citation": {"source": "week01_nlp.pdf", "page": 2},
                }
            ],
        },
        "output_txt": "샘플 TXT 본문" if include_txt else "",
        "output_path": "",
    }


def test_checkpoint_manager_history_filter_load_and_delete(tmp_path: Path):
    cm = CheckpointManager(checkpoints_dir=tmp_path)

    # 1) 완료된 사용자 실행 2건 + 미완료(draft 없음) 1건 + 테스트 실행 1건 저장
    cm.save(
        "run_20261201_100000_aaaaaa",
        _make_sample_state("run_20261201_100000_aaaaaa", "운영체제", include_txt=False),
        status="completed",
    )
    cm.save(
        "run_20261201_205500_bbbbbb",
        _make_sample_state("run_20261201_205500_bbbbbb", "지능시스템", include_txt=True),
        status="completed",
    )
    cm.save(
        "run_20261201_210000_broken",
        {"run_id": "run_20261201_210000_broken", "lecture_title": "중단됨", "draft": {}},
        status="in_progress",
    )
    cm.save(
        "test_internal_001",
        _make_sample_state("test_internal_001", "내부 테스트"),
        status="completed",
    )

    # 2) 기본 조회 시 draft 없는 실행과 test_ 실행은 제외되고 최신순 정렬
    history = cm.list_history()
    assert [h["run_id"] for h in history] == [
        "run_20261201_205500_bbbbbb",
        "run_20261201_100000_aaaaaa",
    ]
    assert history[0]["display_time"] == "2026-12-01 20:55"
    assert history[0]["model"] == "qwen2.5:7b"
    assert history[0]["num_questions"] == 1
    assert history[0]["num_choices"] == 4

    # 3) output_txt가 비어 있던 체크포인트도 불러오기 시 TXT 전문이 자동 복원됨
    loaded = cm.load_history_result("run_20261201_100000_aaaaaa")
    assert loaded["lecture_title"] == "운영체제"
    assert "[전공 시험 대비 요점정리 및 객관식 예상문제] 운영체제" in loaded["output_txt"]

    # 4) 삭제 후 목록에서 제거됨
    assert cm.delete_history("run_20261201_205500_bbbbbb") is True
    assert [h["run_id"] for h in cm.list_history()] == ["run_20261201_100000_aaaaaa"]


def test_apptest_history_load_and_delete_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """UI에서 이전 생성 기록을 선택해 4개 결과 탭으로 즉시 불러오고 삭제할 수 있다."""
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.setattr(app_config, "CHECKPOINTS_DIR", tmp_path)

    cm = CheckpointManager(checkpoints_dir=tmp_path)
    run_a = "run_20261201_190000_111111"
    run_b = "run_20261201_205500_222222"
    cm.save(run_a, _make_sample_state(run_a, "데이터베이스"), status="completed")
    cm.save(run_b, _make_sample_state(run_b, "지능시스템"), status="completed")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"] is None

    # 최신 기록(run_b: 지능시스템)이 기본 선택되어 있으며, 불러오기 클릭 시 즉시 결과 표시
    hist_select = at.selectbox(key="history_selected_run_id")
    assert hist_select.value == run_b

    at.button(key="btn_load_history").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"]["lecture_title"] == "지능시스템"
    assert any("저장된 기록을 불러왔습니다" in s.value and "지능시스템" in s.value for s in at.success)

    # 다른 기록(run_a: 데이터베이스) 선택 후 불러오기
    at.selectbox(key="history_selected_run_id").set_value(run_a).run(timeout=15)
    at.button(key="btn_load_history").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"]["lecture_title"] == "데이터베이스"

    # 현재 보고 있는 기록(run_a) 삭제 시 화면 결과도 깔끔히 초기화되고 1건만 남음
    at.button(key="btn_delete_history").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert [h["run_id"] for h in cm.list_history()] == [run_b]

    # 전체 초기화 클릭 시 모든 기록이 비워짐
    at.button(key="btn_clear_all_history").click().run(timeout=15)
    assert not at.exception
    assert cm.list_history() == []
