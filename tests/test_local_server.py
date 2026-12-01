"""로컬 Ollama 서버 자동 실행 유틸리티 및 런처 연동 테스트."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import local_server
from src.llm_client import MultiProviderStructuredClient
from src.schemas import StudyGuideDraft

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_is_ollama_default_url():
    assert local_server.is_ollama_default_url("http://localhost:11434/v1") is True
    assert local_server.is_ollama_default_url("http://127.0.0.1:11434/v1") is True
    assert local_server.is_ollama_default_url("http://[::1]:11434/v1") is True
    assert local_server.is_ollama_default_url("http://localhost:1234/v1") is False
    assert local_server.is_ollama_default_url("https://openrouter.ai/api/v1") is False
    assert local_server.is_ollama_default_url("") is False


def test_ensure_ollama_running_skips_in_external_deployment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "true")
    monkeypatch.delenv("ALLOW_LOCAL_BASE_URL", raising=False)
    popen_mock = MagicMock()
    monkeypatch.setattr(local_server.subprocess, "Popen", popen_mock)

    res = local_server.ensure_ollama_running()
    assert res.status == "skipped_policy"
    assert res.is_ready is False
    popen_mock.assert_not_called()


def test_ensure_ollama_running_already_running(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.setattr(local_server, "is_ollama_running", lambda **_: True)
    popen_mock = MagicMock()
    monkeypatch.setattr(local_server.subprocess, "Popen", popen_mock)

    res = local_server.ensure_ollama_running()
    assert res.status == "already_running"
    assert res.is_ready is True
    popen_mock.assert_not_called()


def test_ensure_ollama_running_starts_when_down(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    health_checks = iter([False, False, True])
    monkeypatch.setattr(local_server, "is_ollama_running", lambda **_: next(health_checks, True))
    monkeypatch.setattr(local_server, "find_ollama_executable", lambda: "C:/Ollama/ollama.exe")
    popen_mock = MagicMock()
    monkeypatch.setattr(local_server.subprocess, "Popen", popen_mock)

    res = local_server.ensure_ollama_running(wait_timeout_sec=2.0, poll_interval_sec=0.05)
    assert res.status == "started"
    assert res.is_ready is True
    assert res.executable == "C:/Ollama/ollama.exe"
    popen_mock.assert_called_once()
    assert popen_mock.call_args[0][0] == ["C:/Ollama/ollama.exe", "serve"]


def test_ensure_ollama_running_not_installed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.setattr(local_server, "is_ollama_running", lambda **_: False)
    monkeypatch.setattr(local_server, "find_ollama_executable", lambda: None)

    res = local_server.ensure_ollama_running()
    assert res.status == "not_installed"
    assert res.is_ready is False


def test_launchers_invoke_local_server_module():
    run_bat = (PROJECT_ROOT / "run.bat").read_text(encoding="utf-8")
    run_sh = (PROJECT_ROOT / "run.sh").read_text(encoding="utf-8")
    assert "-m src.local_server" in run_bat
    assert "-m src.local_server" in run_sh


def test_pick_optimal_local_model_and_auto_resolve(monkeypatch: pytest.MonkeyPatch):
    assert local_server.pick_optimal_local_model(["nomic-embed-text", "gemma3:12b", "qwen2.5:7b"]) == "qwen2.5:7b"
    assert local_server.pick_optimal_local_model(["nomic-embed-text", "llama3.1:8b"]) == "llama3.1:8b"

    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.setattr(
        local_server,
        "_fetch_json_no_proxy",
        lambda url, timeout_sec=1.5: (
            {"models": [{"name": "nomic-embed-text"}, {"name": "gemma3:12b"}]}
            if "11434" in url
            else None
        ),
    )
    cfg = local_server.resolve_optimal_local_settings(probe_live=True)
    assert cfg.runtime_label == "Ollama"
    assert cfg.base_url == "http://localhost:11434/v1"
    assert cfg.model == "gemma3:12b"


def test_openai_compatible_auto_repairs_true_false_choices_validation_error():
    """로컬 모델이 choices=['True', 'False']로 검증 실패해도 자동 수정 재시도로 정상 복구한다."""
    client = MultiProviderStructuredClient(
        provider="openai_compatible",
        api_key="",
        base_url="http://localhost:11434/v1",
        mock_mode=True,
    )
    client.mock_mode = False
    client._client = MagicMock()

    bad_payload = {
        "overview": "개관입니다.",
        "section_summaries": [
            {
                "section_title": "1장",
                "summary_paragraph": "핵심 내용 [lec.pdf, p.1].",
                "bullet_points": ["요점 1 [lec.pdf, p.1]"],
                "citations": [{"source": "lec.pdf", "page": 1}],
            }
        ],
        "glossary": [
            {"term": "프로세스", "definition": "실행 중인 프로그램", "citation": {"source": "lec.pdf", "page": 1}}
        ],
        "misconceptions": [
            {
                "misconception": "오개념",
                "correction": "정정",
                "citation": {"source": "lec.pdf", "page": 1},
            }
        ],
        "mcqs": [
            {
                "id": 1,
                "topic": "1장",
                "difficulty": "medium",
                "question": "스레드는 스택을 공유하는가?",
                "choices": ["True", "False"],
                "answer_index": 2,
                "explanation": "오답입니다 [lec.pdf, p.1].",
                "citation": {"source": "lec.pdf", "page": 1},
            }
        ],
    }

    fixed_payload = json.loads(json.dumps(bad_payload))
    fixed_payload["mcqs"][0]["choices"] = [
        "코드 영역만 독립 유지한다",
        "데이터 영역만 독립 유지한다",
        "스택과 레지스터를 스레드별로 독립 유지한다",
        "힙 영역을 스레드별로 독립 유지한다",
    ]
    fixed_payload["mcqs"][0]["answer_index"] = 3

    def _make_resp(payload: dict):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), refusal=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )

    client._client.chat.completions.create.side_effect = [
        _make_resp(bad_payload),
        _make_resp(fixed_payload),
    ]

    parsed, in_tok, out_tok = client._call_openai(
        model="qwen2.5:7b",
        system_instruction="sys",
        user_prompt="usr",
        response_schema=StudyGuideDraft,
        temperature=0.2,
        strict_parse=False,
    )
    assert isinstance(parsed, StudyGuideDraft)
    assert len(parsed.mcqs[0].choices) == 4
    assert parsed.mcqs[0].difficulty == "중"  # 'medium' -> '중' 정규화 확인
    assert client._client.chat.completions.create.call_count == 2
    assert in_tok == 200
    assert out_tok == 100

