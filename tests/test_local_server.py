"""로컬 Ollama 서버 자동 실행 유틸리티 및 런처 연동 테스트."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import local_server
from src.llm_client import (
    LOCAL_OLLAMA_NUM_CTX,
    MultiProviderStructuredClient,
    _build_ollama_native_chat_url,
    is_transient_error,
)
from src.schemas import EvaluationReport, RubricScores, StudyGuideDraft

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
    assert popen_mock.call_args.kwargs["env"]["OLLAMA_CONTEXT_LENGTH"] == "16384"


def test_ensure_ollama_running_not_installed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.setattr(local_server, "is_ollama_running", lambda **_: False)
    monkeypatch.setattr(local_server, "find_ollama_executable", lambda: None)

    res = local_server.ensure_ollama_running()
    assert res.status == "not_installed"
    assert res.is_ready is False


def test_find_ollama_executable_falls_back_to_bundled_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """시스템에 Ollama가 설치되어 있지 않으면 배포본 동봉(runtime/ollama/) 실행 파일을 자동 탐지한다."""
    monkeypatch.setattr(local_server.shutil, "which", lambda _: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty_local"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "empty_profile"))

    bundled_dir = tmp_path / "runtime" / "ollama"
    bundled_dir.mkdir(parents=True)
    exe_name = "ollama.exe" if local_server.os.name == "nt" else "ollama"
    bundled_exe = bundled_dir / exe_name
    bundled_exe.write_bytes(b"fake-ollama")

    found = local_server.find_ollama_executable(project_root=tmp_path)
    assert found == str(bundled_exe.resolve())
    assert local_server._is_bundled_ollama_path(found, project_root=tmp_path) is True


def test_ensure_ollama_running_enables_vulkan_for_lite_bundled_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """CPU+Vulkan 경량 번들 런타임 실행 시 OLLAMA_VULKAN=1과 실행 디렉터리(cwd)를 자동 설정한다."""
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.delenv("OLLAMA_VULKAN", raising=False)

    bundled_dir = tmp_path / "runtime" / "ollama"
    (bundled_dir / "lib" / "ollama" / "vulkan").mkdir(parents=True)
    exe_path = bundled_dir / "ollama.exe"
    exe_path.write_bytes(b"fake-ollama")

    health_checks = iter([False, True])
    monkeypatch.setattr(local_server, "is_ollama_running", lambda **_: next(health_checks, True))
    monkeypatch.setattr(local_server, "find_ollama_executable", lambda: str(exe_path))
    popen_mock = MagicMock()
    monkeypatch.setattr(local_server.subprocess, "Popen", popen_mock)

    res = local_server.ensure_ollama_running(wait_timeout_sec=2.0, poll_interval_sec=0.05)
    assert res.status == "started"
    assert popen_mock.call_args.kwargs["env"]["OLLAMA_VULKAN"] == "1"
    assert popen_mock.call_args.kwargs["cwd"] == str(bundled_dir)


def test_launchers_invoke_local_server_module():
    run_bat = (PROJECT_ROOT / "run.bat").read_text(encoding="utf-8")
    run_sh = (PROJECT_ROOT / "run.sh").read_text(encoding="utf-8")
    assert "-m src.local_server" in run_bat
    assert "-m src.local_server" in run_sh
    # 기존 .venv 인터프리터 확인이 시스템 python 탐색(where python / command -v python3)보다 먼저 수행되어야 함
    assert run_bat.index(r'.venv\Scripts\python.exe') < run_bat.index("where python")
    assert run_sh.index(".venv/bin/python") < run_sh.index("command -v python3")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd.exe 배치 스크립트 전용 검증")
def test_run_bat_runs_with_existing_venv_even_without_system_python_in_path(tmp_path: Path):
    """시스템 PATH에 python/py가 없어도 기존 .venv\\Scripts\\python.exe가 정상이면 run.bat이 종료되지 않고 실행된다."""
    import subprocess
    import venv

    raw_bat = (PROJECT_ROOT / "run.bat").read_text(encoding="utf-8")
    # 테스트 중 브라우저 오픈 및 대화형 pause 대기만 제거하고 나머지 배치 분기 로직은 그대로 검증
    test_bat_lines = [
        line
        for line in raw_bat.splitlines()
        if "webbrowser.open" not in line and line.strip().lower() != "pause"
    ]
    test_bat = tmp_path / "run.bat"
    test_bat.write_bytes(("\r\n".join(test_bat_lines) + "\r\n").encode("utf-8"))

    system32 = Path(r"C:\Windows\System32")
    minimal_env = {
        "SystemRoot": r"C:\Windows",
        "COMSPEC": str(system32 / "cmd.exe"),
        "PATH": str(system32),
    }

    # 1) .venv도 없고 PATH에 python/py도 없으면 Python 미설치 오류(exit 1) 반환
    no_venv_proc = subprocess.run(
        [str(system32 / "cmd.exe"), "/c", str(test_bat)],
        cwd=str(tmp_path),
        env=minimal_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert no_venv_proc.returncode == 1
    assert "[ERROR] Python is not installed" in no_venv_proc.stdout

    # 2) 정상 .venv가 존재하면 PATH에 python/py가 전혀 없어도 .venv 인터프리터로 끝까지 실행(exit 0)
    venv.EnvBuilder(with_pip=False).create(tmp_path / ".venv")
    (tmp_path / ".venv" / ".deps_installed").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "local_server.py").write_text(
        'print("MOCK_LOCAL_SERVER_OK")\n', encoding="utf-8"
    )
    (tmp_path / "streamlit.py").write_text(
        'print("MOCK_STREAMLIT_OK")\n', encoding="utf-8"
    )

    ok_proc = subprocess.run(
        [str(system32 / "cmd.exe"), "/c", str(test_bat)],
        cwd=str(tmp_path),
        env=minimal_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + "\n" + ok_proc.stderr
    assert "[ERROR] Python is not installed" not in ok_proc.stdout
    assert "MOCK_LOCAL_SERVER_OK" in ok_proc.stdout
    assert "MOCK_STREAMLIT_OK" in ok_proc.stdout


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
    assert (
        client._client.chat.completions.create.call_args.kwargs["extra_body"]["options"]["num_ctx"]
        == LOCAL_OLLAMA_NUM_CTX
        == 16384
    )
    assert in_tok == 200
    assert out_tok == 100


def test_local_ollama_passes_num_ctx_16384_and_remote_omits_it():
    """로컬 호출 시 num_ctx=16384를 전달하고, 원격 호환 API 및 비지원 로컬 서버 폴백도 안전히 동작한다."""
    sample_eval = EvaluationReport(
        passed=True,
        overall_score=9.0,
        scores=RubricScores(faithfulness=9, citation=9, mcq_quality=9, coverage_and_schema=9),
        issues=[],
        feedback="통과",
    )

    def _ok_resp():
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=sample_eval.model_dump_json(), refusal=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=40),
        )

    # 1) 비-Ollama 로컬 서버(LM Studio 등)가 extra_body(num_ctx)를 거부해도 자동 제거 후 성공
    lms_client = MultiProviderStructuredClient(
        provider="openai_compatible",
        api_key="",
        base_url="http://localhost:1234/v1",
        mock_mode=True,
    )
    lms_client.mock_mode = False
    lms_client._client = MagicMock()
    captured_kwargs: list[dict] = []

    def _lms_side_effect(**kwargs):
        captured_kwargs.append(dict(kwargs))
        if "extra_body" in kwargs:
            raise RuntimeError("400 Bad Request: Unknown field 'num_ctx'")
        return _ok_resp()

    lms_client._client.chat.completions.create.side_effect = _lms_side_effect
    parsed, _, _ = lms_client._call_openai(
        model="qwen2.5:7b",
        system_instruction="sys",
        user_prompt="usr",
        response_schema=EvaluationReport,
        temperature=0.2,
        strict_parse=False,
    )
    assert parsed.passed is True
    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["extra_body"] == {"options": {"num_ctx": 16384}, "num_ctx": 16384}
    assert "extra_body" not in captured_kwargs[1]

    # 2) 원격 OpenAI 호환 API(OpenRouter 등)에는 로컬 전용 num_ctx 옵션을 붙이지 않음
    remote_client = MultiProviderStructuredClient(
        provider="openai_compatible",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        mock_mode=True,
    )
    remote_client.mock_mode = False
    remote_client._client = MagicMock()
    remote_client._client.chat.completions.create.return_value = _ok_resp()
    remote_client._call_openai(
        model="openai/gpt-4.1-mini",
        system_instruction="sys",
        user_prompt="usr",
        response_schema=EvaluationReport,
        temperature=0.2,
        strict_parse=False,
    )
    assert "extra_body" not in remote_client._client.chat.completions.create.call_args.kwargs


def test_local_ollama_native_api_chat_sends_options_num_ctx_16384(monkeypatch: pytest.MonkeyPatch):
    """실제 로컬 Ollama(localhost:11434/v1) 호출 시 /api/chat으로 options.num_ctx=16384가 전달된다."""
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    assert _build_ollama_native_chat_url("http://localhost:11434/v1") == "http://localhost:11434/api/chat"
    assert _build_ollama_native_chat_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434/api/chat"
    assert _build_ollama_native_chat_url("http://localhost:1234/v1") is None
    assert _build_ollama_native_chat_url("https://openrouter.ai/api/v1") is None

    client = MultiProviderStructuredClient(
        provider="openai_compatible",
        api_key="",
        base_url="http://localhost:11434/v1",
        mock_mode=False,
    )
    sample_eval = EvaluationReport(
        passed=True,
        overall_score=9.2,
        scores=RubricScores(faithfulness=9, citation=9, mcq_quality=9, coverage_and_schema=9),
        issues=[],
        feedback="정상",
    )

    post_mock = MagicMock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": sample_eval.model_dump_json()},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 512,
                "eval_count": 128,
            },
            text="",
        )
    )
    monkeypatch.setattr(client._http_client, "post", post_mock)

    res = client.generate_structured(
        model="qwen2.5:7b",
        thinking_level="low",
        system_instruction="시스템 지침",
        user_prompt="긴 강의안 본문",
        response_schema=EvaluationReport,
        temperature=0.25,
    )
    assert res.parsed.passed is True
    assert res.input_tokens == 512
    assert res.output_tokens == 128

    post_mock.assert_called_once()
    called_url = post_mock.call_args.args[0]
    called_json = post_mock.call_args.kwargs["json"]
    assert called_url == "http://localhost:11434/api/chat"
    assert called_json["stream"] is False
    assert called_json["format"] == "json"
    assert called_json["options"]["num_ctx"] == 16384
    assert called_json["options"]["temperature"] == 0.25

    # 미설치 모델 404 응답은 비재시도 오류로 즉시 전달
    post_mock.reset_mock()
    post_mock.return_value = SimpleNamespace(
        status_code=404,
        json=lambda: {"error": "model 'missing:7b' not found"},
        text='{"error":"model \'missing:7b\' not found"}',
    )
    with pytest.raises(RuntimeError, match="missing:7b") as exc_info:
        client.generate_structured(
            model="missing:7b",
            thinking_level="low",
            system_instruction="sys",
            user_prompt="usr",
            response_schema=EvaluationReport,
        )
    assert is_transient_error(exc_info.value) is False
    assert post_mock.call_count == 1
    client._http_client.close()


