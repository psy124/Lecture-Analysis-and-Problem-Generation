"""로컬 Ollama 서버 자동 실행 유틸리티 및 런처 연동 테스트."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src import local_server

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
