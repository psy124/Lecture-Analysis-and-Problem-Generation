"""로컬 모델 미설치 시 기본 모델 자동 다운로드(ollama pull) 테스트."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from src import local_server
from src.config import LOCAL_RECOMMENDED_MODELS


class _FakeOllama:
    """/api/tags · /api/pull 만 흉내 내는 인프로세스 가짜 Ollama 서버."""

    def __init__(self, installed: list[str], *, pull_error: str | None = None) -> None:
        self.installed = list(installed)
        self.pull_error = pull_error
        self.pull_requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # 테스트 출력 억제
                pass

            def do_GET(self) -> None:
                if self.path != "/api/tags":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps({"models": [{"name": n} for n in fake.installed]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length) or b"{}")
                fake.pull_requests.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                events: list[dict[str, Any]] = [{"status": "pulling manifest"}]
                if fake.pull_error:
                    events.append({"error": fake.pull_error})
                else:
                    events += [
                        {"status": "pulling abc", "total": 1000, "completed": 250},
                        {"status": "pulling abc", "total": 1000, "completed": 1000},
                        {"status": "verifying sha256 digest"},
                        {"status": "success"},
                    ]
                    fake.installed.append(req["model"])
                for ev in events:
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self.server.server_address[1]
        self.tags_url = f"http://127.0.0.1:{port}/api/tags"
        self.pull_url = f"http://127.0.0.1:{port}/api/pull"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeOllama":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(autouse=True)
def _local_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "false")
    monkeypatch.delenv("ALLOW_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_AUTO_PULL", raising=False)


def test_model_tag_normalization():
    assert local_server.is_ollama_model_installed("qwen2.5:7b", ["qwen2.5:7b"]) is True
    assert local_server.is_ollama_model_installed("llama3", ["llama3:latest"]) is True
    assert local_server.is_ollama_model_installed("qwen2.5:7b", ["qwen2.5:14b"]) is False


def test_pulls_default_model_when_no_chat_model_installed():
    """임베딩 모델만 있고 채팅 모델이 없으면 기본 모델을 진행률과 함께 자동 다운로드한다."""
    default_model = LOCAL_RECOMMENDED_MODELS[0]
    progress: list[local_server.OllamaPullProgress] = []
    with _FakeOllama(["nomic-embed-text:latest"]) as fake:
        res = local_server.ensure_default_model_if_none_installed(
            progress_cb=progress.append, health_url=fake.tags_url, pull_url=fake.pull_url
        )
        assert res.status == "pulled"
        assert res.is_ready is True
        assert res.model == default_model
        assert fake.pull_requests == [{"model": default_model, "stream": True}]
        assert any(p.fraction == pytest.approx(0.25) for p in progress)
        assert progress[-1].status == "success"

        # 두 번째 호출은 이미 설치되어 있으므로 다시 받지 않음
        res2 = local_server.ensure_default_model_if_none_installed(
            health_url=fake.tags_url, pull_url=fake.pull_url
        )
        assert res2.status == "already_installed"
        assert len(fake.pull_requests) == 1


def test_does_not_pull_when_other_chat_model_exists():
    with _FakeOllama(["gemma3:12b"]) as fake:
        res = local_server.ensure_default_model_if_none_installed(
            health_url=fake.tags_url, pull_url=fake.pull_url
        )
        assert res.status == "already_installed"
        assert res.model == "gemma3:12b"
        assert fake.pull_requests == []


def test_pull_error_disabled_and_policy_paths(monkeypatch: pytest.MonkeyPatch):
    with _FakeOllama([], pull_error="pull model manifest: file does not exist") as fake:
        res = local_server.ensure_ollama_model_available(
            "qwen2.5:7b", health_url=fake.tags_url, pull_url=fake.pull_url
        )
        assert res.status == "failed"
        assert "file does not exist" in res.message

        monkeypatch.setenv("OLLAMA_AUTO_PULL", "false")
        res_disabled = local_server.ensure_ollama_model_available(
            "qwen2.5:7b", health_url=fake.tags_url, pull_url=fake.pull_url
        )
        assert res_disabled.status == "disabled"
        assert "ollama pull qwen2.5:7b" in res_disabled.message
        assert len(fake.pull_requests) == 1

    monkeypatch.setenv("OLLAMA_AUTO_PULL", "true")
    monkeypatch.setenv("EXTERNAL_DEPLOYMENT", "true")
    assert local_server.ensure_ollama_model_available("qwen2.5:7b").status == "skipped_policy"

    # 잘못된 모델 이름은 요청 없이 거부
    assert local_server.pull_ollama_model("bad name; rm -rf").status == "invalid_model"


def test_server_unavailable_returns_without_pull():
    res = local_server.ensure_ollama_model_available(
        "qwen2.5:7b",
        health_url="http://127.0.0.1:9/api/tags",
        pull_url="http://127.0.0.1:9/api/pull",
    )
    assert res.status == "server_unavailable"


def test_resolve_settings_flags_missing_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        local_server,
        "_fetch_json_no_proxy",
        lambda url, timeout_sec=1.5: {"models": []} if "11434" in url else None,
    )
    cfg = local_server.resolve_optimal_local_settings(probe_live=True)
    assert cfg.runtime_label == "Ollama"
    assert cfg.server_reachable is True
    assert cfg.needs_model_download is True
    assert cfg.model == LOCAL_RECOMMENDED_MODELS[0]


def test_launcher_main_auto_pulls_when_no_models(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(
        local_server,
        "ensure_ollama_running",
        lambda **_: local_server.OllamaEnsureResult(status="already_running", message="ok"),
    )
    monkeypatch.setattr(local_server, "list_installed_ollama_models", lambda **_: [])
    calls: list[str] = []

    def _fake_ensure_default(**_):
        calls.append("pull")
        return local_server.OllamaPullResult(status="pulled", message="done", model="qwen2.5:7b")

    monkeypatch.setattr(local_server, "ensure_default_model_if_none_installed", _fake_ensure_default)
    assert local_server.main() == 0
    assert calls == ["pull"]
    assert "Model ready: qwen2.5:7b" in capsys.readouterr().out
