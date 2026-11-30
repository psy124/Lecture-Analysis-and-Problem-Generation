"""테스트 전용 워크스페이스 격리 픽스처 (프로덕션 workspace/ 오염 방지)."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.config as app_config


@pytest.fixture(autouse=True)
def _isolate_workspace_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """각 테스트의 입력·출력·체크포인트·로그 경로를 임시 디렉터리로 격리한다."""
    ws = tmp_path / "workspace"
    monkeypatch.setattr(app_config, "WORKSPACE_ROOT", ws)
    monkeypatch.setattr(app_config, "INPUTS_DIR", ws / "inputs")
    monkeypatch.setattr(app_config, "OUTPUTS_DIR", ws / "outputs")
    monkeypatch.setattr(app_config, "CHECKPOINTS_DIR", ws / "checkpoints")
    monkeypatch.setattr(app_config, "LOGS_DIR", ws / "logs")
