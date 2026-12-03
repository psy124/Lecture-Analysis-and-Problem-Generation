"""포터블 ZIP 배포본 생성기의 민감정보·로컬 데이터 제외 및 압축 해제 무결성 테스트."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from scripts.build_release import (
    DEFAULT_ARCHIVE_ROOT_NAME,
    build_release_package,
    verify_release_zip,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_build_release_excludes_secrets_caches_and_runtime_workspace(tmp_path: Path) -> None:
    """배포 ZIP에 .env 시크릿, .venv, .git, __pycache__, 사용자 업로드 파일이 절대 포함되지 않음을 검증한다."""
    staged_src = tmp_path / "source_repo"
    staged_src.mkdir()

    # 필수 프로젝트 구조 복제
    for fname in ("app.py", "run.bat", "run.sh", "requirements.txt", ".env.example", "README.md"):
        shutil.copy2(PROJECT_ROOT / fname, staged_src / fname)
    for dname in (".streamlit", "src", "scripts"):
        shutil.copytree(PROJECT_ROOT / dname, staged_src / dname)

    # 의도적으로 민감정보(.env), 가상환경, Git 메타데이터, 사용자 업로드 PDF 심기
    (staged_src / ".env").write_text("GEMINI_API_KEY=AIzaTopSecretLeakTest123456\n", encoding="utf-8")
    (staged_src / ".env.local").write_text("OPENAI_API_KEY=sk-proj-leaktest123456\n", encoding="utf-8")
    (staged_src / ".venv" / "Scripts").mkdir(parents=True)
    (staged_src / ".venv" / "Scripts" / "python.exe").write_bytes(b"fake")
    (staged_src / ".git").mkdir()
    (staged_src / ".git" / "config").write_text("[core]", encoding="utf-8")
    (staged_src / "src" / "__pycache__").mkdir(exist_ok=True)
    (staged_src / "src" / "__pycache__" / "leak.pyc").write_bytes(b"\x00\x01")
    (staged_src / "workspace" / "inputs" / "run_secret").mkdir(parents=True)
    (staged_src / "workspace" / "inputs" / "run_secret" / "private_exam.pdf").write_bytes(b"%PDF-1.4")
    (staged_src / "workspace" / "checkpoints").mkdir(parents=True)
    (staged_src / "workspace" / "checkpoints" / "run_secret.json").write_text("{}", encoding="utf-8")

    # run.sh에 의도적으로 CRLF를 섞어도 배포본에서는 LF + 0755 권한으로 정규화되어야 함
    (staged_src / "run.sh").write_bytes(
        (PROJECT_ROOT / "run.sh").read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    )

    out_zip = tmp_path / "out" / "release.zip"
    res = build_release_package(source_root=staged_src, output_zip=out_zip, include_tests=False)

    assert res.zip_path == out_zip
    assert res.zip_path.is_file()
    assert res.sha256_path.is_file()
    assert res.sha256 in res.sha256_path.read_text(encoding="utf-8")
    assert verify_release_zip(out_zip) == res.file_count

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        joined_names = "\n".join(names)
        assert f"{DEFAULT_ARCHIVE_ROOT_NAME}/.env.example" in names
        assert f"{DEFAULT_ARCHIVE_ROOT_NAME}/.env" not in names
        assert "private_exam.pdf" not in joined_names
        assert "run_secret" not in joined_names
        assert ".venv" not in joined_names
        assert "__pycache__" not in joined_names

        # 시크릿 문자열 전수 검사
        for member in names:
            assert b"AIzaTopSecretLeakTest123456" not in zf.read(member)
            assert b"sk-proj-leaktest123456" not in zf.read(member)

        # 압축 해제 후 독립 디렉터리 구조 검증
        unpack_dir = tmp_path / "unpacked"
        zf.extractall(unpack_dir)

    root = unpack_dir / DEFAULT_ARCHIVE_ROOT_NAME
    assert (root / "app.py").is_file()
    assert (root / "run.bat").is_file()
    assert (root / "run.sh").read_bytes().find(b"\r\n") == -1
    assert (root / "workspace" / "inputs" / ".gitkeep").is_file()
    assert list((root / "workspace" / "inputs").iterdir()) == [
        root / "workspace" / "inputs" / ".gitkeep"
    ]


def _stage_minimal_repo(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("app.py", "run.bat", "run.sh", "requirements.txt", ".env.example", "README.md"):
        shutil.copy2(PROJECT_ROOT / fname, dest / fname)
    for dname in (".streamlit", "src", "scripts"):
        shutil.copytree(PROJECT_ROOT / dname, dest / dname)
    return dest


def _create_fake_ollama_dir(dest: Path) -> Path:
    (dest / "lib" / "ollama" / "vulkan").mkdir(parents=True)
    (dest / "lib" / "ollama" / "cuda_v12").mkdir(parents=True)
    (dest / "lib" / "ollama" / "cuda_v13").mkdir(parents=True)
    (dest / "lib" / "ollama" / "rocm_v7_1").mkdir(parents=True)

    (dest / "ollama.exe").write_bytes(b"MZ-fake-ollama-cli")
    (dest / "ollama app.exe").write_bytes(b"MZ-fake-gui-app")
    (dest / "unins000.exe").write_bytes(b"MZ-fake-uninstaller")
    (dest / "lib" / "Ollama.lnk").write_bytes(b"fake-shortcut")
    (dest / "lib" / "ollama" / "ggml-cpu-x64.dll").write_bytes(b"cpu-dll")
    (dest / "lib" / "ollama" / "libllama.dll").write_bytes(b"llama-dll")
    (dest / "lib" / "ollama" / "vulkan" / "ggml-vulkan.dll").write_bytes(b"vulkan-dll")
    (dest / "lib" / "ollama" / "cuda_v12" / "ggml-cuda.dll").write_bytes(b"cuda12-dll")
    (dest / "lib" / "ollama" / "cuda_v13" / "ggml-cuda.dll").write_bytes(b"cuda13-dll")
    (dest / "lib" / "ollama" / "rocm_v7_1" / "ggml-hip.dll").write_bytes(b"rocm-dll")
    return dest


def test_build_release_bundles_lite_ollama_runtime_only(tmp_path: Path) -> None:
    """lite 모드는 CPU+Vulkan Ollama 런타임만 동봉하고 CUDA/ROCm/GUI/언인스톨러/바로가기는 제외한다."""
    staged_src = _stage_minimal_repo(tmp_path / "repo")
    fake_ollama = _create_fake_ollama_dir(tmp_path / "fake_ollama")

    lite_zip = tmp_path / "out" / "release-lite.zip"
    res = build_release_package(
        source_root=staged_src,
        output_zip=lite_zip,
        include_tests=False,
        ollama_bundle="lite",
        ollama_dir=fake_ollama,
    )

    assert res.ollama_bundle == "lite"
    assert res.ollama_file_count == 4  # ollama.exe + 2 cpu/llama dlls + 1 vulkan dll
    assert verify_release_zip(lite_zip, expect_ollama=True) == res.file_count

    with zipfile.ZipFile(lite_zip, "r") as zf:
        names = set(zf.namelist())
        prefix = f"{DEFAULT_ARCHIVE_ROOT_NAME}/runtime/ollama"
        assert f"{prefix}/ollama.exe" in names
        assert f"{prefix}/lib/ollama/ggml-cpu-x64.dll" in names
        assert f"{prefix}/lib/ollama/libllama.dll" in names
        assert f"{prefix}/lib/ollama/vulkan/ggml-vulkan.dll" in names

        # 대용량 GPU 백엔드 및 불필요 파일 제외 확인
        joined = "\n".join(names)
        assert "cuda_v12" not in joined
        assert "cuda_v13" not in joined
        assert "rocm_v7_1" not in joined
        assert "ollama app.exe" not in joined
        assert "unins000" not in joined
        assert ".lnk" not in joined

    # cuda12 모드는 cuda_v12만 추가 포함하고 cuda_v13/rocm은 제외
    cuda_zip = tmp_path / "out" / "release-cuda12.zip"
    cuda_res = build_release_package(
        source_root=staged_src,
        output_zip=cuda_zip,
        include_tests=False,
        ollama_bundle="cuda12",
        ollama_dir=fake_ollama,
    )
    assert cuda_res.ollama_file_count == 5
    with zipfile.ZipFile(cuda_zip, "r") as zf:
        joined_cuda = "\n".join(zf.namelist())
        assert "cuda_v12/ggml-cuda.dll" in joined_cuda
        assert "cuda_v13" not in joined_cuda
        assert "rocm_v7_1" not in joined_cuda
