"""다른 PC(Windows / macOS / Linux)에서 압축 해제 후 바로 실행할 수 있는 클린 포터블 ZIP 배포본 생성기.

보안 및 이식성 보장 항목:
- 로컬 .env(API 키), .venv, .git, __pycache__, 사용자 업로드 PDF/체크포인트/출력물/로그 완벽 제외
- workspace/{inputs,outputs,checkpoints,logs}/.gitkeep 빈 디렉터리 구조 보존
- Windows 배치 파일(*.bat) CRLF(\r\n) 정규화 및 Unix 셸 스크립트(*.sh) LF(\n) + 0755 실행 권한 부여
- 선택적 포터블 Ollama 런타임 동봉 (기본 CLI 모드: lite = CPU + Vulkan 경량 런타임)
- 생성 직후 아카이브 무결성·민감정보 유출 여부 자동 검증 및 SHA-256 체크섬 파일 생성
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE_ROOT_NAME = "Lecture-Study-Guide-Generator"
DEFAULT_OUTPUT_FILENAME = f"{DEFAULT_ARCHIVE_ROOT_NAME}-portable.zip"
OLLAMA_BUNDLE_REL_DIR = "runtime/ollama"
OllamaBundleMode = Literal["none", "lite", "cuda12", "full"]
_VALID_OLLAMA_MODES: tuple[str, ...] = ("none", "lite", "cuda12", "full")

# 배포본에 포함할 명시적 화이트리스트 경로 (루트 기준)
_ROOT_FILES = (
    "app.py",
    "run.bat",
    "run.sh",
    "build_release.bat",
    "requirements.txt",
    "requirements-full.txt",
    ".env.example",
    ".gitattributes",
    ".gitignore",
    "README.md",
)
_INCLUDED_DIRS = (
    ".streamlit",
    "src",
    "scripts",
)
_WORKSPACE_SUBDIRS = (
    "inputs",
    "outputs",
    "checkpoints",
    "logs",
)
_FORBIDDEN_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".ds_store",
    "thumbs.db",
}
_FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pyd", ".log", ".tmp", ".lnk"}


@dataclass(frozen=True)
class ReleaseBuildResult:
    """생성된 배포 ZIP 메타데이터."""

    zip_path: Path
    sha256_path: Path
    sha256: str
    file_count: int
    size_bytes: int
    ollama_bundle: OllamaBundleMode = "none"
    ollama_file_count: int = 0


def find_ollama_install_dir(explicit_dir: Path | None = None) -> Path | None:
    """배포본에 동봉할 로컬 Ollama 설치 디렉터리를 탐지한다."""
    if explicit_dir is not None:
        candidate = explicit_dir.expanduser().resolve()
        if (candidate / "ollama.exe").is_file() or (candidate / "ollama").is_file():
            return candidate
        return None

    which_exe = shutil.which("ollama")
    if which_exe:
        parent = Path(which_exe).resolve().parent
        if (parent / "ollama.exe").is_file() or (parent / "ollama").is_file():
            return parent

    if os.name == "nt":
        candidates: list[Path] = []
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(Path(local_app_data) / "Programs" / "Ollama")
        user_profile = os.environ.get("USERPROFILE", "").strip()
        if user_profile:
            candidates.append(Path(user_profile) / "AppData" / "Local" / "Programs" / "Ollama")
        for cand in candidates:
            if (cand / "ollama.exe").is_file():
                return cand.resolve()

    return None


def collect_ollama_bundle_files(
    ollama_dir: Path,
    *,
    mode: OllamaBundleMode = "lite",
) -> list[tuple[Path, str]]:
    """지정된 모드(lite/cuda12/full)에 따라 동봉할 포터블 Ollama 런타임 파일 목록을 수집한다."""
    if mode == "none":
        return []
    if mode not in _VALID_OLLAMA_MODES:
        raise ValueError(f"지원하지 않는 Ollama 번들 모드입니다: {mode!r}")

    base_dir = ollama_dir.resolve()
    exe_path = base_dir / "ollama.exe"
    if not exe_path.is_file():
        unix_exe = base_dir / "ollama"
        if unix_exe.is_file():
            exe_path = unix_exe
        else:
            raise FileNotFoundError(
                f"Ollama 실행 파일(ollama.exe)을 찾을 수 없습니다: {base_dir}"
            )

    collected: list[tuple[Path, str]] = [
        (exe_path, f"{OLLAMA_BUNDLE_REL_DIR}/{exe_path.name}")
    ]

    lib_ollama_dir = base_dir / "lib" / "ollama"
    if lib_ollama_dir.is_dir():
        for entry in sorted(lib_ollama_dir.iterdir()):
            name_lower = entry.name.lower()
            if entry.is_file():
                if entry.suffix.lower() in _FORBIDDEN_SUFFIXES:
                    continue
                if name_lower in _FORBIDDEN_NAMES:
                    continue
                collected.append((entry, f"{OLLAMA_BUNDLE_REL_DIR}/lib/ollama/{entry.name}"))
                continue

            if not entry.is_dir():
                continue

            include_dir = False
            if mode == "full":
                include_dir = True
            elif mode == "lite":
                include_dir = name_lower == "vulkan"
            elif mode == "cuda12":
                include_dir = name_lower == "vulkan" or name_lower.startswith("cuda_v12")

            if not include_dir:
                continue

            for sub_file in sorted(entry.rglob("*")):
                if not sub_file.is_file():
                    continue
                if sub_file.suffix.lower() in _FORBIDDEN_SUFFIXES:
                    continue
                if sub_file.name.lower() in _FORBIDDEN_NAMES:
                    continue
                rel_sub = sub_file.relative_to(base_dir).as_posix()
                collected.append((sub_file, f"{OLLAMA_BUNDLE_REL_DIR}/{rel_sub}"))

    return collected


def _normalize_line_endings(rel_posix: str, raw_bytes: bytes) -> bytes:
    """실행 환경과 무관하게 .bat은 CRLF, .sh는 LF로 줄바꿈을 정규화한다."""
    lower = rel_posix.lower()
    if lower.endswith(".bat"):
        text = raw_bytes.decode("utf-8")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        return normalized.encode("utf-8")
    if lower.endswith(".sh"):
        text = raw_bytes.decode("utf-8")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        return normalized.encode("utf-8")
    return raw_bytes


def _make_zip_info(arcname: str, *, is_executable: bool = False) -> zipfile.ZipInfo:
    """재현 가능하고 Unix 실행 권한(0755/0644)이 설정된 ZipInfo를 생성한다."""
    now_tuple = time.localtime()[:6]
    info = zipfile.ZipInfo(filename=arcname, date_time=now_tuple)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix 호환 권한 비트 기록 (Windows에서도 정상 압축 해제됨)
    unix_mode = 0o100755 if is_executable else 0o100644
    info.external_attr = unix_mode << 16
    return info


def collect_release_files(
    source_root: Path,
    *,
    include_tests: bool = True,
) -> list[tuple[Path, str]]:
    """배포본에 포함할 (실제파일경로, 루트기준상대경로POSIX) 목록을 수집한다."""
    collected: list[tuple[Path, str]] = []
    seen_rel: set[str] = set()

    for rel_name in _ROOT_FILES:
        candidate = source_root / rel_name
        if candidate.is_file():
            collected.append((candidate, rel_name))
            seen_rel.add(rel_name)

    target_dirs = list(_INCLUDED_DIRS) + (["tests"] if include_tests else [])
    for dir_name in target_dirs:
        base_dir = source_root / dir_name
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(source_root).parts
            if any(part == "__pycache__" or part.startswith(".pytest") for part in rel_parts):
                continue
            if path.name.lower() in _FORBIDDEN_NAMES:
                continue
            if path.suffix.lower() in _FORBIDDEN_SUFFIXES:
                continue
            if path.name.startswith(".env") and path.name != ".env.example":
                continue
            rel_posix = path.relative_to(source_root).as_posix()
            if rel_posix not in seen_rel:
                collected.append((path, rel_posix))
                seen_rel.add(rel_posix)

    return collected


def verify_release_zip(
    zip_path: Path,
    *,
    archive_root: str = DEFAULT_ARCHIVE_ROOT_NAME,
    expect_ollama: bool = False,
) -> int:
    """생성된 배포 ZIP에 민감정보·캐시·런타임 데이터가 없고 필수 실행 파일이 정상인지 검증한다."""
    required_entries = {
        f"{archive_root}/app.py",
        f"{archive_root}/run.bat",
        f"{archive_root}/run.sh",
        f"{archive_root}/requirements.txt",
        f"{archive_root}/.env.example",
        f"{archive_root}/.streamlit/config.toml",
        f"{archive_root}/src/workflow.py",
        f"{archive_root}/src/preprocess.py",
        f"{archive_root}/src/ocr.py",
        f"{archive_root}/workspace/inputs/.gitkeep",
        f"{archive_root}/workspace/outputs/.gitkeep",
        f"{archive_root}/workspace/checkpoints/.gitkeep",
        f"{archive_root}/workspace/logs/.gitkeep",
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"손상된 ZIP 엔트리가 감지되었습니다: {bad_member}")

        names = set(zf.namelist())
        missing = sorted(required_entries - names)
        if missing:
            raise RuntimeError(f"배포본에 필수 파일이 누락되었습니다: {missing}")

        if expect_ollama:
            has_ollama_exe = (
                f"{archive_root}/{OLLAMA_BUNDLE_REL_DIR}/ollama.exe" in names
                or f"{archive_root}/{OLLAMA_BUNDLE_REL_DIR}/ollama" in names
            )
            if not has_ollama_exe:
                raise RuntimeError(
                    f"배포본에 동봉 Ollama 실행 파일({OLLAMA_BUNDLE_REL_DIR}/ollama.exe)이 누락되었습니다."
                )

        for name in names:
            parts = Path(name).parts
            lower_parts = [p.lower() for p in parts]
            base_lower = Path(name).name.lower()

            if any(p in (".venv", "venv", ".git", "__pycache__", ".pytest_cache", "dist") for p in lower_parts):
                raise RuntimeError(f"제외 대상 디렉터리가 배포본에 포함되었습니다: {name}")
            if base_lower in _FORBIDDEN_NAMES or (
                base_lower.startswith(".env") and base_lower != ".env.example"
            ):
                raise RuntimeError(f"민감 설정 파일(.env 등)이 배포본에 포함되었습니다: {name}")
            if base_lower.startswith("unins000") or base_lower.endswith(".lnk"):
                raise RuntimeError(f"불필요한 설치/바로가기 파일이 배포본에 포함되었습니다: {name}")
            if len(parts) >= 3 and parts[1] == "workspace" and base_lower != ".gitkeep":
                raise RuntimeError(f"로컬 런타임 작업 파일이 배포본에 포함되었습니다: {name}")

        run_bat_bytes = zf.read(f"{archive_root}/run.bat")
        if b"\r\n" not in run_bat_bytes or b"\r\r\n" in run_bat_bytes:
            raise RuntimeError("run.bat 줄바꿈이 Windows CRLF 규격이 아닙니다.")

        run_sh_info = zf.getinfo(f"{archive_root}/run.sh")
        run_sh_bytes = zf.read(f"{archive_root}/run.sh")
        if b"\r\n" in run_sh_bytes:
            raise RuntimeError("run.sh에 CRLF(\\r\\n)가 포함되어 있어 macOS/Linux 실행이 실패할 수 있습니다.")
        unix_perm = (run_sh_info.external_attr >> 16) & 0o777
        if (unix_perm & 0o111) == 0:
            raise RuntimeError("run.sh에 Unix 실행 권한(chmod +x)이 설정되지 않았습니다.")

        return len(names)


def _compute_file_sha256(path: Path) -> str:
    """대용량 ZIP 파일도 메모리 부담 없이 SHA-256 해시를 계산한다."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_release_package(
    *,
    source_root: Path = PROJECT_ROOT,
    output_zip: Path | None = None,
    archive_root: str = DEFAULT_ARCHIVE_ROOT_NAME,
    include_tests: bool = True,
    ollama_bundle: OllamaBundleMode = "none",
    ollama_dir: Path | None = None,
) -> ReleaseBuildResult:
    """포터블 ZIP 배포 패키지와 SHA-256 체크섬 파일을 생성하고 무결성을 검증한다."""
    if ollama_bundle not in _VALID_OLLAMA_MODES:
        raise ValueError(f"지원하지 않는 Ollama 번들 모드입니다: {ollama_bundle!r}")

    dist_dir = source_root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    target_zip = (output_zip or (dist_dir / DEFAULT_OUTPUT_FILENAME)).resolve()
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    files = collect_release_files(source_root, include_tests=include_tests)
    ollama_files: list[tuple[Path, str]] = []
    if ollama_bundle != "none":
        resolved_ollama_dir = find_ollama_install_dir(ollama_dir)
        if resolved_ollama_dir is None:
            raise FileNotFoundError(
                "포터블 배포본에 포함할 로컬 Ollama 설치 경로를 찾지 못했습니다. "
                "Ollama를 설치하거나 --ollama-dir <경로>를 지정해 주세요 "
                "(Ollama 없이 빌드하려면 --ollama-bundle none)."
            )
        ollama_files = collect_ollama_bundle_files(resolved_ollama_dir, mode=ollama_bundle)

    tmp_zip = target_zip.with_suffix(".zip.tmp")

    with zipfile.ZipFile(
        tmp_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as zf:
        for file_path, rel_posix in files:
            raw_bytes = file_path.read_bytes()
            payload = _normalize_line_endings(rel_posix, raw_bytes)
            arcname = f"{archive_root}/{rel_posix}"
            is_exec = rel_posix.lower().endswith(".sh")
            zf.writestr(_make_zip_info(arcname, is_executable=is_exec), payload)

        for file_path, rel_posix in ollama_files:
            arcname = f"{archive_root}/{rel_posix}"
            is_exec = rel_posix.lower().endswith((".exe", "/ollama"))
            info = _make_zip_info(arcname, is_executable=is_exec)
            with file_path.open("rb") as src_fh, zf.open(info, "w") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)

        # 빈 workspace 하위 폴더 구조(.gitkeep) 강제 생성
        for sub in _WORKSPACE_SUBDIRS:
            arcname = f"{archive_root}/workspace/{sub}/.gitkeep"
            zf.writestr(_make_zip_info(arcname, is_executable=False), b"")

    tmp_zip.replace(target_zip)
    entry_count = verify_release_zip(
        target_zip,
        archive_root=archive_root,
        expect_ollama=(ollama_bundle != "none"),
    )

    digest = _compute_file_sha256(target_zip)
    sha256_path = target_zip.with_suffix(target_zip.suffix + ".sha256")
    sha256_path.write_text(f"{digest}  {target_zip.name}\n", encoding="utf-8")

    return ReleaseBuildResult(
        zip_path=target_zip,
        sha256_path=sha256_path,
        sha256=digest,
        file_count=entry_count,
        size_bytes=target_zip.stat().st_size,
        ollama_bundle=ollama_bundle,
        ollama_file_count=len(ollama_files),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="포터블 ZIP 배포 패키지 생성기")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"생성할 ZIP 파일 경로 (기본값: dist/{DEFAULT_OUTPUT_FILENAME})",
    )
    parser.add_argument(
        "--no-tests",
        action="store_true",
        help="tests/ 디렉터리를 배포본에서 제외",
    )
    parser.add_argument(
        "--ollama-bundle",
        choices=_VALID_OLLAMA_MODES,
        default="lite",
        help=(
            "포터블 Ollama 런타임 동봉 범위 "
            "(lite=CPU+Vulkan 기본값, cuda12=CPU+Vulkan+CUDA12, full=전체, none=미포함)"
        ),
    )
    parser.add_argument(
        "--ollama-dir",
        type=Path,
        default=None,
        help="Ollama 설치 디렉터리 수동 지정 (생략 시 시스템 설치 경로 자동 탐지)",
    )
    args = parser.parse_args()

    res = build_release_package(
        output_zip=args.output,
        include_tests=not args.no_tests,
        ollama_bundle=args.ollama_bundle,
        ollama_dir=args.ollama_dir,
    )
    size_mb = res.size_bytes / (1024.0 * 1024.0)
    size_label = f"{size_mb:,.2f} MB" if size_mb >= 1.0 else f"{res.size_bytes / 1024.0:,.1f} KB"
    print("============================================================")
    print("  Portable Release Package Built & Verified Successfully!")
    print("============================================================")
    print(f"  ZIP Path   : {res.zip_path}")
    print(f"  Size       : {size_label} ({res.file_count} files)")
    print(f"  Ollama     : {res.ollama_bundle} ({res.ollama_file_count} files)")
    print(f"  SHA-256    : {res.sha256}")
    print(f"  Checksum   : {res.sha256_path}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
