"""PDF 슬라이드·삽입 이미지 및 이미지 파일용 오프라인 일괄 OCR 엔진.

우선순위:
1. Windows 환경: Windows 내장 WinRT Windows.Media.Ocr 우선 (한국어·영어 네이티브 인식, 무설치 즉시 동작)
2. pytesseract + tesseract CLI (설치된 경우 — macOS/Linux/Windows 공통 kor+eng 인식)
3. rapidocr_onnxruntime (설치된 경우 — 보조 ONNX OCR 백엔드)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from PIL import Image

# Decompression Bomb 방어 (최대 약 8,000 x 8,000 픽셀 허용)
_MAX_DECODE_PIXELS = 64_000_000
# Windows.Media.Ocr 최대 허용 변 길이(4096) 여유 안전 상한
_OCR_MAX_SIDE_PX = 3600
_OCR_MIN_SIDE_PX = 48

_RAPIDOCR_ENGINE = None
_RAPIDOCR_CHECKED = False
_WIN_OCR_AVAILABLE: bool | None = None

_WINDOWS_BATCH_OCR_PS1 = r"""
param([string]$ManifestPath)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapPixelFormat, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null

$engine = $null
foreach ($tag in @('ko', 'ko-KR')) {
    try {
        $lang = New-Object Windows.Globalization.Language($tag)
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
        if ($engine -ne $null) { break }
    } catch {}
}
if ($engine -eq $null) {
    try {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    } catch {}
}
if ($engine -eq $null) {
    foreach ($tag in @('en-US', 'en')) {
        try {
            $lang = New-Object Windows.Globalization.Language($tag)
            $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
            if ($engine -ne $null) { break }
        } catch {}
    }
}
if ($engine -eq $null) {
    $avail = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($avail -and $avail.Count -gt 0) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($avail[0])
    }
}
if ($engine -eq $null) {
    Write-Output "{}"
    exit 0
}

$paths = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($paths -is [string]) { $paths = @($paths) }

$out = @{}
foreach ($p in $paths) {
    $pathStr = [string]$p
    if (-not (Test-Path -LiteralPath $pathStr)) {
        $out[$pathStr] = ""
        continue
    }
    $fs = $null
    $stream = $null
    try {
        $fs = [System.IO.File]::OpenRead($pathStr)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        if ($bitmap.BitmapPixelFormat -ne [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8) {
            $bitmap = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert($bitmap, [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8)
        }
        $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $lines = New-Object System.Collections.Generic.List[string]
        foreach ($ln in $res.Lines) {
            if ($ln.Text) {
                [void]$lines.Add($ln.Text)
            }
        }
        $out[$pathStr] = ($lines -join "`n")
    } catch {
        $out[$pathStr] = ""
    } finally {
        if ($stream -ne $null) { $stream.Dispose() }
        if ($fs -ne $null) { $fs.Dispose() }
    }
}
$out | ConvertTo-Json -Compress -Depth 3
"""


def _get_rapidocr_engine():
    """설치된 경우 RapidOCR 인스턴스를 지연 초기화한다."""
    global _RAPIDOCR_ENGINE, _RAPIDOCR_CHECKED
    if not _RAPIDOCR_CHECKED:
        _RAPIDOCR_CHECKED = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _RAPIDOCR_ENGINE = RapidOCR()
        except Exception:
            _RAPIDOCR_ENGINE = None
    return _RAPIDOCR_ENGINE


def _has_tesseract() -> bool:
    """pytesseract 패키지 및 tesseract 실행 파일 존재 여부를 반환한다."""
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # type: ignore # noqa: F401

        return True
    except Exception:
        return False


def _find_powershell_exe() -> str | None:
    """Windows PowerShell 5.1(WinRT 호환) 실행 파일 경로를 반환한다."""
    if sys.platform != "win32":
        return None
    sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
    candidate = Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("powershell")


def is_ocr_available() -> bool:
    """현재 실행 환경에서 사용 가능한 로컬 OCR 백엔드가 있는지 확인한다."""
    global _WIN_OCR_AVAILABLE
    if os.getenv("DISABLE_PDF_OCR", "").strip().lower() in ("1", "true", "yes"):
        return False
    if _get_rapidocr_engine() is not None:
        return True
    if _has_tesseract():
        return True
    if sys.platform == "win32":
        if _WIN_OCR_AVAILABLE is None:
            _WIN_OCR_AVAILABLE = _find_powershell_exe() is not None
        return _WIN_OCR_AVAILABLE
    return False


def prepare_image_for_ocr(src_path: Path, dst_path: Path) -> bool:
    """임의의 이미지 파일을 OCR 안전 해상도·RGB 배경으로 정규화하여 저장한다.

    투명(RGBA/LA/P) 배경은 흰색 배경에 합성하여 어두운 글자가 검은 배경에 묻히는 현상을 방지한다.
    """
    old_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = _MAX_DECODE_PIXELS
    try:
        with Image.open(src_path) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return False
            if w * h > _MAX_DECODE_PIXELS:
                raise ValueError(
                    f"이미지 해상도({w}x{h})가 허용 상한을 초과했습니다: {src_path.name}"
                )

            # 투명 채널이 있는 이미지는 흰색 배경 위에 합성
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
                white_bg.paste(rgba, mask=rgba.split()[3])
                rgb = white_bg
            else:
                rgb = im.convert("RGB")

            rw, rh = rgb.size
            long_side = max(rw, rh)
            short_side = min(rw, rh)

            # 너무 작은 이미지는 업스케일, 너무 큰 이미지는 OCR 상한 이내로 다운스케일
            scale = 1.0
            if long_side > _OCR_MAX_SIDE_PX:
                scale = _OCR_MAX_SIDE_PX / float(long_side)
            elif long_side < 900 and short_side >= 16:
                scale = min(2.0, 1400.0 / float(long_side))
            if short_side * scale < _OCR_MIN_SIDE_PX:
                scale = max(scale, _OCR_MIN_SIDE_PX / float(max(1, short_side)))

            if abs(scale - 1.0) > 0.05:
                new_w = min(_OCR_MAX_SIDE_PX, max(_OCR_MIN_SIDE_PX, int(round(rw * scale))))
                new_h = min(_OCR_MAX_SIDE_PX, max(_OCR_MIN_SIDE_PX, int(round(rh * scale))))
                rgb = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

            rgb.save(dst_path, format="JPEG", quality=93)
            return True
    finally:
        Image.MAX_IMAGE_PIXELS = old_max


def _ocr_with_rapidocr(engine, image_paths: Sequence[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in image_paths:
        key = str(path)
        try:
            result, _ = engine(key)
            if not result:
                out[key] = ""
                continue
            lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
            out[key] = "\n".join(lines)
        except Exception:
            out[key] = ""
    return out


def _ocr_with_tesseract(image_paths: Sequence[Path]) -> dict[str, str]:
    import pytesseract  # type: ignore

    out: dict[str, str] = {}
    lang = "kor+eng"
    for idx, path in enumerate(image_paths):
        key = str(path)
        try:
            with Image.open(path) as im:
                try:
                    text = pytesseract.image_to_string(im, lang=lang)
                except Exception:
                    if idx == 0:
                        lang = "eng"
                    text = pytesseract.image_to_string(im, lang="eng")
            out[key] = (text or "").strip()
        except Exception:
            out[key] = ""
    return out


def _ocr_with_windows_media(image_paths: Sequence[Path]) -> dict[str, str]:
    ps_exe = _find_powershell_exe()
    if not ps_exe or not image_paths:
        return {str(p): "" for p in image_paths}

    str_paths = [str(p) for p in image_paths]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    timeout_sec = min(180.0, max(30.0, 2.5 * len(str_paths)))

    with tempfile.TemporaryDirectory(prefix="win_ocr_") as tmp:
        tdir = Path(tmp)
        manifest_path = tdir / "manifest.json"
        script_path = tdir / "batch_ocr.ps1"
        manifest_path.write_text(json.dumps(str_paths, ensure_ascii=False), encoding="utf-8")
        script_path.write_text(_WINDOWS_BATCH_OCR_PS1, encoding="utf-8-sig")

        try:
            proc = subprocess.run(
                [
                    ps_exe,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script_path),
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                creationflags=creationflags,
            )
        except Exception:
            return {p: "" for p in str_paths}

        if proc.returncode != 0 or not proc.stdout.strip():
            return {p: "" for p in str_paths}

        raw_stdout = proc.stdout.strip()
        json_start = raw_stdout.find("{")
        if json_start > 0:
            raw_stdout = raw_stdout[json_start:]
        try:
            parsed = json.loads(raw_stdout)
        except Exception:
            return {p: "" for p in str_paths}

        if not isinstance(parsed, dict):
            return {p: "" for p in str_paths}
        return {p: str(parsed.get(p) or "").strip() for p in str_paths}


def ocr_image_files(image_paths: Sequence[Path]) -> dict[str, str]:
    """여러 이미지 파일에서 텍스트를 일괄 OCR 추출해 {경로문자열: 추출텍스트} 사전을 반환한다."""
    if not image_paths or not is_ocr_available():
        return {str(p): "" for p in image_paths}

    # Windows에서는 추가 설치 없이 한국어·영어를 동시에 정확히 인식하는 내장 Windows.Media.Ocr 우선 사용
    if sys.platform == "win32" and _find_powershell_exe() is not None:
        win_res = _ocr_with_windows_media(image_paths)
        if any(v.strip() for v in win_res.values()):
            return win_res

    if _has_tesseract():
        return _ocr_with_tesseract(image_paths)

    rapid_engine = _get_rapidocr_engine()
    if rapid_engine is not None:
        return _ocr_with_rapidocr(rapid_engine, image_paths)

    if sys.platform == "win32":
        return _ocr_with_windows_media(image_paths)

    return {str(p): "" for p in image_paths}
