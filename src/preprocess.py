"""강의 자료(PDF/TXT/MD) 수집, 최소 전처리(NFC), Kiwi 기반 한국어 문장 분리 및 키워드 추출."""

from __future__ import annotations

import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import src.config as app_config
from src.ocr import is_ocr_available, ocr_image_files, prepare_image_for_ocr
from src.schemas import DocumentPage

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

# 제어문자 제거용 패턴 (\n=0x0A, \t=0x09는 유지하고 깨진 제어문자만 제거)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]")
# 3회 이상 연속 줄바꿈 정리 패턴
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# 마크다운 및 강의 자료 단원/주차/파트 헤더 감지 패턴
_MD_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"제\s*\d+\s*[장절편부]"
    r"|\d+\s*[장절편부](?:[\s.\-:]|$)"
    r"|\d+\s*주차(?:[\s.\-:]|$)"
    r"|(?:Chapter|Unit|Section|Week|Part)\s*\d+(?:[\s.\-:·]|(?=[가-힣A-Za-z])|$)"
    r"|\d+\.\s+[^\d]"
    r").{0,80}$",
    re.IGNORECASE,
)
_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:(?:제\s*)?(\d+)\s*([장절편부]|주차)|(Chapter|Unit|Section|Week|Part)\s*(\d+))",
    re.IGNORECASE,
)
_ATTACHED_HEADING_SPACE_RE = re.compile(
    r"^((?:Chapter|Unit|Section|Week|Part)\s*\d+)([가-힣A-Za-z])",
    re.IGNORECASE,
)
# 영문/수식 기반 전공 용어(예: TCP/IP, O(n log n), B-Tree, RRF 등) 보존용 보조 패턴
_TECH_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_\-/+]{1,30}\b")
# 폴백 문장 분리 패턴 (kiwipiepy 미설치 환경 대비)
_FALLBACK_SENT_SPLIT_RE = re.compile(r"(?<=[.!?다요음함])\s+(?=[가-힣A-Za-z0-9(\[\"'#])")

_KIWI_INSTANCE = None
_KIWI_LOAD_ATTEMPTED = False


def _get_kiwi():
    """kiwipiepy Kiwi 인스턴스를 지연 초기화(싱글톤)한다."""
    global _KIWI_INSTANCE, _KIWI_LOAD_ATTEMPTED
    if not _KIWI_LOAD_ATTEMPTED:
        _KIWI_LOAD_ATTEMPTED = True
        try:
            from kiwipiepy import Kiwi  # type: ignore

            _KIWI_INSTANCE = Kiwi()
        except Exception:
            _KIWI_INSTANCE = None
    return _KIWI_INSTANCE


def minimal_clean_text(raw_text: str) -> str:
    """'필요한 만큼만 정제' 원칙에 따라 최소 전처리만 수행한다.

    - Unicode NFC 정규화
    - CR/CRLF -> LF 통일 및 깨진 제어문자 제거
    - 3회 이상 연속 줄바꿈을 2회(\n\n)로 축소
    - 수식, 코드 블록, 기호, 전문용어, 들여쓰기는 원형 보존
    """
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    """한글·영문 혼합 텍스트의 토큰 수를 보수적으로 추정한다."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # 영문/ASCII는 약 3.8자당 1토큰, 한국어/유니코드는 약 1.4자당 1토큰으로 근사
    estimated = int(ascii_chars / 3.8 + non_ascii_chars / 1.4) + 1
    return max(1, estimated)


def split_korean_sentences(text: str) -> list[str]:
    """Kiwi의 split_into_sents를 사용해 한국어/혼합 문장을 분리한다."""
    cleaned = text.strip()
    if not cleaned:
        return []

    kiwi = _get_kiwi()
    if kiwi is not None:
        sentences: list[str] = []
        # 빈 줄 단위로 문단을 나누어 코드/목록 구조를 보존하며 문장 분리
        for block in cleaned.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            try:
                for sent in kiwi.split_into_sents(block):
                    s_text = sent.text.strip()
                    if s_text:
                        sentences.append(s_text)
            except Exception:
                sentences.append(block)
        if sentences:
            return sentences

    # 폴백: 줄바꿈과 종결 기호 기준 분리
    fallback_sents: list[str] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = _FALLBACK_SENT_SPLIT_RE.split(line)
        for part in parts:
            part = part.strip()
            if part:
                fallback_sents.append(part)
    return fallback_sents


def extract_keywords(text: str, max_keywords: int = 40) -> list[str]:
    """Kiwi 형태소 분석으로 일반명사(NNG)·고유명사(NNP) 및 영문 전문용어를 추출한다."""
    if not text.strip():
        return []

    seen: set[str] = set()
    keywords: list[str] = []

    kiwi = _get_kiwi()
    if kiwi is not None:
        try:
            for token in kiwi.tokenize(text):
                if token.tag in ("NNG", "NNP") and len(token.form) >= 2:
                    form = token.form.strip()
                    if form and form not in seen:
                        seen.add(form)
                        keywords.append(form)
        except Exception:
            pass
    else:
        # 폴백: 한글 2자 이상 어절 추출
        for word in re.findall(r"[가-힣]{2,}", text):
            if word not in seen:
                seen.add(word)
                keywords.append(word)

    # 전공 영문 약어/용어(예: ACID, B-Tree, RRF, HTTP) 추가 보존
    for term in _TECH_TERM_RE.findall(text):
        if term not in seen:
            seen.add(term)
            keywords.append(term)

    return keywords[:max_keywords]


def _extract_heading_key(title: str) -> tuple[str, int] | None:
    """'PART 1', '1장', 'Week 02' 같은 반복 슬라이드 배너의 구조 키를 추출한다."""
    match = _STRUCTURAL_PREFIX_RE.match((title or "").strip())
    if not match:
        return None
    if match.group(1) is not None and match.group(2) is not None:
        return (match.group(2).lower(), int(match.group(1)))
    if match.group(3) is not None and match.group(4) is not None:
        return (match.group(3).lower(), int(match.group(4)))
    return None


def _detect_section_title(text: str, fallback: str) -> str:
    """페이지 첫 몇 줄에서 단원/주차/챕터/파트 헤더를 탐지한다."""
    prev_key = _extract_heading_key(fallback)
    for line in text.splitlines()[:8]:
        stripped = line.strip()
        if not stripped:
            continue
        md_match = _MD_HEADER_RE.match(stripped)
        if md_match:
            return md_match.group(2).strip()
        if _SECTION_HEADING_RE.match(stripped):
            new_key = _extract_heading_key(stripped)
            if new_key is not None and prev_key is not None and new_key == prev_key:
                # 같은 PART/Chapter/Week 번호의 반복 배너는 최초 단원명을 유지
                return fallback
            return _ATTACHED_HEADING_SPACE_RE.sub(r"\1 \2", stripped)
    return fallback


def _adaptive_pdf_matrix(
    rect: Any,
    *,
    target_long: float = 2200.0,
    max_side: float = 3500.0,
) -> Any:
    """PDF 페이지/영역 크기에 맞춰 OCR 최적 해상도(장변 ~2200px, 상한 3500px) 변환 행렬을 계산한다."""
    import pymupdf  # type: ignore

    long_pt = max(1.0, float(max(rect.width, rect.height)))
    scale = max(1.0, min(3.0, target_long / long_pt))
    if long_pt * scale > max_side:
        scale = max_side / long_pt
    return pymupdf.Matrix(scale, scale)


def _merge_page_text_with_image_ocr(base_text: str, crop_ocr_texts: list[str]) -> str:
    """기존 PDF 텍스트와 슬라이드 내 삽입 이미지 OCR 텍스트를 중복 없이 병합한다."""
    base_compact = re.sub(r"\s+", "", base_text).lower()
    seen_norm: set[str] = set()
    unique_lines: list[str] = []

    for block in crop_ocr_texts:
        for raw_line in block.splitlines():
            cleaned = minimal_clean_text(raw_line)
            if not cleaned:
                continue
            compact = re.sub(r"\s+", "", cleaned).lower()
            # 1글자 테두리 노이즈 제거 (단, 한글 음절은 유지)
            if len(compact) < 2 and not re.match(r"^[가-힣]$", compact):
                continue
            if compact in seen_norm:
                continue
            if len(compact) >= 4 and compact in base_compact:
                continue
            seen_norm.add(compact)
            unique_lines.append(cleaned)

    if not unique_lines:
        return base_text
    joined_ocr = "\n".join(unique_lines)
    return f"{base_text.rstrip()}\n\n[슬라이드 내 이미지 텍스트]\n{joined_ocr}"


def _extract_pdf_images_via_ocr(
    file_path: Path,
    pages: list[tuple[int, str]],
    image_empty_indices: set[int],
) -> tuple[list[tuple[int, str]], int, int]:
    """PyMuPDF로 텍스트가 없는 이미지 슬라이드 전체와 혼합 슬라이드 내 대형 삽입 이미지를 일괄 OCR 추출한다.

    Returns:
        (보강된 pages 리스트, OCR로 복구된 빈 페이지 수, 삽입 이미지 OCR로 보강된 혼합 페이지 수)
    """
    if not is_ocr_available():
        return pages, 0, 0

    import pymupdf  # type: ignore

    updated_pages = list(pages)
    ocr_recovered_pages = 0
    ocr_enriched_pages = 0

    with tempfile.TemporaryDirectory(prefix="pdf_ocr_") as tmp_dir:
        tdir = Path(tmp_dir)
        full_page_tasks: dict[int, Path] = {}
        crop_tasks_by_page: dict[int, list[Path]] = {}
        all_image_paths: list[Path] = []

        with pymupdf.open(str(file_path)) as doc:
            # 여러 텍스트 페이지에 동일하게 반복되는 배경/로고 템플릿 이미지(xref)는 중복 OCR에서 제외
            non_empty_xref_counts: Counter[int] = Counter()
            for idx, page in enumerate(doc, start=1):
                if minimal_clean_text(updated_pages[idx - 1][1]):
                    try:
                        page_xrefs = {
                            int(info.get("xref", 0) or 0)
                            for info in page.get_image_info(xrefs=True)
                            if int(info.get("xref", 0) or 0) > 0
                        }
                        for xr in page_xrefs:
                            non_empty_xref_counts[xr] += 1
                    except Exception:
                        continue

            for idx, page in enumerate(doc, start=1):
                cur_text = updated_pages[idx - 1][1]
                if not minimal_clean_text(cur_text):
                    # 텍스트 레이어가 비어 있는 슬라이드: 이미지 또는 충분한 벡터 도형이 있으면 슬라이드 전체 렌더링 후 OCR
                    should_ocr_full = idx in image_empty_indices
                    if not should_ocr_full:
                        try:
                            should_ocr_full = len(page.get_drawings()) >= 12
                        except Exception:
                            should_ocr_full = False
                    if should_ocr_full and page.rect.width >= 32 and page.rect.height >= 32:
                        img_path = tdir / f"p{idx:04d}_full.jpg"
                        mat = _adaptive_pdf_matrix(page.rect, target_long=2200.0)
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                        if pix.width >= 48 and pix.height >= 48:
                            pix.pil_save(str(img_path), format="JPEG", quality=93)
                            full_page_tasks[idx] = img_path
                            all_image_paths.append(img_path)
                else:
                    # 텍스트가 일부 존재하는 혼합 슬라이드: 본문 내 대형 다이어그램/코드 캡처 이미지를 위치순으로 추출해 OCR
                    try:
                        infos = page.get_image_info(xrefs=True)
                    except Exception:
                        infos = []
                    candidate_rects: list[Any] = []
                    for info in infos:
                        xref = int(info.get("xref", 0) or 0)
                        if xref > 0 and non_empty_xref_counts[xref] >= 5:
                            continue
                        im_w = int(info.get("width", 0) or 0)
                        im_h = int(info.get("height", 0) or 0)
                        if im_w < 160 or im_h < 80 or (im_w * im_h) < 25_000:
                            continue
                        bbox = pymupdf.Rect(info.get("bbox", (0, 0, 0, 0))) & page.rect
                        if bbox.is_empty or bbox.width < 90 or bbox.height < 40:
                            continue
                        if any(
                            abs(bbox.x0 - prev.x0) < 4.0
                            and abs(bbox.y0 - prev.y0) < 4.0
                            and abs(bbox.x1 - prev.x1) < 4.0
                            and abs(bbox.y1 - prev.y1) < 4.0
                            for prev in candidate_rects
                        ):
                            continue
                        candidate_rects.append(bbox)

                    candidate_rects.sort(key=lambda r: (round(float(r.y0) / 20.0), float(r.x0)))
                    for crop_idx, bbox in enumerate(candidate_rects):
                        crop_path = tdir / f"p{idx:04d}_crop{crop_idx:02d}.jpg"
                        mat = _adaptive_pdf_matrix(bbox, target_long=1800.0)
                        pix = page.get_pixmap(matrix=mat, clip=bbox, alpha=False)
                        if pix.width >= 48 and pix.height >= 48:
                            pix.pil_save(str(crop_path), format="JPEG", quality=93)
                            crop_tasks_by_page.setdefault(idx, []).append(crop_path)
                            all_image_paths.append(crop_path)

        if not all_image_paths:
            return updated_pages, 0, 0

        ocr_map = ocr_image_files(all_image_paths)

        for idx, img_path in full_page_tasks.items():
            ocr_txt = ocr_map.get(str(img_path), "")
            if minimal_clean_text(ocr_txt):
                updated_pages[idx - 1] = (idx, ocr_txt)
                image_empty_indices.discard(idx)
                ocr_recovered_pages += 1

        for idx, crop_paths in crop_tasks_by_page.items():
            crop_texts = [
                ocr_map.get(str(cp), "")
                for cp in crop_paths
                if minimal_clean_text(ocr_map.get(str(cp), ""))
            ]
            if not crop_texts:
                continue
            orig_text = updated_pages[idx - 1][1]
            merged_text = _merge_page_text_with_image_ocr(orig_text, crop_texts)
            if merged_text != orig_text:
                updated_pages[idx - 1] = (idx, merged_text)
                ocr_enriched_pages += 1

    return updated_pages, ocr_recovered_pages, ocr_enriched_pages


def _read_pdf_pages_with_stats(
    file_path: Path,
    *,
    max_pdf_pages: int | None = None,
) -> tuple[list[tuple[int, str]], dict[str, int]]:
    """PDF 파일을 PyMuPDF + pypdf 폴백 + 이미지 OCR로 읽고 추출 통계를 반환한다."""
    page_limit = max_pdf_pages if max_pdf_pages is not None else app_config.MAX_PDF_PAGES
    pages: list[tuple[int, str]] = []
    stats = {
        "total_pages": 0,
        "empty_pages": 0,
        "image_only_pages": 0,
        "pypdf_fallback_pages": 0,
        "ocr_recovered_pages": 0,
        "ocr_enriched_pages": 0,
    }
    pymupdf_error: Exception | None = None
    pypdf_error: Exception | None = None

    try:
        import pymupdf  # type: ignore

        empty_indices: list[int] = []
        image_empty_indices: set[int] = set()
        with pymupdf.open(str(file_path)) as doc:
            total_pages = len(doc)
            if page_limit > 0 and total_pages > page_limit:
                raise ValueError(
                    f"PDF 페이지 수가 허용 상한({page_limit}페이지)을 초과했습니다: "
                    f"{file_path.name} ({total_pages}페이지)"
                )
            stats["total_pages"] = total_pages
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                pages.append((idx, text))
                if not minimal_clean_text(text):
                    empty_indices.append(idx)
                    try:
                        if page.get_images(full=False):
                            image_empty_indices.add(idx)
                    except Exception:
                        pass

        # 1) PyMuPDF에서 텍스트가 비어 있던 페이지만 pypdf로 페이지 단위 보완
        if empty_indices:
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(file_path))
                for idx in empty_indices:
                    if idx - 1 < len(reader.pages):
                        fb_text = reader.pages[idx - 1].extract_text() or ""
                        if minimal_clean_text(fb_text):
                            pages[idx - 1] = (idx, fb_text)
                            stats["pypdf_fallback_pages"] += 1
                            image_empty_indices.discard(idx)
            except Exception as exc:
                pypdf_error = exc

        # 2) 이미지 전용 슬라이드 및 슬라이드 내 대형 삽입 이미지(표/다이어그램/코드 캡처) 일괄 OCR 추출
        try:
            pages, ocr_recovered, ocr_enriched = _extract_pdf_images_via_ocr(
                file_path, pages, image_empty_indices
            )
            stats["ocr_recovered_pages"] = ocr_recovered
            stats["ocr_enriched_pages"] = ocr_enriched
        except Exception:
            pass

        stats["empty_pages"] = sum(1 for _, t in pages if not minimal_clean_text(t))
        stats["image_only_pages"] = len(image_empty_indices)
        return pages, stats
    except ValueError:
        raise
    except Exception as exc:
        pymupdf_error = exc

    # PyMuPDF 미설치/실패 시 pypdf 전체 폴백
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        if page_limit > 0 and total_pages > page_limit:
            raise ValueError(
                f"PDF 페이지 수가 허용 상한({page_limit}페이지)을 초과했습니다: "
                f"{file_path.name} ({total_pages}페이지)"
            )
        stats["total_pages"] = total_pages
        pages = []
        image_only_count = 0
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append((idx, text))
            if not minimal_clean_text(text):
                try:
                    if list(getattr(page, "images", [])):
                        image_only_count += 1
                except Exception:
                    pass
        stats["empty_pages"] = sum(1 for _, t in pages if not minimal_clean_text(t))
        stats["image_only_pages"] = image_only_count
        return pages, stats
    except ValueError:
        raise
    except Exception as exc:
        pypdf_error = exc
        raise RuntimeError(
            f"PDF 파싱 실패({file_path.name}): PyMuPDF={pymupdf_error}, pypdf={pypdf_error}"
        ) from exc


def _read_pdf_pages(file_path: Path, *, max_pdf_pages: int | None = None) -> list[tuple[int, str]]:
    """PDF 파일을 페이지 단위 (1-indexed page, raw_text) 리스트로 읽는다.

    PyMuPDF(pymupdf)를 우선 사용하고, 빈 페이지 또는 실패 시 pypdf로 폴백한다.
    """
    pages, _ = _read_pdf_pages_with_stats(file_path, max_pdf_pages=max_pdf_pages)
    return pages


def _read_markdown_sections(file_path: Path) -> list[tuple[int, str, str]]:
    """Markdown 파일을 헤더(#, ##, ###) 기준 섹션 단위 (page_idx, section, raw_text)로 분리한다."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    sections: list[tuple[int, str, str]] = []
    current_title = file_path.stem
    current_lines: list[str] = []

    for line in lines:
        match = _MD_HEADER_RE.match(line.strip())
        if match and len(match.group(1)) <= 2:
            if any(item.strip() for item in current_lines):
                sections.append(
                    (len(sections) + 1, current_title, "\n".join(current_lines))
                )
            current_title = match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(item.strip() for item in current_lines):
        sections.append((len(sections) + 1, current_title, "\n".join(current_lines)))

    if not sections:
        sections.append((1, file_path.stem, raw))
    return sections


def _read_txt_pages(file_path: Path) -> list[tuple[int, str, str]]:
    """TXT 파일을 폼피드(\f) 또는 섹션 헤더/적정 길이 기준 가상 페이지로 분할한다."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    if "\f" in raw:
        chunks = [part for part in raw.split("\f") if part.strip()]
        result: list[tuple[int, str, str]] = []
        current_sec = file_path.stem
        for idx, chunk in enumerate(chunks, start=1):
            current_sec = _detect_section_title(chunk, current_sec)
            result.append((idx, current_sec, chunk))
        return result or [(1, file_path.stem, raw)]

    # 섹션 헤더 또는 약 2,500자 단위로 가상 페이지 분할
    lines = raw.splitlines()
    pages: list[tuple[int, str, str]] = []
    current_sec = file_path.stem
    buf: list[str] = []
    buf_chars = 0

    for line in lines:
        stripped = line.strip()
        is_heading = bool(stripped and _SECTION_HEADING_RE.match(stripped))
        if (is_heading and buf_chars > 300) or buf_chars >= 2500:
            pages.append((len(pages) + 1, current_sec, "\n".join(buf)))
            buf = []
            buf_chars = 0
        if is_heading:
            current_sec = stripped
        buf.append(line)
        buf_chars += len(line) + 1

    if buf:
        pages.append((len(pages) + 1, current_sec, "\n".join(buf)))
    return pages or [(1, file_path.stem, raw)]


def _ocr_standalone_images(image_files: list[Path]) -> dict[Path, str]:
    """업로드된 단일 이미지 파일(.png, .jpg, .jpeg, .webp) 목록을 일괄 정규화 및 OCR 처리한다."""
    if not image_files or not is_ocr_available():
        return {p: "" for p in image_files}

    with tempfile.TemporaryDirectory(prefix="img_ocr_") as tmp_dir:
        tdir = Path(tmp_dir)
        prepared_map: dict[Path, Path] = {}
        for idx, src_path in enumerate(image_files):
            dst_path = tdir / f"img_{idx:04d}.jpg"
            if prepare_image_for_ocr(src_path, dst_path):
                prepared_map[src_path] = dst_path

        if not prepared_map:
            return {p: "" for p in image_files}

        raw_ocr = ocr_image_files(list(prepared_map.values()))
        return {
            src_path: raw_ocr.get(str(dst_path), "")
            for src_path in image_files
            for dst_path in ([prepared_map[src_path]] if src_path in prepared_map else [])
        }


def load_and_preprocess_files(
    file_paths: Iterable[Path],
    *,
    warnings_out: list[str] | None = None,
    max_pdf_pages: int | None = None,
) -> list[DocumentPage]:
    """여러 강의 자료 파일(.pdf, .txt, .md, .png, .jpg, .jpeg, .webp)을 로드하고 전처리된 DocumentPage 리스트를 반환한다."""
    path_list = list(file_paths)
    document_pages: list[DocumentPage] = []
    scanned_full_pdfs: list[str] = []
    empty_image_files: list[str] = []
    total_pdf_limit = max_pdf_pages if max_pdf_pages is not None else app_config.MAX_PDF_PAGES
    cumulative_pdf_pages = 0

    standalone_images = [
        p for p in path_list if p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    ]
    image_ocr_results = (
        _ocr_standalone_images(standalone_images) if standalone_images else {}
    )

    for path in path_list:
        suffix = path.suffix.lower()
        source_name = path.name

        if suffix == ".pdf":
            if total_pdf_limit > 0 and cumulative_pdf_pages >= total_pdf_limit:
                raise ValueError(
                    f"전체 업로드 PDF의 누적 페이지 수가 허용 상한({total_pdf_limit}페이지)을 초과했습니다 ({source_name})."
                )
            remaining_limit = (
                total_pdf_limit - cumulative_pdf_pages
                if total_pdf_limit > 0
                else 0
            )
            try:
                raw_pages, pdf_stats = _read_pdf_pages_with_stats(
                    path, max_pdf_pages=remaining_limit
                )
            except ValueError as exc:
                if cumulative_pdf_pages > 0 and "허용 상한" in str(exc):
                    raise ValueError(
                        f"전체 업로드 PDF의 누적 페이지 수가 허용 상한({total_pdf_limit}페이지)을 초과했습니다 ({source_name})."
                    ) from exc
                raise
            cumulative_pdf_pages += pdf_stats.get("total_pages", len(raw_pages))
            current_section = path.stem
            extracted_count = 0
            for page_no, raw_text in raw_pages:
                clean_text = minimal_clean_text(raw_text)
                if not clean_text:
                    continue
                extracted_count += 1
                current_section = _detect_section_title(clean_text, current_section)
                document_pages.append(
                    DocumentPage(
                        source=source_name,
                        page=page_no,
                        section=current_section,
                        raw_text=raw_text,
                        clean_text=clean_text,
                        sentences=split_korean_sentences(clean_text),
                        keywords=extract_keywords(clean_text),
                        token_count=estimate_tokens(clean_text),
                    )
                )

            total_pdf_pages = pdf_stats.get("total_pages", len(raw_pages))
            empty_pdf_pages = max(0, total_pdf_pages - extracted_count)
            image_only_pages = pdf_stats.get("image_only_pages", 0)
            if total_pdf_pages > 0 and extracted_count == 0:
                scanned_full_pdfs.append(source_name)
                if warnings_out is not None:
                    warnings_out.append(
                        f"'{source_name}'({total_pdf_pages}페이지)에서 텍스트 레이어 및 이미지 OCR 추출을 모두 시도했으나 "
                        f"인식 가능한 텍스트를 찾지 못했습니다 (글자가 없는 이미지 전용 스캔 PDF일 수 있습니다)."
                    )
            elif total_pdf_pages > 0 and (
                image_only_pages > 0
                or (empty_pdf_pages >= 3 and (empty_pdf_pages / total_pdf_pages) >= 0.3)
            ):
                if warnings_out is not None:
                    img_note = (
                        f" (이미지 전용 추정 {image_only_pages}페이지)"
                        if image_only_pages > 0
                        else ""
                    )
                    warnings_out.append(
                        f"'{source_name}'의 총 {total_pdf_pages}페이지 중 {empty_pdf_pages}페이지{img_note}에서 "
                        f"OCR 시도 후에도 인식 가능한 텍스트가 추출되지 않아 요약·출제에서 제외되었습니다."
                    )
        elif suffix in SUPPORTED_IMAGE_SUFFIXES:
            raw_text = image_ocr_results.get(path, "")
            clean_text = minimal_clean_text(raw_text)
            if not clean_text:
                empty_image_files.append(source_name)
                if warnings_out is not None:
                    warnings_out.append(
                        f"이미지 파일 '{source_name}'에서 OCR로 인식 가능한 텍스트를 찾지 못했습니다."
                    )
                continue
            section_title = _detect_section_title(clean_text, path.stem)
            document_pages.append(
                DocumentPage(
                    source=source_name,
                    page=1,
                    section=section_title,
                    raw_text=raw_text,
                    clean_text=clean_text,
                    sentences=split_korean_sentences(clean_text),
                    keywords=extract_keywords(clean_text),
                    token_count=estimate_tokens(clean_text),
                )
            )
        elif suffix == ".md":
            for page_no, section_title, raw_text in _read_markdown_sections(path):
                clean_text = minimal_clean_text(raw_text)
                if not clean_text:
                    continue
                document_pages.append(
                    DocumentPage(
                        source=source_name,
                        page=page_no,
                        section=section_title,
                        raw_text=raw_text,
                        clean_text=clean_text,
                        sentences=split_korean_sentences(clean_text),
                        keywords=extract_keywords(clean_text),
                        token_count=estimate_tokens(clean_text),
                    )
                )
        elif suffix == ".txt":
            for page_no, section_title, raw_text in _read_txt_pages(path):
                clean_text = minimal_clean_text(raw_text)
                if not clean_text:
                    continue
                document_pages.append(
                    DocumentPage(
                        source=source_name,
                        page=page_no,
                        section=section_title,
                        raw_text=raw_text,
                        clean_text=clean_text,
                        sentences=split_korean_sentences(clean_text),
                        keywords=extract_keywords(clean_text),
                        token_count=estimate_tokens(clean_text),
                    )
                )
        else:
            raise ValueError(
                f"지원하지 않는 파일 형식입니다: {source_name} (.pdf, .txt, .md, .png, .jpg, .jpeg, .webp만 지원)"
            )

    if not document_pages:
        if scanned_full_pdfs:
            raise ValueError(
                f"업로드된 PDF({', '.join(scanned_full_pdfs)})에서 텍스트 레이어 및 OCR 추출을 시도했으나 텍스트를 찾지 못했습니다. "
                f"글자가 없는 이미지 전용 스캔 PDF이거나 해상도가 너무 낮을 수 있습니다."
            )
        if empty_image_files:
            raise ValueError(
                f"업로드된 이미지({', '.join(empty_image_files)})에서 OCR로 텍스트를 추출하지 못했습니다."
            )
        raise ValueError("업로드된 파일에서 추출 가능한 텍스트를 찾지 못했습니다.")

    return document_pages
