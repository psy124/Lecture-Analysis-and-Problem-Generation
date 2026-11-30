"""강의 자료(PDF/TXT/MD) 수집, 최소 전처리(NFC), Kiwi 기반 한국어 문장 분리 및 키워드 추출."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable

import src.config as app_config
from src.schemas import DocumentPage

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


def _read_pdf_pages_with_stats(
    file_path: Path,
    *,
    max_pdf_pages: int | None = None,
) -> tuple[list[tuple[int, str]], dict[str, int]]:
    """PDF 파일을 PyMuPDF 우선 + 빈 페이지별 pypdf 폴백으로 읽고 추출 통계를 반환한다."""
    page_limit = max_pdf_pages if max_pdf_pages is not None else app_config.MAX_PDF_PAGES
    pages: list[tuple[int, str]] = []
    stats = {
        "total_pages": 0,
        "empty_pages": 0,
        "image_only_pages": 0,
        "pypdf_fallback_pages": 0,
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

        # PyMuPDF에서 텍스트가 비어 있던 페이지만 pypdf로 페이지 단위 보완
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


def load_and_preprocess_files(
    file_paths: Iterable[Path],
    *,
    warnings_out: list[str] | None = None,
    max_pdf_pages: int | None = None,
) -> list[DocumentPage]:
    """여러 강의 자료 파일(.pdf, .txt, .md)을 로드하고 전처리된 DocumentPage 리스트를 반환한다."""
    document_pages: list[DocumentPage] = []
    scanned_full_pdfs: list[str] = []
    total_pdf_limit = max_pdf_pages if max_pdf_pages is not None else app_config.MAX_PDF_PAGES
    cumulative_pdf_pages = 0

    for path in file_paths:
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
                        f"'{source_name}'({total_pdf_pages}페이지)에서 추출 가능한 텍스트를 찾지 못했습니다. "
                        f"텍스트 레이어가 없는 이미지 전용 스캔 PDF일 가능성이 높으며, 현재 버전은 OCR을 지원하지 않습니다."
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
                        f"텍스트가 추출되지 않았습니다. 스캔/이미지 슬라이드는 현재 OCR을 지원하지 않아 요약·출제에서 제외됩니다."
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
                f"지원하지 않는 파일 형식입니다: {source_name} (.pdf, .txt, .md만 지원)"
            )

    if not document_pages:
        if scanned_full_pdfs:
            raise ValueError(
                f"업로드된 PDF({', '.join(scanned_full_pdfs)})에서 텍스트를 추출하지 못했습니다. "
                f"텍스트 레이어가 없는 이미지 전용 스캔 PDF일 가능성이 높습니다. "
                f"현재 버전은 OCR을 지원하지 않으므로 텍스트 선택이 가능한 PDF 또는 TXT/MD 파일로 변환해 업로드해 주세요."
            )
        raise ValueError("업로드된 파일에서 추출 가능한 텍스트를 찾지 못했습니다.")

    return document_pages
