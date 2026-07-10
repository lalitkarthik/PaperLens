"""Fast default parser: pymupdf4llm markdown + per-page Tesseract OCR fallback.

pymupdf4llm gives correct multi-column reading order, markdown tables, and
font-size-based headings (`#`/`##`/`###`). We split that markdown on headings
into Sections and track page spans + a nested heading_path.
"""
import io
import re
import logging

import fitz  # PyMuPDF
import pymupdf4llm
import pytesseract
from PIL import Image

from paperlens.app.rag.parsers.base import Section

logger = logging.getLogger(__name__)

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _clean_title(raw: str) -> str:
    return re.sub(r"[*_`]", "", raw).strip() or "Section"


def _ocr_page(page) -> str:
    try:
        pix = page.get_pixmap()
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)
    except Exception as e:
        logger.error(f"OCR failed: {e}")
        return ""


def split_markdown_sections(pages) -> list[Section]:
    """pages: list of (page_no, markdown) -> list[Section]. Shared with docling."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, title) for heading_path
    first_page = pages[0][0] if pages else 1
    cur = {"title": "Body", "lines": [], "page_start": first_page,
           "page_end": first_page, "heading_path": ""}

    def flush():
        text = "\n".join(cur["lines"]).strip()
        if text:
            sections.append(Section(title=cur["title"], markdown=text,
                                    page_start=cur["page_start"],
                                    page_end=cur["page_end"],
                                    heading_path=cur["heading_path"]))

    for page_no, text in pages:
        for line in text.splitlines():
            m = _HEADING.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = _clean_title(m.group(2))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                cur = {"title": title, "lines": [], "page_start": page_no,
                       "page_end": page_no,
                       "heading_path": " > ".join(t for _, t in stack)}
            else:
                cur["lines"].append(line)
                cur["page_end"] = page_no
    flush()

    if not sections and pages:
        blob = "\n".join(t for _, t in pages).strip()
        if blob:
            sections = [Section("Body", blob, pages[0][0], pages[-1][0], "")]
    return sections


class PyMuPDFParser:
    def to_sections(self, pdf_path: str) -> list[Section]:
        md_pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True,
                                           show_progress=False)
        doc = fitz.open(pdf_path)
        pages = []
        try:
            for i, pg in enumerate(md_pages):
                page_no = pg.get("metadata", {}).get("page_number") or (i + 1)
                text = (pg.get("text") or "").strip()
                if len(text) < 30 and i < len(doc):
                    text = _ocr_page(doc[i]).strip()
                    if text:
                        logger.info(f"OCR fallback used on page {page_no}")
                pages.append((page_no, text))
        finally:
            doc.close()
        return split_markdown_sections(pages)
