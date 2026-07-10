"""Opt-in hi-fi parser: Docling (layout + TableFormer + integrated OCR).

Heavier (local ML, ~GB models). Import is lazy so docling stays an optional dep.
"""
import logging

from paperlens.app.rag.parsers.base import Section
from paperlens.app.rag.parsers.pymupdf_backend import split_markdown_sections

logger = logging.getLogger(__name__)


class DoclingParser:
    def to_sections(self, pdf_path: str) -> list[Section]:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as e:
            raise RuntimeError(
                "Docling backend selected but not installed. Run `pip install docling` "
                "or set PARSER_BACKEND=pymupdf."
            ) from e
        logger.info("Parsing with Docling (hi-fi)")
        md = DocumentConverter().convert(pdf_path).document.export_to_markdown()
        # Docling doesn't expose per-line pages here; treat as a single page span.
        return split_markdown_sections([(1, md)])
