"""Parser factory. Select backend via PARSER_BACKEND config."""
from paperlens.app.config.models import PARSER_BACKEND
from paperlens.app.rag.parsers.base import Section, Parser


def get_parser(backend: str | None = None):
    backend = (backend or PARSER_BACKEND).lower()
    if backend == "pymupdf":
        from paperlens.app.rag.parsers.pymupdf_backend import PyMuPDFParser
        return PyMuPDFParser()
    if backend == "docling":
        from paperlens.app.rag.parsers.docling_backend import DoclingParser
        return DoclingParser()
    raise ValueError(f"Unknown PARSER_BACKEND: {backend!r} (use 'pymupdf' or 'docling')")
