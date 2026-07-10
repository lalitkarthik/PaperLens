"""Markdown-structure-aware chunking.

Consumes the parser's list[Section] (real headings already split out) and, within
each section, keeps markdown tables as atomic chunks (never split mid-row), tags
isolated equation blocks, and token-splits the remaining prose. Every chunk carries
section + page + chunk_type + heading_path metadata.
"""
import re
from llama_index.core.node_parser import SentenceSplitter
from paperlens.app.config.models import CHUNK_TOKENS, CHUNK_OVERLAP

_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


def _segment(markdown):
    """Split a section body into ordered ('text'|'table', block) segments."""
    segments, buf, buf_type = [], [], "text"

    def push():
        if buf:
            text = "\n".join(buf).strip()
            if text:
                segments.append((buf_type, text))

    for line in markdown.splitlines():
        t = "table" if _TABLE_LINE.match(line) else "text"
        if t != buf_type:
            push()
            buf, buf_type = [], t
        buf.append(line)
    push()
    return segments


def _is_equation(text):
    return text.count("$$") >= 2 and len(text.split()) < 40


def chunk_paper(sections):
    """sections: list[Section] -> list of chunk dicts."""
    splitter = SentenceSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for s_idx, section in enumerate(sections):
        c_idx = 0
        for seg_type, seg in _segment(section.markdown):
            if seg_type == "table":
                pieces, ctype = [seg], "table"  # atomic — never split a table
            else:
                pieces, ctype = splitter.split_text(seg), "text"
            for piece in pieces:
                piece = piece.strip()
                if not piece:
                    continue
                chunk_type = ctype
                if ctype == "text" and _is_equation(piece):
                    chunk_type = "equation"
                chunks.append({
                    "content": piece,
                    "section_title": section.title,
                    "section_index": s_idx,
                    "chunk_index": c_idx,
                    "page_start": section.page_start,
                    "page_end": section.page_end,
                    "token_count": len(piece.split()),
                    "chunk_type": chunk_type,
                    "heading_path": section.heading_path,
                })
                c_idx += 1
    return chunks
