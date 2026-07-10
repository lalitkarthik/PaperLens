from paperlens.app.rag.chunker import chunk_paper
from paperlens.app.rag.parsers.base import Section
from paperlens.app.rag.parsers.pymupdf_backend import split_markdown_sections


def test_chunks_carry_metadata():
    secs = [Section(title="Introduction", markdown="word " * 800,
                    page_start=2, page_end=2, heading_path="Introduction")]
    chunks = chunk_paper(secs)
    c = chunks[0]
    assert c["section_title"] == "Introduction"
    assert c["page_start"] == 2 and c["page_end"] == 2
    assert c["chunk_index"] == 0
    assert c["token_count"] > 0
    assert c["chunk_type"] == "text"
    assert c["heading_path"] == "Introduction"


def test_table_is_atomic_chunk():
    md = ("Some prose before.\n"
          "| a | b |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |\n"
          "Some prose after.")
    secs = [Section("Results", md, 5, 5, "Results")]
    chunks = chunk_paper(secs)
    tables = [c for c in chunks if c["chunk_type"] == "table"]
    assert len(tables) == 1
    assert "| 1 | 2 |" in tables[0]["content"] and "| 3 | 4 |" in tables[0]["content"]


def test_markdown_heading_split_builds_sections_and_paths():
    pages = [(1, "# Title\nintro text\n## 1 Introduction\nbody one\n"
                 "## 2 Methods\nmethod body\n### 2.1 Setup\nsetup body")]
    secs = split_markdown_sections(pages)
    titles = [s.title for s in secs]
    assert "1 Introduction" in titles
    assert "2 Methods" in titles
    setup = next(s for s in secs if s.title == "2.1 Setup")
    assert setup.heading_path == "Title > 2 Methods > 2.1 Setup"


def test_never_crosses_section_boundary():
    pages = [(1, "## Abstract\n" + "a " * 600 + "\n## Conclusion\n" + "b " * 600)]
    secs = split_markdown_sections(pages)
    chunks = chunk_paper(secs)
    for c in chunks:
        if c["section_title"] == "Abstract":
            assert "b b b" not in c["content"]


def test_fallback_single_body_when_no_headings():
    pages = [(1, "just running text with no headers " * 50)]
    secs = split_markdown_sections(pages)
    assert len(secs) == 1 and secs[0].title == "Body"
    chunks = chunk_paper(secs)
    assert all(c["section_title"] == "Body" for c in chunks) and len(chunks) >= 1
