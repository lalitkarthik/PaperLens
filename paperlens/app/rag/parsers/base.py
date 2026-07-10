"""Parser abstraction: PDF -> ordered list of markdown Sections."""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Section:
    title: str
    markdown: str
    page_start: int
    page_end: int
    heading_path: str = ""


class Parser(Protocol):
    def to_sections(self, pdf_path: str) -> list[Section]:
        ...
