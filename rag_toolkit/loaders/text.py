"""Plaintext loader.

Locator resolves to: the source file's lines line_start..line_end inclusive.
Extracted content is a literal slice of the file, so containment is exact here.
"""

from __future__ import annotations

from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import loader


def _line_spans(content: str) -> list[Span]:
    """One span per line, contiguous over the whole content."""
    spans: list[Span] = []
    offset = 0
    for i, line in enumerate(content.splitlines(keepends=True), start=1):
        spans.append(Span(offset, offset + len(line), {"line_start": i, "line_end": i}))
        offset += len(line)
    return spans


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@loader("text", ".txt", ".text", ".log", ".rst", ".csv")
def load(path: Path, rel: str | None = None) -> Document:
    content = read_text(path)
    return Document(
        source_path=rel or path.name,
        content=content,
        doc_type="text",
        file_sha256=sha256_file(path),
        spans=_line_spans(content),
    )
