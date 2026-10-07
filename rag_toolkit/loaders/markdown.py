"""Markdown loader.

Locator resolves to: the source file's lines line_start..line_end inclusive,
plus the nearest enclosing ATX heading at that point.

Content is the file verbatim - markdown is already readable text, and stripping
syntax would break the exact line mapping for no retrieval benefit.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import loader
from .text import read_text

ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def _spans(content: str) -> list[Span]:
    spans: list[Span] = []
    offset = 0
    heading = ""
    in_fence = False

    for i, line in enumerate(content.splitlines(keepends=True), start=1):
        stripped = line.rstrip("\n")
        if FENCE.match(stripped):
            in_fence = not in_fence
        elif not in_fence:
            # A heading inside a fenced block is code, not structure.
            m = ATX.match(stripped)
            if m:
                heading = m.group(2)

        spans.append(Span(offset, offset + len(line),
                          {"line_start": i, "line_end": i, "heading": heading}))
        offset += len(line)
    return spans


@loader("markdown", ".md", ".markdown", ".mdx")
def load(path: Path, rel: str | None = None) -> Document:
    content = read_text(path)
    return Document(
        source_path=rel or path.name,
        content=content,
        doc_type="markdown",
        file_sha256=sha256_file(path),
        spans=_spans(content),
    )
