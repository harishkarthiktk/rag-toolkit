"""Code chunker: split at top-level declarations.

Regex-driven, not a parser. It splits where a top-level def/class/func/fn
begins, which keeps a function whole in one chunk most of the time. Unusual
layouts fall back to the recursive splitter within the oversized region.
"""

from __future__ import annotations

from ..core.models import Chunk, Document
from ..registry import chunker
from .base import build_chunks
from .recursive import SEPARATORS, _split


def _boundaries(doc: Document) -> list[int]:
    """Character offsets where a new top-level symbol starts."""
    marks, last = [], None
    for span in doc.spans:
        symbol = span.locator.get("symbol", "")
        if symbol and symbol != last:
            marks.append(span.char_start)
        last = symbol
    if not marks or marks[0] != 0:
        marks.insert(0, 0)
    return marks


@chunker("code_aware")
def chunk(doc: Document, size: int, overlap: int, count, min_size: int = 0) -> list[Chunk]:
    marks = _boundaries(doc)
    regions = [(s, marks[i + 1] if i + 1 < len(marks) else len(doc.content))
               for i, s in enumerate(marks)]

    ranges: list[tuple[int, int]] = []
    for start, end in regions:
        body = doc.content[start:end]
        if not body.strip():
            continue
        if count(body) <= size:
            ranges.append((start, end))
        else:
            ranges.extend(_split(body, start, size, count, SEPARATORS))

    ranges = [(s, min(e, len(doc.content))) for s, e in ranges if e > s]
    return build_chunks(doc, ranges)
