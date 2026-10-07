"""Default chunker: separator cascade.

Split on the most semantic separator that keeps pieces under budget, falling
back through weaker ones. Character offsets are tracked throughout, because a
chunk that cannot be mapped back to a span cannot be cited.
"""

from __future__ import annotations

from ..core.models import Chunk, Document
from ..registry import chunker
from .base import build_chunks

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, base: int, size: int, count, seps) -> list[tuple[int, int]]:
    if count(text) <= size or not text.strip():
        return [(base, base + len(text))]

    if not seps:
        # No separator left: hard-cut on an estimated character budget.
        approx = max(1, int(len(text) * size / max(1, count(text))))
        return [(base + i, base + min(i + approx, len(text)))
                for i in range(0, len(text), approx)]

    sep, rest = seps[0], seps[1:]
    if sep not in text:
        return _split(text, base, size, count, rest)

    pieces, out = text.split(sep), []
    buf, buf_start, offset = "", base, base

    for i, piece in enumerate(pieces):
        candidate = piece if not buf else buf + sep + piece
        if count(candidate) <= size:
            if not buf:
                buf_start = offset
            buf = candidate
        else:
            if buf:
                out.append((buf_start, buf_start + len(buf)))
            if count(piece) > size:
                out.extend(_split(piece, offset, size, count, rest))
                buf, buf_start = "", offset
            else:
                buf, buf_start = piece, offset
        offset += len(piece) + len(sep)

    if buf:
        out.append((buf_start, buf_start + len(buf)))
    return out


@chunker("recursive")
def chunk(doc: Document, size: int, overlap: int, count, min_size: int = 0) -> list[Chunk]:
    ranges = _split(doc.content, 0, size, count, SEPARATORS)
    ranges = [(s, min(e, len(doc.content))) for s, e in ranges if e > s]
    return build_chunks(doc, ranges)
