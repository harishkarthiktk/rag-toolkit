"""Markdown chunker: split at ATX headings first, recursive within a section.

Heading boundaries are the document's own structure, so respecting them keeps
a chunk about one topic and makes the section heading a meaningful part of the
citation.

YAML frontmatter (--- delimited block at the start of the file) is excluded
from chunking - it contains metadata, not retrievable content.

min_size merges sections below the threshold forward into the next section,
preventing tiny header-only chunks from polluting retrieval results.
"""

from __future__ import annotations

import re

from ..core.models import Chunk, Document
from ..registry import chunker
from .base import build_chunks
from .recursive import SEPARATORS, _split

HEADING = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
FENCE = re.compile(r"^\s*(?:```|~~~)", re.MULTILINE)
FRONTMATTER = re.compile(r"^---\r?\n.*?^---\r?\n", re.MULTILINE | re.DOTALL)


def _fenced_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges covered by fenced code blocks."""
    marks = [m.start() for m in FENCE.finditer(text)]
    return list(zip(marks[0::2], marks[1::2]))


def _sections(content: str) -> list[tuple[int, int]]:
    fences = _fenced_spans(content)

    def in_fence(pos: int) -> bool:
        return any(a <= pos < b for a, b in fences)

    starts = [m.start() for m in HEADING.finditer(content) if not in_fence(m.start())]
    if not starts:
        return [(0, len(content))]
    if starts[0] != 0:
        starts.insert(0, 0)
    return [(s, starts[i + 1] if i + 1 < len(starts) else len(content))
            for i, s in enumerate(starts)]


def _merge_small(
    content: str,
    ranges: list[tuple[int, int]],
    min_size: int,
    count,
) -> list[tuple[int, int]]:
    """Merge chunks smaller than min_size forward into the next chunk.

    If the last chunk is still below min_size, merge it backward into the
    previous one. If the entire document is below min_size, it is emitted
    as a single chunk.
    """
    if not ranges:
        return ranges

    merged: list[tuple[int, int]] = []
    pending_start, pending_end = ranges[0]

    for start, end in ranges[1:]:
        if count(content[pending_start:pending_end]) < min_size:
            pending_end = end  # merge forward
        else:
            merged.append((pending_start, pending_end))
            pending_start, pending_end = start, end

    # Handle final pending span
    if merged and count(content[pending_start:pending_end]) < min_size:
        last_start, _ = merged[-1]
        merged[-1] = (last_start, pending_end)
    else:
        merged.append((pending_start, pending_end))

    return merged


@chunker("markdown_aware")
def chunk(doc: Document, size: int, overlap: int, count, min_size: int = 0) -> list[Chunk]:
    content = doc.content

    # Skip YAML frontmatter - it is metadata, not retrievable content.
    fm_end = 0
    fm_match = FRONTMATTER.match(content)
    if fm_match:
        fm_end = fm_match.end()

    # Get heading-based sections from post-frontmatter content, then offset
    # positions back to the full document coordinate space.
    raw_sections = _sections(content[fm_end:])
    sections = [(s + fm_end, e + fm_end) for s, e in raw_sections]

    # Split oversized sections with the recursive separator cascade.
    raw_ranges: list[tuple[int, int]] = []
    for start, end in sections:
        section = content[start:end]
        if count(section) <= size:
            raw_ranges.append((start, end))
        else:
            raw_ranges.extend(_split(section, start, size, count, SEPARATORS))

    # Merge tiny chunks so header-only sections don't pollute results.
    ranges = _merge_small(content, raw_ranges, min_size, count) if min_size > 0 else raw_ranges

    ranges = [(s, min(e, len(content))) for s, e in ranges if e > s]
    return build_chunks(doc, ranges)
