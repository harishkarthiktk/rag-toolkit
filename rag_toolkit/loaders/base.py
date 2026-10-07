"""Loader contract (SPEC 6.3).

A loader is:

    def load(path: Path, rel: str | None = None) -> Document

with three invariants:

1. spans are ordered, non-overlapping and contiguous over [0, len(content)).
   This covers the EXTRACTED content, not the source bytes. Material a loader
   drops (a WEBVTT header, HTML tags, PDF layout) is simply never in content.

2. Normalized-form locatability. For any span,
   content[span.char_start:span.char_end], normalized, is findable within the
   region span.locator resolves to in the source file.

   This is containment, not equality, because equality is unachievable for
   lossy formats: HTML strips tags, and PDF has no source text offsets at all,
   only positioned glyph runs whose reading order is reconstructed. Containment
   after normalization is the strongest contract all loaders can honour, and it
   still catches the failure that matters - a locator pointing at the wrong
   page, line or timestamp.

3. load() is pure. Same bytes in, same Document out. No timestamps, no random
   ids, or incremental indexing cannot detect a no-op.

Each loader module states, in its docstring, what "the region the locator
resolves to" means for its format. rag verify relies on that mapping.
"""

from __future__ import annotations

from ..core.models import Document, normalize


def check_spans(doc: Document) -> list[str]:
    """Invariant 1, checked structurally. Returns a list of problems."""
    problems = []
    expected = 0
    for i, span in enumerate(doc.spans):
        if span.char_start != expected:
            problems.append(
                f"span {i}: starts at {span.char_start}, expected {expected}")
        if span.char_end < span.char_start:
            problems.append(f"span {i}: end {span.char_end} < start {span.char_start}")
        if not span.locator:
            problems.append(f"span {i}: empty locator")
        expected = span.char_end
    if doc.spans and expected != len(doc.content):
        problems.append(
            f"spans cover {expected} chars, content is {len(doc.content)}")
    return problems


def contains(haystack: str, needle: str) -> bool:
    """Invariant 2's comparison."""
    return normalize(needle) in normalize(haystack)
