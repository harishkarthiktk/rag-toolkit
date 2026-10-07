"""Chunker contract and the span-to-locator merge.

A chunker is:

    def chunk(doc: Document, size: int, overlap: int, count) -> list[Chunk]

`count` is the token counter, injected so chunkers never import a tokenizer
themselves and the unit stays consistent with what meta.json records.
"""

from __future__ import annotations

from ..core.models import Chunk, Document, make_chunk_id


def merge_locators(doc: Document, start: int, end: int) -> dict:
    """Combine the locators of every span overlapping [start, end).

    This is what turns a character range back into something citable. The
    merge rule is per doc type because the coordinate systems differ: lines
    take a min/max, timestamps take first/last, pages take the first page the
    chunk touches.
    """
    hits = [s for s in doc.spans if s.char_start < end and s.char_end > start]
    if not hits:
        return {}

    first, last = hits[0].locator, hits[-1].locator
    out: dict = {}

    if "line_start" in first:
        out["line_start"] = min(s.locator.get("line_start", 1) for s in hits)
        out["line_end"] = max(s.locator.get("line_end", 1) for s in hits)

    if "heading" in first:
        # The heading in force where the chunk begins is the one that describes it.
        out["heading"] = first.get("heading", "")

    if "ts_start" in first:
        out["ts_start"] = first["ts_start"]
        out["ts_end"] = last.get("ts_end", first["ts_start"])
        out["cue_start"] = first.get("cue_start", 0)
        out["cue_end"] = last.get("cue_end", 0)

    if "page" in first:
        out["page"] = first["page"]
        out["page_end"] = last.get("page", first["page"])
        out["page_char_start"] = first.get("page_char_start", 0)
        out["page_char_end"] = last.get("page_char_end", 0)

    if "selector" in first:
        out["selector"] = first["selector"]
        out["block_start"] = first.get("block_index", 0)
        out["block_end"] = last.get("block_index", 0)

    if "symbol" in first:
        out["symbol"] = first.get("symbol") or last.get("symbol", "")

    return out


def build_chunks(doc: Document, ranges: list[tuple[int, int]]) -> list[Chunk]:
    """Turn character ranges into Chunks, skipping anything blank."""
    chunks: list[Chunk] = []
    ordinal = 0
    for start, end in ranges:
        text = doc.content[start:end].strip()
        if not text:
            continue
        chunks.append(Chunk(
            chunk_id=make_chunk_id(doc.file_sha256, ordinal),
            source_path=doc.source_path,
            doc_type=doc.doc_type,
            text=text,
            char_start=start,
            char_end=end,
            locator=merge_locators(doc, start, end),
            file_sha256=doc.file_sha256,
        ))
        ordinal += 1
    return chunks
