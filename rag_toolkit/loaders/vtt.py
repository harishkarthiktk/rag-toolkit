"""WebVTT loader with cue merging (SPEC 6.4).

Locator resolves to: the concatenated text of all cues whose timestamps fall
within ts_start..ts_end.

UNVERIFIED AGAINST A REAL TRANSCRIPT. The merge thresholds below were written
to spec, not tuned on data. Run `rag verify` once a .vtt is indexed.

Why merging happens here and not in the chunker: a transcript with one short
line per cue and no speaker labels yields useless six-word chunks, and the
chunker cannot recover timestamp ranges it never saw. Merging is therefore part
of extraction.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import loader
from .text import read_text

TIMING = re.compile(
    r"(\d{2,}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})\s*-->\s*"
    r"(\d{2,}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
)
TAGS = re.compile(r"</?[cvibu][^>]*>|</?\d+>")

# Merge until this many characters, then look for a clean break.
TARGET_CHARS = 1600
# A pause longer than this is treated as a paragraph boundary.
GAP_SECONDS = 2.0
# Cues that are only a placeholder label carry no content.
PLACEHOLDERS = {"speaker", "inaudible", "silence", "music", "applause"}


def _seconds(stamp: str) -> float:
    stamp = stamp.replace(",", ".")
    parts = stamp.split(":")
    if len(parts) == 2:
        parts = ["0"] + parts
    h, m, s = parts
    return int(h) * 3600 + int(m) * 60 + float(s)


def _hhmmss(stamp: str) -> str:
    total = _seconds(stamp)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def parse_cues(raw: str) -> list[tuple[str, str, str]]:
    """Return (ts_start, ts_end, text) triples, placeholders dropped."""
    cues: list[tuple[str, str, str]] = []
    block: list[str] = []
    timing: tuple[str, str] | None = None

    def flush():
        if timing and block:
            text = " ".join(TAGS.sub("", ln).strip() for ln in block).strip()
            text = " ".join(text.split())
            if text and text.casefold().strip(":-") not in PLACEHOLDERS:
                cues.append((timing[0], timing[1], text))

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("WEBVTT"):
            continue
        m = TIMING.search(stripped)
        if m:
            flush()
            timing = (m.group(1), m.group(2))
            block = []
            continue
        if not stripped:
            flush()
            timing, block = None, []
            continue
        if timing is not None:
            block.append(stripped)
    flush()
    return cues


def merge_cues(cues):
    """Group cues into paragraph-sized blocks.

    Breaks preferentially at a sentence end, or at a pause longer than
    GAP_SECONDS, once the block is big enough to be worth retrieving against.
    """
    blocks = []
    cur: list[tuple[str, str, str]] = []
    size = 0

    for idx, cue in enumerate(cues):
        cur.append(cue)
        size += len(cue[2]) + 1

        if size < TARGET_CHARS // 2:
            continue

        ends_sentence = cue[2].rstrip().endswith((".", "?", "!"))
        gap = False
        if idx + 1 < len(cues):
            gap = _seconds(cues[idx + 1][0]) - _seconds(cue[1]) > GAP_SECONDS

        if size >= TARGET_CHARS or ends_sentence or gap:
            blocks.append(cur)
            cur, size = [], 0

    if cur:
        blocks.append(cur)
    return blocks


@loader("vtt", ".vtt", ".srt")
def load(path: Path, rel: str | None = None) -> Document:
    cues = parse_cues(read_text(path))
    blocks = merge_cues(cues)

    pieces: list[str] = []
    spans: list[Span] = []
    offset = 0
    cue_no = 0

    for block in blocks:
        text = " ".join(c[2] for c in block)
        piece = text + "\n\n"
        spans.append(Span(offset, offset + len(piece), {
            "ts_start": _hhmmss(block[0][0]),
            "ts_end": _hhmmss(block[-1][1]),
            "cue_start": cue_no,
            "cue_end": cue_no + len(block) - 1,
        }))
        pieces.append(piece)
        offset += len(piece)
        cue_no += len(block)

    return Document(
        source_path=rel or path.name,
        content="".join(pieces),
        doc_type="vtt",
        file_sha256=sha256_file(path),
        spans=spans,
    )
