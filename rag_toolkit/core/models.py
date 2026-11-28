"""Core dataclasses. See SPEC 6.1.

Span is the load-bearing type. Loaders extract plaintext, and extraction
destroys position: once you hold a clean string you no longer know which line,
page or cue any character came from. Span preserves that mapping so the chunker
can attach a locator to every chunk afterwards.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

# Width of the file-hash prefix in a chunk_id. 8 hex chars is 32 bits, where
# collisions become non-trivial in the low tens of thousands of files, and a
# collision silently merges two unrelated documents' chunks under shared ids.
HASH_PREFIX = 16


@dataclass
class Span:
    """Maps a character range in Document.content back to the source file."""

    char_start: int
    char_end: int
    locator: dict


@dataclass
class Document:
    source_path: str          # relative to project root
    content: str              # extracted plaintext
    doc_type: str
    file_sha256: str
    spans: list[Span] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    source_path: str
    doc_type: str
    text: str
    char_start: int
    char_end: int
    locator: dict
    file_sha256: str


@dataclass
class Citation:
    chunk_id: str
    source_path: str
    doc_type: str
    score: float
    text: str
    display: str
    locator: dict
    # Near-identical hits this one displaced. Reported, never silently dropped.
    duplicates: list = field(default_factory=list)


def make_chunk_id(file_sha256: str, ordinal: int) -> str:
    """Stable, content-derived chunk id.

    Never a counter or uuid: re-indexing an unchanged file must produce
    identical ids, otherwise incremental indexing cannot detect no-ops.
    """
    return f"{file_sha256[:HASH_PREFIX]}_{ordinal:04d}"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    """Normalization used by the SPEC 6.3 invariant-2 containment check."""
    return " ".join(text.split()).casefold()
