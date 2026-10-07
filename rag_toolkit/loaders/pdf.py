"""PDF loader via pymupdf.

Locator resolves to: the full extracted text of `page`, re-extracted with the
same pymupdf version.

Why the locator is a page and not a character offset into the file: PDF is a
page-description format, not a text format. There is no text layer to index
into - only positioned glyph runs whose reading order is reconstructed
heuristically at extraction time. A byte offset into the source would be
meaningless, so the page is the finest address that stays true, and the
in-page offsets below are into OUR extracted text, not into the file.

This is also why extracted text is persisted at index time rather than
re-derived on query: change pymupdf and the reconstruction can shift, and for
a scanned PDF there is no text in the file at all.
"""

from __future__ import annotations

from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import loader


@loader("pdf", ".pdf")
def load(path: Path, rel: str | None = None) -> Document:
    import fitz

    pieces: list[str] = []
    spans: list[Span] = []
    offset = 0

    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if not text:
                continue  # image-only page, nothing citable
            piece = text + "\n\n"
            spans.append(Span(offset, offset + len(piece), {
                "page": number,
                "page_char_start": 0,
                "page_char_end": len(text),
            }))
            pieces.append(piece)
            offset += len(piece)

    return Document(
        source_path=rel or path.name,
        content="".join(pieces),
        doc_type="pdf",
        file_sha256=sha256_file(path),
        spans=spans,
    )
