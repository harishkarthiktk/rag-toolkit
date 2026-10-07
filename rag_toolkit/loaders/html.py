"""HTML loader via BeautifulSoup.

Locator resolves to: the .get_text() output of the node matched by `selector`.

Extraction is lossy by design - tags are dropped and whitespace collapses - so
the extracted text is not a slice of the source bytes. That is exactly why the
loader contract checks normalized containment rather than string equality.
"""

from __future__ import annotations

from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import loader
from .text import read_text

# Elements treated as citable units. Anything else is folded into its parent.
BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre",
          "blockquote", "td", "th", "figcaption"]
DROP = ["script", "style", "noscript", "template", "svg"]


def _selector(node) -> str:
    """A short, readable path to the node. Not guaranteed unique."""
    parts = []
    for parent in list(node.parents)[::-1]:
        if parent.name in (None, "[document]", "html"):
            continue
        parts.append(parent.name)
    parts.append(node.name)
    if node.get("id"):
        return f"#{node['id']}"
    return " > ".join(parts[-3:])


@loader("html", ".html", ".htm", ".xhtml")
def load(path: Path, rel: str | None = None) -> Document:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(read_text(path), "html.parser")
    for tag in soup(DROP):
        tag.decompose()

    pieces: list[str] = []
    spans: list[Span] = []
    offset = 0

    for order, node in enumerate(soup.find_all(BLOCKS)):
        text = " ".join(node.get_text(" ", strip=True).split())
        if not text:
            continue
        piece = text + "\n\n"
        # block_index is the citable address. The selector is for humans and is
        # not guaranteed unique, so it cannot be what verify resolves against.
        spans.append(Span(offset, offset + len(piece), {
            "selector": _selector(node),
            "block_index": order,
        }))
        pieces.append(piece)
        offset += len(piece)

    if not spans:  # no block elements, fall back to the whole document
        text = " ".join(soup.get_text(" ", strip=True).split())
        spans = [Span(0, len(text), {"selector": "body", "block_index": -1})]
        pieces = [text]

    return Document(
        source_path=rel or path.name,
        content="".join(pieces),
        doc_type="html",
        file_sha256=sha256_file(path),
        spans=spans,
    )
