"""Source code loader.

Locator resolves to: the source file's lines line_start..line_end inclusive,
plus the enclosing top-level symbol where one can be identified.

Symbol detection is regex-based, not a parser. It recognises the common
top-level declaration forms across the supported languages and will miss
anything unusual - decorators spanning lines, nested classes, generics-heavy
signatures. It is a citation aid, not an index of the language.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.models import Document, Span, sha256_file
from ..registry import CODE_EXTENSIONS, loader
from .text import read_text

SYMBOL = re.compile(
    r"^\s{0,4}(?:"
    r"(?:async\s+)?def\s+(?P<py>\w+)"
    r"|class\s+(?P<cls>\w+)"
    r"|func\s+(?:\([^)]*\)\s*)?(?P<go>\w+)"
    r"|fn\s+(?P<rs>\w+)"
    r"|(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+(?P<js>\w+)"
    r"|(?:export\s+)?(?:const|let|var)\s+(?P<jsconst>\w+)\s*=\s*(?:async\s*)?\("
    r"|(?:public|private|protected|static|final|\s)*[\w<>\[\]]+\s+(?P<java>\w+)\s*\([^;]*\)\s*\{"
    r")"
)


def symbol_at(line: str) -> str | None:
    m = SYMBOL.match(line)
    if not m:
        return None
    for key in ("py", "cls", "go", "rs", "js", "jsconst", "java"):
        if m.group(key):
            kind = {"py": "def", "cls": "class", "go": "func", "rs": "fn"}.get(key, "")
            return f"{kind} {m.group(key)}()".strip() if kind in ("def", "func", "fn") \
                else (f"class {m.group(key)}" if key == "cls" else f"{m.group(key)}()")
    return None


@loader("code", *sorted(CODE_EXTENSIONS))
def load(path: Path, rel: str | None = None) -> Document:
    content = read_text(path)
    spans: list[Span] = []
    offset = 0
    current = ""

    for i, line in enumerate(content.splitlines(keepends=True), start=1):
        found = symbol_at(line.rstrip("\n"))
        if found:
            current = found
        spans.append(Span(offset, offset + len(line), {
            "line_start": i, "line_end": i, "symbol": current,
        }))
        offset += len(line)

    return Document(
        source_path=rel or path.name,
        content=content,
        doc_type="code",
        file_sha256=sha256_file(path),
        spans=spans,
    )
