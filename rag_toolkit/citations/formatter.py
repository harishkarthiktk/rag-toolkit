"""Render a Citation for humans, for agents, and for prompts (SPEC 6.2).

A chunk without a rendered citation is not usable: the whole value of the
toolkit is that a retrieved passage says where it came from precisely enough
that a reader can go and check it.
"""

from __future__ import annotations

from ..core.models import Citation


def display(c: Citation) -> str:
    loc = c.locator or {}
    name = c.source_path

    if "ts_start" in loc:
        return f"{name} @ {_short(loc['ts_start'])}-{_short(loc.get('ts_end', ''))}"

    if "page" in loc:
        end = loc.get("page_end", loc["page"])
        pages = f"p.{loc['page']}" if end == loc["page"] else f"p.{loc['page']}-{end}"
        return f"{name} {pages}"

    lines = ""
    if "line_start" in loc:
        a, b = loc["line_start"], loc.get("line_end", loc["line_start"])
        lines = f":{a}" if a == b else f":{a}-{b}"

    if loc.get("symbol"):
        return f"{name}{lines} {loc['symbol']}"
    if loc.get("selector"):
        return f"{name}{lines} § {loc['selector']}"
    if loc.get("heading"):
        return f"{name}{lines} § {loc['heading']}"
    return f"{name}{lines}"


def _short(stamp: str) -> str:
    """Trim milliseconds; they are noise in a citation a human reads."""
    return stamp.split(".")[0] if stamp else ""


def human(c: Citation, rank: int, width: int = 88) -> str:
    head = f"[{rank}] {display(c)}   ({c.score:.3f})"
    body = "\n".join("    " + ln for ln in _wrap(c.text, width - 4))
    out = f"{head}\n{body}"
    if c.duplicates:
        # Name the suppressed locations. A collapsed hit that vanished without
        # trace would look like the corpus simply lacks it.
        where = ", ".join(display(d) for d in c.duplicates[:3])
        more = f" and {len(c.duplicates) - 3} more" if len(c.duplicates) > 3 else ""
        out += f"\n    +{len(c.duplicates)} near-identical: {where}{more}"
    return out


def context(c: Citation, rank: int) -> str:
    """Prompt-ready block: an LLM can cite straight from this."""
    return f"--- [{rank}] {display(c)} ---\n{c.text}"


def as_dict(c: Citation) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "source_path": c.source_path,
        "doc_type": c.doc_type,
        "score": round(c.score, 6),
        "text": c.text,
        "display": display(c),
        "locator": c.locator,
        "duplicates": [{"chunk_id": d.chunk_id,
                        "source_path": d.source_path,
                        "display": display(d)} for d in c.duplicates],
    }


def _wrap(text: str, width: int) -> list[str]:
    import textwrap

    out: list[str] = []
    for para in text.splitlines():
        out.extend(textwrap.wrap(para, width) or [""])
    return out
