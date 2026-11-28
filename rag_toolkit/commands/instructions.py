"""rag init --add-instructions - write condensed rag guidance into agent rules files.

The guidance lives between BEGIN and END marker lines. Re-runs replace only that
span, so anything the user wrote outside the markers is never changed.
"""

from __future__ import annotations

from pathlib import Path

from ..config import TEMPLATES
from ..errors import RagError

BEGIN = "<!-- rag:begin -->"
END = "<!-- rag:end -->"
TARGETS = ("CLAUDE.md", "AGENTS.md")


def render_block() -> str:
    body = (TEMPLATES / "agent_instructions.md").read_text(encoding="utf-8").strip("\n")
    return f"{BEGIN}\n{body}\n{END}\n"


def merge_block(existing: str, block: str) -> str:
    """Return the full new text for a file. Pure. Raises RagError on bad markers."""
    nl = "\r\n" if "\r\n" in existing else "\n"
    wrapped = block.replace("\r\n", "\n").replace("\n", nl)
    lines = existing.splitlines(keepends=True)
    begins = [i for i, ln in enumerate(lines) if ln.strip() == BEGIN]
    ends = [i for i, ln in enumerate(lines) if ln.strip() == END]

    if not begins and not ends:
        if not existing.strip():
            return wrapped
        sep = "" if existing.endswith("\n") else nl
        return f"{existing}{sep}{nl}{wrapped}"

    if len(begins) == 1 and len(ends) == 1 and begins[0] < ends[0]:
        last = ends[0] == len(lines) - 1
        if last and not lines[-1].endswith("\n"):
            wrapped = wrapped.rstrip("\r\n")
        head = "".join(lines[: begins[0]])
        tail = "".join(lines[ends[0] + 1 :])
        return f"{head}{wrapped}{tail}"

    raise RagError(
        f"malformed rag markers: {len(begins)} begin, {len(ends)} end",
        remedy=f"delete the {BEGIN} ... {END} block by hand, then re-run",
    )


def plan_patch(old: str | None, block: str) -> tuple[str, str]:
    """Return (status, new_text). old is None when the file does not exist."""
    if old is None:
        return "created", merge_block("", block)
    new = merge_block(old, block)
    if new == old:
        return "unchanged", old
    has_begin = any(ln.strip() == BEGIN for ln in old.splitlines())
    return ("updated" if has_begin else "appended"), new


def _read(path: Path) -> str:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError as e:
        raise RagError(
            f"{path.name} is not valid UTF-8",
            remedy=f"convert {path.name} to UTF-8, then re-run",
        ) from e


def _write(path: Path, text: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(text)
    if _read(path) != text:
        raise RagError(f"failed to verify write to {path}")


def run_for_project(project: Path) -> None:
    block = render_block()

    present: list[Path] = []
    for name in TARGETS:
        path = project / name
        if path.is_symlink() and not path.exists():
            raise RagError(
                f"{name} is a dangling symlink",
                remedy=f"fix or remove {path}, then re-run",
            )
        if path.is_dir():
            raise RagError(f"{name} is a directory", remedy=f"remove or rename {path}")
        if path.exists():
            present.append(path)

    if not present:
        present = [project / "AGENTS.md"]

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in present:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)

    # Compute every merge before writing anything, so one bad file
    # cannot leave another target half-patched.
    plans = []
    for path in unique:
        old = _read(path) if path.exists() else None
        status, new = plan_patch(old, block)
        plans.append((path, status, new))

    for path, status, new in plans:
        if status != "unchanged":
            _write(path, new)
        print(f"{path.name}: {status}")
