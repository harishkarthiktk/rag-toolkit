"""Depth-limited file discovery (SPEC 5, Phase 2).

depth semantics, asserted here and documented in the README because ambiguity
is a common source of a silently-empty index:

    depth: 0  ->  only files sitting directly in `path`
    depth: N  ->  descend N directory levels below `path`

So depth 1 on `.` reaches `./a.md` and `./sub/b.md`, but not `./sub/deep/c.md`.
"""

from __future__ import annotations

import fnmatch
import os
import subprocess
from pathlib import Path

from ..config import Config, Source
from ..registry import get_loader

# Always skipped, regardless of config. These never contain corpus material and
# walking them is slow enough to matter.
ALWAYS_SKIP = {
    ".git", ".rag", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
    ".next", ".turbo", ".cache",
}


def _matches(rel_name: str, rel_path: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(rel_name, pat):
            return True
        # "**/x/**" should also match "x/..." at the root.
        if pat.startswith("**/") and fnmatch.fnmatch(rel_path, pat[3:]):
            return True
    return False


def _gitignored(project: Path, paths: list[Path]) -> set[Path]:
    """Ask git which paths are ignored. Returns empty set outside a repo."""
    if not paths:
        return set()
    try:
        proc = subprocess.run(
            ["git", "-C", str(project), "check-ignore", "--stdin"],
            input="\n".join(str(p) for p in paths),
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode not in (0, 1):
        return set()
    return {Path(line) for line in proc.stdout.splitlines() if line}


def _walk_source(cfg: Config, src: Source) -> list[Path]:
    root = (cfg.project / src.path).resolve()
    if not root.is_dir():
        return []

    found: list[Path] = []
    max_bytes = cfg.max_file_mb * 1024 * 1024

    for dirpath, dirnames, filenames in os.walk(root, followlinks=cfg.follow_symlinks):
        here = Path(dirpath)
        level = len(here.relative_to(root).parts)

        dirnames[:] = [
            d for d in dirnames
            if d not in ALWAYS_SKIP and not (d.startswith(".") and d != ".")
        ]
        if level >= src.depth:
            dirnames[:] = []

        for name in filenames:
            path = here / name
            if path.is_symlink() and not cfg.follow_symlinks:
                continue
            if get_loader(path.suffix) is None:
                continue

            rel = path.relative_to(cfg.project).as_posix()
            if not _matches(name, rel, src.include):
                continue
            if src.exclude and _matches(name, rel, src.exclude):
                continue
            try:
                if path.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            found.append(path)

    return found


def crawl(cfg: Config) -> list[Path]:
    """Return the sorted, deduplicated set of files to index."""
    seen: list[Path] = []
    for src in cfg.sources:
        seen.extend(_walk_source(cfg, src))

    unique = sorted(set(seen))
    if cfg.respect_gitignore:
        ignored = _gitignored(cfg.project, unique)
        unique = [p for p in unique if p not in ignored]
    return unique


def relative(cfg: Config, path: Path) -> str:
    return path.resolve().relative_to(cfg.project).as_posix()
