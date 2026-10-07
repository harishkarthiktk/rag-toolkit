"""meta.json: what the index was built with, and the mismatch guard (SPEC 6.5).

Editing chunk_size or the model in rag.yaml without rebuilding silently
returns garbage - the index still answers, just wrongly. That is the highest
severity failure mode in this design, so a mismatch is a hard error, never a
warning, and never a silent auto-rebuild.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ..errors import mismatch

SCHEMA_VERSION = 2

# Any of these changing invalidates the index.
GUARDED = [
    "schema_version",
    "embedding_provider",
    "embedding_model",
    "embedding_dim",
    "chunker_strategy",
    "chunk_size",
    "chunk_size_unit",
    "chunk_overlap",
    "retrieval_mode",
    "ann_backend",
]


def toolkit_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[2]),
             "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build(cfg, provider, dim: int, unit: str, backend: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "embedding_provider": provider.name,
        "embedding_model": provider.model,
        "embedding_dim": dim,
        "chunker_strategy": cfg.chunk_strategy,
        "chunk_size": cfg.chunk_size,
        "chunk_size_unit": unit,
        "chunk_overlap": cfg.chunk_overlap,
        "retrieval_mode": "dense",
        "ann_backend": backend,
        "indexed_at": now(),
        "toolkit_commit": toolkit_commit(),
    }


def read(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def check(stored: dict, current: dict):
    """Raise on the first guarded field that differs."""
    for field in GUARDED:
        was, now = stored.get(field), current.get(field)
        if was != now:
            raise mismatch(field, was, now)
