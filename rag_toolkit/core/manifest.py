"""Incremental indexing bookkeeping (SPEC 6.6).

manifest.json maps each indexed file to its hash, cheap stat fields, and the
chunk ids it produced. The chunk ids are what make an incremental delete
possible without re-reading the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .models import sha256_file


@dataclass
class Partition:
    unchanged: list[str]
    changed: list[str]
    new: list[str]
    deleted: list[str]

    @property
    def to_index(self) -> list[str]:
        return sorted(self.changed + self.new)

    @property
    def to_delete(self) -> list[str]:
        return sorted(self.changed + self.deleted)

    def summary(self) -> str:
        return (f"unchanged {len(self.unchanged)}, changed {len(self.changed)}, "
                f"new {len(self.new)}, deleted {len(self.deleted)}")


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def stat_entry(path: Path) -> tuple[int, int]:
    st = path.stat()
    return int(st.st_mtime), st.st_size


def partition(manifest: dict, files: dict[str, Path]) -> Partition:
    """Split the crawl against the manifest.

    mtime and size are a cheap prefilter; the file is only hashed when those
    differ. Hashing every file on every run would dominate the runtime of an
    otherwise no-op index.
    """
    unchanged, changed, new = [], [], []

    for rel, path in files.items():
        entry = manifest.get(rel)
        if entry is None:
            new.append(rel)
            continue
        mtime, size = stat_entry(path)
        if entry.get("mtime") == mtime and entry.get("size") == size:
            unchanged.append(rel)
        elif entry.get("sha256") == sha256_file(path):
            # Touched but identical content: refresh stats, do not re-embed.
            entry["mtime"], entry["size"] = mtime, size
            unchanged.append(rel)
        else:
            changed.append(rel)

    deleted = [rel for rel in manifest if rel not in files]
    return Partition(sorted(unchanged), sorted(changed), sorted(new), sorted(deleted))


def chunk_ids_for(manifest: dict, rels: list[str]) -> list[str]:
    out: list[str] = []
    for rel in rels:
        out.extend(manifest.get(rel, {}).get("chunk_ids", []))
    return out


def record(manifest: dict, rel: str, path: Path, sha: str, chunk_ids: list[str]):
    mtime, size = stat_entry(path)
    manifest[rel] = {"sha256": sha, "mtime": mtime, "size": size,
                     "chunk_ids": chunk_ids}
