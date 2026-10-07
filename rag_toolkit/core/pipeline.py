"""crawl -> load -> chunk -> embed -> persist."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import CONFIG_DIR, REGISTRY_FILE, Config
from ..errors import RagError
from ..embedding import base as embedding
from ..registry import get_chunker, get_loader, resolve_chunker
from . import crawler, manifest as mf, meta as mt, tokens
from .store import BACKEND, Store


def _chunker_for(cfg: Config, path: Path):
    src = cfg.sources[0] if cfg.sources else None
    configured = src.chunker if src else "auto"
    name = resolve_chunker(path.suffix, configured)
    if configured == "auto" and cfg.chunk_strategy != "recursive":
        name = cfg.chunk_strategy
    fn = get_chunker(name)
    if fn is None:  # a T2 chunker not present yet
        name, fn = "recursive", get_chunker("recursive")
    return name, fn


def crawl_map(cfg: Config) -> dict[str, Path]:
    return {crawler.relative(cfg, p): p for p in crawler.crawl(cfg)}


def plan(cfg: Config, full: bool) -> tuple[dict, dict[str, Path], mf.Partition]:
    files = crawl_map(cfg)
    manifest = {} if full else mf.load(cfg.manifest_file)
    return manifest, files, mf.partition(manifest, files)


def run(cfg: Config, full: bool = False, verbose: bool = True) -> dict:
    manifest, files, part = plan(cfg, full)

    if full and cfg.index_path.exists():
        import shutil
        shutil.rmtree(cfg.index_path)

    # Only a fresh index gets to pick a provider: once vectors are stored the
    # provider is a property of them, not a preference. --full wiped the index
    # just above, so that counts as fresh.
    stored = mt.read(cfg.meta_file)
    provider = embedding.resolve(
        cfg, pinned=stored.get("embedding_provider") if stored else None)

    store = Store(cfg.store_path, provider)
    count, unit, limit = provider.token_counter()
    size = tokens.effective_size(cfg.chunk_size, limit)
    if size < cfg.chunk_size and verbose:
        print(f"note: chunk_size {cfg.chunk_size} clamped to {size} "
              f"({provider.model} accepts {limit} tokens)")

    # Step 4: one delete covering both changed and removed files.
    stale_ids = mf.chunk_ids_for(manifest, part.to_delete)
    if stale_ids and store.exists():
        store.delete(stale_ids)
    for rel in part.deleted:
        manifest.pop(rel, None)

    embedded = 0
    for rel in part.to_index:
        path = files[rel]
        load = get_loader(path.suffix)
        if load is None:
            continue
        doc = load(path, rel)
        name, chunk_fn = _chunker_for(cfg, path)
        chunks = chunk_fn(doc, size, cfg.chunk_overlap, count, min_size=cfg.chunk_min_size)
        store.upsert(chunks, name)
        mf.record(manifest, rel, path, doc.file_sha256, [c.chunk_id for c in chunks])
        embedded += len(chunks)
        if verbose:
            print(f"  {rel}: {len(chunks)} chunks ({doc.doc_type}/{name})")

    if embedded == 0 and not store.exists():
        raise RagError(
            "nothing to index: no files matched sources.include",
            remedy="check sources.include and depth in rag.yaml, then: rag index --dry-run")

    store.save()
    mf.save(cfg.manifest_file, manifest)

    current = mt.build(cfg, provider, store.dimensions(), unit, BACKEND)
    mt.write(cfg.meta_file, current)
    _register(cfg, store.count())

    return {"embedded": embedded, "files": len(part.to_index),
            "partition": part, "chunks": store.count(), "meta": current}


def _register(cfg: Config, chunks: int):
    """Record this project in the global registry, for `rag list`."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(REGISTRY_FILE.read_text()) if REGISTRY_FILE.is_file() else {}
    except (OSError, ValueError):
        data = {}
    data[str(cfg.project)] = {
        "name": cfg.name,
        "index_path": str(cfg.index_path),
        "last_indexed": mt.now(),
        "chunks": chunks,
    }
    REGISTRY_FILE.write_text(json.dumps(data, indent=2, sort_keys=True))


def stale_files(cfg: Config, indexed_at: str) -> list[str]:
    """Source files modified since the index was built (SPEC 6.7)."""
    from datetime import datetime, timezone

    try:
        when = datetime.strptime(indexed_at, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return []
    out = []
    for rel, path in crawl_map(cfg).items():
        try:
            if path.stat().st_mtime > when:
                out.append(rel)
        except OSError:
            continue
    return sorted(out)
