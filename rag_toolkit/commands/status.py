"""rag status - what the index holds and whether it is behind the sources."""

from __future__ import annotations

from pathlib import Path

from .. import config
from ..chunkers import *  # noqa: F401,F403
from ..core import meta as mt, pipeline
from ..core.store import Store
from ..embedding import base as embedding
from ..errors import OK, no_index
from ..loaders import *  # noqa: F401,F403


def run(args) -> int:
    cfg = config.load(Path(args.project))
    stored = mt.read(cfg.meta_file)
    if stored is None:
        raise no_index(str(cfg.project))

    store = Store(cfg.store_path,
                  embedding.resolve(cfg, pinned=stored.get("embedding_provider")))
    files = pipeline.crawl_map(cfg)
    stale = pipeline.stale_files(cfg, stored.get("indexed_at", ""))

    print(f"project    {cfg.name}  ({cfg.project})")
    print(f"index      {cfg.index_path}")
    print(f"model      {stored['embedding_model']}  dim {stored['embedding_dim']} "
          f"via {stored['embedding_provider']}")
    print(f"chunking   {stored['chunker_strategy']}  "
          f"size {stored['chunk_size']} {stored['chunk_size_unit']}  "
          f"overlap {stored['chunk_overlap']}")
    print(f"retrieval  {stored['retrieval_mode']} via {stored['ann_backend']}")
    print(f"chunks     {store.count()}")
    print(f"files      {len(files)} matched by rag.yaml")
    print(f"indexed    {stored['indexed_at']}  (toolkit {stored['toolkit_commit']})")

    if stale:
        print(f"stale      {len(stale)} file(s) changed since indexing:")
        for rel in stale[:5]:
            print(f"             {rel}")
        if len(stale) > 5:
            print(f"             ... and {len(stale) - 5} more")
        print("           run: rag index")
    else:
        print("stale      0")
    return OK
