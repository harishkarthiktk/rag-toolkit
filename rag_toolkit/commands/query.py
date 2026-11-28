"""rag query - dense semantic retrieval.

Returns chunk text plus its citation, both read from the index. No source file
is opened on this path: for lossy formats like PDF the indexed text cannot be
reliably re-derived from the original anyway, so the index is the source of
truth for what was retrieved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .. import config
from ..chunkers import *  # noqa: F401,F403
from ..citations import formatter
from ..core import meta as mt, pipeline, tokens
from ..core.store import BACKEND, Store
from ..embedding import base as embedding
from ..errors import NO_HITS, OK, RagError, no_index
from ..registry import known_doc_types
from ..loaders import *  # noqa: F401,F403


def resolve(cfg, args):
    """Load meta, enforce the mismatch guard, return (meta, store)."""
    stored = mt.read(cfg.meta_file)
    if stored is None:
        raise no_index(str(cfg.project))

    provider = embedding.resolve(cfg, pinned=stored.get("embedding_provider"))
    _, unit, limit = provider.token_counter()
    current = mt.build(cfg, provider, stored.get("embedding_dim"),
                       unit, BACKEND)
    current["chunk_size"] = tokens.effective_size(cfg.chunk_size, limit)
    mt.check(stored, current)

    store = Store(cfg.store_path, provider)
    if not store.exists():
        raise no_index(str(cfg.project))
    return stored, store


def _doc_types(raw: str | None) -> list[str] | None:
    """Validate --type against the real doc_type set.

    An unknown value used to filter every row away and return zero hits, which
    reads exactly like "nothing in the corpus matched". Silent-empty is the
    failure this toolkit exists to prevent, so an unknown type is an error.
    """
    if not raw:
        return None
    wanted = [t.strip() for t in raw.split(",") if t.strip()]
    known = known_doc_types()
    unknown = [t for t in wanted if t not in known]
    if unknown:
        raise RagError(
            f"unknown doc type(s): {', '.join(unknown)}",
            remedy=f"valid types: {', '.join(known)}")
    return wanted or None


def run(args) -> int:
    cfg = config.load(Path(args.project))
    stored, store = resolve(cfg, args)

    k = args.k or cfg.top_k
    doc_types = _doc_types(args.doc_types)
    min_score = args.min_score if args.min_score is not None else cfg.min_score
    dedup = cfg.dedup_threshold if cfg.dedup else 0.0
    hits = store.search(args.text, k, doc_types=doc_types,
                        source=args.source, min_score=min_score, dedup=dedup)
    stale = pipeline.stale_files(cfg, stored.get("indexed_at", ""))

    if args.json:
        print(json.dumps({
            "query": args.text,
            "project": str(cfg.project),
            "k": k,
            "stale": bool(stale),
            "hits": [formatter.as_dict(h) for h in hits],
        }, indent=2))
        return OK if hits else NO_HITS

    if stale:
        print(f"warning: {len(stale)} source file(s) changed since indexing; "
              f"run: rag index", file=sys.stderr)

    if not hits:
        print("no hits")
        print("try: broader wording, a larger -k, or check `rag status`", file=sys.stderr)
        return NO_HITS

    if args.explain:
        print(f"model      {stored['embedding_model']} (dim {stored['embedding_dim']}) "
              f"via {stored['embedding_provider']}")
        print(f"chunking   {stored['chunker_strategy']} "
              f"{stored['chunk_size']}{stored['chunk_size_unit'][:3]} "
              f"overlap {stored['chunk_overlap']}")
        print(f"retrieval  {stored['retrieval_mode']} via {stored['ann_backend']}, "
              f"{store.count()} chunks, k={k}, min_score={min_score}")
        if doc_types or args.source:
            print(f"filters    type={doc_types or '-'} source={args.source or '-'}")
        collapsed = sum(len(h.duplicates) for h in hits)
        print(f"dedup      {('on at ' + str(dedup)) if dedup else 'off'}, "
              f"{collapsed} hit(s) collapsed")
        print()

    for rank, hit in enumerate(hits, start=1):
        if args.format == "context":
            print(formatter.context(hit, rank))
        else:
            print(formatter.human(hit, rank))
        if args.explain:
            print(f"    -> {hit.chunk_id}  locator={hit.locator}")
        print()
    return OK
