"""rag eval - score retrieval against a hand-written golden set.

Without this, every retrieval change is unfalsifiable: altering chunk overlap or
a dedup threshold produces different results with no way to tell better from
worse. This turns that into a number you can compare across runs.

No LLM and no network. A hit counts when it contains an expected snippet, so the
whole command is containment plus arithmetic and a run is fully reproducible.

The golden set keys on snippets rather than chunk ids or line numbers on
purpose. A chunk_id is derived from the file's content hash, so it changes the
moment the file is edited, and line numbers shift for the same reason. A
copy-pasted sentence survives both, and survives re-chunking.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .. import config
from ..core.models import normalize
from ..errors import OK, RagError
from . import query as query_cmd

DEFAULT_QUERIES = "rag-eval.jsonl"


def queries_path(cfg, override: str | None) -> Path:
    if override:
        return Path(override)
    return cfg.project / DEFAULT_QUERIES


def load_queries(path: Path) -> list[dict]:
    """One JSON object per line: {"query": str, "expect": str | list[str]}.

    Lives in the project root rather than .rag/, because it is written by hand
    and belongs in version control next to rag.yaml.
    """
    if not path.is_file():
        raise RagError(
            f"no golden set at {path}",
            remedy=f'create it: one JSON object per line, '
                   f'{{"query": "...", "expect": "a sentence from the answer"}}')

    out = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise RagError(f"{path}:{number}: not valid JSON ({exc})",
                           remedy="one complete JSON object per line") from exc

        text = row.get("query")
        expect = row.get("expect")
        if not text or not expect:
            raise RagError(f"{path}:{number}: needs both 'query' and 'expect'",
                           remedy='e.g. {"query": "...", "expect": "..."}')
        out.append({"query": text,
                    "expect": [expect] if isinstance(expect, str) else list(expect)})

    if not out:
        raise RagError(f"{path} has no queries", remedy="add at least one line")
    return out


def matched(hit_text: str, expected: list[str]) -> set[int]:
    """Indices of expected snippets contained in this hit.

    Uses the same normalization as `verify`, so whitespace and case differences
    between the document and a pasted snippet do not read as a miss.
    """
    haystack = normalize(hit_text)
    return {i for i, snippet in enumerate(expected)
            if normalize(snippet) in haystack}


def score_one(hits: list, expected: list[str], k: int) -> dict:
    """Per-query metrics under binary relevance.

    A hit is relevant when it supplies an expected snippet nothing above it
    already supplied, so two chunks covering the same snippet do not both earn
    credit.
    """
    credited: set[int] = set()
    relevance: list[int] = []
    first_rank = 0

    for rank, hit in enumerate(hits[:k], 1):
        fresh = matched(hit.text, expected) - credited
        relevance.append(1 if fresh else 0)
        if fresh:
            credited |= fresh
            first_rank = first_rank or rank

    dcg = sum(rel / math.log2(rank + 1)
              for rank, rel in enumerate(relevance, 1) if rel)
    ideal = sum(1 / math.log2(rank + 1)
                for rank in range(1, min(k, len(expected)) + 1))

    return {
        "hit": 1.0 if credited else 0.0,
        "recall": len(credited) / len(expected),
        "rr": 1.0 / first_rank if first_rank else 0.0,
        "ndcg": (dcg / ideal) if ideal else 0.0,
        "found": len(credited),
        "expected": len(expected),
    }


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    return {name: sum(r[name] for r in rows) / n
            for name in ("hit", "recall", "rr", "ndcg")}


def run(args) -> int:
    cfg = config.load(Path(args.project))
    path = queries_path(cfg, args.queries)
    golden = load_queries(path)

    # Same guard a real query goes through, so eval can never quietly score
    # against an index built with different settings than the config describes.
    _, store = query_cmd.resolve(cfg, args)

    k = args.k or cfg.top_k
    dedup = cfg.dedup_threshold if cfg.dedup else 0.0

    rows = []
    for item in golden:
        hits = store.search(item["query"], k,
                            min_score=cfg.min_score, dedup=dedup)
        score = score_one(hits, item["expect"], k)
        score["query"] = item["query"]
        rows.append(score)

    totals = aggregate(rows)

    if args.json:
        print(json.dumps({
            "queries": str(path),
            "count": len(rows),
            "k": k,
            "dedup": dedup,
            "metrics": totals,
            "results": rows,
        }, indent=2))
        return OK

    print(f"eval: {path.name}  ({len(rows)} queries, k={k}, "
          f"dedup={'off' if not dedup else dedup})\n")
    print(f"  hit@{k}      {totals['hit']:.3f}")
    print(f"  recall@{k}   {totals['recall']:.3f}")
    print(f"  MRR         {totals['rr']:.3f}")
    print(f"  nDCG@{k}     {totals['ndcg']:.3f}")

    # The aggregate says whether retrieval is good. Only the misses say what to
    # fix, so they are the part worth printing.
    misses = [r for r in rows if r["found"] < r["expected"]]
    if misses:
        print(f"\n{len(misses)} query/queries missing expected text:")
        for row in misses[:10]:
            print(f"  {row['found']}/{row['expected']}  {row['query']!r}")
        if len(misses) > 10:
            print(f"  ... and {len(misses) - 10} more")
    else:
        print("\nevery expected snippet retrieved")
    return OK
