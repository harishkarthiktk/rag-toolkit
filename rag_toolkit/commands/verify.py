"""rag verify - confirm stored citations still point at the right text.

This is the guard against the failure that matters most: a citation that looks
plausible but points somewhere else. A missing citation is visibly missing; one
that is off by two pages or thirty seconds reads as normal and quietly destroys
trust in every other result.

It re-opens and re-parses source files, which is affordable only because it is
off the query path and user-invoked.

Sampling is deterministic, seeded from each file's own hash, so a pass is
reproducible and a failure can be re-triggered. Random sampling would make a
green run meaningless.
"""

from __future__ import annotations

import random
from pathlib import Path

from .. import config
from ..chunkers import *  # noqa: F401,F403
from ..core import manifest as mf, meta as mt
from ..core.models import normalize
from ..core.store import Store, parse_locator
from ..embedding import base as embedding
from ..errors import OK, RagError, no_index
from ..loaders import *  # noqa: F401,F403
from ..loaders import vtt as vtt_loader
from ..registry import get_loader

SAMPLE = 3


def resolve_region(path: Path, doc_type: str, locator: dict) -> str | None:
    """Re-read the source and return the text the locator points at.

    Each branch mirrors the "locator resolves to" rule in its loader module.
    """
    if doc_type in ("text", "markdown", "code"):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        a = max(1, int(locator.get("line_start", 1)))
        b = min(len(lines), int(locator.get("line_end", a)))
        return "\n".join(lines[a - 1:b])

    if doc_type == "vtt":
        cues = vtt_loader.parse_cues(path.read_text(encoding="utf-8", errors="replace"))
        a = vtt_loader._seconds(locator.get("ts_start", "00:00:00.000"))
        b = vtt_loader._seconds(locator.get("ts_end", "99:00:00.000"))
        inside = [t for s, e, t in cues
                  if vtt_loader._seconds(s) >= a - 0.001
                  and vtt_loader._seconds(e) <= b + 0.001]
        return " ".join(inside)

    if doc_type == "pdf":
        try:
            import fitz
        except ImportError:
            return None
        with fitz.open(path) as pdf:
            first = int(locator.get("page", 1)) - 1
            last = int(locator.get("page_end", locator.get("page", 1))) - 1
            if not 0 <= first < pdf.page_count:
                return None
            last = min(max(last, first), pdf.page_count - 1)
            return "\n".join(pdf[n].get_text() for n in range(first, last + 1))

    if doc_type == "html":
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            return None
        from ..loaders.html import BLOCKS, DROP

        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for tag in soup(DROP):
            tag.decompose()
        blocks = soup.find_all(BLOCKS)
        a = int(locator.get("block_start", 0))
        b = int(locator.get("block_end", a))
        if not blocks or a < 0:
            return soup.get_text(" ")
        return " ".join(n.get_text(" ", strip=True) for n in blocks[a:b + 1])

    return None


def run(args) -> int:
    cfg = config.load(Path(args.project))
    stored = mt.read(cfg.meta_file)
    if stored is None:
        raise no_index(str(cfg.project))
    store = Store(cfg.store_path,
                  embedding.resolve(cfg, pinned=stored.get("embedding_provider")))
    if not store.exists():
        raise no_index(str(cfg.project))

    manifest = mf.load(cfg.manifest_file)
    if not manifest:
        raise no_index(str(cfg.project))

    by_id = {row["id"]: row for row in store.all_chunks()}
    per_type: dict[str, list[int]] = {}
    failures: list[str] = []
    missing_sources = 0

    for rel, entry in sorted(manifest.items()):
        path = cfg.project / rel
        ids = entry.get("chunk_ids", [])
        if not ids:
            continue
        if not path.is_file():
            missing_sources += 1
            continue

        if args.all:
            picked = ids
        else:
            rng = random.Random(entry.get("sha256", rel))
            picked = rng.sample(ids, min(SAMPLE, len(ids)))

        for cid in picked:
            row = by_id.get(cid)
            if row is None:
                failures.append(f"{rel}: chunk {cid} in manifest but not in index")
                continue
            doc_type = row.get("doc_type", "")
            stats = per_type.setdefault(doc_type, [0, 0])
            region = resolve_region(path, doc_type, parse_locator(row.get("locator")))
            stats[1] += 1
            if region is None:
                failures.append(f"{rel}: cannot resolve locator for {doc_type}")
            elif normalize(row.get("text", "")) in normalize(region):
                stats[0] += 1
            else:
                failures.append(
                    f"{rel}: {cid} text not found at its locator\n"
                    f"    locator {row.get('locator')}\n"
                    f"    chunk   {row.get('text','')[:90]!r}\n"
                    f"    source  {region[:90]!r}")

    scope = "all chunks" if args.all else f"{SAMPLE} chunks per file (seeded)"
    print(f"verify: {scope}\n")
    for doc_type, (ok, total) in sorted(per_type.items()):
        mark = "pass" if ok == total else "FAIL"
        print(f"  {doc_type:9s} {ok}/{total}  {mark}")

    if missing_sources:
        print(f"\n  {missing_sources} indexed file(s) no longer on disk "
              f"(query still works; run `rag index` to prune)")

    if failures:
        print(f"\n{len(failures)} failure(s):")
        for line in failures[:10]:
            print(f"  {line}")
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more")
        raise RagError(
            "citation verification failed",
            remedy="if a parser was upgraded since indexing, run: rag index --full")

    if not per_type:
        print("  nothing to verify")
    else:
        print("\nall sampled citations resolve correctly")
    return OK
