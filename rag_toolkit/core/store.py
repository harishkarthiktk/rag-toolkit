"""All txtai calls live here. Nothing else in the toolkit imports txtai.

=============================================================================
Phase 4 probe results - txtai 9.1.0, faiss 1.15.1, torch 2.14.0, macOS arm64
=============================================================================
1. Content store        Embeddings(path=..., content=True). Confirmed working.
2. Extra fields         NOT returned by the plain search("query", k) form,
                        which yields only id/score/text. They ARE returned by
                        the SQL form with an explicit select list. So every
                        read goes through SQL.
   Nested dicts         NOT preserved. A dict field comes back as a JSON
                        string. We therefore serialize `locator` ourselves on
                        write and json.loads it on read, rather than depending
                        on txtai's implicit conversion.
3. String ids           Accepted. chunk_id "{sha16}_{ordinal:04d}" works.
4. Metadata filtering   SQL `where` works on scalar columns, including LIKE.
                        So --type and --source are real where clauses, not
                        post-filtering (post-filtering a top-k would silently
                        return fewer than k).
5. save() layout        Writes config.json, documents (SQLite), embeddings.
6. Dimensions           BAAI/bge-small-en-v1.5 -> 384, confirmed from a probe
                        vector. Tokenizer max_model_length 512, so the default
                        400-token chunk fits.
7. delete(ids)          Works with string ids, removing vectors and content
                        together. This is why there is no second store.

ANN backend: numpy, not faiss.
   txtai 9.1.0's faiss backend sets `nprobe` on an IndexIDMap, which faiss
   1.15.1 rejects with AttributeError, so faiss is unusable at these versions.
   numpy does exact search: better recall than an approximate index, fully
   deterministic, and no faiss dependency on the query path. The cost is a
   linear scan over an in-memory matrix, which is fine at the scale this tool
   targets (a project's documents) and would need revisiting past roughly a
   million chunks.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

from . import dedup as dedup_mod
from .models import Chunk, Citation

BACKEND = "numpy"

# Filtered queries over-fetch candidates before trimming. See search().
OVERFETCH = 20
MIN_OVERFETCH = 100

# Scalar columns written alongside the text. Nested data is JSON in `locator`.
FIELDS = ["source_path", "doc_type", "locator", "file_sha256",
          "char_start", "char_end", "chunker"]


def _mode(provider, which: str):
    """Select the provider's document/query prefix for one operation.

    This lives here, not at the call sites, because txtai vectorizes queries
    through the same hook as documents. Leaving it to callers would let any new
    caller embed under the wrong prefix, which produces no error at all - only
    quietly worse ranking.
    """
    switch = getattr(provider, "mode", None)
    return switch(which) if switch else contextlib.nullcontext()


class Store:
    """Thin wrapper over a txtai Embeddings index."""

    def __init__(self, path: Path, provider):
        self.path = Path(path)
        self.provider = provider
        self._emb = None

    # -- lifecycle ----------------------------------------------------------
    def exists(self) -> bool:
        return (self.path / "config.json").is_file()

    def open(self, create: bool = False):
        if self._emb is not None:
            return self._emb
        # Both branches need this. A saved config.json carries an external
        # provider's transform reference but none of its settings, so a loaded
        # index would resolve a transform that has nothing to embed with.
        self.provider.activate()
        if self.exists():
            # load() restores the model from the saved config, so constructing
            # with path= first would build the encoder twice per invocation.
            from txtai.embeddings import Embeddings

            emb = Embeddings()
            emb.load(str(self.path))
        elif create:
            from txtai.embeddings import Embeddings

            emb = Embeddings(**self.provider.txtai_config(),
                             content=True, backend=BACKEND)
        else:
            raise FileNotFoundError(self.path)
        self._emb = emb
        return emb

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.open(create=True).save(str(self.path))

    def count(self) -> int:
        try:
            return self.open().count()
        except Exception:
            return 0

    def dimensions(self) -> int:
        """Vector width, for the meta.json fingerprint.

        txtai records this itself once it has vectorized a batch, so prefer the
        recorded value: the probe below is a real network round trip under an
        HTTP provider, and it would run on an index that is already built.
        """
        emb = self.open(create=True)
        recorded = emb.config.get("dimensions")
        if recorded:
            return int(recorded)

        import numpy as np

        with _mode(self.provider, "document"):
            return int(np.asarray(emb.transform("probe")).ravel().size)

    # -- writes -------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], chunker_name: str):
        if not chunks:
            return
        rows = [
            (c.chunk_id, {
                "text": c.text,
                "source_path": c.source_path,
                "doc_type": c.doc_type,
                "locator": json.dumps(c.locator, sort_keys=True),
                "file_sha256": c.file_sha256,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "chunker": chunker_name,
            }, None)
            for c in chunks
        ]
        emb = self.open(create=True)
        with _mode(self.provider, "document"):
            emb.upsert(rows)

    def delete(self, chunk_ids: list[str]):
        """One call removes vectors and content together."""
        if chunk_ids:
            self.open(create=True).delete(chunk_ids)

    # -- reads --------------------------------------------------------------
    def search(self, text: str, limit: int,
               doc_types: list[str] | None = None,
               source: str | None = None,
               min_score: float = 0.0,
               dedup: float = 0.0) -> list[Citation]:
        emb = self.open()
        select = ", ".join(["id", "text", "score"] + FIELDS)
        where = [f"similar('{_escape(text)}')"]
        if doc_types:
            joined = ", ".join(f"'{_escape(t)}'" for t in doc_types)
            where.append(f"doc_type in ({joined})")
        if source:
            where.append(f"source_path like '%{_escape(source)}%'")

        # txtai applies the where clause AFTER an ANN candidate window sized
        # from `limit`, so a filtered-for doc_type that is not already near the
        # top simply vanishes: asking for 5 vtt hits can return 0 while asking
        # for 20 returns 7. Over-fetch when filtering, then trim.
        fetch = int(limit)
        if doc_types or source or dedup > 0:
            fetch = max(fetch * OVERFETCH, MIN_OVERFETCH)

        sql = f"select {select} from txtai where {' and '.join(where)} limit {fetch}"
        with _mode(self.provider, "query"):
            rows = emb.search(sql)
        hits = [_citation(row) for row in rows]
        # Suppress across the whole over-fetched candidate set, before trimming.
        # Trimming first would discard the candidates that make the over-fetch
        # worth doing.
        if dedup > 0 and hits:
            hits = dedup_mod.suppress(
                hits, self.vectors([h.chunk_id for h in hits]), dedup)
        hits = hits[:int(limit)]
        # Dense retrieval always returns the nearest neighbours, however far
        # away they are. A floor is the only way "no relevant match" can be
        # distinguished from "here is the least-bad chunk in the corpus".
        if min_score > 0:
            hits = [h for h in hits if h.score >= min_score]
        return hits

    def vectors(self, chunk_ids: list[str]) -> dict:
        """chunk_id -> its stored unit-norm vector.

        Reaches into txtai internals (`database.ids`, `ann.backend`), which is
        exactly why it lives in this module and nowhere else. Ids that cannot be
        resolved are simply absent: the caller treats a missing vector as "keep
        this hit", so a change in those internals degrades to today's behaviour
        instead of dropping results.
        """
        if not chunk_ids:
            return {}
        import numpy as np

        emb = self.open()
        backend = getattr(getattr(emb, "ann", None), "backend", None)
        if backend is None:
            return {}
        matrix = np.asarray(backend)
        out = {}
        for indexid, uid in emb.database.ids(list(chunk_ids)):
            if 0 <= indexid < len(matrix):
                out[uid] = matrix[indexid]
        return out

    def get(self, chunk_id: str) -> dict | None:
        select = ", ".join(["id", "text"] + FIELDS)
        rows = self.open().search(
            f"select {select} from txtai where id = '{_escape(chunk_id)}' limit 1")
        return rows[0] if rows else None

    def all_chunks(self, limit: int = 1_000_000) -> list[dict]:
        select = ", ".join(["id", "text"] + FIELDS)
        return self.open().search(f"select {select} from txtai limit {int(limit)}")


def _escape(value: str) -> str:
    return str(value).replace("'", "''")


def parse_locator(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


def _citation(row: dict) -> Citation:
    return Citation(
        chunk_id=row.get("id", ""),
        source_path=row.get("source_path", ""),
        doc_type=row.get("doc_type", ""),
        score=float(row.get("score", 0.0)),
        text=row.get("text", ""),
        display="",
        locator=parse_locator(row.get("locator")),
    )
