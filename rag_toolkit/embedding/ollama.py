"""Ollama embeddings, via txtai's `external` vectorization method.

Three things about txtai shape this module:

1. TRANSFORM_REF is written verbatim into the index's config.json, because
   txtai resolves a string transform by import. Renaming or moving Transform
   breaks every index already built with it.
2. txtai instantiates that class with no arguments, so the model, url and
   prefixes cannot be passed through txtai. They are published to module state
   by activate() before the index is opened, which is why state lives here
   rather than on the provider.
3. Indexing and querying share one vectorization hook, so the document/query
   split is a mode flag rather than two functions. store.py owns the switching.

Vectors come back L2-normalized already; txtai normalizes again, which is a
division by 1.0 and therefore harmless.

Nothing here touches the HuggingFace Hub, including for tokenization.
"""

from __future__ import annotations

import contextlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from ..core import tokens
from ..errors import RagError

DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_URL = "http://localhost:11434"
TRANSFORM_REF = "rag_toolkit.embedding.ollama.Transform"

# One HTTP request per batch, so txtai's 1024 default would be a single huge
# POST and an all-or-nothing failure unit.
BATCH = 64

PROBE_TIMEOUT = 2.0
EMBED_TIMEOUT = 300.0

# Real input ceilings. Borrowing the matching HuggingFace tokenizer would
# measure chunks in exact tokens, but it would also put the HF Hub back on the
# path of a provider whose whole point is not needing it, so chunks are sized by
# character estimate against the true limit instead.
LIMITS = {DEFAULT_MODEL: 8192}
FALLBACK_LIMIT = 2048

_SETTINGS: Settings | None = None
_MODE = "document"


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    url: str = DEFAULT_URL
    prefixes: dict = field(default_factory=dict)


def settings_from(raw: dict) -> Settings:
    return Settings(
        model=raw.get("model") or DEFAULT_MODEL,
        url=(raw.get("url") or DEFAULT_URL).rstrip("/"),
        prefixes=dict(raw.get("prefixes") or {}),
    )


def configure(settings: Settings) -> None:
    global _SETTINGS
    _SETTINGS = settings


@contextlib.contextmanager
def mode(which: str):
    """Select the prefix for one operation, restoring whatever was set before."""
    global _MODE
    previous = _MODE
    _MODE = which
    try:
        yield
    finally:
        _MODE = previous


def _active() -> Settings:
    if _SETTINGS is None:
        raise RagError(
            "ollama embedding settings were never published",
            remedy="this is a bug: Store.open() must call provider.activate()")
    return _SETTINGS


def _bare(model: str) -> str:
    """Drop the tag: `ollama ls` says nomic-embed-text:latest, configs say nomic-embed-text."""
    return model.split(":", 1)[0]


def _request(url: str, payload: dict | None, timeout: float) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _embed(texts: list[str]) -> list[list[float]]:
    settings = _active()
    url = f"{settings.url}/api/embed"
    try:
        body = _request(url, {"model": settings.model, "input": texts}, EMBED_TIMEOUT)
    except urllib.error.HTTPError as exc:
        raise RagError(
            f"ollama returned HTTP {exc.code} embedding {len(texts)} chunk(s)",
            remedy=f"check the model exists: ollama pull {settings.model}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise RagError(
            f"lost contact with ollama at {settings.url}: {exc}",
            remedy="start ollama, then re-run (partial work is not saved)") from exc

    vectors = body.get("embeddings")
    # A short batch would silently misalign vectors with chunk ids, attaching
    # every citation to the wrong text.
    if not vectors or len(vectors) != len(texts):
        raise RagError(
            f"ollama returned {len(vectors or [])} vectors for {len(texts)} inputs",
            remedy=f"check `ollama ls` lists {settings.model} as an embedding model")
    return vectors


class Transform:
    """The callable txtai resolves from TRANSFORM_REF and instantiates itself."""

    def __call__(self, texts):
        import numpy as np

        prefix = _active().prefixes.get(_MODE, "")
        return np.asarray(_embed([prefix + t for t in texts]), dtype=np.float32)


def tags(url: str, timeout: float = PROBE_TIMEOUT) -> list[str]:
    try:
        body = _request(f"{url}/api/tags", None, timeout)
    except (urllib.error.URLError, OSError, ValueError):
        return []
    return [m.get("name", "") for m in body.get("models") or []]


def has_model(url: str, model: str, timeout: float = PROBE_TIMEOUT) -> bool:
    wanted = _bare(model)
    return any(_bare(name) == wanted for name in tags(url, timeout))


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.model

    def available(self) -> bool:
        return has_model(self.settings.url, self.model)

    def txtai_config(self) -> dict:
        # No `path`: txtai infers method=external from `transform` alone, and
        # learns the dimension from the first batch.
        return {"transform": TRANSFORM_REF, "batch": BATCH}

    def activate(self) -> None:
        configure(self.settings)

    def mode(self, which: str):
        return mode(which)

    def token_counter(self):
        return tokens.char_counter(LIMITS.get(_bare(self.model), FALLBACK_LIMIT))
