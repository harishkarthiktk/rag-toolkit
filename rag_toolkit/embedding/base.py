"""Embedding providers: each decides how txtai embeds, never what it stores.

A provider hands back the txtai vectorization kwargs it needs and nothing else.
store.py adds the storage options, so txtai stays the only embedding engine and
the only vector store, and this package never imports txtai.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..errors import RagError, mismatch, provider_unavailable

LOCAL = "local"
OLLAMA = "ollama"
AUTO = "auto"


@runtime_checkable
class Provider(Protocol):
    name: str   # pinned into meta.json and guarded
    model: str  # provider-native model id

    def available(self) -> bool: ...

    def txtai_config(self) -> dict:
        """Vectorization kwargs for Embeddings(...), used only on index create."""
        ...

    def activate(self) -> None:
        """Publish settings the transform will need. Called before every open()."""
        ...

    def token_counter(self):
        """(count_fn, unit, max_input_tokens)."""
        ...


def build(cfg, name: str) -> Provider:
    """Construct one named provider. Never probes availability."""
    if name == OLLAMA:
        # Imported lazily so the local path costs nothing to load.
        from . import ollama

        return ollama.OllamaProvider(ollama.settings_from(cfg.ollama))
    if name == LOCAL:
        from . import local

        return local.LocalProvider(cfg.local.get("model") or local.DEFAULT_MODEL)
    raise RagError(
        f"unknown embedding provider: {name!r}",
        remedy=f"set embedding.provider to one of: {AUTO}, {OLLAMA}, {LOCAL}",
    )


def resolve(cfg, pinned: str | None = None) -> Provider:
    """Pick the provider for this run.

    `pinned` is the provider recorded in meta.json. When an index exists its
    provider is not a preference any more, it is a property of the stored
    vectors, so there is no failover: a pinned provider that is unreachable is
    an error, because silently switching would mix 768-dim and 384-dim vectors
    into one index and retrieval would degrade with no failure anywhere.
    """
    if pinned:
        # An explicit provider that disagrees with the index is a config change,
        # not a preference to be overridden. `auto` means "defer to the index".
        if cfg.provider != AUTO and cfg.provider != pinned:
            raise mismatch("embedding_provider", pinned, cfg.provider)
        provider = build(cfg, pinned)
        if not provider.available():
            raise provider_unavailable(
                pinned, _why(pinned, provider), _remedy(pinned, provider))
        return provider

    if cfg.provider == AUTO:
        preferred = build(cfg, OLLAMA)
        return preferred if preferred.available() else build(cfg, LOCAL)

    provider = build(cfg, cfg.provider)
    if not provider.available():
        raise provider_unavailable(
            cfg.provider, _why(cfg.provider, provider), _remedy(cfg.provider, provider))
    return provider


def _why(name: str, provider) -> str:
    if name == OLLAMA:
        return f"no model {provider.model!r} at {provider.settings.url}"
    return "not installed"


def _remedy(name: str, provider) -> str:
    if name == OLLAMA:
        return f"start ollama, then: ollama pull {provider.model}"
    return "run: pip install -r requirements.txt"
