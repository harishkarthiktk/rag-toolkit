"""Decorator registries for loaders and chunkers.

Loaders register by file extension, chunkers by name. Both are plain dicts
behind a decorator so adding a format is one file plus one decorator, with no
central list to keep in sync.
"""

from __future__ import annotations

from typing import Callable

_LOADERS: dict[str, Callable] = {}
_LOADER_TYPES: dict[str, str] = {}
_CHUNKERS: dict[str, Callable] = {}

# chunker: auto resolves by extension. Anything not listed falls to recursive.
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".c", ".h", ".cpp", ".hpp", ".rb", ".sh", ".php", ".swift", ".kt",
}


def loader(doc_type: str, *extensions: str):
    """Register a load(path) -> Document function for these extensions."""

    def wrap(fn: Callable) -> Callable:
        for ext in extensions:
            _LOADERS[ext.lower()] = fn
            _LOADER_TYPES[ext.lower()] = doc_type
        fn.doc_type = doc_type
        return fn

    return wrap


def chunker(name: str):
    def wrap(fn: Callable) -> Callable:
        _CHUNKERS[name] = fn
        fn.chunker_name = name
        return fn

    return wrap


def get_loader(ext: str) -> Callable | None:
    return _LOADERS.get(ext.lower())


def doc_type_for(ext: str) -> str | None:
    return _LOADER_TYPES.get(ext.lower())


def get_chunker(name: str) -> Callable | None:
    return _CHUNKERS.get(name)


def supported_extensions() -> list[str]:
    return sorted(_LOADERS)


def known_doc_types() -> list[str]:
    """Every doc_type a loader can emit. This is what --type must match."""
    return sorted(set(_LOADER_TYPES.values()))


def resolve_chunker(ext: str, configured: str) -> str:
    """Map `chunker: auto` to a concrete chunker by extension (SPEC 5)."""
    if configured != "auto":
        return configured
    ext = ext.lower()
    if ext == ".md":
        return "markdown_aware"
    if ext in CODE_EXTENSIONS:
        return "code_aware"
    return "recursive"
