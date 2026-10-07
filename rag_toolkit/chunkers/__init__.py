"""Chunker registry. Importing this package registers every chunker."""

from . import recursive, markdown_aware  # noqa: F401

try:  # T2, present only after Phase 6
    from . import code_aware  # noqa: F401
except ImportError:
    pass

__all__: list[str] = []
