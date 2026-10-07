"""Loader registry. Importing this package registers every loader."""

from . import text, markdown, vtt  # noqa: F401

try:  # T2, present only after Phase 6
    from . import pdf, html, code  # noqa: F401
except ImportError:
    pass

__all__: list[str] = []
