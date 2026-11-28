"""Config loading and the precedence merge (SPEC 4).

Precedence, highest first:
    CLI flags -> RAG_* env vars -> <project>/rag.yaml
    -> ~/.config/rag-toolkit/defaults.yaml -> hardcoded defaults below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .errors import no_config

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "rag-toolkit"
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rag-toolkit"
DEFAULTS_FILE = CONFIG_DIR / "defaults.yaml"
REGISTRY_FILE = CONFIG_DIR / "registry.json"

TEMPLATES = Path(__file__).parent / "templates"

HARDCODED = {
    "name": None,
    "sources": [
        {
            "path": ".",
            "depth": 3,
            "include": ["*.md", "*.txt"],
            "exclude": ["**/.rag/**", "**/node_modules/**", "**/.venv/**"],
            "chunker": "auto",
        }
    ],
    # Each provider carries its own model id. One shared `model` key cannot work:
    # a HuggingFace repo id and an Ollama tag are not interchangeable, so under
    # `auto` the fallback would try to load an Ollama tag as an HF path.
    "embedding": {
        "provider": "auto",
        "ollama": {
            "model": "nomic-embed-text",
            "url": "http://localhost:11434",
            # nomic is trained with asymmetric prefixes. Omitting them costs
            # ranking quality and raises no error.
            "prefixes": {"document": "search_document: ", "query": "search_query: "},
        },
        "local": {"model": "BAAI/bge-small-en-v1.5"},
    },
    "chunking": {"strategy": "recursive", "size": 400, "unit": "tokens", "overlap": 0, "min_size": 0},
    "index": {"path": "./.rag"},
    # dedup collapses near-identical hits so the top-k is not spent on
    # restatements of one point. 0.95 is deliberately conservative, and the
    # collapsed locations are reported rather than hidden.
    "retrieval": {"top_k": 5, "min_score": 0.0, "dedup": True, "dedup_threshold": 0.95},
    "crawl": {"respect_gitignore": True, "follow_symlinks": False, "max_file_mb": 50},
}

# RAG_* env var -> dotted config path.
ENV_MAP = {
    "RAG_PROVIDER": "embedding.provider",
    "RAG_OLLAMA_MODEL": "embedding.ollama.model",
    "RAG_OLLAMA_URL": "embedding.ollama.url",
    "RAG_LOCAL_MODEL": "embedding.local.model",
    "RAG_CHUNK_SIZE": "chunking.size",
    "RAG_CHUNK_UNIT": "chunking.unit",
    "RAG_CHUNK_OVERLAP": "chunking.overlap",
    "RAG_CHUNK_MIN_SIZE": "chunking.min_size",
    "RAG_CHUNK_STRATEGY": "chunking.strategy",
    "RAG_TOP_K": "retrieval.top_k",
    "RAG_DEDUP": "retrieval.dedup",
    "RAG_DEDUP_THRESHOLD": "retrieval.dedup_threshold",
    "RAG_MIN_SCORE": "retrieval.min_score",
    "RAG_INDEX_PATH": "index.path",
}

_INT_KEYS = {"chunking.size", "chunking.overlap", "chunking.min_size", "retrieval.top_k"}


@dataclass
class Source:
    path: str = "."
    depth: int = 3
    include: list[str] = field(default_factory=lambda: ["*.md"])
    exclude: list[str] = field(default_factory=list)
    chunker: str = "auto"


@dataclass
class Config:
    project: Path
    name: str
    sources: list[Source]
    provider: str   # what was requested: auto | ollama | local, not what resolved
    ollama: dict
    local: dict
    chunk_strategy: str
    chunk_size: int
    chunk_unit: str
    chunk_overlap: int
    chunk_min_size: int
    index_path: Path
    top_k: int
    min_score: float
    dedup: bool
    dedup_threshold: float
    respect_gitignore: bool
    follow_symlinks: bool
    max_file_mb: int
    raw: dict

    @property
    def meta_file(self) -> Path:
        return self.index_path / "meta.json"

    @property
    def manifest_file(self) -> Path:
        return self.index_path / "manifest.json"

    @property
    def store_path(self) -> Path:
        return self.index_path / "index"


def _as_bool(value) -> bool:
    """Env vars arrive as strings, where plain bool("false") is True."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _set_dotted(data: dict, dotted: str, value):
    parts = dotted.split(".")
    cursor = data
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def project_config_path(project: Path) -> Path:
    return project / "rag.yaml"


def load(project: Path, overrides: dict | None = None, require: bool = True) -> Config:
    """Resolve the effective config for a project."""
    project = project.resolve()
    cfg_file = project_config_path(project)
    if require and not cfg_file.is_file():
        raise no_config(str(project))

    merged = _deep_merge(HARDCODED, _read_yaml(DEFAULTS_FILE))
    merged = _deep_merge(merged, _read_yaml(cfg_file))

    for env_key, dotted in ENV_MAP.items():
        if env_key in os.environ:
            raw = os.environ[env_key]
            _set_dotted(merged, dotted, int(raw) if dotted in _INT_KEYS else raw)

    for dotted, value in (overrides or {}).items():
        if value is not None:
            _set_dotted(merged, dotted, value)

    sources = [
        Source(
            path=s.get("path", "."),
            depth=int(s.get("depth", 3)),
            include=list(s.get("include") or ["*"]),
            exclude=list(s.get("exclude") or []),
            chunker=s.get("chunker", "auto"),
        )
        for s in merged.get("sources") or []
    ]

    index_path = Path(merged["index"]["path"])
    if not index_path.is_absolute():
        index_path = (project / index_path).resolve()

    return Config(
        project=project,
        name=merged.get("name") or project.name,
        sources=sources,
        provider=merged["embedding"]["provider"],
        ollama=dict(merged["embedding"].get("ollama") or {}),
        local=dict(merged["embedding"].get("local") or {}),
        chunk_strategy=merged["chunking"]["strategy"],
        chunk_size=int(merged["chunking"]["size"]),
        chunk_unit=merged["chunking"].get("unit", "tokens"),
        chunk_overlap=int(merged["chunking"]["overlap"]),
        chunk_min_size=int(merged["chunking"].get("min_size", 0)),
        index_path=index_path,
        top_k=int(merged["retrieval"]["top_k"]),
        min_score=float(merged["retrieval"].get("min_score", 0.0) or 0.0),
        dedup=_as_bool(merged["retrieval"].get("dedup", True)),
        dedup_threshold=float(merged["retrieval"].get("dedup_threshold", 0.95)),
        respect_gitignore=bool(merged["crawl"]["respect_gitignore"]),
        follow_symlinks=bool(merged["crawl"]["follow_symlinks"]),
        max_file_mb=int(merged["crawl"]["max_file_mb"]),
        raw=merged,
    )
