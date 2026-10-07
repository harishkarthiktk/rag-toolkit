"""Exit codes and the error type that carries them.

The codes are a public contract: an agent shelling out to this CLI branches on
them instead of parsing prose. Every non-zero exit prints a one-line remedy to
stderr naming the exact command to run, which is what makes the CLI
self-teaching. Add codes at the end; never renumber.
"""

OK = 0
ERROR = 1
NO_CONFIG = 2
NO_INDEX = 3
MISMATCH = 4
NO_HITS = 5


class RagError(Exception):
    """An error with a known exit code and a suggested remedy."""

    def __init__(self, message: str, code: int = ERROR, remedy: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.remedy = remedy


def no_config(project: str) -> RagError:
    return RagError(
        f"no rag.yaml in {project}",
        NO_CONFIG,
        "run: rag init",
    )


def no_index(project: str) -> RagError:
    return RagError(
        f"no index in {project}/.rag",
        NO_INDEX,
        "run: rag index",
    )


def mismatch(field: str, indexed, current) -> RagError:
    return RagError(
        f"index was built with {field}={indexed!r}, config now says {current!r}",
        MISMATCH,
        "run: rag index --full",
    )


def provider_unavailable(name: str, detail: str, remedy: str) -> RagError:
    """The index's pinned embedding provider cannot be reached.

    Deliberately not MISMATCH. A stopped daemon and an index built with a
    different provider need different fixes, and falling back here instead of
    failing would mix vectors of different dimensions into one index.
    """
    return RagError(f"embedding provider {name!r} unavailable: {detail}", ERROR, remedy)
