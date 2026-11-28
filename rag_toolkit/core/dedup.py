"""Greedy near-duplicate suppression over already-scored candidates.

The failure this fixes: a transcript restates the same point several times, so
asking for 5 hits returns four phrasings of one statement and one real answer,
pushing the answer you wanted past the window.

Greedy rather than clustering, deliberately. Grouping by connected components
chains A~B~C into one cluster even when A and C are unrelated, which silently
merges distinct statements. Keeping the best hit and folding in only candidates
similar to one already kept cannot chain.

Nothing is deleted. A folded hit is attached to the one that displaced it, so
the caller can still report where it was.
"""

from __future__ import annotations

DEFAULT_THRESHOLD = 0.95


def suppress(citations: list, vectors: dict, threshold: float = DEFAULT_THRESHOLD) -> list:
    """Fold near-duplicates into the `duplicates` list of the hit that beat them.

    `citations` must be score-descending, which is the order the index returns.
    `vectors` maps chunk_id to a unit-norm vector; embeddings are L2-normalized
    at index time, so a dot product is already the cosine.

    A citation whose vector could not be resolved is always kept. Dropping a
    real hit because of a lookup failure is the worst outcome available here,
    so the uncertain case keeps the result.
    """
    if threshold <= 0 or not citations:
        return list(citations)

    kept: list = []
    kept_vectors: list = []
    for citation in citations:
        vector = vectors.get(citation.chunk_id)
        if vector is not None and kept_vectors:
            scores = [float(vector @ other) if other is not None else -1.0
                      for other in kept_vectors]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[best] >= threshold:
                kept[best].duplicates.append(citation)
                continue
        kept.append(citation)
        kept_vectors.append(vector)
    return kept
