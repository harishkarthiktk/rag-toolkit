"""Token counting, using the embedding model's own tokenizer.

Counting in characters would be simpler, but bge has a hard 512-token input
limit: anything longer is silently truncated at embed time, so the tail of an
oversized chunk is indexed as if it did not exist. That failure is invisible -
no error, just quietly worse retrieval - so the chunker counts in the same
units the model does.

Falls back to a character budget if the tokenizer cannot be loaded. The unit
actually used is recorded in meta.json and guarded on query.
"""

from __future__ import annotations

# Rough chars-per-token for English prose, used only in fallback mode.
CHARS_PER_TOKEN = 4

FALLBACK_LIMIT = 512

_cache: dict = {}


def hf_counter(model: str, limit: int | None = None):
    """Return (count_fn, unit, max_input_tokens) for a HuggingFace tokenizer.

    `limit` lets a provider declare the real input ceiling. Reading it off the
    tokenizer only works when the tokenizer repo belongs to the model actually
    doing the embedding; an Ollama model borrows a tokenizer purely to count,
    and nomic accepts 8192 where the borrowed config would imply far less.
    """
    key = (model, limit)
    if key in _cache:
        return _cache[key]

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model)
        if limit is None:
            limit = int(getattr(tok, "model_max_length", FALLBACK_LIMIT) or FALLBACK_LIMIT)
            if limit > 100000:  # some tokenizers report a sentinel
                limit = FALLBACK_LIMIT

        def count(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False))

        result = (count, "tokens", limit)
    except Exception:
        def count(text: str) -> int:
            return max(1, len(text) // CHARS_PER_TOKEN)

        result = (count, "chars_estimated", limit or FALLBACK_LIMIT)

    _cache[key] = result
    return result


def char_counter(limit: int):
    """Estimate tokens from characters, for a model whose tokenizer we do not have.

    A provider that gets its weights from somewhere other than the HF Hub has no
    tokenizer to borrow without reintroducing a dependency on the Hub. The
    estimate is coarse, but `limit` is the model's real ceiling, and the unit is
    recorded in meta.json and guarded, so nothing silently disagrees about it.
    """
    def count(text: str) -> int:
        return max(1, len(text) // CHARS_PER_TOKEN)

    return (count, "chars_estimated", limit)


def effective_size(requested: int, limit: int) -> int:
    """Clamp the configured chunk size to what the model can actually read.

    Two tokens of headroom for the [CLS]/[SEP] the tokenizer adds at embed time.
    """
    return min(requested, max(16, limit - 2))
