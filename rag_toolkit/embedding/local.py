"""The HuggingFace path: txtai loads the model itself from the HF Hub cache."""

from __future__ import annotations

from ..core import tokens

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class LocalProvider:
    name = "local"

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def available(self) -> bool:
        # transformers and txtai are hard dependencies, so this path always works.
        return True

    def txtai_config(self) -> dict:
        return {"path": self.model}

    def activate(self) -> None:
        return None

    def token_counter(self):
        return tokens.hf_counter(self.model)
