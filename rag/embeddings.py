"""ChromaDB 1.5+ compatible embedding functions with sentence-transformers and deterministic fallback."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from chromadb.utils.embedding_functions import register_embedding_function

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|_+")


def _tokenize_godot(text: str) -> list[tuple[str, float]]:
    """Extract weighted exact identifiers, split sub-tokens, and character trigrams."""
    weighted: list[tuple[str, float]] = []
    raw_tokens = _TOKEN_RE.findall(text)
    for tok in raw_tokens:
        low = tok.lower()
        weighted.append((f"tok:{low}", 2.2))
        # Split CamelCase & snake_case so 'CharacterBody2D' matches 'CharacterBody2D' + 'character' + 'body'
        parts = [p.lower() for p in _CAMEL_SPLIT_RE.split(tok) if len(p) >= 2]
        for p in parts:
            weighted.append((f"sub:{p}", 1.4))
        if len(low) >= 4:
            for i in range(len(low) - 2):
                weighted.append((f"tri:{low[i : i + 3]}", 0.35))
    for i in range(len(raw_tokens) - 1):
        bg = f"bg:{raw_tokens[i].lower()}_{raw_tokens[i + 1].lower()}"
        weighted.append((bg, 1.8))
    return weighted


@register_embedding_function
class DeterministicGodotEmbeddingFunction(EmbeddingFunction[Documents]):
    """Zero-network 384-dim feature-hashed embedding tuned for Godot 4 API identifiers."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for doc in input:
            vec = [0.0] * self.dim
            for feat, weight in _tokenize_godot(doc):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
            else:
                vec[0] = 1.0
            vectors.append(vec)
        return vectors  # type: ignore[return-value]

    @staticmethod
    def name() -> str:
        return "goassist_deterministic_godot"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> DeterministicGodotEmbeddingFunction:
        return DeterministicGodotEmbeddingFunction(dim=int(config.get("dim", 384)))


def get_embedding_function(backend: str | None = None) -> EmbeddingFunction[Documents]:
    """Return SentenceTransformer embedding if explicitly available/enabled, else deterministic fallback."""
    chosen = (backend or os.getenv("EMBEDDING_BACKEND", "auto")).lower()
    if chosen in ("sentence-transformers", "st"):
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    if chosen == "auto":
        try:
            import sentence_transformers  # noqa: F401
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        except Exception:
            return DeterministicGodotEmbeddingFunction()
    return DeterministicGodotEmbeddingFunction()
