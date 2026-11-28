"""Dense and sparse (BM25-style) text encoders for Qdrant hybrid retrieval."""

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize financial text preserving numbers, decimals, and hyphenated periods."""
    return _TOKEN_RE.findall(text.lower())


class TextEmbedder(Protocol):
    """Protocol for dense text embedding providers."""

    @property
    def dimension(self) -> int:
        """Vector dimensionality."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class DeterministicHashEmbedder:
    """Fast, deterministic feature-hashing dense embedder for offline/CI execution."""

    def __init__(self, dimension: int = 256) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = tokenize(text)
        if not tokens:
            return vec

        # Unigrams + bigrams capture both exact metrics and short financial phrases
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        counts = Counter(features)
        for feat, tf in counts.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            idx = raw_int % self._dimension
            sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log(tf))

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class SparseBM25Encoder:
    """Deterministic BM25-style sparse vector encoder for Qdrant sparse indices."""

    def __init__(self, vocab_buckets: int = 65536, k1: float = 1.5, b: float = 0.75) -> None:
        self._vocab_buckets = vocab_buckets
        self._k1 = k1
        self._b = b
        self._avg_dl = 64.0

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        """Encode text into Qdrant-compatible (sparse_indices, sparse_values)."""
        tokens = tokenize(text)
        if not tokens:
            return [], []

        dl = float(len(tokens))
        tf_counts = Counter(tokens)
        bucket_weights: dict[int, float] = {}

        for token, tf in tf_counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self._vocab_buckets
            denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_dl))
            weight = (tf * (self._k1 + 1.0)) / max(denom, 1e-6)
            bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight

        sorted_items = sorted(bucket_weights.items())
        return [idx for idx, _ in sorted_items], [val for _, val in sorted_items]
