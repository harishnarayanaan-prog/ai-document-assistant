"""Pluggable EmbeddingProvider interface with offline deterministic default."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier of the active embedding provider."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output vector dimensionality."""

    @property
    @abstractmethod
    def is_offline(self) -> bool:
        """Whether this provider runs locally without external network calls."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dimension)."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string as a 1D float32 vector of shape (dimension,)."""
        mat = self.embed_texts([text])
        return mat[0]


class HashingEmbeddingProvider(EmbeddingProvider):
    """Deterministic, stateless, offline embedding provider using scikit-learn HashingVectorizer.

    Produces L2-normalized float32 vectors over character-safe word/bigram features with zero downloads.
    """

    def __init__(self, n_features: int = 2048) -> None:
        if n_features <= 0:
            raise ValueError(f"n_features must be > 0, got {n_features}")
        self._dim = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            lowercase=True,
            alternate_sign=False,
            norm="l2",
            token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
        )

    @property
    def name(self) -> str:
        return "hashing"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def is_offline(self) -> bool:
        return True

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        sparse = self._vectorizer.transform(list(texts))
        return sparse.astype(np.float32).toarray()


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Optional local neural embedding provider activated only via EMBEDDING_PROVIDER=sentence_transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install it explicitly to enable this optional provider."
            ) from exc
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def name(self) -> str:
        return f"sentence-transformers:{self._model_name}"

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def is_offline(self) -> bool:
        return True

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def create_embedding_provider(
    provider_name: str = "hashing", model_name: str = "all-MiniLM-L6-v2"
) -> EmbeddingProvider:
    """Factory returning the configured EmbeddingProvider."""
    key = provider_name.strip().lower()
    if key in ("", "hashing", "tfidf"):
        return HashingEmbeddingProvider()
    if key == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(model_name=model_name)
    raise ValueError(f"Unknown embedding provider: {provider_name}")
