"""Offline mocked tests for env-gated neural embedding provider and final_v4 evaluation."""

from __future__ import annotations

import sys
import types

import numpy as np

from app.config import load_settings
from app.eval.evaluate import evaluate_embedding_on_v4
from app.eval.final_v4 import FINAL_V4_CORPUS, FINAL_V4_QUERIES, final_v4_sha256
from app.providers.embeddings import (
    HashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    create_embedding_provider,
)


class _FakeSentenceTransformer:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def get_sentence_embedding_dimension(self) -> int:
        return 16

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                vecs[i, ord(ch) % 16] += 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vecs[i]))
                if norm > 0:
                    vecs[i] /= norm
        return vecs


def test_env_gate_selects_sentence_transformers_with_mock(monkeypatch) -> None:
    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence_transformers")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

    settings = load_settings()
    assert settings.embedding_provider == "sentence_transformers"
    provider = create_embedding_provider(settings.embedding_provider, settings.embedding_model_name)
    assert isinstance(provider, SentenceTransformerEmbeddingProvider)
    assert provider.name == "sentence-transformers:all-MiniLM-L6-v2"
    assert provider.dimension == 16
    assert provider.is_offline is True
    mat = provider.embed_texts(["hello", "world"])
    assert mat.shape == (2, 16)
    assert provider.embed_texts([]).shape == (0, 16)


def test_final_v4_dataset_shape_and_offline_eval() -> None:
    assert len(FINAL_V4_CORPUS) >= 10
    ans = [q for q in FINAL_V4_QUERIES if not q.is_unanswerable]
    unans = [q for q in FINAL_V4_QUERIES if q.is_unanswerable]
    assert len(ans) == 15
    assert len(unans) == 15
    assert final_v4_sha256() == "218125cd003c7f16d551db38112f0f52921c75d52927a4ea9b6c1f2784f31c7a"

    res = evaluate_embedding_on_v4(
        HashingEmbeddingProvider(n_features=2048),
        "hashing (mock/offline test)",
    )
    assert res["retrieval"]["n_answerable"] == 15
    assert res["final_v4_refusal"]["unanswerable_queries"] == 15
