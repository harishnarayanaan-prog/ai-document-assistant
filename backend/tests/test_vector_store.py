"""Unit tests for embedding determinism and persistent NumPy+JSON vector store."""

from pathlib import Path
import numpy as np
import pytest

from app.providers.embeddings import (
    HashingEmbeddingProvider,
    create_embedding_provider,
)
from app.services.ingestion import ingest_bytes
from app.storage.vector_store import NumpyJsonVectorStore


def test_hashing_embedding_determinism_and_normalization() -> None:
    p1 = HashingEmbeddingProvider(n_features=1024)
    p2 = HashingEmbeddingProvider(n_features=1024)

    texts = [
        "FastAPI uses Pydantic v2 for request validation.",
        "Cosine similarity measures vector alignment.",
    ]
    v1 = p1.embed_texts(texts)
    v2 = p2.embed_texts(texts)

    assert v1.shape == (2, 1024)
    assert v1.dtype == np.float32
    assert np.allclose(v1, v2, atol=1e-7)
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)
    assert p1.is_offline is True
    assert p1.name == "hashing"
    assert p1.embed_texts([]).shape == (0, 1024)


def test_create_embedding_provider_validation() -> None:
    p = create_embedding_provider("hashing")
    assert p.name == "hashing"
    with pytest.raises(ValueError):
        create_embedding_provider("nonexistent_provider")


def test_vector_store_add_search_delete_and_persist_reload(tmp_path: Path) -> None:
    embedder = HashingEmbeddingProvider(n_features=512)
    store = NumpyJsonVectorStore(data_dir=tmp_path, dimension=embedder.dimension)

    doc1 = ingest_bytes(
        "motors.txt",
        b"Three-phase induction motors convert electrical energy into mechanical torque.",
        doc_id="doc_motor",
    )
    doc2 = ingest_bytes(
        "cooking.txt",
        b"Sourdough bread fermentation requires flour, water, salt, and wild yeast.",
        doc_id="doc_bread",
    )

    store.add_document(doc1, embedder.embed_texts([c.text for c in doc1.chunks]))
    store.add_document(doc2, embedder.embed_texts([c.text for c in doc2.chunks]))

    assert store.count_chunks() == 2
    assert len(store.list_documents()) == 2

    q = embedder.embed_query("How do induction motors produce mechanical torque?")
    results = store.search(q, top_k=2)
    assert len(results) == 2
    assert results[0].chunk.doc_id == "doc_motor"
    assert results[0].score > results[1].score

    # Reload from disk into a brand new store instance
    reloaded = NumpyJsonVectorStore(data_dir=tmp_path, dimension=embedder.dimension)
    assert reloaded.count_chunks() == 2
    reloaded_results = reloaded.search(q, top_k=1)
    assert reloaded_results[0].chunk.chunk_id == results[0].chunk.chunk_id
    assert reloaded_results[0].score == pytest.approx(results[0].score, rel=1e-6)

    # Delete document & verify persistence
    removed = reloaded.delete_document("doc_motor")
    assert removed == 1
    assert reloaded.count_chunks() == 1

    reloaded_after_del = NumpyJsonVectorStore(data_dir=tmp_path, dimension=embedder.dimension)
    assert reloaded_after_del.count_chunks() == 1
    assert [d.doc_id for d in reloaded_after_del.list_documents()] == ["doc_bread"]

    with pytest.raises(KeyError):
        reloaded_after_del.delete_document("missing_doc")
