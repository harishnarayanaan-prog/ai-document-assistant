"""Hand-written sample corpus retrieval evaluation (Hit@k and MRR)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import AppSettings
from app.providers.embeddings import HashingEmbeddingProvider
from app.providers.llm import ExtractiveLLMProvider
from app.services.rag import RagPipeline
from app.storage.vector_store import NumpyJsonVectorStore


@dataclass(frozen=True)
class EvalQuery:
    question: str
    expected_filename: str
    expected_keyword: str


SAMPLE_CORPUS: dict[str, bytes] = {
    "rag_chunking.md": (
        b"# Document Chunking\n\n"
        b"Overlapping character windows preserve sentence context across chunk boundaries. "
        b"A chunk overlap of 100 characters reduces split-entity loss during retrieval.\n\n"
        b"PDF ingestion extracts page numbers so every citation reports exact page provenance."
    ),
    "vector_storage.txt": (
        b"Cosine similarity compares normalized embedding vectors using their dot product. "
        b"Persistent storage saves a float32 NumPy matrix in vectors.npy alongside JSON metadata. "
        b"Deleting a document removes its corresponding rows from both vectors and metadata."
    ),
    "fastapi_concurrency.md": (
        b"# FastAPI Concurrency\n\n"
        b"An asyncio Lock serializes document uploads, deletions, and vector searches. "
        b"Oversized uploads exceeding the byte threshold return HTTP 413 Payload Too Large. "
        b"Unknown document identifiers return HTTP 404 Not Found."
    ),
    "offline_embeddings.txt": (
        b"HashingVectorizer maps word and bigram tokens deterministically into a fixed vector dimension. "
        b"Because hashing requires no vocabulary fitting or external model download, it runs fully offline. "
        b"An extractive answerer selects top-scoring sentences without calling any paid LLM."
    ),
}

EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery(
        question="Why does chunking use character overlap?",
        expected_filename="rag_chunking.md",
        expected_keyword="overlap",
    ),
    EvalQuery(
        question="How does PDF ingestion track provenance for citations?",
        expected_filename="rag_chunking.md",
        expected_keyword="page",
    ),
    EvalQuery(
        question="How are vectors and metadata persisted on disk?",
        expected_filename="vector_storage.txt",
        expected_keyword="vectors.npy",
    ),
    EvalQuery(
        question="What similarity metric compares normalized embedding vectors?",
        expected_filename="vector_storage.txt",
        expected_keyword="Cosine similarity",
    ),
    EvalQuery(
        question="What HTTP status code is returned for oversized uploads?",
        expected_filename="fastapi_concurrency.md",
        expected_keyword="413",
    ),
    EvalQuery(
        question="How does FastAPI serialize concurrent uploads and queries?",
        expected_filename="fastapi_concurrency.md",
        expected_keyword="asyncio Lock",
    ),
    EvalQuery(
        question="Why can HashingVectorizer run completely offline without downloads?",
        expected_filename="offline_embeddings.txt",
        expected_keyword="vocabulary fitting",
    ),
    EvalQuery(
        question="How does the extractive answerer build answers without a paid LLM?",
        expected_filename="offline_embeddings.txt",
        expected_keyword="top-scoring sentences",
    ),
]


def run_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Ingest sample corpus into a temp store and compute Hit@1, Hit@3, Hit@5, and MRR."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = AppSettings(
            data_dir=Path(tmp_dir),
            chunk_size=220,
            chunk_overlap=50,
            similarity_threshold=0.0,  # Evaluate pure retrieval ranking across top_k_max
        )
        embedder = HashingEmbeddingProvider(n_features=2048)
        store = NumpyJsonVectorStore(data_dir=Path(tmp_dir), dimension=embedder.dimension)
        llm = ExtractiveLLMProvider()
        rag = RagPipeline(settings, embedder, store, llm)

        for fname, content in SAMPLE_CORPUS.items():
            rag.ingest_document(fname, content)

        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: list[float] = []
        per_query: list[dict[str, Any]] = []

        for item in EVAL_QUERIES:
            q_vec = embedder.embed_query(item.question)
            results = store.search(q_vec, top_k=top_k_max)
            rank_found: int | None = None
            for rank, res in enumerate(results, start=1):
                if (
                    res.chunk.filename == item.expected_filename
                    and item.expected_keyword.lower() in res.chunk.text.lower()
                ):
                    rank_found = rank
                    break

            if rank_found is not None:
                if rank_found <= 1:
                    hits_at_1 += 1
                if rank_found <= 3:
                    hits_at_3 += 1
                if rank_found <= 5:
                    hits_at_5 += 1
                rr = 1.0 / rank_found
            else:
                rr = 0.0

            reciprocal_ranks.append(rr)
            per_query.append(
                {
                    "question": item.question,
                    "expected_filename": item.expected_filename,
                    "rank_found": rank_found,
                    "reciprocal_rank": round(rr, 4),
                    "top1_filename": results[0].chunk.filename if results else None,
                    "top1_score": round(results[0].score, 4) if results else None,
                }
            )

        n = len(EVAL_QUERIES)
        return {
            "embedding_provider": embedder.name,
            "llm_mode_label": llm.mode_label,
            "corpus_documents": len(SAMPLE_CORPUS),
            "corpus_chunks": store.count_chunks(),
            "num_queries": n,
            "hit_at_1": round(hits_at_1 / n, 4),
            "hit_at_3": round(hits_at_3 / n, 4),
            "hit_at_5": round(hits_at_5 / n, 4),
            "mrr": round(sum(reciprocal_ranks) / n, 4),
            "per_query": per_query,
        }


if __name__ == "__main__":
    print(json.dumps(run_retrieval_evaluation(), indent=2))
