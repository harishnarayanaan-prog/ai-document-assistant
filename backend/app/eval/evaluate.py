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
    expected_filename: str | None
    expected_keyword: str | None
    is_unanswerable: bool = False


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


HARD_SAMPLE_CORPUS: dict[str, bytes] = {
    "rate_limiter.md": (
        b"# Sliding Window Traffic Limiter\n\n"
        b"Each caller bucket stores recent Unix timestamps inside a bounded deque. "
        b"Stale entries older than the horizon are popped from the left before counting. "
        b"When a tenant reaches the request ceiling, HTTP 429 is returned with Retry-After."
    ),
    "jwt_tokens.md": (
        b"# Bearer Token Validation\n\n"
        b"Access credentials are signed with HMAC-SHA256 and short 15-minute lifetimes. "
        b"Tokens using the none algorithm or expired timestamps are rejected immediately. "
        b"Signature verification avoids timing side channels by using constant-time comparison."
    ),
    "webhook_hmac.txt": (
        b"Incoming webhook deliveries include a timestamp and hex digest header. "
        b"Payloads older than 300 seconds are dropped to block replay attacks. "
        b"The receiver concatenates the timestamp and raw body bytes before computing SHA-256."
    ),
    "retry_backoff.md": (
        b"def next_delay(attempt: int, base: float = 0.5, cap: float = 16.0) -> float:\n"
        b'    """Double delay on each failure up to cap and apply deterministic jitter."""\n'
        b"    return min(cap, base * (2 ** attempt))\n"
    ),
    "lru_cache.txt": (
        b"A fixed-capacity OrderedDict evicts the least recently touched key when full. "
        b"Reading an existing entry promotes it to the tail so hot items stay resident. "
        b"Passing a non-positive capacity raises ValueError at initialization."
    ),
    "audit_chain.md": (
        b"# Tamper-Evident Audit Log\n\n"
        b"Every recorded event embeds the SHA-256 digest of its predecessor entry. "
        b"Recomputing hashes sequentially from genesis detects any altered historical row."
    ),
    "proration.txt": (
        b"Mid-cycle plan upgrades charge proportionally to remaining billing cycle days. "
        b"Basis-point tax calculation rounds half-up using Decimal arithmetic to avoid float drift."
    ),
    "health_probes.md": (
        b"# Service Readiness\n\n"
        b"Liveness checks return HTTP 200 without touching external dependencies. "
        b"Readiness probes verify local disk write permission before accepting traffic."
    ),
}

HARD_EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery("How does the system drop old request timestamps from a tenant queue?", "rate_limiter.md", "deque"),
    EvalQuery("What status code is sent when a customer hits their call cap?", "rate_limiter.md", "429"),
    EvalQuery("How long do issued authentication credentials remain valid?", "jwt_tokens.md", "15-minute"),
    EvalQuery("How are forged or unsigned alg=none credentials handled?", "jwt_tokens.md", "none algorithm"),
    EvalQuery("How are replay attacks blocked on incoming event notifications?", "webhook_hmac.txt", "replay"),
    EvalQuery("What inputs are joined before hashing a webhook signature?", "webhook_hmac.txt", "raw body"),
    EvalQuery("How does failure wait time grow without exceeding an upper bound?", "retry_backoff.md", "min(cap"),
    EvalQuery("Where is deterministic jitter mentioned for retry delays?", "retry_backoff.md", "jitter"),
    EvalQuery("Which data structure drops the stalest item once capacity fills up?", "lru_cache.txt", "OrderedDict"),
    EvalQuery("How does accessing a cached key prevent it from being evicted soon?", "lru_cache.txt", "promotes"),
    EvalQuery("What exception occurs if cache size is zero or negative?", "lru_cache.txt", "ValueError"),
    EvalQuery("How can an auditor verify that past log records were never modified?", "audit_chain.md", "genesis"),
    EvalQuery("How is each audit row cryptographically linked to earlier entries?", "audit_chain.md", "predecessor"),
    EvalQuery("How are partial-month subscription charges calculated accurately?", "proration.txt", "Decimal"),
    EvalQuery("Why does tax calculation avoid floating-point arithmetic?", "proration.txt", "float drift"),
    EvalQuery("What is the difference between liveness and readiness checks?", "health_probes.md", "Readiness"),
    EvalQuery("What does readiness verify on the local filesystem?", "health_probes.md", "disk write"),
    EvalQuery("How are timing leaks avoided when comparing authentication digests?", "jwt_tokens.md", "constant-time"),
    EvalQuery("Where is Kubernetes Helm chart autoscaling configured?", None, None, is_unanswerable=True),
    EvalQuery("How are GraphQL Apollo subscriptions authenticated?", None, None, is_unanswerable=True),
    EvalQuery("Which module configures Redis Sentinel failover?", None, None, is_unanswerable=True),
    EvalQuery("How are Stripe Connect onboarding links generated?", None, None, is_unanswerable=True),
    EvalQuery("Where are CUDA GPU kernels compiled for tensor quantization?", None, None, is_unanswerable=True),
    EvalQuery("How does gRPC protobuf codegen target Rust clients?", None, None, is_unanswerable=True),
]


def _evaluate_corpus(
    corpus: dict[str, bytes],
    queries: list[EvalQuery],
    top_k_max: int = 5,
    similarity_threshold: float = 0.0,
) -> dict[str, Any]:
    """Ingest a corpus into a temp store and compute Hit@k, MRR, and refusal rate."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = AppSettings(
            data_dir=Path(tmp_dir),
            chunk_size=220,
            chunk_overlap=50,
            similarity_threshold=similarity_threshold,
        )
        embedder = HashingEmbeddingProvider(n_features=2048)
        store = NumpyJsonVectorStore(data_dir=Path(tmp_dir), dimension=embedder.dimension)
        llm = ExtractiveLLMProvider()
        rag = RagPipeline(settings, embedder, store, llm)

        for fname, content in corpus.items():
            rag.ingest_document(fname, content)

        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: list[float] = []
        refusals = 0
        unanswerable_total = 0
        per_query: list[dict[str, Any]] = []

        for item in queries:
            q_vec = embedder.embed_query(item.question)
            results = store.search(q_vec, top_k=top_k_max)
            top_score = results[0].score if results else 0.0

            if item.is_unanswerable:
                unanswerable_total += 1
                refused = top_score < settings.similarity_threshold
                if refused:
                    refusals += 1
                per_query.append(
                    {
                        "question": item.question,
                        "is_unanswerable": True,
                        "refused": refused,
                        "top1_score": round(top_score, 4),
                    }
                )
                continue

            rank_found: int | None = None
            for rank, res in enumerate(results, start=1):
                if (
                    res.chunk.filename == item.expected_filename
                    and item.expected_keyword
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
                    "is_unanswerable": False,
                    "expected_filename": item.expected_filename,
                    "rank_found": rank_found,
                    "reciprocal_rank": round(rr, 4),
                    "top1_filename": results[0].chunk.filename if results else None,
                    "top1_score": round(top_score, 4),
                }
            )

        n_ans = len(reciprocal_ranks)
        return {
            "dataset": "synthetic",
            "embedding_provider": embedder.name,
            "llm_mode_label": llm.mode_label,
            "corpus_documents": len(corpus),
            "corpus_chunks": store.count_chunks(),
            "num_queries": len(queries),
            "answerable_queries": n_ans,
            "unanswerable_queries": unanswerable_total,
            "hit_at_1": round(hits_at_1 / n_ans, 4) if n_ans else 0.0,
            "hit_at_3": round(hits_at_3 / n_ans, 4) if n_ans else 0.0,
            "hit_at_5": round(hits_at_5 / n_ans, 4) if n_ans else 0.0,
            "mrr": round(sum(reciprocal_ranks) / n_ans, 4) if n_ans else 0.0,
            "refusal_rate": round(refusals / unanswerable_total, 4) if unanswerable_total else None,
            "per_query": per_query,
        }


def run_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Run the original 8-query easy baseline evaluation."""
    return _evaluate_corpus(SAMPLE_CORPUS, EVAL_QUERIES, top_k_max=top_k_max, similarity_threshold=0.0)


def run_hard_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Run the 24-query hard + unanswerable evaluation over HARD_SAMPLE_CORPUS."""
    return _evaluate_corpus(
        HARD_SAMPLE_CORPUS,
        HARD_EVAL_QUERIES,
        top_k_max=top_k_max,
        similarity_threshold=0.12,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {"easy": run_retrieval_evaluation(), "hard": run_hard_retrieval_evaluation()},
            indent=2,
        )
    )
