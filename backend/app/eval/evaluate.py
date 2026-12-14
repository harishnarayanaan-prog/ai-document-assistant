"""Hand-written sample corpus retrieval evaluation (Hit@k and MRR)."""

from __future__ import annotations

import json
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import AppSettings
from app.providers.embeddings import HashingEmbeddingProvider
from app.providers.llm import ExtractiveLLMProvider
from app.services.rag import RagPipeline, should_refuse_scores
from app.storage.vector_store import NumpyJsonVectorStore

PROVIDER_LABEL = "hashing + extractive, no LLM"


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


def bootstrap_ci(values: list[float], seed: int = 42, n_boot: int = 1000) -> list[float]:
    """Compute 95% bootstrap confidence interval over a list of per-query metric values."""
    if not values:
        return []
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def compute_retrieval_metrics(
    ranks: list[int | None],
    *,
    answerable_refused: list[bool],
    unanswerable_refused: list[bool],
) -> dict[str, Any]:
    """Compute Hit@1/3/5, MRR, refusal_rate, false_refusal_rate, and 95% bootstrap CIs."""
    n_ans = len(ranks)
    n_unans = len(unanswerable_refused)
    h1 = [1.0 if (r is not None and r <= 1) else 0.0 for r in ranks]
    h3 = [1.0 if (r is not None and r <= 3) else 0.0 for r in ranks]
    h5 = [1.0 if (r is not None and r <= 5) else 0.0 for r in ranks]
    rr = [1.0 / r if r is not None else 0.0 for r in ranks]
    false_ref = [1.0 if x else 0.0 for x in answerable_refused]
    corr_ref = [1.0 if x else 0.0 for x in unanswerable_refused]

    return {
        "answerable_queries": n_ans,
        "unanswerable_queries": n_unans,
        "hit_at_1": round(sum(h1) / n_ans, 4) if n_ans else 0.0,
        "hit_at_3": round(sum(h3) / n_ans, 4) if n_ans else 0.0,
        "hit_at_5": round(sum(h5) / n_ans, 4) if n_ans else 0.0,
        "mrr": round(sum(rr) / n_ans, 4) if n_ans else 0.0,
        "hit_at_1_ci": bootstrap_ci(h1),
        "hit_at_3_ci": bootstrap_ci(h3),
        "hit_at_5_ci": bootstrap_ci(h5),
        "mrr_ci": bootstrap_ci(rr),
        "refusal_rate": round(sum(corr_ref) / n_unans, 4) if n_unans else None,
        "refusal_rate_ci": bootstrap_ci(corr_ref),
        "false_refusal_rate": round(sum(false_ref) / n_ans, 4) if n_ans else None,
        "false_refusal_rate_ci": bootstrap_ci(false_ref),
    }


def _evaluate_corpus(
    corpus: dict[str, bytes],
    queries: list[EvalQuery],
    top_k_max: int = 5,
    similarity_threshold: float = 0.0,
    margin_threshold: float = 0.0,
) -> dict[str, Any]:
    """Ingest a corpus into a temp store and compute Hit@k, MRR, refusal & false-refusal rates."""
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

        ranks: list[int | None] = []
        answerable_refused: list[bool] = []
        unanswerable_refused: list[bool] = []
        per_query: list[dict[str, Any]] = []

        for item in queries:
            q_vec = embedder.embed_query(item.question)
            results = store.search(q_vec, top_k=top_k_max)
            scores = [r.score for r in results]
            top_score = scores[0] if scores else 0.0
            refused = should_refuse_scores(
                scores,
                similarity_threshold=settings.similarity_threshold,
                margin_threshold=margin_threshold,
            )

            if item.is_unanswerable:
                unanswerable_refused.append(refused)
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

            ranks.append(rank_found)
            answerable_refused.append(refused)
            per_query.append(
                {
                    "question": item.question,
                    "is_unanswerable": False,
                    "expected_filename": item.expected_filename,
                    "rank_found": rank_found,
                    "reciprocal_rank": round(1.0 / rank_found, 4) if rank_found else 0.0,
                    "refused": refused,
                    "top1_filename": results[0].chunk.filename if results else None,
                    "top1_score": round(top_score, 4),
                }
            )

        metrics = compute_retrieval_metrics(
            ranks,
            answerable_refused=answerable_refused,
            unanswerable_refused=unanswerable_refused,
        )
        return {
            "dataset": "synthetic",
            "provider_label": PROVIDER_LABEL,
            "embedding_provider": embedder.name,
            "llm_mode_label": llm.mode_label,
            "similarity_threshold": similarity_threshold,
            "margin_threshold": margin_threshold,
            "corpus_documents": len(corpus),
            "corpus_chunks": store.count_chunks(),
            "num_queries": len(queries),
            **metrics,
            "per_query": per_query,
        }


CALIBRATED_SIMILARITY_THRESHOLD = 0.04
CALIBRATED_MARGIN_THRESHOLD = 0.0


def run_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Run the original 8-query easy baseline evaluation."""
    return _evaluate_corpus(SAMPLE_CORPUS, EVAL_QUERIES, top_k_max=top_k_max, similarity_threshold=0.0)


def run_hard_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Run the 24-query hard DEV evaluation over HARD_SAMPLE_CORPUS."""
    return _evaluate_corpus(
        HARD_SAMPLE_CORPUS,
        HARD_EVAL_QUERIES,
        top_k_max=top_k_max,
        similarity_threshold=CALIBRATED_SIMILARITY_THRESHOLD,
        margin_threshold=CALIBRATED_MARGIN_THRESHOLD,
    )


def load_final_eval_set(
    path: Path | None = None,
) -> tuple[dict[str, bytes], list[EvalQuery]]:
    """Load the locked synthetic final corpus and queries from JSON."""
    target = path or (Path(__file__).resolve().parent / "final_eval_set.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    corpus = {k: v.encode("utf-8") for k, v in raw["corpus"].items()}
    queries = [EvalQuery(**q) for q in raw["queries"]]
    return corpus, queries


def run_final_retrieval_evaluation(top_k_max: int = 5) -> dict[str, Any]:
    """Run the locked 30-query final evaluation over the 10-doc synthetic corpus."""
    corpus, queries = load_final_eval_set()
    return _evaluate_corpus(
        corpus,
        queries,
        top_k_max=top_k_max,
        similarity_threshold=CALIBRATED_SIMILARITY_THRESHOLD,
        margin_threshold=CALIBRATED_MARGIN_THRESHOLD,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "easy": run_retrieval_evaluation(),
                "hard_dev": run_hard_retrieval_evaluation(),
                "final": run_final_retrieval_evaluation(),
            },
            indent=2,
        )
    )
