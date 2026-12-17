"""Hand-written sample corpus retrieval evaluation (Hit@k and MRR)."""

from __future__ import annotations

import json
import math
import random
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression

from app.config import AppSettings
from app.providers.embeddings import (
    EmbeddingProvider,
    HashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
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


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return []
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Compute ROC AUC (1 = positive/answerable, 0 = negative/unanswerable) with tie handling."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p_s in pos:
        for n_s in neg:
            if p_s > n_s:
                wins += 1.0
            elif p_s == n_s:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
        "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "what",
        "when", "where", "which", "who", "why", "with",
    }
)


def query_term_coverage(question: str, chunk_text: str) -> float:
    """Fraction of non-stopword query tokens found in chunk_text."""
    q_tokens = [
        t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 2 and t not in _STOPWORDS
    ]
    if not q_tokens:
        return 0.0
    c_tokens = set(re.findall(r"[a-z0-9]+", chunk_text.lower()))
    hits = sum(1 for t in q_tokens if t in c_tokens)
    return hits / len(q_tokens)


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
        "refusal_rate_ci": wilson_ci(int(sum(corr_ref)), n_unans),
        "false_refusal_rate": round(sum(false_ref) / n_ans, 4) if n_ans else None,
        "false_refusal_rate_ci": wilson_ci(int(sum(false_ref)), n_ans),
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


def load_final_v3_eval_set(
    eval_dir: Path | None = None,
) -> tuple[dict[str, bytes], list[EvalQuery]]:
    """Load the locked final_v3 synthetic corpus and queries from JSON."""
    base = eval_dir or Path(__file__).resolve().parent
    raw_corpus = json.loads((base / "final_v3_corpus.json").read_text(encoding="utf-8"))
    raw_queries = json.loads((base / "final_v3_queries.json").read_text(encoding="utf-8"))
    corpus = {k: v.encode("utf-8") for k, v in raw_corpus.items()}
    queries = [EvalQuery(**q) for q in raw_queries]
    return corpus, queries


def _collect_signal_rows(
    corpus: dict[str, bytes],
    queries: list[EvalQuery],
    top_k_max: int = 5,
    embedder: EmbeddingProvider | None = None,
) -> list[dict[str, Any]]:
    """Ingest corpus and extract candidate refusal signals and retrieval ranks."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = AppSettings(
            data_dir=Path(tmp_dir),
            chunk_size=220,
            chunk_overlap=50,
            similarity_threshold=0.0,
        )
        embedder = embedder or HashingEmbeddingProvider(n_features=2048)
        store = NumpyJsonVectorStore(data_dir=Path(tmp_dir), dimension=embedder.dimension)
        llm = ExtractiveLLMProvider()
        rag = RagPipeline(settings, embedder, store, llm)
        for fname, content in corpus.items():
            rag.ingest_document(fname, content)

        rows: list[dict[str, Any]] = []
        for item in queries:
            q_vec = embedder.embed_query(item.question)
            results = store.search(q_vec, top_k=top_k_max)
            top1 = results[0].score if results else 0.0
            top2 = results[1].score if len(results) >= 2 else 0.0
            margin = top1 - top2
            cov = query_term_coverage(item.question, results[0].chunk.text) if results else 0.0

            rank_found: int | None = None
            if not item.is_unanswerable:
                for rank, res in enumerate(results, start=1):
                    if (
                        res.chunk.filename == item.expected_filename
                        and item.expected_keyword
                        and item.expected_keyword.lower() in res.chunk.text.lower()
                    ):
                        rank_found = rank
                        break

            rows.append(
                {
                    "question": item.question,
                    "label": 0 if item.is_unanswerable else 1,
                    "top1_score": float(top1),
                    "margin": float(margin),
                    "query_term_coverage": float(cov),
                    "rank_found": rank_found,
                }
            )
        return rows


def _best_balanced_accuracy_threshold(
    labels: list[int], scores: list[float]
) -> dict[str, float]:
    """Find threshold maximizing balanced accuracy 0.5 * (TPR + TNR)."""
    uniq = sorted(set(scores))
    candidates = [uniq[0] - 1e-6]
    for i in range(len(uniq) - 1):
        candidates.append(0.5 * (uniq[i] + uniq[i + 1]))
    candidates.append(uniq[-1] + 1e-6)

    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    best = {"threshold": 0.0, "balanced_accuracy": -1.0, "tpr": 0.0, "tnr": 0.0}
    for thr in candidates:
        tp = sum(1 for y, s in zip(labels, scores, strict=True) if y == 1 and s >= thr)
        tn = sum(1 for y, s in zip(labels, scores, strict=True) if y == 0 and s < thr)
        tpr = tp / n_pos if n_pos else 0.0
        tnr = tn / n_neg if n_neg else 0.0
        bacc = 0.5 * (tpr + tnr)
        if bacc > best["balanced_accuracy"]:
            best = {
                "threshold": round(thr, 4),
                "balanced_accuracy": round(bacc, 4),
                "tpr": round(tpr, 4),
                "tnr": round(tnr, 4),
            }
    return best


def _eval_threshold_on_rows(
    rows: list[dict[str, Any]], score_key: str, threshold: float
) -> dict[str, Any]:
    """Evaluate a frozen signal + threshold on a split."""
    ranks = [r["rank_found"] for r in rows if r["label"] == 1]
    ans_refused = [r[score_key] < threshold for r in rows if r["label"] == 1]
    unans_refused = [r[score_key] < threshold for r in rows if r["label"] == 0]
    metrics = compute_retrieval_metrics(
        ranks, answerable_refused=ans_refused, unanswerable_refused=unans_refused
    )
    tp = sum(1 for x in ans_refused if not x)
    tn = sum(1 for x in unans_refused if x)
    tpr = tp / len(ans_refused) if ans_refused else 0.0
    tnr = tn / len(unans_refused) if unans_refused else 0.0
    metrics["balanced_accuracy"] = round(0.5 * (tpr + tnr), 4)
    return metrics


def run_refusal_study() -> dict[str, Any]:
    """Train/select refusal rule on DEV (hard_dev + final_v2) and evaluate final_v3 ONCE."""
    final_v2_corpus, final_v2_queries = load_final_eval_set()
    dev_rows = _collect_signal_rows(HARD_SAMPLE_CORPUS, HARD_EVAL_QUERIES) + _collect_signal_rows(
        final_v2_corpus, final_v2_queries
    )

    v3_corpus, v3_queries = load_final_v3_eval_set()
    v3_rows = _collect_signal_rows(v3_corpus, v3_queries)

    # Fit logistic regression on DEV only
    x_dev = [[r["top1_score"], r["margin"], r["query_term_coverage"]] for r in dev_rows]
    y_dev = [r["label"] for r in dev_rows]
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(x_dev, y_dev)

    for r in dev_rows:
        r["combined_logreg"] = float(
            clf.predict_proba([[r["top1_score"], r["margin"], r["query_term_coverage"]]])[0][1]
        )
    for r in v3_rows:
        r["combined_logreg"] = float(
            clf.predict_proba([[r["top1_score"], r["margin"], r["query_term_coverage"]]])[0][1]
        )

    signals = ["top1_score", "margin", "query_term_coverage", "combined_logreg"]
    dev_signal_stats: dict[str, Any] = {}
    v3_aurocs: dict[str, float] = {}
    v3_labels = [r["label"] for r in v3_rows]

    best_signal = "top1_score"
    best_bacc = -1.0
    best_thr = 0.0

    for sig in signals:
        dev_scores = [r[sig] for r in dev_rows]
        v3_scores = [r[sig] for r in v3_rows]
        auroc_dev = compute_auroc(y_dev, dev_scores)
        auroc_v3 = compute_auroc(v3_labels, v3_scores)
        bacc_info = _best_balanced_accuracy_threshold(y_dev, dev_scores)
        dev_signal_stats[sig] = {"auroc_dev": auroc_dev, **bacc_info}
        v3_aurocs[sig] = auroc_v3
        if bacc_info["balanced_accuracy"] > best_bacc:
            best_bacc = bacc_info["balanced_accuracy"]
            best_signal = sig
            best_thr = bacc_info["threshold"]

    dev_frozen_metrics = _eval_threshold_on_rows(dev_rows, best_signal, best_thr)
    v3_frozen_metrics = _eval_threshold_on_rows(v3_rows, best_signal, best_thr)

    return {
        "provider_label": PROVIDER_LABEL,
        "dev_counts": {"answerable": sum(y_dev), "unanswerable": len(y_dev) - sum(y_dev)},
        "final_v3_counts": {
            "answerable": sum(v3_labels),
            "unanswerable": len(v3_labels) - sum(v3_labels),
        },
        "dev_signals": dev_signal_stats,
        "final_v3_aurocs": v3_aurocs,
        "selected_rule": {
            "signal": best_signal,
            "threshold": best_thr,
            "logreg_coef": [round(float(c), 4) for c in clf.coef_[0]],
            "logreg_intercept": round(float(clf.intercept_[0]), 4),
        },
        "dev_selected_metrics": dev_frozen_metrics,
        "final_v3_selected_metrics": v3_frozen_metrics,
    }


def _retrieval_metrics_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Hit@1/3/5 and MRR with bootstrap 95% CIs over answerable rows."""
    ans_rows = [r for r in rows if r["label"] == 1]
    hit1_vals = [1.0 if (r["rank_found"] is not None and r["rank_found"] <= 1) else 0.0 for r in ans_rows]
    hit3_vals = [1.0 if (r["rank_found"] is not None and r["rank_found"] <= 3) else 0.0 for r in ans_rows]
    hit5_vals = [1.0 if (r["rank_found"] is not None and r["rank_found"] <= 5) else 0.0 for r in ans_rows]
    rr_vals = [1.0 / r["rank_found"] if r["rank_found"] is not None else 0.0 for r in ans_rows]
    n = len(ans_rows)
    return {
        "n_answerable": n,
        "hit@1": {"mean": round(sum(hit1_vals) / n, 4), "ci_95": bootstrap_ci(hit1_vals)},
        "hit@3": {"mean": round(sum(hit3_vals) / n, 4), "ci_95": bootstrap_ci(hit3_vals)},
        "hit@5": {"mean": round(sum(hit5_vals) / n, 4), "ci_95": bootstrap_ci(hit5_vals)},
        "mrr": {"mean": round(sum(rr_vals) / n, 4), "ci_95": bootstrap_ci(rr_vals)},
    }


def evaluate_embedding_on_v4(embedder: EmbeddingProvider, provider_label: str) -> dict[str, Any]:
    """Select refusal rule on DEV (earlier sets) and evaluate ONCE on final_v4."""
    from app.eval.final_v4 import FINAL_V4_CORPUS, FINAL_V4_QUERIES, final_v4_sha256

    final_v2_corpus, final_v2_queries = load_final_eval_set()
    v3_corpus, v3_queries = load_final_v3_eval_set()
    dev_rows = (
        _collect_signal_rows(HARD_SAMPLE_CORPUS, HARD_EVAL_QUERIES, embedder=embedder)
        + _collect_signal_rows(final_v2_corpus, final_v2_queries, embedder=embedder)
        + _collect_signal_rows(v3_corpus, v3_queries, embedder=embedder)
    )
    v4_rows = _collect_signal_rows(FINAL_V4_CORPUS, FINAL_V4_QUERIES, embedder=embedder)

    x_dev = [[r["top1_score"], r["margin"], r["query_term_coverage"]] for r in dev_rows]
    y_dev = [r["label"] for r in dev_rows]
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(x_dev, y_dev)

    for r in dev_rows:
        r["combined_logreg"] = float(
            clf.predict_proba([[r["top1_score"], r["margin"], r["query_term_coverage"]]])[0][1]
        )
    for r in v4_rows:
        r["combined_logreg"] = float(
            clf.predict_proba([[r["top1_score"], r["margin"], r["query_term_coverage"]]])[0][1]
        )

    signals = ["top1_score", "margin", "query_term_coverage", "combined_logreg"]
    best_signal = "top1_score"
    best_bacc = -1.0
    best_thr = 0.0
    dev_signals: dict[str, Any] = {}
    v4_aurocs: dict[str, float] = {}
    v4_labels = [r["label"] for r in v4_rows]

    for sig in signals:
        dev_scores = [r[sig] for r in dev_rows]
        v4_scores = [r[sig] for r in v4_rows]
        bacc_info = _best_balanced_accuracy_threshold(y_dev, dev_scores)
        dev_signals[sig] = {"auroc_dev": compute_auroc(y_dev, dev_scores), **bacc_info}
        v4_aurocs[sig] = compute_auroc(v4_labels, v4_scores)
        if bacc_info["balanced_accuracy"] > best_bacc:
            best_bacc = bacc_info["balanced_accuracy"]
            best_signal = sig
            best_thr = bacc_info["threshold"]

    return {
        "provider": provider_label,
        "final_v4_sha256": final_v4_sha256(),
        "retrieval": _retrieval_metrics_from_rows(v4_rows),
        "selected_rule": {"signal": best_signal, "threshold": best_thr},
        "dev_signals": dev_signals,
        "final_v4_aurocs": v4_aurocs,
        "final_v4_refusal": _eval_threshold_on_rows(v4_rows, best_signal, best_thr),
    }


def run_neural_vs_hashing_v4_study() -> dict[str, Any]:
    """Run final_v4 comparison between HashingEmbeddingProvider and SentenceTransformer."""
    hashing_res = evaluate_embedding_on_v4(
        HashingEmbeddingProvider(n_features=2048),
        "hashing (HashingEmbeddingProvider, offline)",
    )
    neural_embedder = SentenceTransformerEmbeddingProvider(model_name="all-MiniLM-L6-v2")
    neural_res = evaluate_embedding_on_v4(
        neural_embedder,
        "sentence-transformers:all-MiniLM-L6-v2 (real model, Live-smoke verified)",
    )
    return {"hashing": hashing_res, "neural": neural_res}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "easy": run_retrieval_evaluation(),
                "hard_dev": run_hard_retrieval_evaluation(),
                "final_v2": run_final_retrieval_evaluation(),
                "refusal_study": run_refusal_study(),
            },
            indent=2,
        )
    )
