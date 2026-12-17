"""Pre-registered synthetic final_v4 corpus (>=10 docs) and 30 queries (15 paraphrase, 15 unanswerable)."""

from __future__ import annotations

import hashlib
import json

from app.eval.evaluate import EvalQuery

FINAL_V4_CORPUS: dict[str, bytes] = {
    "01_cache_eviction.md": (
        b"# Distributed Cache Eviction\n\n"
        b"The L2 read-through cache uses segmented LRU with a 4 GiB per-node memory ceiling. "
        b"Entries older than 900 seconds are expired lazily on lookup, and hot keys pinned by the "
        b"coordinator bypass eviction until their lease lapses.\n"
    ),
    "02_circuit_breaker.md": (
        b"# Upstream Circuit Breaker\n\n"
        b"A rolling 20-request window monitors downstream HTTP 5xx and timeout failures. "
        b"When the error ratio crosses 40 percent, the breaker trips open for 15 seconds before "
        b"admitting a single half-open probe request.\n"
    ),
    "03_schema_migrations.md": (
        b"# Zero-Downtime Schema Migrations\n\n"
        b"All relational migrations must follow expand-and-contract phasing. Additive nullable columns "
        b"are deployed first, dual-writes backfill historical rows in batches of 500, and legacy "
        b"columns are dropped only after two release cycles.\n"
    ),
    "04_telemetry_sampling.md": (
        b"# Trace and Metric Sampling\n\n"
        b"Tail-based span sampling retains 100 percent of traces containing an error status or latency "
        b"exceeding 750 milliseconds, while healthy baseline traffic is sampled at 2 percent to bound "
        b"collector bandwidth.\n"
    ),
    "05_tls_rotation.md": (
        b"# Internal mTLS Certificate Rotation\n\n"
        b"Workload leaf certificates are minted with a 24-hour lifetime by the local SPIFFE agent. "
        b"Automatic renewal triggers at two-thirds lifetime (16 hours), and connections drain cleanly "
        b"without dropping active gRPC streams.\n"
    ),
    "06_queue_backpressure.md": (
        b"# Ingestion Queue Backpressure\n\n"
        b"When consumer lag exceeds 12,000 messages, the edge gateway returns HTTP 429 with a "
        b"Retry-After header of 5 seconds. Dead-letter records are quarantined in object storage for "
        b"14 days for manual inspection.\n"
    ),
    "07_snapshot_compaction.md": (
        b"# Storage Snapshot Compaction\n\n"
        b"Write-ahead log segments rotate every 64 MiB. Background tiered compaction merges level-0 "
        b"SSTables when four or more overlapping files accumulate, throttling disk I/O to 120 MiB/s "
        b"so foreground reads stay unaffected.\n"
    ),
    "08_canary_rollout.md": (
        b"# Automated Canary Promotion\n\n"
        b"New service revisions receive 5 percent of production requests for 30 minutes. Promotion "
        b"halts automatically if p99 latency regresses by more than 12 percent or crash-loop restarts "
        b"exceed zero.\n"
    ),
    "09_secret_hygiene.md": (
        b"# Credential and Token Hygiene\n\n"
        b"Static API tokens are prohibited in container images and repository commits. Short-lived OIDC "
        b"workload identities exchange assertions at runtime, and pre-receive hooks reject high-entropy "
        b"strings matching key prefixes.\n"
    ),
    "10_backup_verification.md": (
        b"# Automated Backup Restore Drills\n\n"
        b"Encrypted snapshots run nightly at 02:00 UTC. Every Sunday an isolated sandbox restores the "
        b"latest snapshot and executes checksum and row-count assertions to verify Recovery Point "
        b"Objective under 15 minutes.\n"
    ),
}

FINAL_V4_QUERIES: list[EvalQuery] = [
    # 15 Answerable semantic paraphrases (low lexical overlap where natural)
    EvalQuery("How much RAM is allocated per host for the second-tier cache?", "01_cache_eviction.md", "4 GiB", False),
    EvalQuery("When do stale cached items get purged on read?", "01_cache_eviction.md", "900 seconds", False),
    EvalQuery("What failure threshold causes the upstream protection switch to open?", "02_circuit_breaker.md", "40 percent", False),
    EvalQuery("How long does the breaker wait before testing recovery with one probe?", "02_circuit_breaker.md", "15 seconds", False),
    EvalQuery("How many historical database records are backfilled per batch during migration?", "03_schema_migrations.md", "500", False),
    EvalQuery("What latency cutoff guarantees full retention of a distributed trace?", "04_telemetry_sampling.md", "750 milliseconds", False),
    EvalQuery("What fraction of normal healthy spans are kept by the collector?", "04_telemetry_sampling.md", "2 percent", False),
    EvalQuery("At what age does an internal workload certificate begin renewing?", "05_tls_rotation.md", "16 hours", False),
    EvalQuery("Which status code tells clients to slow down during heavy consumer backlog?", "06_queue_backpressure.md", "429", False),
    EvalQuery("How long are failed dead-letter events preserved for review?", "06_queue_backpressure.md", "14 days", False),
    EvalQuery("What disk bandwidth cap prevents background merges from slowing queries?", "07_snapshot_compaction.md", "120 MiB/s", False),
    EvalQuery("What tail-latency regression stops a canary deployment from advancing?", "08_canary_rollout.md", "12 percent", False),
    EvalQuery("How do workloads authenticate without embedding static credentials?", "09_secret_hygiene.md", "OIDC", False),
    EvalQuery("At what UTC hour are nightly encrypted backups captured?", "10_backup_verification.md", "02:00 UTC", False),
    EvalQuery("What is the target maximum data-loss window verified on Sundays?", "10_backup_verification.md", "15 minutes", False),
    # 15 Unanswerable adjacent queries (plausible topics absent from the corpus)
    EvalQuery("What eviction algorithm does the L1 browser cache use?", None, None, True),
    EvalQuery("Which vendor hardware HSM stores the root CA private key?", None, None, True),
    EvalQuery("How many availability zones host the multi-region Kafka brokers?", None, None, True),
    EvalQuery("What is the monthly cloud budget cap for trace storage?", None, None, True),
    EvalQuery("Which Slack channel receives canary rollback alerts?", None, None, True),
    EvalQuery("What compression codec is used inside Parquet analytics tables?", None, None, True),
    EvalQuery("How many concurrent GPU workers run during model fine-tuning?", None, None, True),
    EvalQuery("What is the password complexity policy for human admin logins?", None, None, True),
    EvalQuery("Which SQL dialect is used for offline billing reconciliation?", None, None, True),
    EvalQuery("How long does DNS TTL propagation take during failover?", None, None, True),
    EvalQuery("What rate limit applies to GraphQL introspection queries?", None, None, True),
    EvalQuery("Which Kubernetes CNI plugin enforces pod network policies?", None, None, True),
    EvalQuery("What is the cold-start latency target for serverless Python functions?", None, None, True),
    EvalQuery("How are GDPR right-to-be-forgotten requests audited in Jira?", None, None, True),
    EvalQuery("What TLS cipher suite is mandated for legacy FTP transfers?", None, None, True),
]


def final_v4_sha256() -> str:
    """Return deterministic SHA-256 over the locked final_v4 corpus and queries."""
    payload = {
        "corpus": {k: v.decode("utf-8") for k, v in sorted(FINAL_V4_CORPUS.items())},
        "queries": [
            {
                "question": q.question,
                "expected_filename": q.expected_filename,
                "expected_keyword": q.expected_keyword,
                "is_unanswerable": q.is_unanswerable,
            }
            for q in FINAL_V4_QUERIES
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
