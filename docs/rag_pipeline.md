# RAG Pipeline Specification

## 1. Ingestion & Chunking (`backend/app/services/ingestion.py`)

- **Supported Formats:** `.pdf` (extracted page-by-page with `pypdf.PdfReader`), `.txt`, `.md` (strict UTF-8).
- **Validation Rules:**
  - Files exceeding `MAX_UPLOAD_BYTES` (default `10 MB`) raise `PayloadTooLargeError` (`HTTP 413`).
  - Unsupported extensions raise `UnsupportedFileTypeError` (`HTTP 400`).
  - Zero-byte files, whitespace-only text, invalid UTF-8, or unreadable/empty PDFs raise `CorruptOrEmptyFileError` (`HTTP 400`).
- **Text Cleaning & Chunking:**
  - Normalizes `\r\n`/`\r`, collapses horizontal whitespace, and strips blank-line bursts.
  - Default `CHUNK_SIZE = 500` characters, `CHUNK_OVERLAP = 100` characters (`step = chunk_size - chunk_overlap = 400`).
  - Every chunk preserves provenance: `doc_id`, `chunk_id` (`<doc_id>::p<page>::c<idx>`), `filename`, `page`, `chunk_index`, and `text`.

## 2. Embeddings (`backend/app/providers/embeddings.py`)

- **Default (`hashing`):** `HashingVectorizer(n_features=2048, ngram_range=(1, 2), lowercase=True, alternate_sign=False, norm="l2")`.
- **Why Hashing over TF-IDF:** Dynamic document uploads and deletions do not invalidate previously stored vectors because the feature space does not depend on a fitted corpus vocabulary.
- **Limitation:** Lexical unigram/bigram hashing does not capture semantic synonyms (e.g., `"automobile"` vs `"car"`). Enable `EMBEDDING_PROVIDER=sentence_transformers` if neural embeddings are desired and installed.

## 3. Vector Retrieval & Thresholding (`backend/app/storage/vector_store.py`, `services/rag.py`)

- **Similarity Metric:** Exact cosine similarity over L2-normalized `float32` vectors (`vectors @ q / (||v|| * ||q||)`).
- **Relevance Gate:** Retrieved chunks are filtered against `SIMILARITY_THRESHOLD` (default `0.08`). If zero chunks meet the threshold (or the store is empty), `RagPipeline.query` returns `"No relevant context found in the uploaded documents for this question."` with `has_relevant_context=False` and `citations=[]` rather than fabricating an answer.

## 5. Sample Corpus Retrieval Evaluation (`backend/app/eval/evaluate.py`)

Evaluated offline with `HashingEmbeddingProvider` (`hashing`) and `ExtractiveLLMProvider` (`extractive, no LLM`) on 4 hand-written documents (8 chunks) and 8 queries:

| Metric | Observed Result |
|---|---:|
| `Hit@1` | `0.7500` (6 / 8) |
| `Hit@3` | `1.0000` (8 / 8) |
| `Hit@5` | `1.0000` (8 / 8) |
| `MRR` | `0.8542` |

## 4. Answer Generation (`backend/app/providers/llm.py`)

- **Default (`extractive, no LLM`):** Splits retrieved chunks into sentences and ranks unique sentences by `0.65 * query_token_overlap + 0.35 * chunk_cosine_score`, returning the top 3 sentences in original order.
- **Honesty & Provenance:** Responses include `embedding_provider`, `llm_provider`, `llm_mode_label`, and full `citations` with `filename`, `page`, `chunk_id`, `score`, and `text`.

## 6. Refusal Calibration Protocol (Pre-Registered Before `final` Run)

- **Provider Label**: `hashing` (`HashingEmbeddingProvider`) + `extractive, no LLM` (`ExtractiveLLMProvider`).
- **DEV Set**: `HARD_SAMPLE_CORPUS` (8 synthetic docs) + `HARD_EVAL_QUERIES` (24 queries: 18 answerable, 6 unanswerable).
- **Locked `final` Set**: [`backend/app/eval/final_eval_set.json`](../backend/app/eval/final_eval_set.json) (10 synthetic docs, ~2.6 KB total; 30 queries: 20 answerable, 10 unanswerable).
  - **SHA-256**: `704A77E4402370224A9F03BA3FFF1BDE72DFD783D33F789B4387303735EA6A66`
- **Candidate Refusal Rules** (evaluated on DEV only):
  - `similarity_threshold` in `{0.04, 0.06, 0.08, 0.10, 0.12, 0.14}`
  - `margin_threshold` (`top1.score - top2.score`) in `{0.0, 0.01, 0.02}`
- **Selection Criterion on DEV**: Maximize `(correct_answers + correct_refusals)` subject to `false_refusal_rate <= 0.15` (`<= 2/18`).
- **Locking Rule**: Freeze the winning rule on DEV, then evaluate `final_eval_set.json` **once** without tuning on `final`.
- **DEV Calibration Outcome**: At the prior `similarity_threshold=0.12`, `refusal_rate` was `1.0000` (`6/6`) on unanswerable queries, **but** `false_refusal_rate` on answerable DEV queries was `0.6111` (`11/18`). Under the DEV cap `false_refusal_rate <= 0.15`, the winning rule is `similarity_threshold=0.04`, `margin_threshold=0.0` (`false_refusal_rate=0.0556`, `refusal_rate=0.1667`).

### Results (`hashing + extractive, no LLM`, synthetic corpora)

| Split | `Hit@1` (95% CI) | `Hit@3` (95% CI) | `Hit@5` (95% CI) | `MRR` (95% CI) | Correct Refusal (95% CI) | False Refusal (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Hard DEV (history `thr=0.12`, 24q) | `0.6111` `[0.3889, 0.8333]` | `0.7778` `[0.5556, 0.9444]` | `0.8889` `[0.7222, 1.0000]` | `0.7009` `[0.5093, 0.8722]` | `1.0000` (`6/6`) | `0.6111` (`11/18`) |
| Hard DEV (calibrated `thr=0.04`, 24q) | `0.6111` `[0.3889, 0.8333]` | `0.7778` `[0.5556, 0.9444]` | `0.8889` `[0.7222, 1.0000]` | `0.7009` `[0.5093, 0.8722]` | `0.1667` (`1/6`) `[0.0000, 0.5000]` | `0.0556` (`1/18`) `[0.0000, 0.1667]` |
| Locked `final` (`thr=0.04`, 30q, evaluated ONCE) | `0.9500` `[0.8500, 1.0000]` | `1.0000` `[1.0000, 1.0000]` | `1.0000` `[1.0000, 1.0000]` | `0.9750` `[0.9250, 1.0000]` | `0.0000` (`0/10`) `[0.0000, 0.0000]` | `0.0000` (`0/20`) `[0.0000, 0.0000]` |
