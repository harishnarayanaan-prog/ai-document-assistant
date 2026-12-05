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
