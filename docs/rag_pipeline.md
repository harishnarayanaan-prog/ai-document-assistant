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
- **Relevance Gate & Low-Confidence Labeling:** Retrieved chunks are checked against `SIMILARITY_THRESHOLD` (default `0.08`). Because lexical `HashingVectorizer` embeddings cannot reliably distinguish topically adjacent unanswerable queries from answerable ones (see Section 7), `RagPipeline.query` **always returns the retrieved sources with their similarity scores** when documents are indexed, and prefixes a visible **`[Low confidence]`** label (with `has_relevant_context=False`) whenever scores fall below the threshold rather than claiming reliable refusal.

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

## 7. Refusal Re-Evaluation Protocol (Pre-Registered Before `final_v3` Run)

- **Motivation**: Under the earlier `0.04` threshold, `final` (v2) achieved `0/10` (`0%`) correct refusals, while `0.12` caused `11/18` (`61%`) false refusals on DEV. Both prior sets (`HARD_SAMPLE_CORPUS` and `final_eval_set.json`) are now treated as **DEV** (`54` queries total: `38` answerable, `16` unanswerable).
- **Locked `final_v3` Set** (10 new synthetic documents on non-software operational topics; 30 new queries: 15 paraphrased answerable, 15 topically adjacent unanswerable):
  - Corpus: [`backend/app/eval/final_v3_corpus.json`](../backend/app/eval/final_v3_corpus.json) — **SHA-256**: `FFA0FB79C458A4EB2F4C92B82D43564ABC3F0CF2DF435978322222367F7C0A6B`
  - Queries: [`backend/app/eval/final_v3_queries.json`](../backend/app/eval/final_v3_queries.json) — **SHA-256**: `3278A8BD496BE6B06EB84CF7FCDC15CA02DF0961F911F5745C4A09FA7761E459`
- **Candidate Refusal Signals**:
  1. `top1_score`: top-1 cosine similarity score
  2. `margin`: `top1_score - top2_score`
  3. `query_term_coverage`: fraction of non-stopword query terms present in the top-1 chunk
  4. `combined_logreg`: logistic regression trained **only on DEV** using `[top1_score, margin, query_term_coverage]`
- **Evaluation & Selection**:
  - Report threshold-free **AUROC** for each signal on DEV and `final_v3`.
  - Select the winning signal and threshold on DEV by maximizing **balanced accuracy** `0.5 * (TPR + TNR)` (where `TPR` = answerable answered, `TNR` = unanswerable refused), reporting both rates.
  - Freeze the rule and evaluate `final_v3` **once**.
  - Report `Hit@1/3/5` and `MRR` with bootstrap 95% CIs, and `correct_refusal_rate` / `false_refusal_rate` with **Wilson 95% intervals**.
  - If the best rule cannot reliably separate answerable from unanswerable queries (AUROC near `0.5` or weak balanced accuracy), document that lexical hashing embeddings cannot perform reliable refusal and set the default runtime behavior to always return retrieved sources with scores and a visible `"low confidence"` label.


### Refusal Re-Evaluation Results (`hashing + extractive, no LLM`, synthetic corpora)

#### Signal AUROC (Threshold-Free) & DEV Balanced Accuracy Selection

| Signal | DEV AUROC (54q) | DEV Best Threshold | DEV Balanced Acc | DEV TPR (Ans) | DEV TNR (Unans) | `final_v3` AUROC (30q) |
|---|---:|---:|---:|---:|---:|---:|
| `top1_score` | `0.8783` | `0.1069` | `0.8816` | `0.7632` | `1.0000` | `0.6800` |
| `margin` | `0.8372` | `0.0387` | `0.8289` | `0.6579` | `1.0000` | `0.7133` |
| `query_term_coverage` | `0.9211` | `0.0556` | `0.9211` | `0.8421` | `1.0000` | `0.7089` |
| `combined_logreg` (frozen) | `0.9342` | `0.5568` | `0.9342` | `0.8684` | `1.0000` | `0.7467` |

#### Frozen Rule Evaluation (`combined_logreg >= 0.5568`, DEV vs `final_v3`)

| Split | `Hit@1` (95% Boot CI) | `Hit@3` (95% Boot CI) | `Hit@5` (95% Boot CI) | `MRR` (95% Boot CI) | Correct Refusal (Wilson 95% CI) | False Refusal (Wilson 95% CI) | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| DEV (`hard_dev + final_v2`, 54q: 38 ans, 16 unans) | `0.7895` `[0.6579, 0.8947]` | `0.8947` `[0.7895, 0.9737]` | `0.9474` `[0.8684, 1.0000]` | `0.8452` `[0.7399, 0.9351]` | `1.0000` (`16/16`) `[0.8064, 1.0000]` | `0.1316` (`5/38`) `[0.0575, 0.2733]` | `0.9342` |
| Locked `final_v3` (30q: 15 ans, 15 unans, evaluated ONCE) | `0.4667` `[0.2000, 0.7333]` | `0.6667` `[0.4000, 0.8667]` | `0.6667` `[0.4000, 0.8667]` | `0.5444` `[0.3222, 0.7778]` | `0.2000` (`3/15`) `[0.0705, 0.4519]` | `0.0000` (`0/15`) `[0.0000, 0.2039]` | `0.6000` |

**Finding & Runtime Behavior Change**: Even the best combined logistic-regression rule (`AUROC = 0.7467` on `final_v3`) achieved only **`20.0%` (`3/15`) correct refusals** (`balanced_accuracy = 0.6000`) when unanswerable queries were topically adjacent to the corpus, because shared domain tokens produce non-trivial lexical hashing overlap. **Lexical hashing embeddings cannot perform reliable refusal.** Accordingly, the default `RagPipeline.query` behavior now **always returns retrieved sources with their similarity scores** and attaches a visible **`[Low confidence]`** label when below threshold, rather than claiming reliable refusal.
