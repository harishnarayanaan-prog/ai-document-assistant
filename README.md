# AI Document Assistant (Offline-First RAG)

A software-only Retrieval-Augmented Generation (RAG) web application for uploading documents (`.pdf`, `.txt`, `.md`), chunking and embedding them locally, persisting vectors on disk, and answering questions with expandable source citations.

> **Honesty & Offline Defaults:** Out of the box, this application runs **100% offline** using `HashingEmbeddingProvider` (`scikit-learn` `HashingVectorizer`, 2048-D L2-normalized vectors) and `ExtractiveLLMProvider` (explicitly labeled **`extractive, no LLM`**). It does **not** claim generative LLM reasoning unless an optional external LLM provider is configured via `.env`.

## Architecture & Docs

- [`docs/architecture.md`](docs/architecture.md) — System Mermaid diagram & module responsibilities
- [`docs/rag_pipeline.md`](docs/rag_pipeline.md) — Ingestion, chunking, embedding, cosine retrieval, thresholding, and evaluation
- [`docs/verification_matrix.md`](docs/verification_matrix.md) — Feature-to-test verification matrix

## Setup & Startup Commands (Windows PowerShell)

### 1. Backend Setup & Server

```powershell
cd D:\Projects\AIDocumentAssistant
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# Start FastAPI backend on http://127.0.0.1:8000
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup & Dev Server

```powershell
cd D:\Projects\AIDocumentAssistant\frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Tests, Evaluation & Production Build

```powershell
# Backend test suite (25 tests, 96% coverage) & lint
cd D:\Projects\AIDocumentAssistant\backend
..\.venv\Scripts\ruff.exe check app tests
..\.venv\Scripts\pytest.exe --cov=app --cov-report=term-missing -v

# Retrieval evaluation (synthetic corpora, "hashing + extractive, no LLM"):
# - Easy (4 docs, 8 queries): Hit@1=0.7500, Hit@3=1.0000, MRR=0.8542
# - Hard DEV + v2 combined (54q, frozen logreg): Hit@1=0.7895, MRR=0.8452, refusal=1.0000 [0.8064, 1.0000], false_refusal=0.1316 [0.0575, 0.2733]
# - Locked final_v3 (10 docs, 15 paraphrased ans + 15 topically adjacent unans, evaluated ONCE):
#   Hit@1=0.4667 [0.2000, 0.7333], Hit@3=0.6667 [0.4000, 0.8667], MRR=0.5444 [0.3222, 0.7778],
#   correct_refusal=0.2000 (3/15) [0.0705, 0.4519], false_refusal=0.0000 (0/15) [0.0000, 0.2039], AUROC=0.7467
# - Locked final_v4 (10 synthetic docs, 30 queries: 15 paraphrases + 15 adjacent unanswerables; SHA-256 218125cd...31c7a):
#   - Hashing (HashingEmbeddingProvider, offline): Hit@1=0.6000 [0.3333, 0.8667], Hit@3=0.8000 [0.6000, 1.0000], MRR=0.6778 [0.4667, 0.8889],
#     correct_refusal=0.8000 [0.5481, 0.9295], false_refusal=0.4000 [0.1982, 0.6425], AUROC=0.7822 (query_term_coverage)
#   - Neural (sentence-transformers:all-MiniLM-L6-v2, Live-smoke verified): Hit@1=1.0000 [1.0000, 1.0000], Hit@3=1.0000 [1.0000, 1.0000], MRR=1.0000 [1.0000, 1.0000],
#     correct_refusal=0.8000 [0.5481, 0.9295], false_refusal=0.1333 [0.0374, 0.3788], AUROC=0.9111 (top1_score)
#   Note: Neural embeddings fix paraphrase retrieval and reduce false refusals, but 3/15 adjacent unanswerables still pass the threshold;
#   therefore the UI keeps the low-confidence label behaviour rather than claiming reliable hard refusal.
..\.venv\Scripts\python.exe -m app.eval.evaluate

# Frontend tests (5 tests via mocked fetch, 97.54% lines / 86.84% branches) and production build (239.69 kB JS, 16.69 kB CSS)
cd D:\Projects\AIDocumentAssistant\frontend
npm test
npm run build
```

## API Reference

| Endpoint | Purpose | Status Codes |
|---|---|---|
| `GET /api/health` | Service status & active provider summary | `200` |
| `GET /api/providers` | Active embedding/LLM providers, offline status, doc/chunk counts | `200` |
| `POST /api/documents` | Upload & index `.pdf`, `.txt`, or `.md` | `201`, `400`, `413`, `422` |
| `GET /api/documents` | List indexed documents & chunk totals | `200` |
| `DELETE /api/documents/{doc_id}` | Delete document & its vectors from store | `200`, `404` |
| `POST /api/query` | Ask question (`{"question", "top_k"}`) with cited chunks | `200`, `422` |

## Limitations & Pending Work

- Lexical `HashingVectorizer` embeddings do not capture semantic synonyms and **cannot perform reliable refusal** on topically adjacent unanswerable queries (`20.0%` correct refusal rate on `final_v3`). By default, the assistant always returns retrieved sources with their similarity scores and a visible `[Low confidence]` label when below threshold rather than claiming reliable refusal.
- Extractive answers select and order sentences directly from retrieved chunks rather than paraphrasing (`extractive, no LLM`).
- Optional `sentence-transformers` integration, streaming responses, and Docker setup are pending / not verified.
