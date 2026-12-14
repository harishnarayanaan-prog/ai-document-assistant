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
# - Hard DEV (8 docs, 18 ans + 6 unans, thr=0.04): Hit@1=0.6111, Hit@3=0.7778, MRR=0.7009, refusal=0.1667, false_refusal=0.0556
# - Locked Final (10 docs, 20 ans + 10 unans, thr=0.04): Hit@1=0.9500, Hit@3=1.0000, Hit@5=1.0000, MRR=0.9750, refusal=0.0000, false_refusal=0.0000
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

- Lexical `HashingVectorizer` embeddings do not capture semantic synonyms without enabling the optional `sentence_transformers` provider.
- Extractive answers select and order sentences directly from retrieved chunks rather than paraphrasing (`extractive, no LLM`).
- Optional `sentence-transformers` integration, streaming responses, and Docker setup are pending / not verified.
