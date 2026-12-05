# AI Document Assistant — Architecture

> **Offline-First Honesty Note:** By default, this application uses a deterministic `HashingEmbeddingProvider` (`scikit-learn`) and an extractive sentence-scoring answerer labeled `"extractive, no LLM"`. No paid API key or model download is required.

## System Overview

```mermaid
flowchart LR
    UI["React + Vite Frontend"] -->|"REST (POST /api/documents, /api/query)"| API["FastAPI Routes (routes.py)"]
    API -->|"asyncio.Lock"| RAG["RagPipeline (services/rag.py)"]
    RAG --> ING["Ingestion & Chunking (services/ingestion.py)"]
    RAG --> EMB["EmbeddingProvider (hashing default)"]
    RAG --> VS["VectorStore (NumpyJsonVectorStore)"]
    RAG --> LLM["LLMProvider (extractive, no LLM default)"]
    VS -->|"vectors.npy + metadata.json"| DISK["Local data/ Storage"]
```

## Module Responsibilities

- **Ingestion (`backend/app/services/ingestion.py`):** Validates size limits (`413`), file extensions (`.pdf`, `.txt`, `.md` -> `400` otherwise), empty/corrupt inputs (`400`), cleans text, extracts PDF pages via `pypdf`, and chunks with configurable size and overlap.
- **Embeddings (`backend/app/providers/embeddings.py`):** Defines `EmbeddingProvider` interface. Default `HashingEmbeddingProvider` produces deterministic L2-normalized 2048-D float32 vectors offline. Optional `SentenceTransformerEmbeddingProvider` is gated behind `EMBEDDING_PROVIDER=sentence_transformers`.
- **Vector Store (`backend/app/storage/vector_store.py`):** Defines `VectorStore` interface. `NumpyJsonVectorStore` persists `vectors.npy` and `metadata.json` on disk and computes cosine similarity search.
- **Answerer (`backend/app/providers/llm.py`):** Defines `LLMProvider` interface. Default `ExtractiveLLMProvider` (`"extractive, no LLM"`) ranks sentences from retrieved chunks by query token overlap and chunk similarity. Optional `EnvOpenAICompatibleLLMProvider` reads `.env` credentials when `LLM_PROVIDER=openai_compatible`.
- **API (`backend/app/api/routes.py`, `main.py`):** Exposes `/api/health`, `/api/documents`, `/api/documents/{doc_id}`, `/api/query`, `/api/providers` with Pydantic v2 validation, `asyncio.Lock` concurrency safety, and CORS restricted to local Vite origins.
- **Frontend (`frontend/src/`):** React + TypeScript + Tailwind UI with file upload, document list + delete, query box with `top_k`, expandable source citations, provider status badge, and explicit loading/error/empty states.
