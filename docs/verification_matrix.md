# Verification Matrix

> **Allowed Status Labels:** `Implemented` | `Unit-test verified` | `Integration-test verified` | `Mock-verified` | `Lint verified` | `Build verified` | `Simulation verified` | `Hardware verified` | `Not verified`
>
> **No Hardware Involved:** All features run purely in software; `Hardware verified` is not applicable.

| Feature / Requirement | Module(s) | Verification Test(s) / Command | Status Label |
|---|---|---|---|
| Repo structure, `.gitignore`, `.env.example`, pinned deps | `.gitignore`, `.env.example`, `backend/requirements.txt`, `frontend/package-lock.json` | Git ignore & dependency install checks | Implemented |
| PDF/TXT/MD ingestion, cleaning, overlapping chunking & metadata | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py` (`test_clean_text_and_chunk_boundaries_and_overlap`, `test_ingest_txt_md_and_pdf`) | Unit-test verified |
| Empty, corrupt, invalid UTF-8, unsupported, oversized & traversal/reserved filename rejection | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py` (`test_ingest_rejects_empty_corrupt_unsupported_and_oversized`, `test_ingest_rejects_traversal_and_reserved_filenames`) | Unit-test verified |
| Deterministic offline `HashingEmbeddingProvider` | `backend/app/providers/embeddings.py` | `backend/tests/test_vector_store.py::test_hashing_embedding_determinism_and_normalization` | Unit-test verified |
| Persistent `NumpyJsonVectorStore` (`vectors.npy` + `metadata.json`, cosine search, delete, reload) | `backend/app/storage/vector_store.py` | `backend/tests/test_vector_store.py::test_vector_store_add_search_delete_and_persist_reload` | Unit-test verified |
| `RagPipeline` ranking, citations, `"extractive, no LLM"` label, below-threshold `"no relevant context found"`, prompt-injection data isolation | `backend/app/services/rag.py`, `backend/app/providers/llm.py` | `backend/tests/test_rag.py` (4 tests) | Integration-test verified |
| FastAPI REST API (`/api/health`, `/api/documents`, `/api/documents/{id}`, `/api/query`, `/api/providers`), status codes (`400`, `404`, `413`, `422`), CORS | `backend/app/api/routes.py`, `backend/app/main.py` | `backend/tests/test_api.py::test_api_upload_list_query_delete_and_error_codes` | Integration-test verified |
| Retrieval evaluation on tiny 4-doc / 8-query sample corpus (`Hit@1=0.75`, `Hit@3=1.0`, `MRR=0.8542`) | `backend/app/eval/evaluate.py` | `backend/tests/test_eval.py`, `python -m app.eval.evaluate` | Unit-test verified |
| Optional `sentence-transformers` embedding, live external LLM, & streaming/Docker | `backend/app/providers/embeddings.py`, `llm.py` | Not installed/tested in offline test suite | Not verified |
| React + TypeScript UI (upload, doc list/delete, query, expandable citations, provider badge, states) | `frontend/src/*` | `frontend/src/test/App.test.tsx` (3 tests via mocked `fetch`, `npm test`) | Mock-verified |
| Backend lint (`ruff`) & Frontend TypeScript check (`tsc --noEmit`) | `backend/`, `frontend/` | `ruff check app tests`, `tsc --noEmit` | Lint verified |
| Frontend Vite production bundle | `frontend/` | `npm run build` (`vite build`: `239.69 kB` JS, `16.69 kB` CSS) | Build verified |
