# Verification Matrix

> **Allowed Status Labels:** `Implemented` | `Unit-test verified` | `Integration-test verified` | `Build verified` | `Simulation verified` | `Hardware verified` | `Not verified`
>
> **No Hardware Involved:** All features run purely in software; `Hardware verified` is not applicable.

| Feature / Requirement | Module(s) | Verification Test(s) / Command | Status Label |
|---|---|---|---|
| Repo structure, `.gitignore`, `.env.example`, pinned deps | `.gitignore`, `.env.example`, `backend/requirements.txt`, `frontend/package-lock.json` | Git ignore & dependency install checks | Implemented |
| PDF/TXT/MD ingestion, cleaning, overlapping chunking & metadata | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py` (`test_clean_text_and_chunk_boundaries_and_overlap`, `test_ingest_txt_md_and_pdf`) | Unit-test verified |
| Empty, corrupt, invalid UTF-8, unsupported & oversized rejection | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py::test_ingest_rejects_empty_corrupt_unsupported_and_oversized` | Unit-test verified |
| Deterministic offline `HashingEmbeddingProvider` | `backend/app/providers/embeddings.py` | `backend/tests/test_vector_store.py::test_hashing_embedding_determinism_and_normalization` | Unit-test verified |
| Persistent `NumpyJsonVectorStore` (`vectors.npy` + `metadata.json`, cosine search, delete, reload) | `backend/app/storage/vector_store.py` | `backend/tests/test_vector_store.py::test_vector_store_add_search_delete_and_persist_reload` | Unit-test verified |
| `RagPipeline` ranking, citations, `"extractive, no LLM"` label, below-threshold `"no relevant context found"` | `backend/app/services/rag.py`, `backend/app/providers/llm.py` | `backend/tests/test_rag.py` (3 tests) | Integration-test verified |
| FastAPI REST API (`/api/health`, `/api/documents`, `/api/documents/{id}`, `/api/query`, `/api/providers`), status codes (`400`, `404`, `413`, `422`), CORS | `backend/app/api/routes.py`, `backend/app/main.py` | `backend/tests/test_api.py::test_api_upload_list_query_delete_and_error_codes` | Integration-test verified |
| Retrieval evaluation on sample corpus (`Hit@k`, `MRR`) | `backend/app/eval/evaluate.py` | `backend/tests/test_eval.py`, `python -m app.eval.evaluate` | Unit-test verified |
| Optional `sentence-transformers` embedding & streaming/Docker | `backend/app/providers/embeddings.py` (env flag only) | Not installed/tested in offline test suite | Not verified |
| React + TypeScript UI (upload, doc list/delete, query, expandable citations, provider badge, states) | `frontend/src/*` | `frontend/src/test/App.test.tsx` (`npm test`) | Unit-test verified |
| Frontend TypeScript check & Vite production bundle | `frontend/` | `npm run build` (`tsc --noEmit && vite build`) | Build verified |
