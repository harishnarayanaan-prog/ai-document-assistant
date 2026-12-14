# Verification Matrix

> **Allowed Status Labels:** `Implemented` | `Unit-test verified` | `Integration-test verified` | `Mock-verified` | `Lint verified` | `Build verified` | `Simulation verified` | `Hardware verified` | `Not verified`
>
> **No Hardware Involved:** All features run purely in software; `Hardware verified` is not applicable.

| Feature / Requirement | Module(s) | Verification Test(s) / Command | Status Label |
|---|---|---|---|
| Repo structure, `.gitignore`, `.env.example`, pinned deps | `.gitignore`, `.env.example`, `backend/requirements.txt`, `frontend/package-lock.json` | Git ignore & dependency install checks | Implemented |
| PDF/TXT/MD ingestion, cleaning, overlapping chunking & metadata | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py` (`test_clean_text_and_chunk_boundaries_and_overlap`, `test_ingest_txt_md_and_pdf`) | Unit-test verified |
| Empty, corrupt, invalid UTF-8, unsupported, oversized & traversal/reserved filename rejection | `backend/app/services/ingestion.py` | `backend/tests/test_ingestion.py` (`test_ingest_rejects_empty_corrupt_unsupported_and_oversized`, `test_ingest_rejects_traversal_and_reserved_filenames`) | Unit-test verified |
| Deterministic offline `HashingEmbeddingProvider` & missing optional `sentence-transformers` guard | `backend/app/providers/embeddings.py` | `backend/tests/test_vector_store.py`, `backend/tests/test_providers.py` (`86%` coverage) | Unit-test verified |
| Env-gated `EnvOpenAICompatibleLLMProvider` (mocked HTTP, 401, timeout, no key leak) | `backend/app/providers/llm.py` | `backend/tests/test_providers.py` (`98%` coverage) | Mock-verified |
| Persistent `NumpyJsonVectorStore` (`vectors.npy` + `metadata.json`, cosine search, delete, reload) | `backend/app/storage/vector_store.py` | `backend/tests/test_vector_store.py::test_vector_store_add_search_delete_and_persist_reload` | Unit-test verified |
| `RagPipeline` ranking, citations, `"extractive, no LLM"` label, below-threshold `"no relevant context found"`, prompt-injection data isolation | `backend/app/services/rag.py`, `backend/app/providers/llm.py` | `backend/tests/test_rag.py` (4 tests) | Integration-test verified |
| FastAPI REST API (`/api/health`, `/api/documents`, `/api/documents/{id}`, `/api/query`, `/api/providers`), status codes (`400`, `404`, `413`, `422`), CORS | `backend/app/api/routes.py`, `backend/app/main.py` | `backend/tests/test_api.py::test_api_upload_list_query_delete_and_error_codes` | Integration-test verified |
| Retrieval evaluation (`hashing + extractive, no LLM`, synthetic): easy (`Hit@1=0.75`, `MRR=0.8542`), hard DEV (`thr=0.04`, `Hit@1=0.6111`, `MRR=0.7009`, `refusal=0.1667`, `false_refusal=0.0556`), & locked `final` (10 docs / 30 queries: `Hit@1=0.9500`, `Hit@3=1.0000`, `MRR=0.9750`, `refusal=0.0000`, `false_refusal=0.0000`) | `backend/app/eval/evaluate.py`, `final_eval_set.json` | `backend/tests/test_eval.py`, `backend/tests/test_refusal_and_metrics.py`, `python -m app.eval.evaluate` | Unit-test verified |
| Optional live `sentence-transformers` model run, live external LLM, & streaming/Docker | `backend/app/providers/embeddings.py`, `llm.py` | Not run against live external endpoints or installed neural weights | Not verified |
| React + TypeScript UI (upload progress/success/413/400, doc list/empty/delete, query/citations/errors, provider badge) | `frontend/src/*` | `frontend/src/test/App.test.tsx` (5 tests via mocked `fetch`; `@vitest/coverage-v8@3.2.4`: `97.54%` lines, `86.84%` branches) | Mock-verified |
| Backend lint (`ruff`) & Frontend TypeScript check (`tsc --noEmit`) | `backend/`, `frontend/` | `ruff check app tests`, `tsc --noEmit` | Lint verified |
| Frontend Vite production bundle | `frontend/` | `npm run build` (`vite build`: `239.69 kB` JS, `16.69 kB` CSS) | Build verified |
