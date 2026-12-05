"""FastAPI application factory for AI Document Assistant (RAG)."""

from __future__ import annotations

import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import AppSettings, load_settings
from app.providers.embeddings import create_embedding_provider
from app.providers.llm import create_llm_provider
from app.services.rag import RagPipeline
from app.storage.vector_store import NumpyJsonVectorStore

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI RAG application."""
    cfg = settings or load_settings()

    embedder = create_embedding_provider(
        provider_name=cfg.embedding_provider,
        model_name=cfg.embedding_model_name,
    )
    store = NumpyJsonVectorStore(data_dir=cfg.data_dir, dimension=embedder.dimension)
    llm = create_llm_provider(
        provider_name=cfg.llm_provider,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        api_key=cfg.llm_api_key,
    )
    pipeline = RagPipeline(
        settings=cfg,
        embedding_provider=embedder,
        vector_store=store,
        llm_provider=llm,
    )

    app = FastAPI(
        title="AI Document Assistant (Offline RAG)",
        version="1.0.0",
        description="Offline-first document ingestion, cosine vector retrieval, and cited extractive QA.",
    )
    app.state.rag_pipeline = pipeline
    app.state.rag_lock = asyncio.Lock()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    return app


app = create_app()
