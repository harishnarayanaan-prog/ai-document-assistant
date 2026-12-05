"""REST API endpoints for document upload, listing, deletion, RAG querying, and providers."""

from __future__ import annotations

import asyncio
from typing import Any
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from app.schemas.rag import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentMetadata,
    ProvidersStatusResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.ingestion import (
    CorruptOrEmptyFileError,
    PayloadTooLargeError,
    UnsupportedFileTypeError,
)

router = APIRouter(prefix="/api")


def _get_pipeline_and_lock(request: Request) -> tuple[Any, asyncio.Lock]:
    return request.app.state.rag_pipeline, request.app.state.rag_lock


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    pipeline, lock = _get_pipeline_and_lock(request)
    async with lock:
        prov = pipeline.get_providers_status()
    return {
        "status": "ok",
        "service": "ai-document-assistant",
        "embedding_provider": prov.embedding_provider,
        "llm_mode_label": prov.llm_mode_label,
        "offline": prov.embedding_offline and prov.llm_offline,
    }


@router.get("/providers", response_model=ProvidersStatusResponse)
async def get_providers(request: Request) -> ProvidersStatusResponse:
    pipeline, lock = _get_pipeline_and_lock(request)
    async with lock:
        return pipeline.get_providers_status()


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(request: Request) -> DocumentListResponse:
    pipeline, lock = _get_pipeline_and_lock(request)
    async with lock:
        docs = pipeline.list_documents()
        total_chunks = pipeline.store.count_chunks()
    return DocumentListResponse(
        documents=docs,
        total_documents=len(docs),
        total_chunks=total_chunks,
    )


@router.post(
    "/documents",
    response_model=DocumentMetadata,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> DocumentMetadata:
    pipeline, lock = _get_pipeline_and_lock(request)
    max_bytes = pipeline.settings.max_upload_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File '{file.filename}' exceeds max upload size ({max_bytes} bytes).",
        )

    filename = file.filename or "upload.txt"
    try:
        async with lock:
            return pipeline.ingest_document(filename=filename, content=content)
    except PayloadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)
        ) from exc
    except (UnsupportedFileTypeError, CorruptOrEmptyFileError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
async def delete_document(doc_id: str, request: Request) -> DeleteDocumentResponse:
    pipeline, lock = _get_pipeline_and_lock(request)
    async with lock:
        try:
            removed = pipeline.delete_document(doc_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            ) from exc
    return DeleteDocumentResponse(deleted=True, doc_id=doc_id, removed_chunks=removed)


@router.post("/query", response_model=QueryResponse)
async def query_documents(body: QueryRequest, request: Request) -> QueryResponse:
    if not body.question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Question cannot be blank or whitespace only.",
        )
    pipeline, lock = _get_pipeline_and_lock(request)
    async with lock:
        return pipeline.query(question=body.question, top_k=body.top_k)
