"""Pydantic schemas for document ingestion, citations, queries, and providers."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata stored for an ingested document."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    """Response for GET /api/documents."""

    documents: list[DocumentMetadata]
    total_documents: int
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    """Response for DELETE /api/documents/{doc_id}."""

    deleted: bool
    doc_id: str
    removed_chunks: int


class QueryRequest(BaseModel):
    """Request body for POST /api/query."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)


class CitedChunk(BaseModel):
    """Retrieved document chunk with similarity score and source provenance."""

    doc_id: str
    chunk_id: str
    filename: str
    page: int
    chunk_index: int
    score: float
    text: str


class QueryResponse(BaseModel):
    """Answer response with explicit provider labels and cited chunks."""

    question: str
    answer: str
    has_relevant_context: bool
    similarity_threshold: float
    embedding_provider: str
    llm_provider: str
    llm_mode_label: str
    citations: list[CitedChunk]


class ProvidersStatusResponse(BaseModel):
    """Active embedding and answerer provider metadata."""

    embedding_provider: str
    embedding_dimension: int
    embedding_offline: bool
    llm_provider: str
    llm_mode_label: str
    llm_offline: bool
    similarity_threshold: float
    total_documents: int
    total_chunks: int
