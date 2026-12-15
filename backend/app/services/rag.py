"""RAG orchestration pipeline connecting ingestion, embeddings, vector store, and answerer."""

from __future__ import annotations

from app.config import AppSettings
from app.providers.embeddings import EmbeddingProvider
from app.providers.llm import LLMProvider
from app.schemas.rag import (
    CitedChunk,
    DocumentMetadata,
    ProvidersStatusResponse,
    QueryResponse,
)
from app.services.ingestion import ingest_bytes
from app.storage.vector_store import VectorStore


def should_refuse_scores(
    scores: list[float],
    *,
    similarity_threshold: float,
    margin_threshold: float = 0.0,
) -> bool:
    """Return True when top similarity score or top1-top2 margin is below threshold."""
    if not scores:
        return True
    if scores[0] < similarity_threshold:
        return True
    if margin_threshold > 0.0 and len(scores) >= 2 and (scores[0] - scores[1]) < margin_threshold:
        return True
    return False


class RagPipeline:
    """Coordinates document ingestion, cosine retrieval, threshold gating, and cited answers."""

    def __init__(
        self,
        settings: AppSettings,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        llm_provider: LLMProvider,
    ) -> None:
        self.settings = settings
        self.embedder = embedding_provider
        self.store = vector_store
        self.llm = llm_provider

    def ingest_document(self, filename: str, content: bytes) -> DocumentMetadata:
        doc = ingest_bytes(
            filename=filename,
            content=content,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            max_upload_bytes=self.settings.max_upload_bytes,
        )
        vectors = self.embedder.embed_texts([c.text for c in doc.chunks])
        return self.store.add_document(doc, vectors)

    def list_documents(self) -> list[DocumentMetadata]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> int:
        return self.store.delete_document(doc_id)

    def get_providers_status(self) -> ProvidersStatusResponse:
        docs = self.store.list_documents()
        return ProvidersStatusResponse(
            embedding_provider=self.embedder.name,
            embedding_dimension=self.embedder.dimension,
            embedding_offline=self.embedder.is_offline,
            llm_provider=self.llm.name,
            llm_mode_label=self.llm.mode_label,
            llm_offline=self.llm.is_offline,
            similarity_threshold=self.settings.similarity_threshold,
            total_documents=len(docs),
            total_chunks=self.store.count_chunks(),
        )

    def query(self, question: str, top_k: int = 4) -> QueryResponse:
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be blank.")

        q_vec = self.embedder.embed_query(cleaned_q)
        raw_results = self.store.search(q_vec, top_k=top_k)

        threshold = self.settings.similarity_threshold
        scores = [r.score for r in raw_results]
        if not raw_results:
            return QueryResponse(
                question=cleaned_q,
                answer="No documents indexed in the store.",
                has_relevant_context=False,
                similarity_threshold=threshold,
                embedding_provider=self.embedder.name,
                llm_provider=self.llm.name,
                llm_mode_label=self.llm.mode_label,
                citations=[],
            )

        is_low_confidence = should_refuse_scores(scores, similarity_threshold=threshold)
        citations = [
            CitedChunk(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                filename=r.chunk.filename,
                page=r.chunk.page,
                chunk_index=r.chunk.chunk_index,
                score=round(r.score, 4),
                text=r.chunk.text,
            )
            for r in raw_results
        ]
        answer_text = self.llm.generate_answer(cleaned_q, raw_results)
        if is_low_confidence:
            answer_text = f"[Low confidence] {answer_text}"

        return QueryResponse(
            question=cleaned_q,
            answer=answer_text,
            has_relevant_context=not is_low_confidence,
            similarity_threshold=threshold,
            embedding_provider=self.embedder.name,
            llm_provider=self.llm.name,
            llm_mode_label=(
                f"{self.llm.mode_label}; low confidence"
                if is_low_confidence
                else self.llm.mode_label
            ),
            citations=citations,
        )
