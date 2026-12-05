"""VectorStore interface and persistent NumPy + JSON cosine-similarity store."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from app.schemas.rag import DocumentMetadata
from app.services.ingestion import IngestedDocument, TextChunk


@dataclass(frozen=True)
class SearchResult:
    """Single retrieved chunk with cosine similarity score."""

    chunk: TextChunk
    score: float


class VectorStore(ABC):
    """Abstract interface so FAISS/Chroma can replace the storage layer later."""

    @abstractmethod
    def add_document(self, doc: IngestedDocument, vectors: np.ndarray) -> DocumentMetadata:
        """Persist document metadata, chunk metadata, and embedding vectors."""

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        """Return up to top_k most similar chunks sorted descending by cosine similarity."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        """Delete a document and its chunks; return removed chunk count or raise KeyError."""

    @abstractmethod
    def list_documents(self) -> list[DocumentMetadata]:
        """Return metadata for all stored documents."""

    @abstractmethod
    def count_chunks(self) -> int:
        """Return total number of stored chunk vectors."""


class NumpyJsonVectorStore(VectorStore):
    """Persistent cosine-similarity vector store backed by vectors.npy and metadata.json."""

    def __init__(self, data_dir: Path, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be > 0, got {dimension}")
        self.data_dir = Path(data_dir)
        self.dimension = int(dimension)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._vectors_path = self.data_dir / "vectors.npy"
        self._meta_path = self.data_dir / "metadata.json"

        self._vectors: np.ndarray = np.zeros((0, self.dimension), dtype=np.float32)
        self._documents: dict[str, DocumentMetadata] = {}
        self._chunks: list[TextChunk] = []
        self._load()

    def _load(self) -> None:
        if self._meta_path.exists() and self._vectors_path.exists():
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            stored_dim = int(raw.get("dimension", self.dimension))
            if stored_dim != self.dimension:
                raise ValueError(
                    f"Vector store dimension mismatch: disk has {stored_dim}, provider has {self.dimension}"
                )
            self._documents = {
                doc_id: DocumentMetadata.model_validate(doc_dict)
                for doc_id, doc_dict in raw.get("documents", {}).items()
            }
            self._chunks = [TextChunk(**c) for c in raw.get("chunks", [])]
            loaded_vecs = np.load(self._vectors_path)
            self._vectors = np.asarray(loaded_vecs, dtype=np.float32).reshape(
                len(self._chunks), self.dimension
            )
        else:
            self._save()

    def _save(self) -> None:
        tmp_vecs = self.data_dir / "vectors.tmp.npy"
        with tmp_vecs.open("wb") as fh:
            np.save(fh, self._vectors)
        tmp_vecs.replace(self._vectors_path)

        payload = {
            "dimension": self.dimension,
            "documents": {
                doc_id: doc.model_dump() for doc_id, doc in self._documents.items()
            },
            "chunks": [asdict(c) for c in self._chunks],
        }
        tmp_meta = self.data_dir / "metadata.tmp.json"
        tmp_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_meta.replace(self._meta_path)

    def add_document(
        self, doc: IngestedDocument, vectors: np.ndarray
    ) -> DocumentMetadata:
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape != (len(doc.chunks), self.dimension):
            raise ValueError(
                f"Expected vectors shape ({len(doc.chunks)}, {self.dimension}), got {vecs.shape}"
            )
        if doc.doc_id in self._documents:
            raise ValueError(f"Document '{doc.doc_id}' already exists in vector store")

        meta = DocumentMetadata(
            doc_id=doc.doc_id,
            filename=doc.filename,
            file_type=doc.file_type,
            size_bytes=doc.size_bytes,
            page_count=doc.page_count,
            chunk_count=len(doc.chunks),
            uploaded_at=doc.uploaded_at,
        )
        self._documents[doc.doc_id] = meta
        self._chunks.extend(doc.chunks)
        if self._vectors.shape[0] == 0:
            self._vectors = vecs.copy()
        else:
            self._vectors = np.vstack([self._vectors, vecs])
        self._save()
        return meta

    def search(
        self, query_vector: np.ndarray, top_k: int = 4
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if self._vectors.shape[0] == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dimension:
            raise ValueError(
                f"Query vector dimension {q.shape[0]} != store dimension {self.dimension}"
            )
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []

        doc_norms = np.linalg.norm(self._vectors, axis=1)
        denom = np.maximum(doc_norms * q_norm, 1e-12)
        scores = (self._vectors @ q) / denom
        # Zero out rows with zero vector norm
        scores = np.where(doc_norms > 0.0, scores, 0.0)

        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(-scores, kind="mergesort")[:k]
        return [
            SearchResult(chunk=self._chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]

    def delete_document(self, doc_id: str) -> int:
        if doc_id not in self._documents:
            raise KeyError(f"Unknown document id: {doc_id}")

        keep_mask = [c.doc_id != doc_id for c in self._chunks]
        removed = len(self._chunks) - sum(keep_mask)
        self._chunks = [c for c, keep in zip(self._chunks, keep_mask) if keep]
        if self._chunks:
            self._vectors = self._vectors[np.array(keep_mask, dtype=bool)]
        else:
            self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
        del self._documents[doc_id]
        self._save()
        return removed

    def list_documents(self) -> list[DocumentMetadata]:
        return list(self._documents.values())

    def count_chunks(self) -> int:
        return len(self._chunks)
