"""Document parsing (PDF, TXT, MD), validation, text cleaning, and chunking."""

from __future__ import annotations

import io
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def validate_safe_filename(filename: str) -> str:
    """Reject path traversal, absolute/drive paths, and reserved Windows device names."""
    stripped = filename.strip()
    if not stripped:
        raise UnsupportedFileTypeError("Filename cannot be empty.")
    if "/" in stripped or "\\" in stripped or ".." in stripped or ":" in stripped:
        raise UnsupportedFileTypeError(
            f"Invalid filename '{stripped}': path traversal and directory paths are forbidden."
        )
    stem = Path(stripped).stem.upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise UnsupportedFileTypeError(
            f"Invalid filename '{stripped}': reserved Windows device name."
        )
    return stripped


class IngestionError(Exception):
    """Base error for document ingestion failures."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when uploaded file extension is not PDF, TXT, or MD."""


class PayloadTooLargeError(IngestionError):
    """Raised when uploaded file exceeds max_upload_bytes."""


class CorruptOrEmptyFileError(IngestionError):
    """Raised when file is empty, unreadable, or yields no extractable text."""


@dataclass(frozen=True)
class TextChunk:
    """Single cleaned text chunk with document/page provenance."""

    doc_id: str
    chunk_id: str
    filename: str
    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class IngestedDocument:
    """Parsed document metadata and resulting text chunks."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int
    uploaded_at: str
    chunks: list[TextChunk]


def clean_text(raw_text: str) -> str:
    """Normalize line endings and collapse redundant whitespace while preserving paragraph breaks."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split cleaned text into deterministic overlapping character windows."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, got {chunk_overlap} (chunk_size={chunk_size})"
        )

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_size)
        slice_text = cleaned[start:end].strip()
        if slice_text:
            chunks.append(slice_text)
        if end >= n:
            break
        start += step
    return chunks


def _extract_pages(filename: str, content: bytes) -> tuple[str, list[tuple[int, str]]]:
    """Extract (page_number, cleaned_text) pairs for PDF, TXT, or MD files."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'none'}'. Allowed: .pdf, .txt, .md"
        )

    if len(content) == 0:
        raise CorruptOrEmptyFileError(f"File '{filename}' is empty (0 bytes).")

    if ext in {".txt", ".md"}:
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CorruptOrEmptyFileError(
                f"File '{filename}' is not valid UTF-8 text."
            ) from exc
        cleaned = clean_text(decoded)
        if not cleaned:
            raise CorruptOrEmptyFileError(
                f"File '{filename}' contains no readable text."
            )
        return ext.lstrip("."), [(1, cleaned)]

    # PDF extraction
    try:
        reader = PdfReader(io.BytesIO(content))
        if len(reader.pages) == 0:
            raise CorruptOrEmptyFileError(f"PDF '{filename}' contains zero pages.")
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            if cleaned:
                pages.append((idx, cleaned))
        if not pages:
            raise CorruptOrEmptyFileError(
                f"PDF '{filename}' contains no extractable text."
            )
        return "pdf", pages
    except CorruptOrEmptyFileError:
        raise
    except Exception as exc:
        raise CorruptOrEmptyFileError(
            f"Failed to parse PDF '{filename}': {exc}"
        ) from exc


def ingest_bytes(
    filename: str,
    content: bytes,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    max_upload_bytes: int = 10 * 1024 * 1024,
    doc_id: str | None = None,
) -> IngestedDocument:
    """Validate, parse, clean, and chunk an uploaded document."""
    safe_name = validate_safe_filename(filename)

    if len(content) > max_upload_bytes:
        raise PayloadTooLargeError(
            f"File '{safe_name}' ({len(content)} bytes) exceeds max limit ({max_upload_bytes} bytes)."
        )

    file_type, pages = _extract_pages(safe_name, content)
    assigned_doc_id = doc_id or uuid.uuid4().hex[:12]

    all_chunks: list[TextChunk] = []
    global_idx = 0
    for page_num, page_text in pages:
        for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            all_chunks.append(
                TextChunk(
                    doc_id=assigned_doc_id,
                    chunk_id=f"{assigned_doc_id}::p{page_num}::c{global_idx}",
                    filename=safe_name,
                    page=page_num,
                    chunk_index=global_idx,
                    text=piece,
                )
            )
            global_idx += 1

    if not all_chunks:
        raise CorruptOrEmptyFileError(f"No text chunks extracted from '{safe_name}'.")

    return IngestedDocument(
        doc_id=assigned_doc_id,
        filename=safe_name,
        file_type=file_type,
        size_bytes=len(content),
        page_count=len(pages),
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        chunks=all_chunks,
    )
