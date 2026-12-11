"""Unit tests for document ingestion, validation, PDF/TXT/MD parsing, and chunking."""

import zlib
import pytest

from app.services.ingestion import (
    CorruptOrEmptyFileError,
    PayloadTooLargeError,
    UnsupportedFileTypeError,
    chunk_text,
    clean_text,
    ingest_bytes,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Construct a valid minimal single-page PDF in memory for testing without fixtures."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream)

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        (
            f"4 0 obj << /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("latin-1")
            + compressed
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)


def test_clean_text_and_chunk_boundaries_and_overlap() -> None:
    raw = "  Line one.\r\n\r\n\r\n   Line   two.  "
    assert clean_text(raw) == "Line one.\n\nLine two."

    # 100-char text with chunk_size=40 and overlap=10 -> step=30
    sample = "".join(chr(65 + (i % 26)) for i in range(100))
    chunks = chunk_text(sample, chunk_size=40, chunk_overlap=10)
    assert len(chunks) == 3
    assert len(chunks[0]) == 40
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[1][-10:] == chunks[2][:10]
    assert chunks[2] == sample[60:100]

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=20, chunk_overlap=20)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=20, chunk_overlap=-1)


def test_ingest_txt_md_and_pdf() -> None:
    md_doc = ingest_bytes(
        "guide.md",
        b"# Title\n\nCosine similarity measures the angle between two vectors.",
        chunk_size=50,
        chunk_overlap=10,
    )
    assert md_doc.file_type == "md"
    assert md_doc.page_count == 1
    assert len(md_doc.chunks) >= 2
    assert md_doc.chunks[0].filename == "guide.md"
    assert md_doc.chunks[0].page == 1

    pdf_bytes = _build_minimal_pdf("Induction motors convert electrical power into torque.")
    pdf_doc = ingest_bytes("motor.pdf", pdf_bytes, chunk_size=200, chunk_overlap=20)
    assert pdf_doc.file_type == "pdf"
    assert pdf_doc.page_count == 1
    assert "Induction motors convert electrical power into torque." in pdf_doc.chunks[0].text


def test_ingest_rejects_empty_corrupt_unsupported_and_oversized() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        ingest_bytes("malware.exe", b"MZ")

    with pytest.raises(PayloadTooLargeError):
        ingest_bytes("big.txt", b"a" * 200, max_upload_bytes=100)

    with pytest.raises(CorruptOrEmptyFileError):
        ingest_bytes("empty.txt", b"")

    with pytest.raises(CorruptOrEmptyFileError):
        ingest_bytes("whitespace.md", b"   \n\t  ")

    with pytest.raises(CorruptOrEmptyFileError):
        ingest_bytes("bad_utf8.txt", b"\xff\xfe\xfd")

    with pytest.raises(CorruptOrEmptyFileError):
        ingest_bytes("corrupt.pdf", b"%PDF-1.4\nnot-a-valid-pdf")


@pytest.mark.parametrize(
    "bad_filename",
    [
        pytest.param("../x.pdf", id="unix_parent_traversal"),
        pytest.param("..\\x.pdf", id="windows_parent_traversal"),
        pytest.param("/etc/passwd.txt", id="unix_absolute_path"),
        pytest.param("C:\\temp\\doc.md", id="windows_drive_path"),
        pytest.param("CON.pdf", id="reserved_con"),
        pytest.param("nul.txt", id="reserved_nul_lowercase"),
        pytest.param("COM1.md", id="reserved_com1"),
        pytest.param("LPT9.txt", id="reserved_lpt9"),
        pytest.param("   ", id="blank_filename"),
    ],
)
def test_ingest_rejects_traversal_and_reserved_filenames(bad_filename: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        ingest_bytes(bad_filename, b"Valid document content.")
