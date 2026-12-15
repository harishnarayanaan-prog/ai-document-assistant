"""API endpoint, status code, upload limit, CORS, and persistence tests."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.config import AppSettings
from app.main import create_app


def test_api_upload_list_query_delete_and_error_codes(tmp_path: Path) -> None:
    cfg = AppSettings(
        data_dir=tmp_path,
        max_upload_bytes=1024,
        chunk_size=250,
        chunk_overlap=40,
        similarity_threshold=0.12,
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Health + CORS check
        r_health = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert r_health.status_code == 200
        assert r_health.json()["offline"] is True
        assert r_health.headers.get("access-control-allow-origin") == "http://localhost:5173"

        r_bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in r_bad_cors.headers

        # Providers endpoint
        r_prov = client.get("/api/providers")
        assert r_prov.status_code == 200
        assert r_prov.json()["embedding_provider"] == "hashing"
        assert r_prov.json()["llm_mode_label"] == "extractive, no LLM"

        # Upload unsupported -> 400
        r_bad_type = client.post(
            "/api/documents",
            files={"file": ("script.py", b"print(1)", "text/plain")},
        )
        assert r_bad_type.status_code == 400

        # Upload empty -> 400
        r_empty = client.post(
            "/api/documents",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert r_empty.status_code == 400

        # Upload oversized -> 413
        r_big = client.post(
            "/api/documents",
            files={"file": ("huge.txt", b"x" * 1500, "text/plain")},
        )
        assert r_big.status_code == 413

        # Valid upload -> 201
        r_up = client.post(
            "/api/documents",
            files={
                "file": (
                    "notes.md",
                    b"# Vector Retrieval\n\nCosine similarity ranks chunks by normalized dot product.",
                    "text/markdown",
                )
            },
        )
        assert r_up.status_code == 201
        doc_id = r_up.json()["doc_id"]

        # List documents
        r_list = client.get("/api/documents")
        assert r_list.status_code == 200
        assert r_list.json()["total_documents"] == 1

        # Blank query / out-of-range top_k -> 422
        assert client.post("/api/query", json={"question": "   ", "top_k": 3}).status_code == 422
        assert client.post("/api/query", json={"question": "cosine", "top_k": 50}).status_code == 422

        # Valid query -> cited answer
        r_q = client.post(
            "/api/query",
            json={"question": "How does cosine similarity rank chunks?", "top_k": 3},
        )
        assert r_q.status_code == 200
        q_body = r_q.json()
        assert q_body["has_relevant_context"] is True
        assert q_body["llm_mode_label"] == "extractive, no LLM"
        assert len(q_body["citations"]) >= 1
        assert q_body["citations"][0]["filename"] == "notes.md"

        # Unrelated query -> below threshold -> low confidence + sources still shown
        r_unrel = client.post(
            "/api/query",
            json={"question": "quantum entanglement superconductors", "top_k": 3},
        )
        assert r_unrel.status_code == 200
        assert r_unrel.json()["has_relevant_context"] is False
        assert len(r_unrel.json()["citations"]) >= 1
        assert "[Low confidence]" in r_unrel.json()["answer"]

        # Delete unknown doc -> 404
        assert client.delete("/api/documents/doesnotexist").status_code == 404

        # Delete uploaded doc -> 200
        r_del = client.delete(f"/api/documents/{doc_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert client.get("/api/documents").json()["total_documents"] == 0
