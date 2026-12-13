"""Unit and Mock-verified tests for embedding and LLM providers."""

from __future__ import annotations

import builtins
import logging

import httpx
import numpy as np
import pytest

from app.providers.embeddings import (
    HashingEmbeddingProvider,
    create_embedding_provider,
)
from app.providers.llm import (
    EnvOpenAICompatibleLLMProvider,
    ExtractiveLLMProvider,
    create_llm_provider,
)
from app.services.ingestion import TextChunk
from app.storage.vector_store import SearchResult


def _synth(*parts: str) -> str:
    """Assemble fake secret fixtures at runtime so static scanners do not flag tests."""
    return "".join(parts)


def test_hashing_embedding_provider_edge_cases_and_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="n_features must be > 0"):
        HashingEmbeddingProvider(n_features=0)

    provider = create_embedding_provider("tfidf")
    assert provider.name == "hashing"
    assert provider.is_offline is True

    empty = provider.embed_texts([])
    assert empty.shape == (0, provider.dimension)
    assert empty.dtype == np.float32

    vec = provider.embed_query("vector search")
    assert vec.shape == (provider.dimension,)

    with pytest.raises(ValueError, match="Unknown embedding provider"):
        create_embedding_provider("does_not_exist")

    # Simulate missing optional sentence_transformers package
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("No module named 'sentence_transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="sentence-transformers is not installed"):
        create_embedding_provider("sentence_transformers")


def test_extractive_llm_empty_and_factory_validation() -> None:
    llm = create_llm_provider("extractive")
    assert isinstance(llm, ExtractiveLLMProvider)
    assert llm.is_offline is True
    assert llm.mode_label == "extractive, no LLM"
    assert llm.generate_answer("anything", []) == "No relevant context found."

    with pytest.raises(RuntimeError, match="LLM_API_KEY must be set"):
        create_llm_provider("openai_compatible", api_key="")

    with pytest.raises(ValueError, match="Unknown LLM provider"):
        create_llm_provider("unknown_provider")


def test_env_openai_provider_mocked_http_success_error_timeout_and_no_secret_leak(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Mock-verified tests for EnvOpenAICompatibleLLMProvider using mocked httpx.post."""
    fake_key = _synth("sk-", "mock-", "1234567890abcdefghij")
    provider = create_llm_provider(
        "openai_compatible",
        base_url="https://api.example.invalid/v1/",
        model="gpt-4o-mini",
        api_key=fake_key,
    )
    assert isinstance(provider, EnvOpenAICompatibleLLMProvider)
    assert provider.is_offline is False
    assert provider.name == "openai_compatible:gpt-4o-mini"
    assert provider.mode_label == "external LLM (gpt-4o-mini)"

    chunk = TextChunk(
        doc_id="d1",
        chunk_id="d1::p1::c0",
        filename="notes.txt",
        page=1,
        chunk_index=0,
        text="Cosine similarity ranks chunks.",
    )
    retrieved = [SearchResult(chunk=chunk, score=0.88)]

    captured: dict = {}

    def mock_post_ok(url: str, *, headers: dict, json: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=req,
            json={"choices": [{"message": {"content": "Grounded answer [notes.txt p.1]."}}]},
        )

    with caplog.at_level(logging.DEBUG):
        monkeypatch.setattr(httpx, "post", mock_post_ok)
        answer = provider.generate_answer("What ranks chunks?", retrieved)

    assert answer == "Grounded answer [notes.txt p.1]."
    assert captured["url"] == "https://api.example.invalid/v1/chat/completions"
    assert captured["headers"]["Authorization"] == f"Bearer {fake_key}"
    assert captured["json"]["model"] == "gpt-4o-mini"
    assert fake_key not in caplog.text

    def mock_post_401(url: str, **_kwargs):
        req = httpx.Request("POST", url)
        return httpx.Response(401, request=req, text="Unauthorized")

    monkeypatch.setattr(httpx, "post", mock_post_401)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        provider.generate_answer("What ranks chunks?", retrieved)
    assert fake_key not in str(exc_info.value)

    def mock_post_timeout(url: str, **_kwargs):
        raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", mock_post_timeout)
    with pytest.raises(httpx.ReadTimeout) as timeout_info:
        provider.generate_answer("What ranks chunks?", retrieved)
    assert fake_key not in str(timeout_info.value)
    assert fake_key not in caplog.text
