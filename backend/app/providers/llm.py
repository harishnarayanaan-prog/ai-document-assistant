"""Pluggable LLM / answerer provider interface with offline extractive default."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Sequence

import httpx

from app.storage.vector_store import SearchResult

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and",
    "in", "that", "it", "for", "on", "with", "as", "by", "at", "from", "or",
    "this", "which", "what", "when", "where", "who", "how", "why", "do", "does",
    "did", "can", "could", "would", "should", "has", "have", "had",
}


class LLMProvider(ABC):
    """Abstract answer generation interface given a question and retrieved context chunks."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier of the active answer provider."""

    @property
    @abstractmethod
    def mode_label(self) -> str:
        """Explicit honesty label (e.g., 'extractive, no LLM')."""

    @property
    @abstractmethod
    def is_offline(self) -> bool:
        """Whether this answerer operates completely offline."""

    @abstractmethod
    def generate_answer(
        self, question: str, retrieved: Sequence[SearchResult]
    ) -> str:
        """Produce a grounded answer strictly from the retrieved chunks."""


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9_]{2,}", text.lower()))
    filtered = tokens - _STOPWORDS
    return filtered if filtered else tokens


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class ExtractiveLLMProvider(LLMProvider):
    """Offline extractive answerer returning top-ranked sentences from retrieved chunks."""

    def __init__(self, max_sentences: int = 3) -> None:
        self._max_sentences = max_sentences

    @property
    def name(self) -> str:
        return "extractive"

    @property
    def mode_label(self) -> str:
        return "extractive, no LLM"

    @property
    def is_offline(self) -> bool:
        return True

    def generate_answer(
        self, question: str, retrieved: Sequence[SearchResult]
    ) -> str:
        if not retrieved:
            return "No relevant context found."

        q_tokens = _tokenize(question)
        scored_sentences: list[tuple[float, int, str]] = []
        seen: set[str] = set()
        order = 0

        for result in retrieved:
            for sent in _split_sentences(result.chunk.text):
                norm_key = sent.lower()
                if norm_key in seen:
                    continue
                seen.add(norm_key)
                s_tokens = _tokenize(sent)
                overlap = (
                    len(q_tokens & s_tokens) / max(1, len(q_tokens))
                    if q_tokens
                    else 0.0
                )
                combined_score = 0.65 * overlap + 0.35 * max(0.0, result.score)
                scored_sentences.append((combined_score, order, sent))
                order += 1

        if not scored_sentences:
            return retrieved[0].chunk.text

        scored_sentences.sort(key=lambda item: (-item[0], item[1]))
        selected = sorted(
            scored_sentences[: self._max_sentences], key=lambda item: item[1]
        )
        return " ".join(sent for _, _, sent in selected)


class EnvOpenAICompatibleLLMProvider(LLMProvider):
    """Optional external LLM provider activated only via LLM_PROVIDER=openai_compatible and .env key."""

    def __init__(self, base_url: str, model: str, api_key: str) -> None:
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY must be set in .env when LLM_PROVIDER=openai_compatible."
            )
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key

    @property
    def name(self) -> str:
        return f"openai_compatible:{self._model}"

    @property
    def mode_label(self) -> str:
        return f"external LLM ({self._model})"

    @property
    def is_offline(self) -> bool:
        return False

    def generate_answer(
        self, question: str, retrieved: Sequence[SearchResult]
    ) -> str:
        context_block = "\n\n".join(
            f"[{r.chunk.filename} p.{r.chunk.page} #{r.chunk.chunk_index}] {r.chunk.text}"
            for r in retrieved
        )
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer strictly using the provided context. Cite filenames and pages.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                },
            ],
        }
        resp = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


def create_llm_provider(
    provider_name: str = "extractive",
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
    api_key: str = "",
) -> LLMProvider:
    """Factory returning the configured LLMProvider."""
    key = provider_name.strip().lower()
    if key in ("", "extractive", "mock"):
        return ExtractiveLLMProvider()
    if key == "openai_compatible":
        return EnvOpenAICompatibleLLMProvider(
            base_url=base_url, model=model, api_key=api_key
        )
    raise ValueError(f"Unknown LLM provider: {provider_name}")
