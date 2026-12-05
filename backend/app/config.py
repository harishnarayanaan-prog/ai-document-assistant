"""Application configuration loaded from environment variables with offline defaults."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


class AppSettings(BaseModel):
    """Runtime settings for ingestion, embeddings, vector storage, and answer generation."""

    embedding_provider: str = Field(default="hashing")
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    llm_provider: str = Field(default="extractive")
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_api_key: str = Field(default="")

    data_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "data"
    )
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    similarity_threshold: float = Field(default=0.08, ge=0.0, le=1.0)


def load_settings() -> AppSettings:
    """Load settings from environment variables with safe offline defaults."""
    default_data_dir = Path(__file__).resolve().parents[1] / "data"
    env_data_dir = os.getenv("DATA_DIR")
    return AppSettings(
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "hashing").strip().lower(),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "extractive").strip().lower(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip(),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        data_dir=Path(env_data_dir) if env_data_dir else default_data_dir,
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.08")),
    )
