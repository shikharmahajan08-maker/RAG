"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise, and accurate AI assistant."
)


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="gpt-4o-mini")

    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    max_history_turns: int = Field(default=10, ge=0)
    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    default_max_tokens: int = Field(default=1024, ge=1)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)

    rag_enabled: bool = Field(default=False)
    rag_backend: Literal["auto", "embeddings", "bm25"] = Field(default="auto")
    rag_top_k: int = Field(default=4, ge=1)
    rag_chunk_size: int = Field(default=800, ge=100)
    rag_chunk_overlap: int = Field(default=150, ge=0)
    rag_min_score: float | None = Field(default=None, ge=0.0)

    # Optional dedicated embedding settings; default to LLM endpoint/key when blank.
    embedding_base_url: str = Field(default="")
    embedding_api_key: str = Field(default="")
    embedding_model: str = Field(default="")

    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from `.env` and environment."""
    return Settings()


def is_local_base_url(base_url: str) -> bool:
    """Return True when `base_url` points to a local host such as Ollama."""
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging formatting and level once for the application."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    # Prevent verbose third-party HTTP debug logs from cluttering console output.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
