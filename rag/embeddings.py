"""OpenAI-compatible async embedding client and pure-Python vector math."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import openai
from openai import AsyncOpenAI

from core.config import Settings
from core.config import Settings, is_local_base_url

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """User-safe error raised when computing document or query embeddings fails."""


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Return cosine similarity in [-1, 1] between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class Embedder(ABC):
    """Abstract interface for text embedding providers."""

    @abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one dense embedding vector per input string."""


class OpenAIEmbedder(Embedder):
    """Async embedding client supporting any OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, settings: Settings, batch_size: int = 64) -> None:
        base_url = (settings.embedding_base_url or settings.llm_base_url).strip()
        raw_key = (settings.embedding_api_key or settings.llm_api_key).strip()
        model = settings.embedding_model.strip()
        if not model:
            raise EmbeddingError(
                "EMBEDDING_MODEL is not set. Set `EMBEDDING_MODEL` in `.env` or "
                "use `RAG_BACKEND=bm25`."
            )

        is_local = is_local_base_url(base_url)
        effective_key = raw_key or ("ollama" if is_local else "missing-key")
        self._client = AsyncOpenAI(
            api_key=effective_key,
            base_url=base_url,
            timeout=settings.request_timeout_seconds,
            max_retries=1,
        )
        self._model = model
        self._batch_size = max(1, batch_size)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed `texts` in batches using the configured OpenAI-compatible endpoint."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                resp = await self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                )
                ordered = sorted(resp.data, key=lambda item: item.index)
                vectors.extend(list(item.embedding) for item in ordered)
        except openai.OpenAIError as exc:
            logger.warning("Embedding API error (%s): %s", type(exc).__name__, exc)
            raise EmbeddingError(
                f"Failed to generate embeddings with model `{self._model}`. "
                "Check `EMBEDDING_MODEL`, `EMBEDDING_BASE_URL`, and API key, "
                "or switch to `RAG_BACKEND=bm25`."
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error generating embeddings")
            raise EmbeddingError(
                "An unexpected error occurred while generating embeddings."
            ) from exc
        return vectors
