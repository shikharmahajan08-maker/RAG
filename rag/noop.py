"""Default no-op retriever and factory for selecting the active RAG backend."""

from __future__ import annotations

import logging

from core.config import Settings
from rag.base import Document, IndexableRetriever, Retriever
from rag.embeddings import OpenAIEmbedder
from rag.local_retriever import (
    BM25Retriever,
    DEFAULT_BM25_MIN_SCORE,
    DEFAULT_VECTOR_MIN_SCORE,
    InMemoryVectorRetriever,
)

logger = logging.getLogger(__name__)


class NoOpRetriever(Retriever):
    """Stub retriever that always returns an empty document list."""

    async def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Return no documents regardless of query."""
        logger.debug("NoOpRetriever invoked (k=%d); returning empty list.", k)
        return []


def create_rag_retriever(settings: Settings) -> IndexableRetriever:
    """Create a fresh per-session indexable retriever according to `settings`.

    Backend selection:
      - `embeddings`: OpenAI-compatible embeddings + cosine similarity.
      - `bm25`: Pure-Python BM25 lexical matching (works with any provider).
      - `auto`: Uses `embeddings` when `EMBEDDING_MODEL` is set, else `bm25`.
    """
    backend = settings.rag_backend
    if backend == "auto":
        backend = "embeddings" if settings.embedding_model.strip() else "bm25"

    if backend == "embeddings":
        min_score = (
            settings.rag_min_score
            if settings.rag_min_score is not None
            else DEFAULT_VECTOR_MIN_SCORE
        )
        logger.info("Using InMemoryVectorRetriever (model=%s, min_score=%.2f).", settings.embedding_model, min_score)
        return InMemoryVectorRetriever(
            embedder=OpenAIEmbedder(settings),
            min_score=min_score,
        )

    min_score = (
        settings.rag_min_score
        if settings.rag_min_score is not None
        else DEFAULT_BM25_MIN_SCORE
    )
    logger.info("Using BM25Retriever (min_score=%.2f).", min_score)
    return BM25Retriever(min_score=min_score)


def get_retriever(settings: Settings) -> Retriever:
    """Return `NoOpRetriever` when RAG is disabled, else an active RAG retriever."""
    if not settings.rag_enabled:
        return NoOpRetriever()
    return create_rag_retriever(settings)
