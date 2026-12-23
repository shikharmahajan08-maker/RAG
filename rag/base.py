"""Abstract retrieval interfaces and shared document models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """A retrieved text chunk with source attribution, metadata, and optional score."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None


class Retriever(ABC):
    """Abstract interface for document retrieval backends."""

    @abstractmethod
    async def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Return up to `k` relevant documents for `query`."""


class IndexableRetriever(Retriever):
    """Retriever extension supporting runtime document ingestion and inspection."""

    @abstractmethod
    async def add_documents(self, docs: list[Document]) -> int:
        """Index `docs` into this retriever and return the number of chunks added."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all indexed documents from this retriever."""

    @abstractmethod
    def get_overview_chunks(self, k: int = 4) -> list[Document]:
        """Return up to `k` representative chunks for summary/overview questions."""

    @property
    @abstractmethod
    def document_count(self) -> int:
        """Return the total number of indexed chunks."""

    @property
    @abstractmethod
    def sources(self) -> list[str]:
        """Return sorted unique source filenames currently indexed."""
