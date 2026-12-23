"""Lightweight local retrievers implementing `IndexableRetriever` without heavy DB deps."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence

from rag.base import Document, IndexableRetriever
from rag.embeddings import Embedder, cosine_similarity

logger = logging.getLogger(__name__)

DEFAULT_BM25_MIN_SCORE = 0.20
DEFAULT_VECTOR_MIN_SCORE = 0.25

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "him", "his", "how", "i", "in", "into", "is", "it", "its",
        "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should",
        "so", "some", "such", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "to", "too", "up", "us",
        "very", "was", "we", "were", "what", "when", "where", "which", "who",
        "whom", "why", "will", "with", "would", "you", "your",
    }
)

_OVERVIEW_PATTERNS = (
    "summarize",
    "summarise",
    "summary",
    "overview",
    "tl;dr",
    "tldr",
    "key points",
    "main points",
    "main topics",
    "what is this document",
    "what is this file",
    "what is this pdf",
    "what is in this",
    "what does this document",
    "about this document",
    "about this file",
    "about this pdf",
    "explain this document",
)


def _normalize_token(token: str) -> str:
    """Apply lightweight plural normalization while leaving acronyms/codes intact."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Extract normalized lowercase alphanumeric content tokens, skipping stopwords."""
    raw = re.findall(r"[a-z0-9]+", text.lower())
    return [_normalize_token(tok) for tok in raw if tok not in _STOPWORDS]


def is_overview_query(query: str) -> bool:
    """Return True when the user asks for a general summary/overview of uploaded docs."""
    lowered = query.strip().lower()
    return any(phrase in lowered for phrase in _OVERVIEW_PATTERNS)


def _copy_doc(doc: Document, score: float | None = None) -> Document:
    """Return a shallow copy of `doc` with fresh metadata and optional relevance score."""
    return Document(
        text=doc.text,
        source=doc.source,
        metadata=dict(doc.metadata),
        score=score,
    )


def _sample_evenly(docs: Sequence[Document], k: int) -> list[Document]:
    """Select up to `k` chunks spread evenly across the indexed corpus."""
    if k <= 0 or not docs:
        return []
    if len(docs) <= k:
        return [_copy_doc(d) for d in docs]
    if k == 1:
        return [_copy_doc(docs[0])]
    step = (len(docs) - 1) / (k - 1)
    indices = [round(i * step) for i in range(k)]
    return [_copy_doc(docs[idx]) for idx in indices]


class BM25Retriever(IndexableRetriever):
    """Pure-Python BM25 lexical retriever requiring no external DB or embedding API."""

    def __init__(
        self,
        min_score: float = DEFAULT_BM25_MIN_SCORE,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._min_score = min_score
        self._k1 = k1
        self._b = b
        self._docs: list[Document] = []
        self._doc_lengths: list[int] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def document_count(self) -> int:
        return len(self._docs)

    @property
    def sources(self) -> list[str]:
        return sorted({doc.source for doc in self._docs})

    def clear(self) -> None:
        """Remove all indexed chunks and reset BM25 statistics."""
        self._docs.clear()
        self._doc_lengths.clear()
        self._term_freqs.clear()
        self._doc_freqs.clear()
        self._avgdl = 0.0

    def _rebuild_stats(self) -> None:
        total = len(self._docs)
        self._avgdl = (sum(self._doc_lengths) / total) if total else 0.0

    async def add_documents(self, docs: list[Document]) -> int:
        """Tokenize and index `docs` in memory, returning the number of chunks added."""
        added = 0
        for doc in docs:
            if not doc.text.strip():
                continue
            tokens = tokenize(doc.text)
            tf = Counter(tokens)
            self._docs.append(_copy_doc(doc))
            self._doc_lengths.append(len(tokens))
            self._term_freqs.append(tf)
            for term in tf:
                self._doc_freqs[term] += 1
            added += 1
        self._rebuild_stats()
        logger.info("BM25Retriever indexed %d chunks (total=%d).", added, len(self._docs))
        return added

    def get_overview_chunks(self, k: int = 4) -> list[Document]:
        """Return up to `k` representative chunks spread across uploaded docs."""
        return _sample_evenly(self._docs, k=k)

    def _score_doc(self, query_terms: list[str], idx: int) -> float:
        total_docs = len(self._docs)
        doc_len = self._doc_lengths[idx]
        if doc_len == 0 or self._avgdl == 0.0:
            return 0.0
        tf_map = self._term_freqs[idx]
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = self._doc_freqs.get(term, 0)
            idf = math.log(((total_docs - df + 0.5) / (df + 0.5)) + 1.0)
            denom = tf + self._k1 * (1.0 - self._b + self._b * (doc_len / self._avgdl))
            score += idf * ((tf * (self._k1 + 1.0)) / denom)
        return score

    async def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Return up to `k` chunks meeting `min_score` for `query`, or `[]` if none."""
        if not self._docs or k <= 0:
            return []
        if is_overview_query(query):
            return self.get_overview_chunks(k=k)

        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []

        scored: list[tuple[float, int]] = []
        for idx in range(len(self._docs)):
            score = self._score_doc(query_terms, idx)
            if score > 0.0 and score >= self._min_score:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [_copy_doc(self._docs[idx], score=round(score, 4)) for score, idx in scored[:k]]


class InMemoryVectorRetriever(IndexableRetriever):
    """Pure-Python dense-vector retriever using cosine similarity over embeddings."""

    def __init__(
        self,
        embedder: Embedder,
        min_score: float = DEFAULT_VECTOR_MIN_SCORE,
    ) -> None:
        self._embedder = embedder
        self._min_score = min_score
        self._docs: list[Document] = []
        self._vectors: list[list[float]] = []

    @property
    def document_count(self) -> int:
        return len(self._docs)

    @property
    def sources(self) -> list[str]:
        return sorted({doc.source for doc in self._docs})

    def clear(self) -> None:
        """Remove all indexed chunks and stored embedding vectors."""
        self._docs.clear()
        self._vectors.clear()

    async def add_documents(self, docs: list[Document]) -> int:
        """Embed and store `docs` in memory, returning the number of chunks added."""
        non_empty = [_copy_doc(d) for d in docs if d.text.strip()]
        if not non_empty:
            return 0
        vectors = await self._embedder.embed([d.text for d in non_empty])
        if len(vectors) != len(non_empty):
            raise ValueError(
                f"Expected {len(non_empty)} embeddings, received {len(vectors)}."
            )
        self._docs.extend(non_empty)
        self._vectors.extend(vectors)
        logger.info(
            "InMemoryVectorRetriever indexed %d chunks (total=%d).",
            len(non_empty),
            len(self._docs),
        )
        return len(non_empty)

    def get_overview_chunks(self, k: int = 4) -> list[Document]:
        """Return up to `k` representative chunks spread across uploaded docs."""
        return _sample_evenly(self._docs, k=k)

    async def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Embed `query` and return up to `k` chunks scoring at least `min_score`."""
        if not self._docs or k <= 0 or not query.strip():
            return []
        if is_overview_query(query):
            return self.get_overview_chunks(k=k)

        query_vec = (await self._embedder.embed([query]))[0]
        scored: list[tuple[float, int]] = []
        for idx, doc_vec in enumerate(self._vectors):
            score = cosine_similarity(query_vec, doc_vec)
            if score >= self._min_score:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [_copy_doc(self._docs[idx], score=round(score, 4)) for score, idx in scored[:k]]
