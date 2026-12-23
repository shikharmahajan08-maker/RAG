"""Unit tests for RAG interfaces, ingestion, chunking, and local retrievers."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from core.config import Settings
from rag.base import Document, Retriever
from rag.chunking import chunk_documents, split_text
from rag.embeddings import Embedder
from rag.ingest import IngestionError, load_file
from rag.local_retriever import BM25Retriever, InMemoryVectorRetriever
from rag.noop import NoOpRetriever, get_retriever


class _FakeEmbedder(Embedder):
    """Deterministic keyword-axis embedder for testing vector similarity offline."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            vectors.append(
                [
                    1.0 if ("refund" in low or "return" in low) else 0.0,
                    1.0 if ("python" in low or "asyncio" in low) else 0.0,
                    1.0 if ("soccer" in low or "cup" in low) else 0.0,
                ]
            )
        return vectors


def test_document_defaults_empty_metadata() -> None:
    doc = Document(text="hello", source="notes.txt")
    assert doc.text == "hello"
    assert doc.source == "notes.txt"
    assert doc.metadata == {}
    assert doc.score is None


def test_noop_retriever_returns_empty_list() -> None:
    retriever: Retriever = NoOpRetriever()
    results = asyncio.run(retriever.retrieve("anything", k=3))
    assert results == []


def test_get_retriever_factory_selection() -> None:
    assert isinstance(get_retriever(Settings(rag_enabled=False)), NoOpRetriever)
    assert isinstance(
        get_retriever(Settings(rag_enabled=True, rag_backend="auto", embedding_model="")),
        BM25Retriever,
    )
    assert isinstance(
        get_retriever(
            Settings(
                rag_enabled=True,
                rag_backend="auto",
                embedding_model="text-embedding-3-small",
                llm_api_key="sk-test",
            )
        ),
        InMemoryVectorRetriever,
    )


def test_split_text_and_chunk_documents_preserve_metadata() -> None:
    paragraph = "Sentence one about RAG. " * 20
    full_text = f"{paragraph}\n\n{paragraph}"
    chunks = split_text(full_text, chunk_size=200, chunk_overlap=40)

    assert len(chunks) >= 3
    assert all(chunk.strip() for chunk in chunks)

    raw_docs = [Document(text=full_text, source="handbook.pdf", metadata={"page": 2})]
    chunked = chunk_documents(raw_docs, chunk_size=200, chunk_overlap=40)
    assert chunked[0].source == "handbook.pdf"
    assert chunked[0].metadata == {"page": 2, "chunk_index": 0}
    assert chunked[1].metadata == {"page": 2, "chunk_index": 1}


def test_load_file_txt_and_errors(tmp_path: Path) -> None:
    txt = tmp_path / "policy.txt"
    txt.write_text("Refund window is 30 days.", encoding="utf-8")
    docs = load_file(txt, original_name="policy.txt")
    assert len(docs) == 1
    assert docs[0].source == "policy.txt"
    assert "30 days" in docs[0].text

    empty = tmp_path / "empty.md"
    empty.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(IngestionError, match="empty"):
        load_file(empty)

    unsupported = tmp_path / "image.png"
    unsupported.write_bytes(b"fake")
    with pytest.raises(IngestionError, match="Unsupported file type"):
        load_file(unsupported)


def _minimal_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing `text`."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def test_load_file_pdf_extracts_page_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "syllabus.pdf"
    pdf_path.write_bytes(_minimal_pdf_bytes("Final exam date is December 28."))

    docs = load_file(pdf_path, original_name="syllabus.pdf")

    assert len(docs) == 1
    assert docs[0].source == "syllabus.pdf"
    assert docs[0].metadata == {"page": 1}
    assert "December 28" in docs[0].text


def test_bm25_retriever_grounds_relevant_and_rejects_unrelated() -> None:
    async def _run() -> None:
        retriever = BM25Retriever(min_score=0.20)
        await retriever.add_documents(
            [
                Document(text="Company refund policies allow returns within 30 days.", source="policy.md"),
                Document(text="Company working hours are 9 AM to 5 PM Monday to Friday.", source="hr.md"),
                Document(text="Company VPN setup requires two-factor authentication.", source="it.md"),
            ]
        )

        assert retriever.document_count == 3
        assert retriever.sources == ["hr.md", "it.md", "policy.md"]

        # Plural/singular normalization matches "refund policy" -> "refund policies"
        hits = await retriever.retrieve("What is the refund policy?", k=2)
        assert hits
        assert hits[0].source == "policy.md"
        assert hits[0].score is not None and hits[0].score >= 0.20

        # Completely unrelated question returns []
        assert await retriever.retrieve("Who won the 2022 World Cup?", k=2) == []

        # Generic word present in every chunk ("company") scores below min_score
        assert await retriever.retrieve("What is the company stock ticker?", k=2) == []

        # Overview query returns representative chunks even without keyword overlap
        overview = await retriever.retrieve("Summarize this document", k=2)
        assert len(overview) == 2

        retriever.clear()
        assert retriever.document_count == 0
        assert await retriever.retrieve("refund policy", k=2) == []

    asyncio.run(_run())


def test_vector_retriever_scores_and_filters_by_min_score() -> None:
    async def _run() -> None:
        retriever = InMemoryVectorRetriever(embedder=_FakeEmbedder(), min_score=0.25)
        await retriever.add_documents(
            [
                Document(text="Refunds take 5 business days.", source="billing.txt"),
                Document(text="Use asyncio.gather for concurrent tasks.", source="python.txt"),
            ]
        )

        hits = await retriever.retrieve("How do returns work?", k=2)
        assert len(hits) == 1
        assert hits[0].source == "billing.txt"
        assert hits[0].score == pytest.approx(1.0)

        # Orthogonal query vector scores 0.0 < min_score -> []
        assert await retriever.retrieve("Who won the World Cup soccer match?", k=2) == []

    asyncio.run(_run())
