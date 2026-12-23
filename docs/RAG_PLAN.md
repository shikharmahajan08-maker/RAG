# RAG Architecture & Future Persistence Plan

## Implemented in v2 (Strict Grounded RAG)

The app now includes a complete, strictly grounded RAG pipeline behind the `Retriever` / `IndexableRetriever` interfaces:

- `rag/ingest.py` — Loads `.pdf` (`pypdf`, page-by-page metadata), `.txt`, and `.md`/`.markdown`.
- `rag/chunking.py` — Splits documents on paragraph/sentence boundaries with configurable `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP`.
- `rag/embeddings.py` — `OpenAIEmbedder` for any OpenAI-compatible `/embeddings` endpoint + pure-Python `cosine_similarity`.
- `rag/local_retriever.py` — Two per-session `IndexableRetriever` backends with minimum-score gating (`RAG_MIN_SCORE`):
  - `BM25Retriever` (zero external dependencies; works with any LLM provider).
  - `InMemoryVectorRetriever` (dense cosine similarity when `EMBEDDING_MODEL` is configured).
- `rag/noop.py` — `create_rag_retriever(settings)` factory selecting `embeddings`, `bm25`, or `auto` (and `get_retriever()` returning `NoOpRetriever` when `RAG_ENABLED=false`).
- `core/prompts.py` — `STRICT_RAG_RULES`, `NO_INFO_RESPONSE`, and `is_no_info_response()` enforcing document-only answers.
- `app.py` — Supports `cl.AskFileMessage` (via **Upload documents** button or `/upload`), paperclip attachments (`message.elements`), `/clear`, short-circuiting with `No info found in the uploaded documents.` when nothing matches above threshold, and hiding source pills on refusals.

## Optional Next Step: Persistent Vector Database (Chroma or Qdrant)

Because `app.py` depends only on `Retriever` / `IndexableRetriever`, you can swap in persistent disk storage without changing the chat UI:

1. **Add** `rag/chroma_retriever.py` or `rag/qdrant_retriever.py` implementing `IndexableRetriever` (`add_documents`, `retrieve`, `clear`, `get_overview_chunks`, `document_count`, `sources`).
2. **Update** `core/config.py` and `.env.example` with `VECTOR_DB_PATH` (or `QDRANT_URL`) and `VECTOR_COLLECTION_NAME`.
3. **Update** `create_rag_retriever(settings)` in `rag/noop.py` to return the new persistent retriever.
4. **Add** `chromadb` or `qdrant-client` to `requirements.txt`.
