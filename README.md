# Grounded RAG Streaming Chatbot (Chainlit)

A lightweight, streaming AI chatbot built with **Chainlit** and the **OpenAI Python SDK** that answers strictly from your uploaded **PDF / TXT / Markdown** documents and replies **`No info found in the uploaded documents.`** whenever the requested information is not present.

## Features

- **Strict document-only RAG** with two anti-hallucination guardrails:
  1. **Relevance threshold gate**: If no documents are uploaded (when `RAG_ENABLED=true`) or no chunk meets `RAG_MIN_SCORE`, the app immediately replies `No info found in the uploaded documents.` without calling the LLM.
  2. **Strict grounding prompt**: Retrieved chunks are injected into `<context>...</context>` with explicit instructions to answer *only* from `<context>`, cite `[1]`, `[2]`, or reply exactly `No info found in the uploaded documents.`.
- **Flexible upload flows**: Click **Upload documents**, attach files with the paperclip icon (even alongside a question), or type `/upload` (`/clear` resets uploaded docs and history).
- **Zero heavy vector-DB bloat**:
  - `RAG_BACKEND=bm25` (default when `EMBEDDING_MODEL` is blank): pure-Python BM25 lexical retrieval — works with OpenAI, Gemini, OpenRouter, or Ollama immediately.
  - `RAG_BACKEND=embeddings` (or `auto` with `EMBEDDING_MODEL` set): OpenAI-compatible dense embeddings + cosine similarity.
- **Per-session isolation**: Both conversation memory and uploaded documents live inside `cl.user_session` so users never see each other's files.
- **Token-by-token streaming**, **ChatSettings** (`model`, `temperature`, `max_tokens`, `Strict Document-Only RAG`), **starter prompts**, and **graceful error handling**.

---

## Project Structure

```text
app.py                  Thin Chainlit entrypoint (upload actions, strict RAG flow, streaming)
core/
  config.py             Typed settings from .env + logging setup
  llm.py                AsyncOpenAI streaming wrapper + error mapping
  prompts.py            Strict RAG grounding rules, history trimming, build_messages()
rag/
  base.py               Document model, Retriever & IndexableRetriever interfaces
  ingest.py             PDF (pypdf), TXT, and Markdown loaders
  chunking.py           Paragraph/sentence-aware overlapping text splitter
  embeddings.py         OpenAI-compatible async Embedder + cosine similarity
  local_retriever.py    BM25Retriever and InMemoryVectorRetriever with min-score gating
  noop.py               NoOpRetriever + create_rag_retriever() / get_retriever() factory
docs/
  RAG_PLAN.md           Architecture overview + how to swap in persistent Chroma/Qdrant later
tests/
  test_prompts.py       Tests for build_messages(), strict RAG rules, and history trimming
  test_rag.py           Tests for chunking, ingestion, BM25/vector retrievers, and thresholds
  test_llm.py           Tests for LLMClient error mapping
```

---

## Quick Start

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`:

| Provider | `LLM_BASE_URL` | `LLM_MODEL` example | Optional `EMBEDDING_MODEL` |
| --- | --- | --- | --- |
| **OpenAI** | `https://api.openai.com/v1` | `gpt-4o-mini` | `text-embedding-3-small` |
| **Google Gemini** | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` | `text-embedding-004` |
| **OpenRouter** | `https://openrouter.ai/api/v1` | `openai/gpt-4o-mini` | *(leave blank for BM25)* |
| **Ollama (local)** | `http://localhost:11434/v1` | `llama3.2` | `nomic-embed-text` |

> Tip: Leave `EMBEDDING_MODEL` blank to use local BM25 immediately with zero extra embedding API calls, and keep `DEFAULT_TEMPERATURE=0.0`–`0.2` for the strictest factual grounding.

### 3. Run the app

```powershell
chainlit run app.py -w
```

Open `http://localhost:8000`, upload one or more PDF/TXT/MD files, and test both:
- A question **present** in your document → grounded answer with `[1]` citations and side-panel source previews.
- A question **absent** from your document → `No info found in the uploaded documents.`

### 4. Run tests

```powershell
pytest -v
```
