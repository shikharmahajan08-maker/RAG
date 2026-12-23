"""Chainlit entrypoint for the strictly grounded RAG streaming chatbot."""

from __future__ import annotations

import logging
from typing import Any

import chainlit as cl
from chainlit.input_widget import NumberInput, Slider, Switch, TextInput

from core.config import configure_logging, get_settings
from core.llm import LLMClient, LLMError
from core.prompts import (
    ChatMessage,
    NO_INFO_RESPONSE,
    build_messages,
    is_no_info_response,
)
from rag import (
    Document,
    EmbeddingError,
    IndexableRetriever,
    IngestionError,
    NoOpRetriever,
    Retriever,
    SUPPORTED_MIME_TYPES,
    chunk_documents,
    create_rag_retriever,
    load_file,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)

llm_client = LLMClient(settings)


def _upload_actions() -> list[cl.Action]:
    """Build clickable upload and clear buttons shown in the chat UI."""
    return [
        cl.Action(
            name="upload_docs",
            payload={},
            label="Upload documents (PDF / TXT / MD)",
            tooltip="Upload one or more files to index for grounded Q&A",
        ),
        cl.Action(
            name="clear_docs",
            payload={},
            label="Clear uploaded documents",
            tooltip="Remove all uploaded documents from this session",
        ),
    ]


def _get_or_create_retriever() -> Retriever:
    """Return this session's isolated retriever, creating one if not yet initialized."""
    existing: Retriever | None = cl.user_session.get("retriever")
    if isinstance(existing, IndexableRetriever):
        return existing
    try:
        retriever = create_rag_retriever(settings)
    except EmbeddingError as exc:
        logger.warning("Failed to initialize embedding retriever: %s", exc)
        return NoOpRetriever()
    cl.user_session.set("retriever", retriever)
    return retriever


def _format_source_label(idx: int, doc: Document) -> str:
    """Format a concise source pill label with optional PDF page and score."""
    page = doc.metadata.get("page")
    parts = [f"[{idx}] {doc.source}"]
    if page is not None:
        parts.append(f"p.{page}")
    if doc.score is not None:
        parts.append(f"score={doc.score:.2f}")
    return " · ".join(parts)


def _source_elements(docs: list[Document]) -> list[cl.Text]:
    """Build Chainlit side-panel text elements for retrieved RAG documents."""
    return [
        cl.Text(
            name=_format_source_label(idx, doc),
            content=doc.text,
            display="side",
        )
        for idx, doc in enumerate(docs, start=1)
    ]


async def _ingest_uploaded_files(files: list[Any]) -> None:
    """Load, chunk, and index uploaded PDF/TXT/MD files into the session retriever."""
    retriever = _get_or_create_retriever()
    if not isinstance(retriever, IndexableRetriever):
        await cl.Message(
            content=(
                "⚠️ Could not initialize the retrieval backend. Check your "
                "`EMBEDDING_MODEL` / `RAG_BACKEND` settings in `.env`."
            )
        ).send()
        return

    indexed_summary: list[str] = []
    errors: list[str] = []

    status_msg = cl.Message(content=f"Indexing {len(files)} file(s)...")
    await status_msg.send()

    for uploaded in files:
        file_path = getattr(uploaded, "path", None)
        file_name = getattr(uploaded, "name", None) or "uploaded_file"
        if not file_path:
            errors.append(f"`{file_name}`: missing temporary file path.")
            continue
        try:
            raw_docs = load_file(file_path, original_name=file_name)
            chunks = chunk_documents(
                raw_docs,
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
            )
            added = await retriever.add_documents(chunks)
            indexed_summary.append(f"- `{file_name}` ({added} chunks)")
        except (IngestionError, EmbeddingError) as exc:
            errors.append(f"- `{file_name}`: {exc}")
        except Exception:
            logger.exception("Unexpected error ingesting file %s", file_name)
            errors.append(f"- `{file_name}`: unexpected error while processing file.")

    lines: list[str] = []
    if indexed_summary:
        # Uploading a document automatically enables strict document-only grounding.
        cl.user_session.set("rag_active", True)
        chat_settings = dict(cl.user_session.get("chat_settings") or {})
        chat_settings["strict_rag"] = True
        cl.user_session.set("chat_settings", chat_settings)

        lines.append(
            "Indexed documents (strict document-only RAG is **ON** — I will answer "
            f"only from your uploaded files, or reply `{NO_INFO_RESPONSE}`):"
        )
        lines.extend(indexed_summary)
        lines.append(f"\nTotal chunks in session: **{retriever.document_count}**.")

    if errors:
        lines.append("\nSkipped files:")
        lines.extend(errors)

    status_msg.content = "\n".join(lines) if lines else "No files were indexed."
    status_msg.actions = _upload_actions()
    await status_msg.update()


async def _prompt_for_files() -> None:
    """Open Chainlit's file-upload dialog and index selected documents."""
    files = await cl.AskFileMessage(
        content="Upload PDF, TXT, or Markdown files to ground answers in this session.",
        accept=SUPPORTED_MIME_TYPES,
        max_files=5,
        max_size_mb=20,
        timeout=180,
    ).send()
    if files:
        await _ingest_uploaded_files(files)


async def _clear_session_docs() -> None:
    """Clear all indexed documents and chat history for the current session."""
    retriever: Retriever | None = cl.user_session.get("retriever")
    if isinstance(retriever, IndexableRetriever):
        retriever.clear()
    cl.user_session.set("history", [])
    cl.user_session.set("rag_active", settings.rag_enabled)
    chat_settings = dict(cl.user_session.get("chat_settings") or {})
    chat_settings["strict_rag"] = settings.rag_enabled
    cl.user_session.set("chat_settings", chat_settings)
    await cl.Message(
        content="Cleared all uploaded documents and reset conversation history.",
        actions=_upload_actions(),
    ).send()


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    """Provide starter prompts shown on a fresh chat screen."""
    return [
        cl.Starter(
            label="Summarize uploaded doc",
            message="Summarize this uploaded document and list its key points.",
        ),
        cl.Starter(
            label="Extract action items",
            message="List any deadlines, action items, or requirements mentioned in the uploaded documents.",
        ),
        cl.Starter(
            label="Explain a concept simply",
            message="Explain how vector embeddings work in plain English with a short example.",
        ),
        cl.Starter(
            label="Review Python async code",
            message="What are the most common mistakes when using asyncio in Python, and how do I avoid them?",
        ),
    ]


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialize per-session memory, isolated retriever, and ChatSettings."""
    cl.user_session.set("history", [])
    cl.user_session.set("rag_active", settings.rag_enabled)
    retriever: Retriever = _get_or_create_retriever() if settings.rag_enabled else NoOpRetriever()
    cl.user_session.set("retriever", retriever)

    chat_settings = await cl.ChatSettings(
        [
            TextInput(
                id="model",
                label="Model",
                initial=settings.llm_model,
                placeholder="e.g. gpt-4o-mini, gemini-2.5-flash, llama3.2",
            ),
            Slider(
                id="temperature",
                label="Temperature",
                initial=settings.default_temperature,
                min=0.0,
                max=2.0,
                step=0.1,
            ),
            NumberInput(
                id="max_tokens",
                label="Max Tokens",
                initial=settings.default_max_tokens,
                placeholder="1024",
            ),
            Switch(
                id="strict_rag",
                label="Strict Document-Only RAG",
                initial=settings.rag_enabled,
            ),
        ]
    ).send()
    cl.user_session.set("chat_settings", chat_settings)

    mode_note = (
        "Strict document-only RAG is **ON**."
        if settings.rag_enabled
        else "Upload a document anytime to automatically turn on strict document-only RAG."
    )
    await cl.Message(
        content=(
            f"{mode_note}\n"
            "Click **Upload documents**, attach a PDF/TXT/MD file with the paperclip "
            "icon, or type `/upload` (use `/clear` to remove uploaded files)."
        ),
        actions=_upload_actions(),
    ).send()
    logger.info(
        "Initialized new chat session (model=%s, rag_enabled=%s, backend=%s)",
        settings.llm_model,
        settings.rag_enabled,
        settings.rag_backend,
    )


@cl.action_callback("upload_docs")
async def on_upload_docs(action: cl.Action) -> None:
    """Trigger the file-upload prompt when the user clicks Upload documents."""
    await _prompt_for_files()


@cl.action_callback("clear_docs")
async def on_clear_docs(action: cl.Action) -> None:
    """Clear uploaded session documents when the user clicks Clear."""
    await _clear_session_docs()


@cl.on_settings_update
async def on_settings_update(updated_settings: dict) -> None:
    """Persist updated ChatSettings values into the user session."""
    cl.user_session.set("chat_settings", updated_settings)
    model = str(updated_settings.get("model") or settings.llm_model).strip()
    temperature = float(updated_settings.get("temperature", settings.default_temperature))
    max_tokens = int(updated_settings.get("max_tokens") or settings.default_max_tokens)
    strict_rag = bool(updated_settings.get("strict_rag", cl.user_session.get("rag_active", False)))
    cl.user_session.set("rag_active", strict_rag)
    if strict_rag:
        _get_or_create_retriever()
    logger.info(
        "Session settings updated (model=%s, temp=%.2f, max_tokens=%d, strict_rag=%s)",
        model,
        temperature,
        max_tokens,
        strict_rag,
    )
    await cl.Message(
        content=(
            f"Settings updated: **Model** `{model}`, "
            f"**Temperature** `{temperature}`, **Max Tokens** `{max_tokens}`, "
            f"**Strict RAG** `{'ON' if strict_rag else 'OFF'}`."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Handle file uploads, strict RAG retrieval, and streaming LLM responses."""
    raw_text = (message.content or "").strip()
    command = raw_text.lower()

    if command == "/upload":
        await _prompt_for_files()
        return
    if command == "/clear":
        await _clear_session_docs()
        return

    attached_files = [
        el for el in (message.elements or []) if getattr(el, "path", None)
    ]
    if attached_files:
        await _ingest_uploaded_files(attached_files)
        if not raw_text:
            return

    history: list[ChatMessage] = cl.user_session.get("history") or []
    chat_settings: dict = cl.user_session.get("chat_settings") or {}
    strict_rag = bool(cl.user_session.get("rag_active", settings.rag_enabled))
    retriever: Retriever = (
        _get_or_create_retriever()
        if strict_rag
        else (cl.user_session.get("retriever") or NoOpRetriever())
    )

    model = str(chat_settings.get("model") or settings.llm_model).strip()
    temperature = float(chat_settings.get("temperature", settings.default_temperature))
    max_tokens = max(1, int(chat_settings.get("max_tokens") or settings.default_max_tokens))

    docs: list[Document] = []
    if strict_rag:
        if isinstance(retriever, IndexableRetriever) and retriever.document_count == 0:
            await cl.Message(
                content=(
                    f"{NO_INFO_RESPONSE}\n\n"
                    "No documents have been uploaded yet. Click **Upload documents** "
                    "below, attach a PDF/TXT/MD file, or type `/upload`."
                ),
                actions=_upload_actions(),
            ).send()
            return

        try:
            docs = await retriever.retrieve(raw_text, k=settings.rag_top_k)
        except EmbeddingError as exc:
            await cl.Message(content=f"⚠️ {exc}").send()
            return

        if not docs:
            await cl.Message(content=NO_INFO_RESPONSE).send()
            return

    messages = build_messages(
        system_prompt=settings.system_prompt,
        history=history,
        user_message=raw_text,
        docs=docs,
        max_turns=settings.max_history_turns,
        strict_rag=strict_rag,
    )

    reply = cl.Message(content="")
    await reply.send()

    try:
        async for token in llm_client.stream_chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            await reply.stream_token(token)
    except LLMError as exc:
        reply.content = f"⚠️ {exc.user_message}"
        await reply.update()
        return

    if docs and not is_no_info_response(reply.content):
        reply.elements = _source_elements(docs)

    await reply.update()

    history.append({"role": "user", "content": raw_text})
    history.append({"role": "assistant", "content": reply.content})
    cl.user_session.set("history", history)
