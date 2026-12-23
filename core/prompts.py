"""Prompt construction, RAG context formatting, and conversation history trimming."""

from __future__ import annotations

from collections.abc import Sequence

from core.config import DEFAULT_SYSTEM_PROMPT
from rag.base import Document

ChatMessage = dict[str, str]

NO_INFO_RESPONSE = "No info found in the uploaded documents."

STRICT_RAG_RULES = (
    "You must answer the user's question ONLY using facts explicitly stated in "
    "the <context> block provided in the current user message. "
    "Do NOT use outside knowledge, prior chat turns, assumptions, or guesswork. "
    "If the answer is not directly supported by <context>, reply with EXACTLY:\n"
    f"{NO_INFO_RESPONSE}\n"
    "When the answer IS supported, cite the matching source labels like [1], [2]."
)


def is_no_info_response(text: str) -> bool:
    """Return True when the model emitted the strict-RAG 'no info found' refusal."""
    normalized = text.strip().lower().rstrip(".")
    target = NO_INFO_RESPONSE.strip().lower().rstrip(".")
    return (
        normalized == target
        or normalized.startswith("no info found")
        or normalized.startswith("no information found")
        or normalized.startswith("no relevant information found")
    )


def trim_history(
    history: Sequence[ChatMessage],
    max_turns: int,
) -> list[ChatMessage]:
    """Return at most the most recent `max_turns` user/assistant exchanges.

    Each turn corresponds to two messages (one user message and one assistant
    reply). Returns fresh dictionaries so callers do not mutate session state.
    """
    if max_turns <= 0 or not history:
        return []

    max_messages = max_turns * 2
    recent = history[-max_messages:]
    return [{"role": msg["role"], "content": msg["content"]} for msg in recent]


def format_retrieved_context(docs: Sequence[Document]) -> str:
    """Format retrieved documents into a numbered, source-attributed text block."""
    sections: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.source.strip() or "unknown"
        page = doc.metadata.get("page")
        label = f"{source} (page {page})" if page is not None else source
        sections.append(f"[{idx}] Source: {label}\n{doc.text.strip()}")
    return "\n\n".join(sections)


def build_messages(
    system_prompt: str,
    history: Sequence[ChatMessage],
    user_message: str,
    docs: Sequence[Document] | None = None,
    max_turns: int = 10,
    strict_rag: bool = False,
) -> list[ChatMessage]:
    """Assemble the chat completions message list for a single turn.

    Keeps a single leading system prompt so providers with strict message-order
    rules (such as Gemini's OpenAI-compatible endpoint or local Ollama templates)
    behave consistently. When `docs` is non-empty, retrieved context is injected
    into the current user message so it is never persisted in session history.
    When `strict_rag=True`, both the system and user instructions strictly forbid
    answering from outside knowledge and require `NO_INFO_RESPONSE` if absent.
    """
    resolved_system = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    if strict_rag:
        resolved_system = f"{resolved_system}\n\n{STRICT_RAG_RULES}"

    messages: list[ChatMessage] = [{"role": "system", "content": resolved_system}]
    messages.extend(trim_history(history, max_turns=max_turns))

    if docs:
        context_block = format_retrieved_context(docs)
        if strict_rag:
            instruction = (
                "Answer using ONLY the retrieved context below. Do not use prior "
                "knowledge or earlier turns. If the exact answer is not explicitly "
                f"in the context, reply EXACTLY with: {NO_INFO_RESPONSE} "
                "Otherwise cite the source labels (e.g. [1])."
            )
        else:
            instruction = (
                "Use the retrieved context below to help answer the question. "
                "Cite the source labels when you rely on them, and say so clearly "
                "if the context does not contain the answer."
            )
        final_user_content = (
            f"{instruction}\n\n"
            f"<context>\n{context_block}\n</context>\n\n"
            f"Question: {user_message}"
        )
    else:
        final_user_content = user_message

    messages.append({"role": "user", "content": final_user_content})
    return messages
