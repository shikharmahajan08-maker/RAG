"""Unit tests for prompt construction, strict RAG grounding, and history trimming."""

from core.config import DEFAULT_SYSTEM_PROMPT
from core.prompts import (
    NO_INFO_RESPONSE,
    build_messages,
    is_no_info_response,
    trim_history,
)
from rag.base import Document


def test_trim_history_keeps_most_recent_turns() -> None:
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]

    trimmed = trim_history(history, max_turns=2)

    assert trimmed == [
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    # Returned dicts are copies, not references to original entries.
    trimmed[0]["content"] = "mutated"
    assert history[2]["content"] == "u2"


def test_trim_history_zero_or_empty_returns_empty() -> None:
    history = [{"role": "user", "content": "hello"}]
    assert trim_history(history, max_turns=0) == []
    assert trim_history([], max_turns=5) == []


def test_build_messages_without_docs() -> None:
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]

    messages = build_messages(
        system_prompt="Be concise.",
        history=history,
        user_message="How are you?",
        docs=None,
        max_turns=5,
    )

    assert messages == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]


def test_build_messages_uses_default_system_prompt_when_blank() -> None:
    messages = build_messages(
        system_prompt="   ",
        history=[],
        user_message="Ping",
    )

    assert messages[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "Ping"}


def test_build_messages_with_docs_injects_context_and_sources() -> None:
    docs = [
        Document(text="Chainlit uses @cl.on_message.", source="docs/chainlit.md"),
        Document(
            text="Set RAG_ENABLED=true in .env.",
            source="guide.pdf",
            metadata={"page": 3},
        ),
    ]

    messages = build_messages(
        system_prompt="Answer accurately.",
        history=[],
        user_message="How do I enable RAG?",
        docs=docs,
        max_turns=5,
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_content = messages[1]["content"]
    assert "<context>" in user_content
    assert "[1] Source: docs/chainlit.md" in user_content
    assert "Chainlit uses @cl.on_message." in user_content
    assert "[2] Source: guide.pdf (page 3)" in user_content
    assert "Set RAG_ENABLED=true in .env." in user_content
    assert "Question: How do I enable RAG?" in user_content


def test_build_messages_strict_rag_enforces_no_info_refusal() -> None:
    docs = [Document(text="Employees receive 15 sick days.", source="hr.txt")]

    messages = build_messages(
        system_prompt="Helpful assistant.",
        history=[],
        user_message="What is the maternity leave duration?",
        docs=docs,
        strict_rag=True,
    )

    assert NO_INFO_RESPONSE in messages[0]["content"]
    assert "ONLY using facts explicitly stated" in messages[0]["content"]
    assert NO_INFO_RESPONSE in messages[1]["content"]
    assert "Do not use prior knowledge" in messages[1]["content"]


def test_is_no_info_response_matches_refusals_only() -> None:
    assert is_no_info_response(NO_INFO_RESPONSE)
    assert is_no_info_response("no info found in the uploaded documents")
    assert is_no_info_response("No information found in your document.")
    assert not is_no_info_response("The refund window is 30 days [1].")
