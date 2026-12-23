"""Unit tests for LLMClient configuration guards and exception mapping."""

import asyncio

import httpx
import openai
import pytest

from core.config import Settings
from core.llm import LLMClient, LLMError, _map_openai_error


def _make_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _make_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_make_request())


def test_map_openai_errors_produce_friendly_messages() -> None:
    auth_err = openai.AuthenticationError(
        "invalid key", response=_make_response(401), body=None
    )
    rate_err = openai.RateLimitError(
        "too many requests", response=_make_response(429), body=None
    )
    timeout_err = openai.APITimeoutError(request=_make_request())
    conn_err = openai.APIConnectionError(request=_make_request())

    assert "LLM_API_KEY" in _map_openai_error(auth_err).user_message
    assert "Rate limit" in _map_openai_error(rate_err).user_message
    assert "timed out" in _map_openai_error(timeout_err).user_message
    assert "network" in _map_openai_error(conn_err).user_message.lower()


def test_stream_chat_rejects_placeholder_api_key_for_remote_endpoint() -> None:
    settings = Settings(
        llm_base_url="https://api.openai.com/v1",
        llm_api_key="your-api-key-here",
    )
    client = LLMClient(settings)

    async def _consume() -> list[str]:
        return [
            tok
            async for tok in client.stream_chat(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4o-mini",
                temperature=0.7,
                max_tokens=64,
            )
        ]

    with pytest.raises(LLMError) as exc_info:
        asyncio.run(_consume())

    assert "LLM_API_KEY" in exc_info.value.user_message
