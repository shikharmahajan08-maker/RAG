"""OpenAI-compatible async LLM client with streaming and user-safe error mapping."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence

import openai
from openai import AsyncOpenAI

from core.config import Settings, is_local_base_url
from core.prompts import ChatMessage

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your-api-key-here", "changeme"}


class LLMError(Exception):
    """Domain error carrying a safe, user-facing explanation for the UI."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


def _map_openai_error(exc: Exception) -> LLMError:
    """Convert OpenAI SDK exceptions into clear, non-technical UI messages."""
    if isinstance(exc, openai.AuthenticationError):
        return LLMError(
            "Authentication failed. Please verify your `LLM_API_KEY` is valid "
            "for the configured provider."
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return LLMError(
            "Access denied by the provider. Check that your API key has "
            "permission to use this model."
        )
    if isinstance(exc, openai.RateLimitError):
        return LLMError(
            "Rate limit reached or quota exceeded. Please wait a moment and try again."
        )
    if isinstance(exc, openai.APITimeoutError):
        return LLMError(
            "The model request timed out. Try again or increase "
            "`REQUEST_TIMEOUT_SECONDS`."
        )
    if isinstance(exc, openai.APIConnectionError):
        return LLMError(
            "Could not reach the model endpoint. Check your network connection "
            "and `LLM_BASE_URL`."
        )
    if isinstance(exc, openai.NotFoundError):
        return LLMError(
            "Model or endpoint was not found. Verify the model name in Chat "
            "Settings and `LLM_BASE_URL`."
        )
    if isinstance(exc, openai.BadRequestError):
        return LLMError(
            "The provider rejected the request parameters (such as model name, "
            "temperature, or max tokens). Check your Chat Settings."
        )
    if isinstance(exc, openai.APIStatusError):
        return LLMError(
            f"The model provider returned an unexpected error (HTTP {exc.status_code})."
        )
    return LLMError("An unexpected error occurred while contacting the model.")


class LLMClient:
    """Thin async wrapper around `openai.AsyncOpenAI` supporting any compatible endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.llm_base_url.strip()
        self._raw_api_key = settings.llm_api_key.strip()
        self._is_local = is_local_base_url(self._base_url)

        # Local servers (e.g. Ollama) ignore the Bearer token, but AsyncOpenAI
        # requires a non-empty string to initialize cleanly.
        effective_key = self._raw_api_key or ("ollama" if self._is_local else "missing-key")
        self._client = AsyncOpenAI(
            api_key=effective_key,
            base_url=self._base_url,
            timeout=settings.request_timeout_seconds,
            max_retries=1,
        )

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream assistant text tokens for the given message list.

        Raises `LLMError` with a user-safe explanation on configuration, auth,
        rate-limit, timeout, or network failures.
        """
        if not self._is_local and self._raw_api_key.lower() in _PLACEHOLDER_KEYS:
            logger.warning("Blocked request because LLM_API_KEY is missing or placeholder.")
            raise LLMError(
                "No API key is configured. Set `LLM_API_KEY` in your `.env` file "
                "and restart the app."
            )

        logger.info(
            "Starting chat completion stream (model=%s, messages=%d, temp=%.2f, max_tokens=%d)",
            model,
            len(messages),
            temperature,
            max_tokens,
        )

        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=list(messages),  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except openai.OpenAIError as exc:
            logger.warning("OpenAI SDK error (%s): %s", type(exc).__name__, exc)
            raise _map_openai_error(exc) from exc
        except Exception as exc:
            logger.exception("Unexpected error during LLM streaming")
            raise _map_openai_error(exc) from exc
