"""Opt-in, provider-agnostic LLM client for explanation polishing.

Only non-identifying fields are sent to the provider: face shape, hair texture,
maintenance preference, style name/description, and compatibility percentage.
Photos and landmarks never reach this module (see SA-11).

The client speaks the OpenAI-compatible ``/chat/completions`` shape, so it works
with OpenAI and compatible gateways. It is disabled unless
``HAIRSENSE_LLM_API_KEY`` is set; callers should fall back to templates when no
client is available or a request fails.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Protocol

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_TOKENS = 300


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns unusable content."""


class LLMClient(Protocol):
    """Minimal client contract used by the explanation engine."""

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class LLMSettings:
    """Configuration for an OpenAI-compatible chat-completions endpoint."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_tokens: int = DEFAULT_MAX_TOKENS

    @classmethod
    def from_env(cls) -> Optional["LLMSettings"]:
        api_key = os.getenv("HAIRSENSE_LLM_API_KEY", "").strip()
        if not api_key:
            return None

        try:
            timeout_seconds = float(
                os.getenv(
                    "HAIRSENSE_LLM_TIMEOUT_SECONDS",
                    str(DEFAULT_TIMEOUT_SECONDS),
                )
            )
        except ValueError:
            timeout_seconds = DEFAULT_TIMEOUT_SECONDS

        try:
            max_tokens = int(
                os.getenv("HAIRSENSE_LLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS))
            )
        except ValueError:
            max_tokens = DEFAULT_MAX_TOKENS

        return cls(
            api_key=api_key,
            base_url=os.getenv("HAIRSENSE_LLM_BASE_URL", DEFAULT_BASE_URL).strip()
            or DEFAULT_BASE_URL,
            model=os.getenv("HAIRSENSE_LLM_MODEL", DEFAULT_MODEL).strip()
            or DEFAULT_MODEL,
            timeout_seconds=max(1.0, timeout_seconds),
            max_tokens=max(64, max_tokens),
        )


class OpenAICompatibleClient:
    """Small synchronous client for an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        settings: LLMSettings,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.settings = settings
        self._transport = transport

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.settings.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.4,
            "max_tokens": self.settings.max_tokens,
        }

        try:
            with httpx.Client(
                timeout=self.settings.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {self.settings.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            # Do not include the API key or prompt body in the error chain.
            raise LLMError("LLM request failed") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM returned empty content")

        return content
