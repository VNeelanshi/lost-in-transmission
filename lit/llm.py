"""
The only module that imports an LLM SDK.
All callers go through chat(); nothing else touches openai.
"""
import random
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

import openai

from lit import budget, config

LLMErrorKind = Literal["rate_limit", "auth", "server", "bad_request"]


class LLMError(Exception):
    def __init__(self, kind: LLMErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int


def _safe_message(msg: str, api_key: Optional[str]) -> str:
    """Remove any API key from a message before it reaches the user."""
    for key in (api_key, config.LLM_API_KEY):
        if key:
            msg = msg.replace(key, "[REDACTED]")
    return msg


def chat(
    messages: list[dict],
    *,
    model: str,
    temperature: float,
    json_mode: bool = False,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_tokens: Optional[int] = None,
    extra: Optional[dict] = None,
) -> ChatResult:
    """
    Send a chat request and return ChatResult.

    Retries 429 and 5xx up to 4 total attempts with exponential back-off.
    Raises LLMError on all failures — message is always user-safe and key-free.

    extra: passed through to the provider, e.g. {"reasoning_effort": "low"} on
    endpoints that support it (not Groq llama models).
    """
    key = api_key or config.LLM_API_KEY
    url = base_url or config.LLM_BASE_URL

    client = openai.OpenAI(api_key=key or "placeholder", base_url=url)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if extra:
        kwargs.update(extra)

    _delays = [1, 2, 4, 8]

    for attempt in range(4):
        try:
            resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            budget.log_tokens(model=model, prompt_tokens=pt, completion_tokens=ct)
            return ChatResult(text=text, prompt_tokens=pt, completion_tokens=ct)

        except openai.AuthenticationError:
            raise LLMError("auth", "API key is invalid or missing.")

        except openai.BadRequestError:
            raise LLMError("bad_request", "Bad request: check your model name or parameters.")

        except openai.RateLimitError as exc:
            if attempt >= 3:
                raise LLMError(
                    "rate_limit", "The free tier is busy — try again in a minute."
                )
            time.sleep(_retry_after(exc, _delays[attempt]))

        except openai.APIStatusError as exc:
            if exc.status_code and 500 <= exc.status_code < 600:
                if attempt >= 3:
                    raise LLMError(
                        "server",
                        "The LLM provider returned repeated errors. Try again shortly.",
                    )
                time.sleep(_delays[attempt] + random.uniform(0, 0.5))
            else:
                raise LLMError(
                    "server",
                    _safe_message(f"Unexpected error ({exc.status_code}).", key),
                )

        except openai.APIConnectionError:
            raise LLMError(
                "server",
                "Could not reach the LLM provider. Check your internet connection.",
            )

        except openai.APITimeoutError:
            raise LLMError("server", "The LLM request timed out. Try again.")

    # Unreachable — the loop always raises or returns, but satisfies type checkers.
    raise LLMError("server", "Unexpected retry state.")  # pragma: no cover


def _retry_after(exc: Exception, default: float) -> float:
    """Return the Retry-After delay (capped at 30 s) plus a small jitter."""
    try:
        headers = exc.response.headers  # type: ignore[attr-defined]
        wait = float(headers.get("Retry-After", default))
    except Exception:
        wait = default
    return min(wait, 30) + random.uniform(0, 0.5)
