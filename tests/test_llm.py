"""
Tests for lit/llm.py:
- Retry on 429 and 5xx with correct back-off
- No retry on 400/401
- API key never appears in LLMError messages
"""
from unittest.mock import MagicMock, patch

import openai
import pytest

from lit.llm import LLMError, _safe_message, chat

FAKE_KEY = "sk-test-secret-key-abc123"


class _FakeResponse:
    """Minimal stand-in for httpx.Response, good enough for openai SDK constructors."""

    def __init__(self, status_code: int, headers: dict | None = None):
        self.status_code = status_code
        self.headers = headers or {}
        self.request = MagicMock()
        self.history = []
        self.next_request = None


# ---------------------------------------------------------------------------
# _safe_message unit tests (pure, no mocking needed)
# ---------------------------------------------------------------------------


def test_safe_message_redacts_key():
    key = "sk-secret-key-abc123"
    result = _safe_message(f"auth failed for token {key}", key)
    assert key not in result
    assert "[REDACTED]" in result


def test_safe_message_handles_empty_key():
    assert _safe_message("some error", "") == "some error"


def test_safe_message_handles_none_key():
    assert _safe_message("some error", None) == "some error"


# ---------------------------------------------------------------------------
# chat() retry behaviour
# ---------------------------------------------------------------------------


def _make_resp(text: str = "PONG", pt: int = 10, ct: int = 5) -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = text
    resp.usage.prompt_tokens = pt
    resp.usage.completion_tokens = ct
    return resp


@patch("lit.llm.random.uniform", return_value=0.0)
@patch("lit.llm.time.sleep")
@patch("lit.llm.openai.OpenAI")
def test_retries_on_rate_limit(mock_cls, mock_sleep, _mock_rand):
    client = MagicMock()
    mock_cls.return_value = client
    rate_err = openai.RateLimitError(
        "rate limit", response=_FakeResponse(429), body={}
    )
    client.chat.completions.create.side_effect = [rate_err, rate_err, _make_resp()]

    result = chat(
        [{"role": "user", "content": "hi"}],
        model="m",
        temperature=0,
        api_key=FAKE_KEY,
    )

    assert result.text == "PONG"
    assert client.chat.completions.create.call_count == 3
    assert mock_sleep.call_count == 2


@patch("lit.llm.random.uniform", return_value=0.0)
@patch("lit.llm.time.sleep")
@patch("lit.llm.openai.OpenAI")
def test_retries_on_server_error(mock_cls, mock_sleep, _mock_rand):
    client = MagicMock()
    mock_cls.return_value = client
    srv_err = openai.APIStatusError(
        "internal error", response=_FakeResponse(503), body={}
    )
    client.chat.completions.create.side_effect = [srv_err, _make_resp()]

    result = chat(
        [{"role": "user", "content": "hi"}],
        model="m",
        temperature=0,
        api_key=FAKE_KEY,
    )

    assert result.text == "PONG"
    assert client.chat.completions.create.call_count == 2
    assert mock_sleep.call_count == 1


@patch("lit.llm.random.uniform", return_value=0.0)
@patch("lit.llm.time.sleep")
@patch("lit.llm.openai.OpenAI")
def test_raises_rate_limit_after_max_attempts(mock_cls, mock_sleep, _mock_rand):
    client = MagicMock()
    mock_cls.return_value = client
    rate_err = openai.RateLimitError(
        "rate limit", response=_FakeResponse(429), body={}
    )
    client.chat.completions.create.side_effect = rate_err

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            model="m",
            temperature=0,
            api_key=FAKE_KEY,
        )

    assert exc_info.value.kind == "rate_limit"
    assert client.chat.completions.create.call_count == 4
    assert mock_sleep.call_count == 3


@patch("lit.llm.openai.OpenAI")
def test_no_retry_on_auth_error(mock_cls):
    client = MagicMock()
    mock_cls.return_value = client
    client.chat.completions.create.side_effect = openai.AuthenticationError(
        "invalid key", response=_FakeResponse(401), body={}
    )

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            model="m",
            temperature=0,
            api_key=FAKE_KEY,
        )

    assert exc_info.value.kind == "auth"
    assert client.chat.completions.create.call_count == 1


@patch("lit.llm.openai.OpenAI")
def test_no_retry_on_bad_request(mock_cls):
    client = MagicMock()
    mock_cls.return_value = client
    client.chat.completions.create.side_effect = openai.BadRequestError(
        "bad params", response=_FakeResponse(400), body={}
    )

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            model="m",
            temperature=0,
            api_key=FAKE_KEY,
        )

    assert exc_info.value.kind == "bad_request"
    assert client.chat.completions.create.call_count == 1


# ---------------------------------------------------------------------------
# Key redaction in LLMError messages
# ---------------------------------------------------------------------------


@patch("lit.llm.openai.OpenAI")
def test_key_absent_from_auth_error_message(mock_cls):
    client = MagicMock()
    mock_cls.return_value = client
    client.chat.completions.create.side_effect = openai.AuthenticationError(
        f"Invalid auth token: {FAKE_KEY}",
        response=_FakeResponse(401),
        body={},
    )

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            model="m",
            temperature=0,
            api_key=FAKE_KEY,
        )

    assert FAKE_KEY not in exc_info.value.message
    assert FAKE_KEY not in str(exc_info.value)


@patch("lit.llm.openai.OpenAI")
def test_key_absent_from_server_error_message(mock_cls):
    """Even if the SDK somehow leaks the key in a non-5xx message, we sanitise it."""
    client = MagicMock()
    mock_cls.return_value = client
    # Non-5xx APIStatusError falls into the "unexpected error" branch.
    client.chat.completions.create.side_effect = openai.APIStatusError(
        f"unexpected: key={FAKE_KEY}",
        response=_FakeResponse(422),
        body={},
    )

    with pytest.raises(LLMError) as exc_info:
        chat(
            [{"role": "user", "content": "hi"}],
            model="m",
            temperature=0,
            api_key=FAKE_KEY,
        )

    assert FAKE_KEY not in exc_info.value.message


# ---------------------------------------------------------------------------
# retry_after header honour
# ---------------------------------------------------------------------------


@patch("lit.llm.random.uniform", return_value=0.0)
@patch("lit.llm.time.sleep")
@patch("lit.llm.openai.OpenAI")
def test_honors_retry_after_header(mock_cls, mock_sleep, _mock_rand):
    client = MagicMock()
    mock_cls.return_value = client
    rate_err = openai.RateLimitError(
        "rate limit",
        response=_FakeResponse(429, headers={"Retry-After": "5"}),
        body={},
    )
    client.chat.completions.create.side_effect = [rate_err, _make_resp()]

    chat(
        [{"role": "user", "content": "hi"}],
        model="m",
        temperature=0,
        api_key=FAKE_KEY,
    )

    mock_sleep.assert_called_once_with(5.0)


@patch("lit.llm.random.uniform", return_value=0.0)
@patch("lit.llm.time.sleep")
@patch("lit.llm.openai.OpenAI")
def test_retry_after_capped_at_30s(mock_cls, mock_sleep, _mock_rand):
    client = MagicMock()
    mock_cls.return_value = client
    rate_err = openai.RateLimitError(
        "rate limit",
        response=_FakeResponse(429, headers={"Retry-After": "120"}),
        body={},
    )
    client.chat.completions.create.side_effect = [rate_err, _make_resp()]

    chat(
        [{"role": "user", "content": "hi"}],
        model="m",
        temperature=0,
        api_key=FAKE_KEY,
    )

    mock_sleep.assert_called_once_with(30.0)
