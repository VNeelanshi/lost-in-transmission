"""
Token logging and run-cap enforcement.
All state is in-process memory. Resets on restart — acceptable per SPEC §11.
"""
import datetime
from collections import defaultdict
from typing import DefaultDict

_token_log: list[dict] = []
_daily_runs: DefaultDict[str, int] = defaultdict(int)


def log_tokens(*, model: str, prompt_tokens: int, completion_tokens: int) -> None:
    _token_log.append(
        {
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    )


def session_total() -> dict:
    return {
        "prompt_tokens": sum(e["prompt_tokens"] for e in _token_log),
        "completion_tokens": sum(e["completion_tokens"] for e in _token_log),
        "calls": len(_token_log),
    }


def increment_run(key: str = "server") -> int:
    """Increment today's run count for *key*. Returns the new count."""
    today = datetime.date.today().isoformat()
    _daily_runs[f"{today}:{key}"] += 1
    return _daily_runs[f"{today}:{key}"]


def daily_runs(key: str = "server") -> int:
    today = datetime.date.today().isoformat()
    return _daily_runs[f"{today}:{key}"]
