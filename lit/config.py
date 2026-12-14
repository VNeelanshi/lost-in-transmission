"""
Load config from environment variables, falling back to st.secrets when deployed.
Call load_dotenv() first so .env is picked up in local development.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _get(key: str, default: str = "") -> str:
    val = os.environ.get(key, "")
    if val:
        return val
    try:
        import streamlit as st

        return st.secrets.get(key, default)  # type: ignore[return-value]
    except Exception:
        return default


LLM_BASE_URL: str = _get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY: str = _get("LLM_API_KEY", "")
HOP_MODEL: str = _get("HOP_MODEL", "llama-3.1-8b-instant")
JUDGE_MODEL: str = _get("JUDGE_MODEL", "llama-3.3-70b-versatile")
HOP_TEMPERATURE: float = float(_get("HOP_TEMPERATURE", "0.9"))
GAME_HOP_TEMPERATURE: float = float(_get("GAME_HOP_TEMPERATURE", "0.3"))
JUDGE_TEMPERATURE: float = float(_get("JUDGE_TEMPERATURE", "0"))
N_HOPS: int = int(_get("N_HOPS", "8"))
DAILY_RUN_CAP: int = int(_get("DAILY_RUN_CAP", "15"))
SESSION_RUN_CAP: int = int(_get("SESSION_RUN_CAP", "3"))
GAP_SIM_MIN: float = float(_get("GAP_SIM_MIN", "0.80"))
GAP_SURV_MAX: float = float(_get("GAP_SURV_MAX", "0.50"))
