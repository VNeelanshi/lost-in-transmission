import streamlit as st

from lit import config
from lit.budget import session_total
from lit.llm import LLMError, chat

st.set_page_config(page_title="Lost in Transmission", page_icon="📡")
st.title("Lost in Transmission")

# --- session state init ---
for key in ("ping_result", "ping_tokens", "ping_error"):
    if key not in st.session_state:
        st.session_state[key] = None


def _do_ping() -> None:
    st.session_state.ping_result = None
    st.session_state.ping_tokens = None
    st.session_state.ping_error = None
    try:
        result = chat(
            [{"role": "user", "content": "Reply with the single word PONG."}],
            model=config.HOP_MODEL,
            temperature=0,
        )
        st.session_state.ping_result = result.text
        st.session_state.ping_tokens = {
            "prompt": result.prompt_tokens,
            "completion": result.completion_tokens,
        }
    except LLMError as exc:
        st.session_state.ping_error = exc.message


if not config.LLM_API_KEY:
    st.warning(
        "No API key found. Set `LLM_API_KEY` in `.env` or `st.secrets` before pinging."
    )

st.button("Ping LLM", on_click=_do_ping)

if st.session_state.ping_error:
    st.error(st.session_state.ping_error)
elif st.session_state.ping_result is not None:
    st.success(f"Reply: {st.session_state.ping_result}")
    tok = st.session_state.ping_tokens
    st.caption(
        f"Tokens — prompt: {tok['prompt']}, completion: {tok['completion']}"
    )
    totals = session_total()
    st.caption(
        f"Session totals — prompt: {totals['prompt_tokens']}, "
        f"completion: {totals['completion_tokens']}, calls: {totals['calls']}"
    )
