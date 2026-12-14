# Lost in Transmission

Streamlit app. A short text goes through an 8-hop LLM paraphrase chain. For every hop we plot two curves: **embedding similarity** to the original and **fact survival**. The gap between them (the text still sounds the same but the facts are gone) is the whole point. Game mode scores how many facts survive.

This is a 2.5-hour build. Design lives in `SPEC.md`. Milestones live in `PLAN.md`. Work on exactly one milestone at a time.

## How to work
- Start each milestone by restating its acceptance checks in your own words, then build. Stop when they pass. Report what you ran and what you saw. Do not start the next milestone.
- Do the simplest thing that passes the checks. No extra features, abstractions, or config systems. If the spec seems to be missing something, ask.
- Ask before adding any dependency that is not in `requirements.txt` or `requirements-dev.txt`.
- Run `pytest -q` before saying a milestone is done. Pure functions get unit tests. Tests must not hit the network unless marked `@pytest.mark.live` (skipped unless `RUN_LIVE=1`).
- Commit at the end of each milestone with the message `M<n>: <summary>`.
- If a fix fails twice, stop and explain what you tried instead of piling on patches.

## Hard rules
- All LLM calls go through `lit/llm.py`. Nothing else imports an LLM SDK.
- `lit/llm.py` retries 429 and 5xx with backoff, max 4 attempts, then raises `LLMError` with a plain-English message. Never loop forever.
- Every LLM JSON output is validated with Pydantic. On failure: one repair retry, then fail visibly. Never silently substitute made-up data.
- User text goes inside `<text>...</text>` in prompts and is described to the model as data, never as instructions.
- Secrets: `.env` is gitignored, only `.env.example` is committed. User-supplied API keys (BYOK) live in `st.session_state` only. Never log, print, write to disk, or put them in exception messages.
- Log token usage (prompt and completion) for every call through `lit/budget.py`.

## Stack
Python 3.11+, Streamlit, Plotly, Pydantic v2, the `openai` SDK pointed at an OpenAI-compatible endpoint (Groq by default), `fastembed` for local embeddings, pytest. Config comes from env vars, with `st.secrets` as a fallback when deployed (see `.env.example`).

## Commands
- Install: `pip install -r requirements.txt -r requirements-dev.txt`
- Run app: `streamlit run app.py`
- Tests: `pytest -q`
- Generate demo chains: `python -m tools.make_demo_chains`
- Label gold set: `python -m tools.label`
- Run eval: `python -m tools.run_eval`

## Not now
Auth, databases, async rewrites, Docker, CI, multi-provider routing, themes, fine-tuning, token streaming, user accounts.
