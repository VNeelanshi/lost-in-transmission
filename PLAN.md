# PLAN: Lost in Transmission

## M0 — Scaffold + LLM wrapper

**Acceptance checks:**
1. `pytest -q` exits 0 with all tests green.
2. `python -c "import lit.config, lit.llm, lit.budget"` exits 0.
3. `streamlit run app.py --server.headless true` starts without import errors (Ctrl-C to stop).
4. The "Ping LLM" button sends a trivial prompt and displays the reply and token usage.
5. `lit/budget.py` logs prompt and completion tokens; `session_total()` returns a dict.
6. API key is never present in any `LLMError` message (tested in `tests/test_llm.py`).
7. `reasoning_effort="low"` check: Groq does not accept this parameter for llama models
   (it is OpenAI o-series only). Not included in defaults; `extra=` kwarg exists for callers
   who need it on a compatible endpoint.

## M1 — Paraphrase chain + embeddings

**Acceptance checks:**
1. `lit/chain.py` runs an N-hop chain, returning a `Chain` object.
2. `lit/embed.py` loads `BAAI/bge-small-en-v1.5` via fastembed; `cosine_sim` works.
3. `lit/metrics.py` computes similarity and floor_similarity for a chain.
4. Demo chain generation tool (`tools/make_demo_chains.py`) produces valid JSON.
5. At least one cached chain in `data/demo_chains/`.
6. Drift check: by hop 8, mean similarity to original ≤ 0.90 on the demo chain.
7. `pytest -q` still green.

## M2 — Fact extraction + judge

**Acceptance checks:**
1. `lit/extract.py` returns a valid `FactList` for a sample paragraph.
2. `lit/judge.py` returns a valid `JudgeOutput` for a sample chain.
3. `lit/metrics.py` computes survival and anchor_survival.
4. All 3 demo chains have extraction + judgement data.
5. `pytest -q` still green.

## M3 — UI + demo mode

**Acceptance checks:**
1. Demo tab shows the gap chart (similarity + survival + floor dotted line) for each cached chain.
2. Analyze tab: text-area with word-count guard, BYOK expander, Run button.
3. LLMError surfaces as a friendly st.error, not a traceback.
4. `pytest -q` still green.

## M4 — Eval

**Acceptance checks:**
1. `tools/label.py` runs interactively; autosaves to `data/gold/labels.csv`.
2. `tools/run_eval.py` reports accuracy, Cohen's kappa, confusion matrix.
3. 25 gold labels complete; results recorded in `EVAL.md`.
4. Judge threshold verdict written in `EVAL.md` and `GAP_SIM_MIN`/`GAP_SURV_MAX` updated.
5. README has prompt-injection test results (SPEC §12) and known limitations (SPEC §13).

## M5 — Game mode (stretch)

**Acceptance checks:**
1. Game tab scores player text against hop-8 survival.
2. In-memory leaderboard (top 10) with restart-reset notice.
3. Server-side key enforced; `GAME_HOP_TEMPERATURE` used.
