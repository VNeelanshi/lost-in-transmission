# Lost in Transmission

A short text goes through an 8-hop LLM paraphrase chain. At every hop we plot two curves: **embedding similarity** to the original and **fact survival**. The gap between them — the text still *sounds* the same but the facts are gone — is the whole point.

## Quickstart

```bash
cp .env.example .env   # fill in LLM_API_KEY
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

## Commands

| Command | Purpose |
|---------|---------|
| `streamlit run app.py` | Run the app |
| `pytest -q` | Run tests |
| `python -m tools.make_demo_chains` | Generate cached demo chains |
| `python -m tools.label` | Hand-label gold set |
| `python -m tools.run_eval` | Run judge eval |

## Configuration

Copy `.env.example` to `.env`. Verify model IDs for your provider at their console — free-tier availability changes. `reasoning_effort="low"` is **not** supported by Groq llama models (it is OpenAI o-series only); pass it via the `extra=` kwarg in `lit/llm.py` only if your endpoint supports it.

## Prompt-injection tests

*(To be filled in after M3 — SPEC §12)*

## Known limitations

*(To be filled in after M4 — SPEC §13)*

## Judge eval results

*(To be filled in after M4 — see EVAL.md)*
