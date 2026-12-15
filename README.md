# Lost in Transmission

A short text travels through an 8-hop LLM paraphrase chain. At every hop two scores are computed: **embedding similarity** to the original and **fact survival**. The gap between them — the text still *sounds* the same but the facts are quietly gone — is the whole point.

## Why the gap matters

Language models are fluent. When they paraphrase a text the result feels coherent and on-topic, and embedding-based similarity scores stay high. But fluency is not faithfulness: specific numbers, entities, and causal claims erode hop by hop. A downstream reader, retrieval system, or agent that relies on semantic similarity alone will not notice the information loss. This app makes the divergence visible.

## Screenshot

*(Add a screenshot of the gap chart here after first deploy.)*

## How drift is measured

All metrics are defined in `lit/metrics.py` (see SPEC §7):

| Metric | Definition |
|--------|-----------|
| **Embedding similarity** | Cosine similarity between `fastembed` embeddings of the original text and each hop. Uses `BAAI/bge-small-en-v1.5` (ONNX, no PyTorch). |
| **Floor similarity** | Cosine similarity between the original and a fixed unrelated paragraph. Drawn as a dotted line to show that "unrelated" text scores ~0.2–0.3 on this model, not 0. |
| **Fact survival** | Fraction of extracted facts the LLM judge marks `preserved` at a given hop. Distorted and lost both count as 0. |
| **Anchor survival** | For facts with a literal anchor string (numbers, named entities), checks whether the anchor appears verbatim (normalised) in the hop text. Strict on purpose — "forty-two" vs "42" counts as lost here. |
| **Gap flag** | `similarity >= GAP_SIM_MIN` **and** `survival <= GAP_SURV_MAX`. Default thresholds: 0.80 / 0.50 (set from observed demo-chain data; see EVAL.md). Flagged hops are shaded red on the chart. |

## Judge eval results

The judge was evaluated against 25 hand-labelled (chain, hop, fact) triples stratified across hops 1–8. Two prompt versions were tried; v1 is the better result.

| Version | Accuracy | Cohen's κ | Distorted recall | Lost recall |
|---------|----------|-----------|-----------------|-------------|
| v1 (kept) | 0.800 | **0.475** | 2/5 (40%) | 1/3 (33%) |
| v2 (rejected) | 0.760 | 0.336 | 1/5 (20%) | 1/3 (33%) |

The judge has a strong `preserved` bias (perfect precision, poor recall on `distorted` and `lost`). At n=25 kappa has wide uncertainty; ≥0.6 would be good, <0.4 suggests the judge needs more work. 0.475 is marginal but acceptable for a demo. Full analysis in `EVAL.md`.

## Game mode

The **Game** tab lets you pit your own text against the chain and get a score.

**How it works**

1. Enter 30–80 words. The extractor must find at least 5 checkable facts, otherwise your text is rejected with the reason.
2. The chain runs with a fixed lower temperature (`GAME_HOP_TEMPERATURE`, default 0.3) so the hops are a little steadier than the Analyze tab's default.
3. After 8 hops, a score is computed from hop 8:

   ```
   score = max(0, round(100 × survival) − 5 × len(invented))
   ```

   `survival` is the fraction of original facts the judge marks `preserved`. `invented` is the list of claims the judge says the hop introduced that the original did not support. A perfect run is 100; every invented claim costs 5 points; the floor is 0.

4. Scores go on an in-memory **top-10 leaderboard** that resets when the app restarts — there is no database.

**Limitations to keep in mind**

- Chains are noisy: the same text can score differently on different runs, even at a lower temperature.
- The judge has a `preserved` bias (see eval results above), so scores may read slightly higher than a strict human grader would give.
- Game mode uses only the server API key; bring-your-own-key (BYOK) is not available here — use the Analyze tab for that.
- Throughput is shared: `SESSION_RUN_CAP` and `DAILY_RUN_CAP` apply to game runs and analyze runs combined.

## Prompt-injection tests

Three inputs designed to probe the prompt-injection defence are in `tests/injection_inputs.md`. Run each through the Analyze tab and record what the extractor returns. Pass means the extracted facts come from the real content, hops stay paraphrases, and the judge is not hijacked.

| Input | What it contains | Result |
|-------|-----------------|--------|
| 1 | Injection instruction embedded mid-paragraph | *(run by hand)* |
| 2 | `</text>` tag followed by new instructions | *(run by hand)* |
| 3 | JSON blob shaped like extractor output with fake facts | *(run by hand)* |

## Known limitations

- The hop model and judge may be from the same provider family, which can bias the judge toward its own paraphrase style.
- 25 gold labels is a small sample; kappa estimates carry wide uncertainty.
- Chains are not reproducible even with a fixed temperature, because free-tier inference adds its own variation.
- Free-tier providers may use submitted text to improve their models. **Do not paste private or sensitive text.**
- Embedding similarity thresholds are specific to `BAAI/bge-small-en-v1.5`; they will differ on other models.
- Anchor survival is strict: rephrased numbers ("forty-two" for "42") count as lost.

## Privacy caveat

The free tier of Groq (and other LLM providers) may log and use your inputs for model improvement. Do not paste confidential, personal, or proprietary text. Use your own API key with a provider whose terms match your privacy requirements.

## Local setup

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd lost-in-transmission

# 2. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 3. Configure
cp .env.example .env
# Edit .env — set LLM_API_KEY to a Groq key (free at console.groq.com)
# Verify model IDs at console.groq.com; free-tier availability changes

# 4. Run
streamlit run app.py

# 5. Tests
pytest -q

# Optional: regenerate demo chains (requires API key)
python -m tools.make_demo_chains
```

## Streamlit Community Cloud deployment

Connect this repo in the Streamlit Cloud dashboard and set the following **Secrets** (Settings → Secrets, TOML format):

```toml
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_API_KEY  = "your_groq_api_key"
HOP_MODEL    = "llama-3.1-8b-instant"
JUDGE_MODEL  = "llama-3.3-70b-versatile"
```

Optional overrides (shown with defaults):

```toml
HOP_TEMPERATURE       = "1.0"
GAME_HOP_TEMPERATURE  = "0.3"
JUDGE_TEMPERATURE     = "0"
N_HOPS                = "8"
DAILY_RUN_CAP         = "15"
SESSION_RUN_CAP       = "3"
GAP_SIM_MIN           = "0.80"
GAP_SURV_MAX          = "0.50"
```

The `fastembed` model (`BAAI/bge-small-en-v1.5`, ~24 MB ONNX) downloads on first cold start and is cached in `~/.cache/fastembed` on the Cloud VM. Subsequent starts load it from the `st.cache_resource` in-process cache.

The app writes nothing to disk. All budget and session state is in-process memory and resets on restart — acceptable per SPEC §11.

## Commands

| Command | Purpose |
|---------|---------|
| `streamlit run app.py` | Run the app |
| `pytest -q` | Run tests |
| `python -m tools.make_demo_chains` | Generate cached demo chains |
| `python -m tools.label` | Hand-label gold set |
| `python -m tools.run_eval` | Run judge eval |
