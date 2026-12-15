"""Lost in Transmission — Streamlit app."""
import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from lit import budget, config
from lit.budget import server_cap_error
from lit.chain import run_chain
from lit.extract import extract_facts
from lit.funfacts import FUNFACTS
from lit.judge import judge_chain
from lit.llm import LLMError
from lit.metrics import (
    compute_floor_similarity,
    compute_game_score,
    compute_similarity,
    compute_survival,
    gap_flag,
)
from lit.schemas import Chain

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Lost in Transmission", page_icon="📡")
st.title("📡 Lost in Transmission")
st.caption(
    "A short text travels through 8 paraphrase hops. "
    "Watch embedding similarity stay high while facts quietly disappear."
)

st.info(
    "A fun side project about how meaning drifts when AI rewrites text. "
    "Please don't paste private, personal, or confidential information into the text box: "
    "your text is sent to an AI provider (Groq by default). "
    "If you use your own API key, enter it only in the key field. "
    "It is kept for your session only and never saved.",
    icon="🔒",
)

# ── session state ─────────────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "analyze_chain": None,
    "analyze_error": None,
    "analyze_running": False,
    "byok_provider": "Groq",
    "byok_key": "",
    "byok_custom_url": "",
    "byok_hop_model": "",
    "byok_judge_model": "",
    "_session_runs_server": 0,
    "_session_runs_byok": 0,
    # Game tab
    "game_text": "",
    "game_name": "",
    "game_running": False,
    "game_error": None,
    "game_chain": None,
    "game_score": None,
    "game_added_to_lb": False,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── demo chains ───────────────────────────────────────────────────────────────
_DEMO_DIR = Path(__file__).parent / "data" / "demo_chains"
_CHAIN_FILES = sorted(_DEMO_DIR.glob("*.json"))
_CHAIN_DISPLAY = {
    f.stem: f.stem.split("_", 1)[1].replace("_", " ").title()
    for f in _CHAIN_FILES
}

# ── sample texts ──────────────────────────────────────────────────────────────
_SAMPLES_PATH = Path(__file__).parent / "data" / "samples.json"
_SAMPLES: list[dict] = json.loads(_SAMPLES_PATH.read_text(encoding="utf-8"))
_SAMPLE_TITLES = ["(choose a sample)"] + [s["title"] for s in _SAMPLES]
_SAMPLE_MAP = {s["title"]: s["text"] for s in _SAMPLES}


def _load_chain(path: Path) -> Chain:
    with path.open() as fh:
        return Chain.model_validate(json.load(fh))


# ── BYOK helpers ──────────────────────────────────────────────────────────────

def _resolve_byok() -> tuple[str | None, str, str, str]:
    """Return (api_key, base_url, hop_model, judge_model) from session state."""
    provider = st.session_state.get("byok_provider", "Groq")
    raw_key = st.session_state.get("byok_key", "").strip()
    api_key = raw_key or config.LLM_API_KEY or None

    if provider == "Groq":
        base_url = "https://api.groq.com/openai/v1"
    elif provider == "Gemini":
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    else:
        base_url = st.session_state.get("byok_custom_url", "").strip() or config.LLM_BASE_URL

    hop_model = st.session_state.get("byok_hop_model", "").strip() or config.HOP_MODEL
    judge_model = st.session_state.get("byok_judge_model", "").strip() or config.JUDGE_MODEL
    return api_key, base_url, hop_model, judge_model


# ── sample callback ───────────────────────────────────────────────────────────

def _load_sample() -> None:
    sel = st.session_state.get("sample_select", "(choose a sample)")
    if sel and sel != "(choose a sample)":
        st.session_state["analyze_text"] = _SAMPLE_MAP[sel]


# ── run callback (validation + flag only) ────────────────────────────────────

def _do_run() -> None:
    st.session_state.analyze_chain = None
    st.session_state.analyze_error = None
    st.session_state.analyze_running = False

    text = st.session_state.get("analyze_text", "").strip()
    wc = len(text.split())
    if wc < 30 or wc > 80:
        st.session_state.analyze_error = (
            f"Text must be 30–80 words (yours has {wc}). "
            "Trim or expand it and try again."
        )
        return

    using_byok_key = bool(st.session_state.get("byok_key", "").strip())

    if using_byok_key:
        if st.session_state["_session_runs_byok"] >= 10:
            st.session_state.analyze_error = (
                "You've used 10 runs with your own key this session — that's the per-session sanity limit."
            )
            return
    else:
        if st.session_state["_session_runs_server"] >= config.SESSION_RUN_CAP:
            st.session_state.analyze_error = (
                f"You've used {config.SESSION_RUN_CAP} free runs this session. "
                "Add your own API key above to continue."
            )
            return
        if budget.daily_runs("server") >= config.DAILY_RUN_CAP:
            st.session_state.analyze_error = (
                "Daily free quota used up — come back tomorrow, or use your own key."
            )
            return

    st.session_state.analyze_running = True


# ── chart renderer ────────────────────────────────────────────────────────────

_VERDICT_NUM = {"preserved": 0, "distorted": 1, "lost": 2}

_COLORSCALE = [
    [0.0,   "#2ecc71"],
    [0.333, "#2ecc71"],
    [0.334, "#f39c12"],
    [0.666, "#f39c12"],
    [0.667, "#e74c3c"],
    [0.999, "#e74c3c"],
    [1.0,   "#bdc3c7"],
]


def _render_charts(chain: Chain) -> None:
    # -- dual-line + floor chart --
    hops_data = [h for h in chain.hops if h.similarity is not None]
    x = [h.hop for h in hops_data]
    sim_y = [h.similarity for h in hops_data]
    surv_y = [h.survival if h.survival is not None else None for h in hops_data]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=sim_y,
        name="Embedding similarity",
        line=dict(color="#3498db", width=2),
        mode="lines+markers",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=surv_y,
        name="Fact survival",
        line=dict(color="#e67e22", width=2),
        mode="lines+markers",
    ))
    if chain.floor_similarity is not None:
        fig.add_hline(
            y=chain.floor_similarity,
            line_dash="dot",
            line_color="#95a5a6",
            annotation_text="floor (unrelated text)",
            annotation_position="bottom right",
        )
    for h in chain.hops:
        if gap_flag(h):
            fig.add_vrect(
                x0=h.hop - 0.5,
                x1=h.hop + 0.5,
                fillcolor="rgba(231, 76, 60, 0.12)",
                layer="below",
                line_width=0,
            )
    fig.update_layout(
        title="Similarity vs fact survival over paraphrase hops",
        xaxis_title="Hop",
        yaxis_title="Score (0–1)",
        yaxis_range=[0, 1.05],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=70, b=50),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

    # -- fact-by-hop heatmap --
    fact_ids = [f.id for f in chain.facts]
    hop_nums = [h.hop for h in chain.hops if h.hop > 0]

    z: list[list[int]] = []
    text_grid: list[list[str]] = []
    for fid in fact_ids:
        row_z: list[int] = []
        row_t: list[str] = []
        for hn in hop_nums:
            hop = next((h for h in chain.hops if h.hop == hn), None)
            if hop and fid in hop.verdicts:
                v = hop.verdicts[fid]
                row_z.append(_VERDICT_NUM.get(v, 3))
                row_t.append(v)
            else:
                row_z.append(3)
                row_t.append("")
        z.append(row_z)
        text_grid.append(row_t)

    fig2 = go.Figure(go.Heatmap(
        z=z,
        x=[f"Hop {n}" for n in hop_nums],
        y=fact_ids,
        text=text_grid,
        texttemplate="%{text}",
        colorscale=_COLORSCALE,
        zmin=0,
        zmax=3,
        showscale=False,
    ))
    fig2.update_layout(
        title="Fact survival by hop",
        yaxis_autorange="reversed",
        margin=dict(l=60, r=20, t=60, b=50),
        height=max(200, 60 + len(fact_ids) * 40),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # -- per-hop expanders --
    st.subheader("Hop texts")
    for hop in chain.hops:
        if hop.hop == 0:
            with st.expander("Original text"):
                st.write(hop.text)
            continue
        is_gap = gap_flag(hop)
        label = f"Hop {hop.hop}"
        if is_gap:
            label += " — gap ⚠"
        with st.expander(label):
            st.write(hop.text)
            if hop.invented:
                st.warning("Invented claims: " + "; ".join(hop.invented))


# ── leaderboard (shared across all sessions; resets on restart) ───────────────

@st.cache_resource
def _get_leaderboard() -> list[dict]:
    return []


def _add_to_leaderboard(lb: list[dict], name: str, score: int) -> None:
    lb.append({"name": name, "score": score})
    lb.sort(key=lambda x: x["score"], reverse=True)
    del lb[10:]


# ── game run callback ─────────────────────────────────────────────────────────

def _do_game_run() -> None:
    st.session_state.game_chain = None
    st.session_state.game_score = None
    st.session_state.game_error = None
    st.session_state.game_running = False
    st.session_state.game_added_to_lb = False

    text = st.session_state.get("game_text", "").strip()
    wc = len(text.split())
    if wc < 30 or wc > 80:
        st.session_state.game_error = (
            f"Text must be 30–80 words (yours has {wc}). Trim or expand it and try again."
        )
        return

    err = server_cap_error(
        st.session_state["_session_runs_server"],
        config.SESSION_RUN_CAP,
        budget.daily_runs("server"),
        config.DAILY_RUN_CAP,
    )
    if err:
        st.session_state.game_error = err
        return

    st.session_state.game_running = True


# ── tabs ──────────────────────────────────────────────────────────────────────

tab_demo, tab_analyze, tab_game = st.tabs(["Demo", "Analyze", "Game"])

# ---- Demo tab ---------------------------------------------------------------
with tab_demo:
    st.caption("Explore pre-computed chains — no API key needed.")
    if not _CHAIN_FILES:
        st.warning("No demo chains found in data/demo_chains/.")
    else:
        selected_stem = st.selectbox(
            "Choose a chain",
            [f.stem for f in _CHAIN_FILES],
            format_func=lambda k: _CHAIN_DISPLAY.get(k, k),
        )
        demo_chain = _load_chain(_DEMO_DIR / f"{selected_stem}.json")
        with st.expander("Original text", expanded=True):
            st.write(demo_chain.original)
        _render_charts(demo_chain)

# ---- Analyze tab ------------------------------------------------------------
with tab_analyze:
    st.caption("Paste 30–80 words to run a live paraphrase chain.")

    st.selectbox(
        "Try a sample",
        _SAMPLE_TITLES,
        key="sample_select",
        on_change=_load_sample,
    )

    st.text_area(
        "Your text",
        height=130,
        key="analyze_text",
        placeholder="Paste 30–80 words here…",
    )
    st.caption("Your text is sent to the AI provider. Don't paste private or confidential information.")

    with st.expander("Use my own key"):
        st.radio(
            "Provider",
            ["Groq", "Gemini", "Custom"],
            key="byok_provider",
            horizontal=True,
        )
        _prov = st.session_state.get("byok_provider", "Groq")
        if _prov == "Groq":
            st.caption("Base URL: `https://api.groq.com/openai/v1`")
        elif _prov == "Gemini":
            st.caption("Base URL: `https://generativelanguage.googleapis.com/v1beta/openai/`")
        else:
            st.text_input("Custom base URL", key="byok_custom_url", placeholder="https://…")
        st.text_input(
            "API key",
            type="password",
            key="byok_key",
            help="Kept in your browser session only — never saved or logged.",
        )
        st.caption("Your key is kept for this session only and never saved.")
        col1, col2 = st.columns(2)
        with col1:
            st.text_input("Hop model", key="byok_hop_model", placeholder=config.HOP_MODEL)
        with col2:
            st.text_input("Judge model", key="byok_judge_model", placeholder=config.JUDGE_MODEL)

    if not config.LLM_API_KEY and not st.session_state.get("byok_key", "").strip():
        st.info("No server key configured. Add your API key in the expander above.")

    st.button("Run", on_click=_do_run, type="primary")

    if st.session_state.analyze_error:
        st.error(st.session_state.analyze_error)

    # ── live analysis with progress ──────────────────────────────────────────
    if st.session_state.get("analyze_running"):
        text = st.session_state.get("analyze_text", "").strip()
        api_key, base_url, hop_model, judge_model = _resolve_byok()
        using_byok_key = bool(st.session_state.get("byok_key", "").strip())

        try:
            with st.status(
                "Usually takes 12–15 seconds on the free tier.", expanded=True
            ) as _status:
                _progress = st.progress(0)

                # Step 1: Extract facts
                _status.update(label="Step 1 of 11: Extract facts")
                _progress.progress(1 / 11)
                st.caption(f"💡 {FUNFACTS[0]}")
                fact_list = extract_facts(
                    text, api_key=api_key, base_url=base_url, model=judge_model
                )
                st.write(f"Found {len(fact_list.facts)} facts.")

                # Steps 2–9: Hops 1–8 (via on_hop callback)
                def _on_hop(hop_num: int, hop_text: str) -> None:
                    step = hop_num + 1
                    _status.update(label=f"Step {step} of 11: Hop {hop_num}")
                    _progress.progress(step / 11)
                    st.caption(f"💡 {FUNFACTS[step % len(FUNFACTS)]}")
                    preview = hop_text[:140] + ("…" if len(hop_text) > 140 else "")
                    st.write(f"**Hop {hop_num}:** {preview}")

                _chain = run_chain(
                    text,
                    fact_list.facts,
                    chain_id="user",
                    api_key=api_key,
                    base_url=base_url,
                    model=hop_model,
                    on_hop=_on_hop,
                )

                # Step 10: Compute similarity + judge
                _status.update(label="Step 10 of 11: Judging facts")
                _progress.progress(10 / 11)
                st.caption(f"💡 {FUNFACTS[9 % len(FUNFACTS)]}")
                _chain = compute_similarity(_chain)
                _chain = compute_floor_similarity(_chain)
                _chain = judge_chain(
                    _chain, api_key=api_key, base_url=base_url, judge_model=judge_model
                )
                st.write("Facts judged.")

                # Step 11: Score
                _status.update(label="Step 11 of 11: Scoring")
                _progress.progress(1.0)
                st.caption(f"💡 {FUNFACTS[10 % len(FUNFACTS)]}")
                _chain = compute_survival(_chain)

                _status.update(label="Analysis complete!", state="complete")

            st.session_state.analyze_chain = _chain

            if using_byok_key:
                st.session_state["_session_runs_byok"] += 1
            else:
                budget.increment_run("server")
                st.session_state["_session_runs_server"] += 1

        except LLMError as exc:
            st.session_state.analyze_error = exc.message
            st.error(exc.message)

        finally:
            st.session_state.analyze_running = False

    if st.session_state.analyze_chain is not None:
        _chain = st.session_state.analyze_chain
        st.success(
            f"Chain complete — {len(_chain.hops) - 1} hops, {len(_chain.facts)} facts."
        )
        _render_charts(_chain)

# ---- Game tab ---------------------------------------------------------------
with tab_game:
    st.caption("How many facts can your text survive? Run the 8-hop chain and find out.")

    if not config.LLM_API_KEY:
        st.info(
            "Game mode uses a server API key that hasn't been configured here. "
            "Use the **Analyze** tab with your own key instead."
        )
    else:
        st.text_input(
            "Your name (optional — shown on the leaderboard)",
            key="game_name",
            placeholder="Anonymous",
        )
        st.text_area(
            "Your text (30–80 words)",
            height=130,
            key="game_text",
            placeholder="Paste 30–80 words here…",
        )
        st.caption(
            "Your text is sent to the AI provider. Don't paste private or confidential information."
        )

        st.button("Play", on_click=_do_game_run, type="primary")

        if st.session_state.game_error:
            st.error(st.session_state.game_error)

        if st.session_state.get("game_running"):
            text = st.session_state.get("game_text", "").strip()
            try:
                with st.status("Running your chain…", expanded=True) as _gstatus:
                    _gprogress = st.progress(0)

                    _gstatus.update(label="Step 1 of 11: Extracting facts")
                    _gprogress.progress(1 / 11)
                    _gfacts = extract_facts(
                        text,
                        api_key=config.LLM_API_KEY,
                        base_url=config.LLM_BASE_URL,
                        model=config.JUDGE_MODEL,
                    )
                    if len(_gfacts.facts) < 5:
                        raise ValueError(
                            f"Only {len(_gfacts.facts)} fact(s) found in your text "
                            f"(need at least 5). Try adding more specific details."
                        )
                    st.write(f"Found {len(_gfacts.facts)} facts.")

                    def _on_game_hop(hop_num: int, hop_text: str) -> None:
                        step = hop_num + 1
                        _gstatus.update(label=f"Step {step} of 11: Hop {hop_num}")
                        _gprogress.progress(step / 11)
                        preview = hop_text[:120] + ("…" if len(hop_text) > 120 else "")
                        st.write(f"**Hop {hop_num}:** {preview}")

                    _gchain = run_chain(
                        text,
                        _gfacts.facts,
                        chain_id="game",
                        api_key=config.LLM_API_KEY,
                        base_url=config.LLM_BASE_URL,
                        model=config.HOP_MODEL,
                        temperature=config.GAME_HOP_TEMPERATURE,
                        on_hop=_on_game_hop,
                    )

                    _gstatus.update(label="Step 10 of 11: Judging facts")
                    _gprogress.progress(10 / 11)
                    _gchain = compute_similarity(_gchain)
                    _gchain = compute_floor_similarity(_gchain)
                    _gchain = judge_chain(
                        _gchain,
                        api_key=config.LLM_API_KEY,
                        base_url=config.LLM_BASE_URL,
                        judge_model=config.JUDGE_MODEL,
                    )

                    _gstatus.update(label="Step 11 of 11: Scoring")
                    _gprogress.progress(1.0)
                    _gchain = compute_survival(_gchain)

                    _hop8 = next((h for h in _gchain.hops if h.hop == config.N_HOPS), None)
                    _surv8 = (_hop8.survival or 0.0) if _hop8 else 0.0
                    _inv8 = len(_hop8.invented) if _hop8 else 0
                    _gscore = compute_game_score(_surv8, _inv8)

                    _gstatus.update(label="Done!", state="complete")

                st.session_state.game_chain = _gchain
                st.session_state.game_score = _gscore
                budget.increment_run("server")
                st.session_state["_session_runs_server"] += 1

            except ValueError as exc:
                st.session_state.game_error = str(exc)
                st.error(str(exc))
            except LLMError as exc:
                st.session_state.game_error = exc.message
                st.error(exc.message)
            finally:
                st.session_state.game_running = False

        if st.session_state.game_chain is not None:
            _gscore = st.session_state.game_score
            st.metric("Your score", _gscore, help="max(0, round(100 × survival) − 5 × invented)")
            st.caption(
                "⚠️ Chains are noisy — LLM output doesn't reproduce exactly, "
                "so your score will vary run to run."
            )
            _render_charts(st.session_state.game_chain)

            st.divider()
            _lb = _get_leaderboard()
            st.subheader("🏆 Leaderboard — top 10")
            st.caption("Resets when the app restarts — no database.")

            if not st.session_state.game_added_to_lb:
                if st.button("Add my score to the leaderboard"):
                    _lbname = st.session_state.get("game_name", "").strip() or "Anonymous"
                    _add_to_leaderboard(_lb, _lbname, _gscore)
                    st.session_state.game_added_to_lb = True
                    st.rerun()

            if _lb:
                import pandas as pd
                _lbdf = pd.DataFrame(_lb, columns=["name", "score"])
                _lbdf.index = _lbdf.index + 1
                _lbdf.index.name = "rank"
                st.dataframe(_lbdf, use_container_width=True)
            else:
                st.caption("No scores yet — be the first!")
