from lit import config
from lit import embed as embed_mod
from lit.schemas import Chain, HopResult

FLOOR_TEXT = (
    "Every morning, fresh bread arrives at the local bakery before the shop opens, "
    "filling the air with a warm, yeasty scent that draws neighbors from several blocks away."
)


# ---------------------------------------------------------------------------
# Embedding-based similarity
# ---------------------------------------------------------------------------

def compute_similarity(chain: Chain) -> Chain:
    orig_vec = embed_mod.embed(chain.original)
    hops = []
    for hop in chain.hops:
        if hop.hop == 0:
            hops.append(hop.model_copy(update={"similarity": 1.0}))
        else:
            vec = embed_mod.embed(hop.text)
            sim = embed_mod.cosine_sim(orig_vec, vec)
            hops.append(hop.model_copy(update={"similarity": sim}))
    return chain.model_copy(update={"hops": hops})


def compute_floor_similarity(chain: Chain) -> Chain:
    orig_vec = embed_mod.embed(chain.original)
    floor_vec = embed_mod.embed(FLOOR_TEXT)
    floor_sim = embed_mod.cosine_sim(orig_vec, floor_vec)
    return chain.model_copy(update={"floor_similarity": floor_sim})


# ---------------------------------------------------------------------------
# Anchor matching (strict substring, normalized)
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Lowercase, strip commas, collapse whitespace."""
    text = text.lower().replace(",", "")
    return " ".join(text.split())


def anchor_match(anchor: str, hop_text: str) -> bool:
    """True if the normalized anchor is a substring of the normalized hop text."""
    return _normalize(anchor) in _normalize(hop_text)


# ---------------------------------------------------------------------------
# Survival metrics (derived from judge verdicts + anchor matching)
# ---------------------------------------------------------------------------

def compute_survival(chain: Chain) -> Chain:
    """
    Fill survival (from judge verdicts) and anchor_survival (from text matching)
    for every hop in the chain.
    """
    n_facts = len(chain.facts)
    anchored = [f for f in chain.facts if f.anchor is not None]
    hops = []
    for hop in chain.hops:
        if hop.hop == 0:
            a_surv = 1.0 if anchored else None
            hops.append(hop.model_copy(update={"survival": 1.0, "anchor_survival": a_surv}))
        else:
            if hop.verdicts:
                preserved = sum(1 for v in hop.verdicts.values() if v == "preserved")
                surv: float | None = preserved / n_facts if n_facts > 0 else 0.0
            else:
                surv = None
            if anchored:
                hits = sum(1 for f in anchored if anchor_match(f.anchor, hop.text))
                a_surv = hits / len(anchored)
            else:
                a_surv = None
            hops.append(hop.model_copy(update={"survival": surv, "anchor_survival": a_surv}))
    return chain.model_copy(update={"hops": hops})


# ---------------------------------------------------------------------------
# Gap flag
# ---------------------------------------------------------------------------

def compute_game_score(survival: float, invented_count: int) -> int:
    """Score = max(0, round(100 * survival) - 5 * invented_count)."""
    return max(0, round(100 * survival) - 5 * invented_count)


def gap_flag(
    hop: HopResult,
    *,
    sim_min: float | None = None,
    surv_max: float | None = None,
) -> bool:
    """True when similarity >= sim_min AND survival <= surv_max (the interesting gap)."""
    if sim_min is None:
        sim_min = config.GAP_SIM_MIN
    if surv_max is None:
        surv_max = config.GAP_SURV_MAX
    if hop.similarity is None or hop.survival is None:
        return False
    return hop.similarity >= sim_min and hop.survival <= surv_max
