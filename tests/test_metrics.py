import pytest
from sklearn.metrics import cohen_kappa_score

from lit.metrics import _normalize, anchor_match, compute_survival, gap_flag
from lit.schemas import Chain, Fact, HopResult


# ---------------------------------------------------------------------------
# _normalize
# ---------------------------------------------------------------------------

def test_normalize_lowercases():
    assert _normalize("Hello World") == "hello world"


def test_normalize_strips_commas():
    assert _normalize("1,200-seat") == "1200-seat"


def test_normalize_collapses_whitespace():
    assert _normalize("  a   b  ") == "a b"


def test_normalize_combined():
    assert _normalize("26,000  Tons") == "26000 tons"


# ---------------------------------------------------------------------------
# anchor_match
# ---------------------------------------------------------------------------

def test_anchor_match_found():
    assert anchor_match("729-foot", "a giant 729-foot ore ship")


def test_anchor_match_case_insensitive():
    assert anchor_match("November 10, 1975", "on november 10 1975 during a storm")


def test_anchor_match_comma_normalization():
    # "1,200-seat" → "1200-seat"; hop has "1200-seat amphitheater"
    assert anchor_match("1,200-seat", "a 1200-seat amphitheater was planned")


def test_anchor_match_not_found():
    assert not anchor_match("729-foot", "a massive ore carrier of unknown length")


def test_anchor_match_rephrased_number_fails():
    # Strict: "forty-two" does not match anchor "42"
    assert not anchor_match("42", "forty-two crew members boarded")


# ---------------------------------------------------------------------------
# gap_flag
# ---------------------------------------------------------------------------

def _hop(sim: float | None, surv: float | None) -> HopResult:
    return HopResult(hop=1, text="x", similarity=sim, survival=surv)


def test_gap_flag_true():
    assert gap_flag(_hop(0.85, 0.40), sim_min=0.80, surv_max=0.50)


def test_gap_flag_false_high_survival():
    assert not gap_flag(_hop(0.85, 0.80), sim_min=0.80, surv_max=0.50)


def test_gap_flag_false_low_similarity():
    assert not gap_flag(_hop(0.60, 0.20), sim_min=0.80, surv_max=0.50)


def test_gap_flag_boundary_sim_equal():
    # sim == sim_min is a hit
    assert gap_flag(_hop(0.80, 0.30), sim_min=0.80, surv_max=0.50)


def test_gap_flag_boundary_surv_equal():
    # surv == surv_max is a hit
    assert gap_flag(_hop(0.90, 0.50), sim_min=0.80, surv_max=0.50)


def test_gap_flag_none_similarity():
    assert not gap_flag(_hop(None, 0.30), sim_min=0.80, surv_max=0.50)


def test_gap_flag_none_survival():
    assert not gap_flag(_hop(0.90, None), sim_min=0.80, surv_max=0.50)


# ---------------------------------------------------------------------------
# compute_survival
# ---------------------------------------------------------------------------

def _make_chain(verdicts: dict[str, str], hop_text: str = "some text") -> Chain:
    facts = [
        Fact(id="f1", text="Fact one.", type="number", anchor="42"),
        Fact(id="f2", text="Fact two.", type="entity", anchor="Alice"),
        Fact(id="f3", text="Fact three.", type="relation", anchor=None),
        Fact(id="f4", text="Fact four.", type="cause", anchor=None),
    ]
    hops = [
        HopResult(hop=0, text="original", similarity=1.0, survival=1.0),
        HopResult(hop=1, text=hop_text, verdicts=verdicts),
    ]
    return Chain(id="test", original="original", facts=facts, hops=hops)


def test_compute_survival_all_preserved():
    verdicts = {"f1": "preserved", "f2": "preserved", "f3": "preserved", "f4": "preserved"}
    chain = compute_survival(_make_chain(verdicts))
    assert chain.hops[1].survival == pytest.approx(1.0)


def test_compute_survival_none_preserved():
    verdicts = {"f1": "lost", "f2": "lost", "f3": "lost", "f4": "lost"}
    chain = compute_survival(_make_chain(verdicts))
    assert chain.hops[1].survival == pytest.approx(0.0)


def test_compute_survival_partial():
    verdicts = {"f1": "preserved", "f2": "distorted", "f3": "lost", "f4": "preserved"}
    chain = compute_survival(_make_chain(verdicts))
    assert chain.hops[1].survival == pytest.approx(2 / 4)


def test_compute_survival_hop0_always_one():
    chain = compute_survival(_make_chain({}))
    assert chain.hops[0].survival == pytest.approx(1.0)
    assert chain.hops[0].anchor_survival == pytest.approx(1.0)


def test_compute_survival_anchor_found():
    # hop text contains both anchors "42" and "alice"
    chain = compute_survival(_make_chain({}, hop_text="alice answered 42 questions"))
    # 2 anchored facts (f1, f2); both anchors present
    assert chain.hops[1].anchor_survival == pytest.approx(1.0)


def test_compute_survival_anchor_missing():
    # hop text contains neither "42" nor "alice"
    chain = compute_survival(_make_chain({}, hop_text="someone answered many questions"))
    assert chain.hops[1].anchor_survival == pytest.approx(0.0)


def test_compute_survival_no_verdicts_gives_none():
    chain = compute_survival(_make_chain({}))
    assert chain.hops[1].survival is None


# ---------------------------------------------------------------------------
# Cohen's kappa sanity (uses sklearn but tests our expected inputs/outputs)
# ---------------------------------------------------------------------------

CLASSES = ["preserved", "distorted", "lost"]


def test_kappa_perfect_agreement():
    labels = ["preserved", "distorted", "lost", "preserved", "preserved"]
    kappa = cohen_kappa_score(labels, labels, labels=CLASSES)
    assert kappa == pytest.approx(1.0)


def test_kappa_systematic_inversion_negative():
    # Perfect anti-correlation between two equally-frequent classes → kappa = -1
    true = ["preserved", "preserved", "lost", "lost"]
    pred = ["lost", "lost", "preserved", "preserved"]
    kappa = cohen_kappa_score(true, pred, labels=CLASSES)
    assert kappa == pytest.approx(-1.0)


def test_kappa_range():
    true = ["preserved", "distorted", "lost", "preserved", "distorted"]
    pred = ["preserved", "preserved", "lost", "distorted", "distorted"]
    kappa = cohen_kappa_score(true, pred, labels=CLASSES)
    assert -1.0 <= kappa <= 1.0
