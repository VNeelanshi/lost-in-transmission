import pytest
from tools.label import build_sample, STRATA


def _make_chain(chain_id, n_facts=6):
    facts = [{"id": f"f{i}", "text": f"Fact {i}.", "type": "entity", "anchor": None} for i in range(1, n_facts + 1)]
    hops = [{"hop": h, "text": f"Hop {h} text for {chain_id}."} for h in range(0, 9)]
    return {"id": chain_id, "facts": facts, "hops": hops}


CHAINS = [_make_chain(f"c{i}") for i in range(1, 4)]


def test_build_sample_total():
    sample = build_sample(CHAINS)
    assert len(sample) == 25


def test_build_sample_stratified():
    sample = build_sample(CHAINS)
    expected = {tuple(r): c for r, c in STRATA}
    for hop_range, expected_count in STRATA:
        in_stratum = [item for item in sample if item["hop"] in hop_range]
        assert len(in_stratum) == expected_count, (
            f"Expected {expected_count} items for hops {list(hop_range)}, got {len(in_stratum)}"
        )


def test_build_sample_deterministic():
    s1 = build_sample(CHAINS, seed=42)
    s2 = build_sample(CHAINS, seed=42)
    assert s1 == s2


def test_build_sample_different_seeds():
    s1 = build_sample(CHAINS, seed=42)
    s2 = build_sample(CHAINS, seed=99)
    assert s1 != s2


def test_build_sample_no_duplicates():
    sample = build_sample(CHAINS)
    keys = [(item["chain_id"], item["hop"], item["fact_id"]) for item in sample]
    assert len(keys) == len(set(keys))


def test_build_sample_no_hop_zero():
    sample = build_sample(CHAINS)
    assert all(item["hop"] != 0 for item in sample)


def test_build_sample_contains_required_fields():
    sample = build_sample(CHAINS)
    for item in sample:
        for field in ("chain_id", "hop", "fact_id", "fact_text", "hop_text"):
            assert field in item, f"Missing field: {field}"
