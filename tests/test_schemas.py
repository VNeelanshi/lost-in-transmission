import pytest
from pydantic import ValidationError

from lit.schemas import Chain, Fact, FactList, HopResult


def _make_fact(n: int) -> Fact:
    return Fact(id=f"f{n}", text=f"Fact number {n}.", type="entity")


def test_factlist_too_few():
    with pytest.raises(ValidationError):
        FactList(facts=[_make_fact(i) for i in range(1, 5)])  # 4 < min 5


def test_factlist_too_many():
    with pytest.raises(ValidationError):
        FactList(facts=[_make_fact(i) for i in range(1, 10)])  # 9 > max 8


def test_factlist_at_min():
    fl = FactList(facts=[_make_fact(i) for i in range(1, 6)])
    assert len(fl.facts) == 5


def test_factlist_at_max():
    fl = FactList(facts=[_make_fact(i) for i in range(1, 9)])
    assert len(fl.facts) == 8


@pytest.mark.parametrize("fact_type", ["number", "entity", "relation", "cause"])
def test_fact_valid_types(fact_type):
    f = Fact(id="f1", text="Some claim.", type=fact_type)
    assert f.type == fact_type


def test_fact_invalid_type():
    with pytest.raises(ValidationError):
        Fact(id="f1", text="Some claim.", type="opinion")


def test_fact_anchor_optional():
    f = Fact(id="f1", text="Claim.", type="number", anchor="42")
    assert f.anchor == "42"
    f2 = Fact(id="f2", text="Claim.", type="relation")
    assert f2.anchor is None


def test_chain_round_trip():
    facts = [_make_fact(i) for i in range(1, 6)]
    hops = [HopResult(hop=0, text="original", similarity=1.0, survival=1.0)]
    chain = Chain(id="test", original="original", facts=facts, hops=hops)
    dumped = chain.model_dump_json()
    restored = Chain.model_validate_json(dumped)
    assert restored.id == chain.id
    assert len(restored.facts) == 5
    assert restored.hops[0].similarity == 1.0
