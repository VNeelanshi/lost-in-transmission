import json
from pathlib import Path

import pytest

SAMPLES_PATH = Path(__file__).parent.parent / "data" / "samples.json"


def test_samples_word_count():
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    assert len(samples) == 5, f"Expected 5 samples, got {len(samples)}"
    for s in samples:
        wc = len(s["text"].split())
        assert 30 <= wc <= 80, (
            f"Sample '{s['title']}' has {wc} words — must be 30–80"
        )


def test_funfacts_no_empty():
    from lit.funfacts import FUNFACTS

    assert FUNFACTS, "FUNFACTS list is empty"
    for i, fact in enumerate(FUNFACTS):
        assert fact.strip(), f"FUNFACTS[{i}] is empty or whitespace-only"
