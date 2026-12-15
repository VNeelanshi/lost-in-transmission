import numpy as np
from fastembed import TextEmbedding

_cache: dict[str, np.ndarray] = {}


def _make_model() -> TextEmbedding:
    return TextEmbedding("BAAI/bge-small-en-v1.5")


try:
    import streamlit as st

    _get_model = st.cache_resource(_make_model)
except ImportError:
    _fallback: list[TextEmbedding] = []

    def _get_model() -> TextEmbedding:  # type: ignore[misc]
        if not _fallback:
            _fallback.append(_make_model())
        return _fallback[0]


def embed(text: str) -> np.ndarray:
    if text in _cache:
        return _cache[text].copy()
    model = _get_model()
    vectors = list(model.embed([text]))
    vec = np.array(vectors[0], dtype=np.float32)
    _cache[text] = vec
    return vec.copy()


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / norm)
