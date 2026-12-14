import numpy as np
import pytest

from lit.embed import cosine_sim


def test_cosine_sim_identical():
    v = np.array([1.0, 0.0, 0.0])
    assert cosine_sim(v, v) == pytest.approx(1.0)


def test_cosine_sim_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_sim(a, b) == pytest.approx(0.0)


def test_cosine_sim_opposite():
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])
    assert cosine_sim(a, b) == pytest.approx(-1.0)


def test_cosine_sim_zero_norm():
    z = np.array([0.0, 0.0])
    v = np.array([1.0, 0.0])
    assert cosine_sim(z, v) == 0.0
    assert cosine_sim(v, z) == 0.0
    assert cosine_sim(z, z) == 0.0


def test_cosine_sim_non_unit():
    a = np.array([3.0, 0.0])
    b = np.array([5.0, 0.0])
    assert cosine_sim(a, b) == pytest.approx(1.0)
