"""Unit tests for M5 game score formula and cap logic. No network calls."""
import pytest

from lit.budget import server_cap_error
from lit.metrics import compute_game_score


# ---------------------------------------------------------------------------
# compute_game_score
# ---------------------------------------------------------------------------

def test_score_perfect():
    assert compute_game_score(1.0, 0) == 100


def test_score_zero_survival():
    assert compute_game_score(0.0, 0) == 0


def test_score_with_invented():
    # round(100 * 0.75) = 75, 75 - 5*3 = 60
    assert compute_game_score(0.75, 3) == 60


def test_score_floor_at_zero():
    # round(100 * 0.1) = 10, 10 - 5*10 = -40 → 0
    assert compute_game_score(0.1, 10) == 0


def test_score_rounding():
    # round(100 * 0.333) = round(33.3) = 33
    assert compute_game_score(0.333, 0) == 33


def test_score_half_survival_no_invented():
    assert compute_game_score(0.5, 0) == 50


def test_score_invented_only_penalty():
    # round(100 * 1.0) = 100, 100 - 5*20 = 0
    assert compute_game_score(1.0, 20) == 0


# ---------------------------------------------------------------------------
# server_cap_error
# ---------------------------------------------------------------------------

def test_cap_no_error_under_both():
    assert server_cap_error(2, 3, 0, 15) is None


def test_cap_session_exactly_at_cap():
    msg = server_cap_error(3, 3, 0, 15)
    assert msg is not None
    assert "3" in msg


def test_cap_session_over_cap():
    msg = server_cap_error(5, 3, 0, 15)
    assert msg is not None


def test_cap_daily_exactly_at_cap():
    msg = server_cap_error(0, 3, 15, 15)
    assert msg is not None
    assert "tomorrow" in msg.lower()


def test_cap_daily_over_cap():
    msg = server_cap_error(0, 3, 20, 15)
    assert msg is not None
    assert "tomorrow" in msg.lower()


def test_cap_session_checked_before_daily():
    # Both exceeded — session error should be returned first.
    msg = server_cap_error(3, 3, 15, 15)
    assert msg is not None
    # Daily message contains "Daily"; session message does not.
    assert "Daily" not in msg


def test_cap_daily_zero_runs_no_error():
    assert server_cap_error(0, 3, 0, 15) is None
