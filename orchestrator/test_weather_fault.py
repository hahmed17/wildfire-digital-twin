"""The weather fault is one cycle long, and the static fallback is not a wind shift."""
from orchestrator import checks

REAL_NE = {"wind_speeds": [8.0, 9.0, 10.0], "wind_directions": [60.0, 65.0, 70.0],
           "used_fallback": False}
FALLBACK = {"wind_speeds": [10.0], "wind_directions": [225.0], "used_fallback": True}
FALLBACK_NO_FLAG = {"wind_speeds": [10.0], "wind_directions": [225.0]}
REAL_SW = {"wind_speeds": [9.0], "wind_directions": [230.0], "used_fallback": False}


def test_real_to_real_shift_is_still_detected():
    assert checks.wind_shift(REAL_NE, REAL_SW) is True


def test_onto_the_fallback_is_not_a_shift():
    assert checks.wind_shift(REAL_NE, FALLBACK) is False


def test_off_the_fallback_is_not_a_shift():
    assert checks.wind_shift(FALLBACK, REAL_NE) is False


def test_fallback_recognised_without_the_flag():
    assert checks.wind_shift(REAL_NE, FALLBACK_NO_FLAG) is False
