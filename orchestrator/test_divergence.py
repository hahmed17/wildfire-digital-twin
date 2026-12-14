"""Tests for the divergence invariant (checks.analysis_diverged).

The case that motivates it is Experiment 5: a language-model policy selected a
legal, evidence-consistent action at every cycle and the filter still ended 340 km
from truth with an area three orders of magnitude too large, with no guardrail
firing. The first test below is that run's shape.
"""
from __future__ import annotations

import math

import numpy as np

from orchestrator import checks


def _ring(cx: float, cy: float, radius_m: float, n_vertex: int = 20) -> np.ndarray:
    """A state vector for a circular perimeter, the shape the filter carries."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_vertex, endpoint=False)
    xy = np.c_[cx + radius_m * np.cos(ang), cy + radius_m * np.sin(ang)]
    return xy.reshape(-1, 1)


# Border 2's first cycle: 566 acres to 4,235 acres over 26.23 h, mean wind 8.8 mph.
R_INITIAL = math.sqrt(566 * 4046.86 / math.pi)
R_CYCLE1 = math.sqrt(4235 * 4046.86 / math.pi)
DT_CYCLE1 = 26.23 * 60
WIND_CYCLE1 = 8.8


def test_experiment5_divergence_is_caught():
    """340 km of centroid travel is past anything a fire could do in one cycle."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    analysis = _ring(340_000.0, 0.0, R_INITIAL * 30)   # far away and enormous
    v = checks.analysis_diverged(analysis, prior, DT_CYCLE1, WIND_CYCLE1)
    assert not v.ok
    assert "centroid" in v.reason
    assert v.centroid_move_m > v.centroid_limit_m


def test_real_growth_is_not_flagged():
    """The sevenfold growth this twin exists to track has to pass."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    analysis = _ring(1500.0, 800.0, R_CYCLE1)          # grew and drifted, plausibly
    v = checks.analysis_diverged(analysis, prior, DT_CYCLE1, WIND_CYCLE1)
    assert v.ok, v.reason
    assert 7.0 < v.area_ratio < 8.0


def test_area_blowup_alone_is_caught():
    """An analysis that stays put but inflates by orders of magnitude is still wrong."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    analysis = _ring(0.0, 0.0, R_INITIAL * 1000)
    v = checks.analysis_diverged(analysis, prior, DT_CYCLE1, WIND_CYCLE1)
    assert not v.ok
    assert "area" in v.reason


def test_area_collapse_is_caught():
    """Collapsing to a point is as impossible as exploding, and as diagnostic."""
    prior = _ring(0.0, 0.0, R_CYCLE1)
    analysis = _ring(0.0, 0.0, R_CYCLE1 / 1000)
    v = checks.analysis_diverged(analysis, prior, DT_CYCLE1, WIND_CYCLE1)
    assert not v.ok
    assert "area" in v.reason


def test_calm_wind_still_allows_the_fire_to_move():
    """The ceiling is wind-scaled but never zero, so a calm cycle is not a trap."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    analysis = _ring(5_000.0, 0.0, R_INITIAL * 1.2)
    v = checks.analysis_diverged(analysis, prior, DT_CYCLE1, wind_speed_mph=0.0)
    assert v.ok, v.reason


def test_unjudgeable_input_passes():
    """A guardrail that fires when it cannot see would discard real corrections."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    assert checks.analysis_diverged(np.zeros((4, 1)), prior, DT_CYCLE1, 8.8).ok
    assert checks.analysis_diverged(prior, None, DT_CYCLE1, 8.8).ok


def test_zero_interval_skips_the_centroid_bound():
    """With no elapsed time there is no spread budget to compare against."""
    prior = _ring(0.0, 0.0, R_INITIAL)
    analysis = _ring(50_000.0, 0.0, R_INITIAL)
    v = checks.analysis_diverged(analysis, prior, dt_minutes=0.0, wind_speed_mph=8.8)
    assert v.ok, v.reason
    assert v.centroid_move_m is None


def test_verdict_serializes_for_the_record():
    prior = _ring(0.0, 0.0, R_INITIAL)
    d = checks.analysis_diverged(_ring(0.0, 0.0, R_CYCLE1), prior,
                                 DT_CYCLE1, WIND_CYCLE1).as_dict()
    assert set(d) == {"ok", "reason", "centroid_move_m", "centroid_limit_m", "area_ratio"}
    assert d["ok"] is True
