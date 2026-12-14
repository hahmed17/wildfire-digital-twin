"""
Regression tests for the 2026-12-14 code review, patch 02.

Each test pins one defect that produced plausible-looking output while running:
nothing raised, and the numbers were wrong. No FARSITE, no network.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

# Coordinates of the Border 2 fire in EPSG:5070, so a dropped zero column matters
# exactly as much as it does on the real run.
X0, Y0 = -1_931_000.0, 1_271_000.0
N_VERTEX = 20


def _circle(r=1500.0, n=N_VERTEX, cx=X0, cy=Y0, clockwise=False):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if clockwise:
        th = -th
    xy = np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]
    return xy.reshape(-1, 1)


# ---------------------------------------------------------------------------
# 3. Observations are resampled once, from full resolution
# ---------------------------------------------------------------------------

def _border2_event(i=1):
    from orchestrator.replay import OBS_TIMESTAMPS, PERIMETER_FILE, SELECTED_IDX
    from orchestrator.state import ObservationEvent
    from pathlib import Path
    if not Path(PERIMETER_FILE).exists():
        pytest.skip("Border 2 perimeters not present")
    t = OBS_TIMESTAMPS[i]
    return ObservationEvent(obs_time=t, arrival_time=t, source="mapped_perimeter",
                            path=PERIMETER_FILE, feature_id=str(SELECTED_IDX[i]))


def test_load_observation_full_resolution_matches_notebook_path():
    import geopandas as gpd
    from geometry import align_states, geom_to_state, state_to_geom, validate_geom
    from orchestrator import adapter

    ev = _border2_event(1)
    full = adapter.load_observation(ev, n_vertex=None)
    assert len(full) > 2 * N_VERTEX                      # not pre-resampled

    gdf = gpd.read_file(ev.path).to_crs(5070)
    nb = geom_to_state(validate_geom(gdf.geometry.iloc[int(ev.feature_id)]))
    a, _ = align_states([full, full], vertex_count=N_VERTEX)
    b, _ = align_states([nb, nb], vertex_count=N_VERTEX)
    ga, gb = state_to_geom(a), state_to_geom(b)
    assert ga.intersection(gb).area / ga.union(gb).area > 0.999


# ---------------------------------------------------------------------------
# 4. The update continues the forecast's random stream
# ---------------------------------------------------------------------------

def test_update_restores_rng_from_forecast(tmp_path, monkeypatch):
    from orchestrator import adapter, steps
    from orchestrator.state import AssimilationDecision, ForecastPlan, ObservationEvent

    state_path = tmp_path / "state.npz"
    prior = _circle()
    adapter.save_state(state_path, prior, 1000.0 * np.eye(2 * N_VERTEX),
                       np.random.default_rng(0))

    advanced = np.random.default_rng(0)
    advanced.normal(size=1000)                           # what the forecast consumed
    expected = advanced.bit_generator.state

    ens_path = tmp_path / "step01.npz"
    Z = prior + np.random.default_rng(3).normal(0, 100, size=(2 * N_VERTEX, 8))
    np.savez(ens_path, zkphat_ensemble=Z, xkhat_ensemble=Z, ykhat_ensemble=Z,
             zero_samples=np.array([], dtype=int), wind_speeds=np.full(8, 5.0),
             wind_directions=np.full(8, 90.0), ensemble_size=8, resolution_m=150,
             workers=1, aligned_obs=prior, aligned_prior=prior)

    seen = {}

    def fake_update(*, rng, prior_state, prior_cov_X, **kw):
        seen["state"] = rng.bit_generator.state
        return prior_state, prior_cov_X

    monkeypatch.setattr(adapter, "enkf_update", fake_update)

    t = datetime(2025, 1, 24, tzinfo=timezone.utc)
    st = {"assim_verdict": AssimilationDecision(action="assimilate", vsize_m=300.0),
          "ensemble_path": str(ens_path), "state_path": str(state_path), "step": 1,
          "current": ObservationEvent(obs_time=t, arrival_time=t,
                                      source="mapped_perimeter", path="x"),
          "plan": ForecastPlan(ensemble_size=8, resolution_m=150, workers=1),
          "cache": {"rng_state": expected, "run_dir": str(tmp_path)}}
    steps.apply_assimilation(st, n_vertex=N_VERTEX)
    assert seen["state"] == expected
