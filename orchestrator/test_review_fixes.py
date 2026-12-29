"""
Regression tests for the 2026-12-14 code review (patches 01-05 and 07),
in one file. Sections are numbered by the review item they pin.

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
# 1. Inflation must be centred on the valid members only
# ---------------------------------------------------------------------------

def test_inflation_ignores_failed_members():
    from orchestrator.adapter import inflate_ensemble

    rng = np.random.default_rng(0)
    Z = _circle() + rng.normal(0, 200, size=(2 * N_VERTEX, 300))
    failed = rng.choice(300, 52, replace=False)
    Z[:, failed] = 0.0
    valid = np.setdiff1d(np.arange(300), failed)

    out = inflate_ensemble(Z, failed, 1.4)

    # The valid members' mean must not move: inflation widens, it never translates.
    shift = np.abs(out[:, valid].mean(axis=1) - Z[:, valid].mean(axis=1)).max()
    assert shift < 1e-6
    # ...and the spread grows by exactly the factor.
    s0 = (Z[:, valid] - Z[:, valid].mean(axis=1, keepdims=True)).std()
    s1 = (out[:, valid] - out[:, valid].mean(axis=1, keepdims=True)).std()
    assert s1 / s0 == pytest.approx(1.4, rel=1e-9)
    # Failed columns are left alone.
    assert np.all(out[:, failed] == 0.0)


# ---------------------------------------------------------------------------
# 2. The innovation must use the aligned observation and valid members only
# ---------------------------------------------------------------------------

def test_innovation_uses_saved_aligned_obs_and_masks_failures(tmp_path):
    from orchestrator import checks
    from orchestrator.agents.assimilation import default_load_ensemble

    rng = np.random.default_rng(1)
    obs = _circle()
    Z = obs + rng.normal(0, 150, size=(2 * N_VERTEX, 8))
    Z[:, [2, 5]] = 0.0                                    # two failed members
    path = tmp_path / "step02.npz"
    np.savez(path, zkphat_ensemble=Z, zero_samples=np.array([2, 5]),
             aligned_obs=obs)

    forecast, obs_vec = default_load_ensemble({"ensemble_path": str(path),
                                               "current": None})
    assert forecast.shape[1] == 6                         # failed members dropped
    assert np.allclose(obs_vec, obs)                      # the saved, aligned pair
    # A forecast centred on the observation is not surprising.
    assert checks.normalized_innovation(forecast, obs_vec, 200.0) < 1.0


def test_reversed_observation_would_look_surprising():
    """Documents why alignment matters: the same perimeter stored clockwise."""
    from orchestrator import checks

    rng = np.random.default_rng(2)
    obs_ccw = _circle()
    obs_cw = _circle(clockwise=True)
    Z = obs_ccw + rng.normal(0, 150, size=(2 * N_VERTEX, 8))
    assert checks.normalized_innovation(Z, obs_ccw, 200.0) < 1.0
    assert checks.normalized_innovation(Z, obs_cw, 200.0) > 2.0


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


# ---------------------------------------------------------------------------
# 5. The EnKF gain is K = P (P + R)^-1, with R counted once
# ---------------------------------------------------------------------------

def test_enkf_mean_matches_state_space_kalman_gain():
    import enkf
    from geometry import align_states

    rng = np.random.default_rng(4)
    n, Ne, vsize = 2 * N_VERTEX, 120, 300.0
    prior = _circle(1500.0)
    obs = _circle(1800.0)
    Z = prior + rng.normal(0, 400, size=(n, Ne))
    ens = {"zkphat_ensemble": Z, "xkhat_ensemble": Z, "zero_samples": []}

    out = enkf.enkf_update(ens, prior, obs, 1000.0 * np.eye(n), n, n, N_VERTEX, Ne,
                           np.random.default_rng(5), vsize=vsize, wsize=0.0)
    analysis_mean = out["xkphat_ensemble"].mean(axis=1, keepdims=True)

    yk = align_states([prior, obs], vertex_count=N_VERTEX)[1]
    zm = Z.mean(axis=1, keepdims=True)
    P = (Z - zm) @ (Z - zm).T / (Ne - 1)
    K = P @ np.linalg.inv(P + vsize ** 2 * np.eye(n))
    expected = zm + K @ (yk - zm)

    assert np.abs(analysis_mean - expected).max() < 1e-3


# ---------------------------------------------------------------------------
# 6. FARSITE inputs and output parsing
# ---------------------------------------------------------------------------

def test_farsite_constants_come_from_config():
    import config
    import farsite

    assert farsite.FARSITE_SPOT_PROBABILITY == config.FARSITE_SPOT_PROBABILITY
    assert farsite.FUEL_MOISTURES_DATA == config.FUEL_MOISTURES_DATA
    assert farsite.DEFAULT_HUMIDITY == config.DEFAULT_HUMIDITY
    assert farsite.DEFAULT_HUMIDITY >= 1, "RAWS humidity is percent, not a fraction"


def test_orchestrator_humidity_is_percent():
    from orchestrator import adapter, replay
    assert adapter.FARSITE_PARAMS["humidity"] >= 1
    assert replay.FARSITE_PARAMS["humidity"] >= 1


def test_output_geom_takes_largest_polygon_over_all_features(tmp_path):
    import geopandas as gpd
    import farsite
    from shapely.geometry import MultiLineString, Point

    spot = Point(X0 + 5000, Y0).buffer(100)             # spot fire, written first
    early = Point(X0, Y0).buffer(800)                    # earlier timestep
    final = Point(X0, Y0).buffer(1500)                   # final perimeter, as lines
    ring = list(final.exterior.coords)
    half = len(ring) // 2
    lines = MultiLineString([ring[:half + 1], ring[half:]])
    gpd.GeoDataFrame(geometry=[spot.exterior, early.exterior, lines],
                     crs="EPSG:5070").to_file(tmp_path / "x_out_Perimeters.shp")

    f = farsite.Farsite.__new__(farsite.Farsite)
    f.outpath = str(tmp_path / "x_out")
    out = f.output_geom()
    assert out is not None
    assert out.area == pytest.approx(final.area, rel=1e-3)


def test_output_geom_takes_end_of_run_perimeter(tmp_path):
    """FARSITE writes a perimeter at each clock-aligned timestep it crosses; only
    the last one (largest Elapsed_Mi) is the end of the sub-step. Here the
    intermediate one is written first, as on Border 2."""
    import geopandas as gpd
    import farsite
    from shapely.geometry import LineString, Point

    mid = Point(X0, Y0).buffer(1400)
    end = Point(X0, Y0).buffer(1500)
    gpd.GeoDataFrame(
        {"Fire_Type": ["Expanding Fire"] * 2, "Elapsed_Mi": [8.0, 30.0]},
        geometry=[LineString(mid.exterior.coords), LineString(end.exterior.coords)],
        crs="EPSG:5070").to_file(tmp_path / "x_out_Perimeters.shp")

    f = farsite.Farsite.__new__(farsite.Farsite)
    f.outpath = str(tmp_path / "x_out")
    assert f.output_geom().area == pytest.approx(end.area, rel=1e-3)


def test_output_geom_closes_perimeter_cut_at_landscape_edge(tmp_path):
    """A fire that reaches the landscape edge comes back as an open line. It must
    still give a polygon (closed, as the old parser did), not a failed member."""
    import geopandas as gpd
    import farsite
    from shapely.geometry import LineString, Point

    ring = list(Point(X0, Y0).buffer(1500).exterior.coords)
    open_line = LineString(ring[:-8])                     # gap where the edge cut it
    gpd.GeoDataFrame({"Fire_Type": ["Expanding Fire"], "Elapsed_Mi": [30.0]},
                     geometry=[open_line], crs="EPSG:5070"
                     ).to_file(tmp_path / "x_out_Perimeters.shp")

    f = farsite.Farsite.__new__(farsite.Farsite)
    f.outpath = str(tmp_path / "x_out")
    out = f.output_geom()
    assert out is not None and out.is_valid
    assert out.area > 0.9 * Point(X0, Y0).buffer(1500).area


# ---------------------------------------------------------------------------
# 7-11. Medium fixes
# ---------------------------------------------------------------------------

def test_streak_requires_same_direction_and_one_threshold():
    from orchestrator import checks, metrics
    from orchestrator.agents import assimilation

    assert metrics.DISAGREEMENT_THRESHOLD == checks.DISAGREEMENT_THRESHOLD
    assert assimilation.SURPRISE_THRESHOLD == checks.DISAGREEMENT_THRESHOLD
    assert checks.consecutive_same_direction([2.5, 3.0, 4.0]) == 3
    assert checks.consecutive_same_direction([2.5, -3.0, 4.0]) == 1   # alternating
    assert checks.consecutive_same_direction([-2.5, -3.0]) == 2
    assert checks.consecutive_same_direction([3.0, 1.8]) == 0         # below threshold


def test_innovation_direction_is_sign_of_area_miss():
    from orchestrator import checks
    Z = np.repeat(_circle(1000.0), 4, axis=1)
    assert checks.innovation_direction(Z, _circle(1500.0)) == 1        # under-predicted
    assert checks.innovation_direction(Z, _circle(500.0)) == -1        # over-predicted


def test_divergence_check_uses_seed_time_on_first_cycle():
    from orchestrator import steps
    from orchestrator.state import ObservationEvent

    t0 = datetime(2025, 1, 23, 18, 22, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=26)
    prior = _circle(1000.0)
    far = _circle(1000.0, cx=X0 + 2_000_000.0)             # 2,000 km away
    st = {"current": ObservationEvent(obs_time=t1, arrival_time=t1,
                                      source="mapped_perimeter", path="x"),
          "cache": {"seed_obs_time": t0.isoformat()}}       # no analysis_time yet
    data = {"wind_speeds": np.full(4, 5.0)}

    class _D(dict):
        files = ["wind_speeds"]

    verdict = steps._divergence_check(st, _D(data), far, prior)
    assert verdict.centroid_move_m is not None, "centroid test must run on cycle 1"
    assert not verdict.ok


def test_forecast_keeps_prior_ordering(tmp_path, monkeypatch):
    """The prior is the alignment reference, so its vertex order (which X follows)
    is not rolled to match the observation."""
    from geometry import align_states

    prior = _circle(1000.0)
    obs = np.roll(_circle(1200.0, clockwise=True).reshape(-1, 2), 7, axis=0).reshape(-1, 1)
    p_al, o_al = align_states([prior, obs], vertex_count=N_VERTEX)
    # vertex 0 of the prior stays where it was
    assert np.allclose(p_al[:2], prior[:2], atol=1.0)
    # and the observation now runs in the same direction, starting near it
    assert np.hypot(*(o_al[:2] - p_al[:2]).ravel()) < 400.0


# ---------------------------------------------------------------------------
# 08. FARSITE scratch directory from WDT_FARSITE_TMP, landscape cached there
# ---------------------------------------------------------------------------

def _farsite_tmp_dir_in_fresh_process(env_value):
    """FARSITE_TMP_DIR is read at import, so check it in a fresh interpreter."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "WDT_FARSITE_TMP"}
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    if env_value is not None:
        env["WDT_FARSITE_TMP"] = env_value
    out = subprocess.run([sys.executable, "-c",
                          "import farsite; print(farsite.FARSITE_TMP_DIR)"],
                         capture_output=True, text=True, env=env, cwd=root, check=True)
    return Path(out.stdout.strip().splitlines()[-1]), root


def test_farsite_tmp_dir_follows_environment(tmp_path):
    got, _ = _farsite_tmp_dir_in_fresh_process(str(tmp_path / "scratch"))
    assert got == tmp_path / "scratch"


def test_farsite_tmp_dir_defaults_to_src_tmp():
    got, root = _farsite_tmp_dir_in_fresh_process(None)
    assert got == root / "src" / "tmp"


def test_landscape_is_cached_once_in_scratch(tmp_path, monkeypatch):
    import farsite

    src = tmp_path / "landscape.lcp"
    src.write_bytes(b"LCP" * 1000)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(farsite, "FARSITE_TMP_DIR", scratch)

    monkeypatch.delenv("WDT_FARSITE_TMP", raising=False)
    assert farsite._local_lcp(str(src)) == str(src)      # no override: untouched

    monkeypatch.setenv("WDT_FARSITE_TMP", str(scratch))
    first = farsite._local_lcp(str(src))
    second = farsite._local_lcp(str(src))
    assert first == second and first.startswith(str(scratch / "lcp_cache"))
    assert open(first, "rb").read() == src.read_bytes()
    assert not list((scratch / "lcp_cache").glob(".*.part"))   # no partial left
