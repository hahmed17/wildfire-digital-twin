"""enkf.step starts FARSITE at the beginning of the forecast interval when told to."""
import datetime as dt
import numpy as np
import enkf


def _capture(monkeypatch):
    seen = {}

    def fake_run_ensemble(**kw):
        seen["observation_time"] = kw["observation_time"]
        n = kw["n_samples"]; m = 2 * kw["n_vertex"]
        z = np.zeros((m, n))
        return dict(xkhat_ensemble=z, zkphat_ensemble=z, ykhat_ensemble=z,
                    zero_samples=[], member_results=[])

    def fake_update(**kw):
        return dict(adjusted_state=np.zeros((2 * kw["n_vertex"], 1)),
                    X=np.eye(2 * kw["n_vertex"]))

    monkeypatch.setattr(enkf, "run_ensemble", fake_run_ensemble)
    monkeypatch.setattr(enkf, "enkf_update", fake_update)
    return seen


def _call(start_time=None):
    t_start = dt.datetime(2025, 1, 23, 18, 22)
    t_end = t_start + dt.timedelta(hours=26, minutes=14)
    kw = dict(t=0, initial_state=np.zeros((40, 1)), observation_state=np.zeros((40, 1)),
              observation_time=t_end, X=np.eye(40), n_vertex=20, n_samples=3,
              rng=np.random.default_rng(0), sampled_wslst=[1, 1, 1], sampled_wdlst=[0, 0, 0],
              dt=t_end - t_start, vsize=300.0, wsize=100.0, dist_res=150, perim_res=150,
              lcppath="x.lcp")
    if start_time is not None:
        kw["start_time"] = start_time
    enkf.step(**kw)
    return t_start, t_end


def test_members_start_at_start_time(monkeypatch):
    seen = _capture(monkeypatch)
    t_start, _ = _call(start_time=dt.datetime(2025, 1, 23, 18, 22))
    assert seen["observation_time"] == t_start


def test_without_start_time_behaviour_is_unchanged(monkeypatch):
    seen = _capture(monkeypatch)
    _, t_end = _call()
    assert seen["observation_time"] == t_end
