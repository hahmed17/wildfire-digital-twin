"""
E0 -- offline re-analysis of cycle 1. Needs no FARSITE runs.

    python tools/e0_offline_reanalysis.py \
        --fixed-run outputs/Border_2_Orchestrator/fixed_clean_510918dc \
        --baseline-pkl outputs/Border_2_Real/Border_2_Real_enkf_results.pkl

What it answers
---------------
After the checkpoint fix, cycle 1 still differed: baseline IoU 0.660 against fixed
0.552, a 0.108 gap, with the two forecasts agreeing to within 2%. That puts the
gap in the update. Three code differences live there, and each can be switched
on or off offline, because both forecast ensembles are already on disk:

    F  forecast   baseline (notebook pickle)  | fixed (orchestrator ensembles/step01.npz)
    O  obs path   single  (notebook: full-res perimeter aligned to 20 vertices once)
                  double  (old orchestrator: resampled to 20, then resampled again)
    R  rng        continued (the notebook's stream, still running after the forecast)
                  fresh     (old orchestrator: reloaded at its pre-forecast state)
    G  gain       old (R counted twice, Q left out) | new (patch 03)

The update is rerun for every combination and scored against truth. It is also
rerun with --seeds other random streams, which gives the spread the update's own
noise produces. That spread is the yardstick: a factor matters only if switching
it moves IoU by more than this.

Checks (printed first; if one fails, do not trust the rest):
  * baseline, single, continued, old  must reproduce the pickle's xkphat_ensemble
  * fixed, double, fresh, old         must reproduce the arm's cycle-1 analysis
                                       area (metrics.json) and its published IoU

Outputs go to outputs/e0_offline/: every row (e0_rows.csv), the seed summary
(e0_seed_summary.csv) and a readable report (e0_report.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import orchestrator  # noqa: F401  -- puts src/ on sys.path
import enkf
from geometry import (align_states, geom_to_state, resample_state_to_vertex_count,
                      state_to_geom, validate_geom)
from orchestrator import metrics, replay

N_VERTEX = 20
N_STATES = 2 * N_VERTEX
SEED = 1234                 # notebook RANDOM_SEED == run_arms SEED
VSIZE, WSIZE = 300.0, 100.0 # baseline / FixedPolicy noise
ACRE = 4046.86


# ---------------------------------------------------------------------------
# The update as it was before patch 03 (verbatim from b44695f, prints removed)
# ---------------------------------------------------------------------------
def enkf_update_old(
    ensemble,         # dict returned by run_ensemble
    initial_state,    # (2*n_vertex, 1) — used for obs alignment
    observation_state,
    X,                # (n_states, n_states) prior covariance
    n_states,
    n_output,
    n_vertex,
    n_samples,
    rng,
    vsize,            # observation noise std (m)
    wsize,            # model noise std (m)
):
    """
    Pure EnKF analysis step. No FARSITE calls.

    Args:
        ensemble:          Output dict from run_ensemble
        initial_state:     (2*n_vertex, 1) prior mean
        observation_state: (2*n_vertex, 1) observed perimeter
        X:                 (n_states, n_states) prior covariance matrix
        n_states:          State dimension (2 * n_vertex)
        n_output:          Output dimension (equals n_states)
        n_vertex:          Number of perimeter vertices
        n_samples:         Number of ensemble members
        rng:               Numpy RNG (for obs noise)
        vsize:             Observation noise std (m)
        wsize:             Model noise std (m)

    Returns:
        dict with keys:
            adjusted_state   (n_states, 1) – analysis mean
            X                (n_states, n_states) – updated covariance
            xkphat_ensemble  (n_states, n_samples) – analysis ensemble
            zkphat_ensemble  (n_states, n_samples) – forecast ensemble (passthrough)
            xkhat_ensemble   (n_states, n_samples) – prior ensemble (passthrough)
            ykhat_ensemble   (n_output, n_samples) – predicted obs ensemble
    """
    initial_state     = np.asarray(initial_state).reshape(-1, 1)
    observation_state = np.asarray(observation_state).reshape(-1, 1)
    initial_state     = resample_state_to_vertex_count(initial_state, n_vertex)
    observation_state = resample_state_to_vertex_count(observation_state, n_vertex)
    n_states = 2 * n_vertex
    n_output = n_states

    if isinstance(X, list):
        X = X[0]
    X = np.asarray(X)
    if X.shape != (n_states, n_states):
        X = 1000.0 * np.eye(n_states)

    xkhat_ensemble  = ensemble['xkhat_ensemble']
    zkphat_ensemble = ensemble['zkphat_ensemble']
    zero_samples    = ensemble['zero_samples']

    # Predicted observations: H(forecast) + obs noise, with H = I since the whole
    # perimeter is observed. This must come from the FARSITE forecast (zkphat), NOT
    # from the prior (xkhat). Using the prior makes the innovation (obs - prior)
    # instead of (obs - forecast), so FARSITE's prediction never enters the
    # innovation, and it estimates the state/obs cross-covariance from prior-space
    # anomalies that are only loosely related to the forecast-space anomalies the
    # gain is then applied to.
    ykhat_ensemble = zkphat_ensemble + rng.normal(0, scale=vsize, size=(n_output, n_samples))

    valid_mask = np.ones(n_samples, dtype=bool)
    valid_mask[zero_samples] = False
    Ne = int(valid_mask.sum())

    if Ne <= 1:
        raise RuntimeError(f"Too few valid FARSITE samples ({Ne}/{n_samples}). EnKF cannot proceed.")

    # Slice valid ensembles
    Z = zkphat_ensemble[:, valid_mask]   # (n_states, Ne)
    Y = ykhat_ensemble[:, valid_mask]    # (n_output, Ne)

    # Model error: perturb the forecast MEMBERS, then take the mean and anomalies from
    # the perturbed ensemble. Adding the noise to the anomalies instead leaves a
    # non-zero mean in Z_anom (~wsize/sqrt(Ne) per coordinate), which injects a random
    # offset into the analysis on top of the intended correction.
    if float(wsize) > 0:
        Z = Z + rng.normal(0.0, float(wsize), size=Z.shape)

    zkphat_mean = Z.mean(axis=1, keepdims=True)
    ykhat_mean  = Y.mean(axis=1, keepdims=True)

    Z_anom = Z - zkphat_mean
    Y_anom = Y - ykhat_mean

    # Align observation
    aligned_states = align_states([initial_state, observation_state], vertex_count=n_vertex)
    yk = aligned_states[1]                           # (n_output, 1)
    innovation = yk - ykhat_mean                     # (n_output, 1)

    # Ensemble-space Kalman gain
    r2   = float(vsize) ** 2
    if r2 <= 0:
        raise ValueError("vsize must be > 0")
    rinv = 1.0 / r2

    S     = rinv * (Y_anom.T @ Y_anom) + (Ne - 1) * np.eye(Ne)
    eps   = 1e-10 * (np.trace(S) / S.shape[0])
    S_reg = S + eps * np.eye(Ne)

    rhs           = rinv * (Y_anom.T @ innovation)
    w             = np.linalg.solve(S_reg, rhs)
    adjusted_state = zkphat_mean + (Z_anom @ w)

    # Analysis ensemble
    xkphat_ensemble = np.zeros((n_states, n_samples))
    innovation_all  = yk - Y                                      # (n_output, Ne)
    rhs_all         = rinv * (Y_anom.T @ innovation_all)         # (Ne, Ne)
    W_all           = np.linalg.solve(S_reg, rhs_all)            # (Ne, Ne)
    xkphat_valid    = Z + (Z_anom @ W_all)                       # (n_states, Ne)
    xkphat_ensemble[:, valid_mask]  = xkphat_valid
    xkphat_ensemble[:, ~valid_mask] = adjusted_state

    # Update covariance from the VALID members only, normalised by Ne - 1.
    # Failed members were filled with the analysis mean above, so they contribute no
    # anomaly; including them while dividing by n_samples - 1 shrinks the covariance
    # by roughly Ne/n_samples (17% at the 248/300 of baseline step 0) and makes the
    # filter progressively overconfident.
    xkphat_mean = xkphat_valid.mean(axis=1, keepdims=True)
    ex = xkphat_valid - xkphat_mean
    X  = (ex @ ex.T) / (Ne - 1) + 1e-10 * np.eye(n_states)

    # Validate / align analysis state geometry
    adjusted_geom  = validate_geom(state_to_geom(adjusted_state))
    adjusted_state = geom_to_state(adjusted_geom)
    adjusted_state = align_states([initial_state, adjusted_state], vertex_count=n_vertex)[1]


    return dict(
        adjusted_state=adjusted_state,
        X=X,
        xkphat_ensemble=xkphat_ensemble,
        zkphat_ensemble=zkphat_ensemble,
        xkhat_ensemble=xkhat_ensemble,
        ykhat_ensemble=ykhat_ensemble,
    )


# ---------------------------------------------------------------------------
# Random streams
# ---------------------------------------------------------------------------

def rng_fresh(seed: int = SEED) -> np.random.Generator:
    """The old orchestrator's update: the generator as seed_state saved it,
    before the forecast drew anything."""
    return np.random.default_rng(seed)


def rng_continued(n_readings: int, n_samples: int, seed: int = SEED) -> np.random.Generator:
    """The notebook's (and, after patch 02, the orchestrator's) update: the same
    generator after the cycle-1 forecast consumed its draws, in the order the code
    makes them -- wind indices (sample_winds / notebook), the prior perturbations
    and one integer seed per member (enkf.run_ensemble)."""
    rng = np.random.default_rng(seed)
    rng.integers(0, n_readings, size=n_samples)          # wind sampling
    rng.normal(size=(N_STATES, n_samples))               # xkhat perturbations
    for _ in range(n_samples):                           # per-member job seeds
        rng.integers(0, 2**31)
    return rng


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _valid_zero_samples(Z: np.ndarray) -> list[int]:
    return [j for j in range(Z.shape[1]) if np.allclose(Z[:, j], 0.0)]


def load_inputs(fixed_run: Path, baseline_pkl: Path, perimeter_file: str):
    import geopandas as gpd

    gdf = gpd.read_file(perimeter_file).iloc[replay.SELECTED_IDX].reset_index(drop=True)
    gdf = gdf.to_crs("EPSG:5070")
    prior_full = geom_to_state(gdf.geometry.iloc[0])      # notebook cell 15
    obs_full = geom_to_state(gdf.geometry.iloc[1])        # notebook cell 19, t=0

    # --- baseline (notebook) ---------------------------------------------------
    res = pd.read_pickle(baseline_pkl)
    Zb = np.asarray(res["zkphat_ensemble"][0], dtype=float)
    obs_nb, prior_nb = align_states([obs_full, prior_full], vertex_count=N_VERTEX)
    base = dict(Z=Zb, zero=_valid_zero_samples(Zb), prior=prior_nb,
                xkphat=(np.asarray(res["xkphat_ensemble"][0], dtype=float)
                        if "xkphat_ensemble" in res and res["xkphat_ensemble"] else None),
                analysis_geom=(res.get("analysis_geom") or [None])[0],
                initial_geom=(res.get("initial_geom") or [None])[0])

    # --- fixed arm (orchestrator) -----------------------------------------------
    d = np.load(fixed_run / "ensembles" / "step01.npz", allow_pickle=True)
    Zf = np.asarray(d["zkphat_ensemble"], dtype=float)
    fixed = dict(Z=Zf, zero=np.asarray(d["zero_samples"], dtype=int).tolist(),
                 prior=np.asarray(d["aligned_prior"]).reshape(-1, 1),
                 aligned_obs=np.asarray(d["aligned_obs"]).reshape(-1, 1))
    m = json.loads((fixed_run / "metrics.json").read_text())
    fixed["published"] = next((c for c in m["cycles"] if c.get("step") == 1), {})

    # --- the two observation paths, for either forecast's prior ----------------
    obs20 = resample_state_to_vertex_count(geom_to_state(validate_geom(
        gdf.geometry.iloc[1])), N_VERTEX)                 # old load_observation

    def obs_input(F: dict, path: str, which: str):
        if path == "single":
            return align_states([obs_full, F["prior"]], vertex_count=N_VERTEX)[0]
        if which == "fixed":
            return F["aligned_obs"]                       # exactly what the arm used
        return align_states([obs20, F["prior"]], vertex_count=N_VERTEX)[0]

    return base, fixed, obs_input


# ---------------------------------------------------------------------------
# One update, scored
# ---------------------------------------------------------------------------

def run_update(F: dict, obs_vec, gain: str, rng) -> dict:
    n = F["Z"].shape[1]
    ens = {"zkphat_ensemble": F["Z"], "xkhat_ensemble": F["Z"], "zero_samples": F["zero"]}
    fn = enkf_update_old if gain == "old" else enkf.enkf_update
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):       # enkf.enkf_update prints
        out = fn(ens, F["prior"], obs_vec, 1000.0 * np.eye(N_STATES), N_STATES,
                 N_STATES, N_VERTEX, n, rng, vsize=VSIZE, wsize=WSIZE)
    return out


def score(analysis, truth_full, truth20) -> dict:
    a = metrics.score_perimeter(analysis, truth_full)
    b = metrics.score_perimeter(analysis, truth20)
    return {"iou_full": a["iou"], "iou_20v": b["iou"],
            "area_err_full": a["area_error_frac"],
            "centroid_m": a["centroid_offset_m"],
            "analysis_ac": (a["analysis_area_m2"] or 0) / ACRE}


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fixed-run", required=True, type=Path,
                    help="orchestrator arm directory holding ensembles/step01.npz")
    ap.add_argument("--baseline-pkl", required=True, type=Path,
                    help="Border_2_Real_enkf_results.pkl from the notebook run")
    ap.add_argument("--perimeter-file", default=replay.PERIMETER_FILE)
    ap.add_argument("--n-readings", type=int, default=148,
                    help="usable wind readings in cycle 1 (prep.csv: n_obs=148)")
    ap.add_argument("--seeds", type=int, default=50,
                    help="extra random streams per configuration, for the noise floor")
    ap.add_argument("--out", type=Path, default=Path("outputs/e0_offline"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    base, fixed, obs_input = load_inputs(args.fixed_run, args.baseline_pkl,
                                         args.perimeter_file)
    truth_full = replay._truth_perimeters(args.perimeter_file)[1]
    truth20 = replay._truth_perimeters(args.perimeter_file, N_VERTEX)[1]
    forecasts = {"baseline": base, "fixed": fixed}
    n_samples = {k: F["Z"].shape[1] for k, F in forecasts.items()}

    report: list[str] = ["# E0 — offline re-analysis of cycle 1\n"]

    # ---- 0. forecasts side by side ---------------------------------------------
    report.append("## Forecasts\n")
    report.append("| forecast | members | valid | mean member area (ac) | median (ac) |")
    report.append("|---|---|---|---|---|")
    for k, F in forecasts.items():
        keep = [j for j in range(F["Z"].shape[1]) if j not in set(F["zero"])]
        areas = [metrics.score_perimeter(F["Z"][:, j], truth_full)["analysis_area_m2"]
                 for j in keep]
        areas = np.array([a for a in areas if a]) / ACRE
        report.append(f"| {k} | {F['Z'].shape[1]} | {len(keep)} | {areas.mean():,.0f} "
                      f"| {np.median(areas):,.0f} |")
    report.append(f"\nTruth (full resolution): {truth_full_area(truth_full):,.0f} ac\n")

    # ---- 1. reproduction checks -----------------------------------------------
    report.append("## Reproduction checks\n")
    ok_all = True

    out = run_update(base, obs_input(base, "single", "baseline"), "old",
                     rng_continued(args.n_readings, n_samples["baseline"]))
    if base["xkphat"] is not None:
        valid = [j for j in range(base["Z"].shape[1]) if j not in set(base["zero"])]
        diff = float(np.abs(out["xkphat_ensemble"][:, valid]
                            - base["xkphat"][:, valid]).max())
        ok = diff < 1.0   # metres; float noise leaves ~0.1 m
        ok_all &= ok
        report.append(f"- baseline/single/continued/old vs pickle `xkphat_ensemble`: "
                      f"max |diff| = {diff:.3g} m → **{'PASS' if ok else 'FAIL'}**")
    s = score(out["adjusted_state"], truth_full, truth20)
    report.append(f"- that analysis scores IoU {s['iou_20v']:.3f} against the 20-vertex "
                  "truth (published corrected baseline: 0.660)")

    out = run_update(fixed, obs_input(fixed, "double", "fixed"), "old", rng_fresh())
    s = score(out["adjusted_state"], truth_full, truth20)
    pub = fixed["published"]
    pub_area = pub.get("analysis_area_m2")
    area = metrics.score_perimeter(out["adjusted_state"], truth_full)["analysis_area_m2"]
    ok = pub_area is not None and abs(area - pub_area) / pub_area < 1e-6
    ok_all &= ok
    report.append(f"- fixed/double/fresh/old: analysis area {area:,.0f} m² vs metrics.json "
                  f"{pub_area:,.0f} m² → **{'PASS' if ok else 'FAIL'}**; IoU(20-vertex "
                  f"truth) {s['iou_20v']:.3f} vs published {pub.get('iou', float('nan')):.3f}")
    if not ok_all:
        report.append("\n**A check failed: the factor table below is not an exact "
                      "decomposition of the published runs.** The most likely causes are "
                      "a different --n-readings, or ensembles that were not written "
                      "by the code at b44695f.\n")

    # ---- 2. the full factorial on the as-run streams ---------------------------
    rows = []
    for fk, F in forecasts.items():
        for path in ("single", "double"):
            obs = obs_input(F, path, fk)
            for gain in ("old", "new"):
                for rk in ("continued", "fresh"):
                    rng = (rng_continued(args.n_readings, n_samples[fk]) if rk == "continued"
                           else rng_fresh())
                    out = run_update(F, obs, gain, rng)
                    rows.append({"forecast": fk, "obs": path, "gain": gain, "rng": rk,
                                 "seed": None, **score(out["adjusted_state"],
                                                       truth_full, truth20)})
                for sd in range(args.seeds):
                    out = run_update(F, obs, gain, np.random.default_rng(10_000 + sd))
                    rows.append({"forecast": fk, "obs": path, "gain": gain, "rng": "seed",
                                 "seed": 10_000 + sd, **score(out["adjusted_state"],
                                                              truth_full, truth20)})
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "e0_rows.csv", index=False)

    exact = df[df.rng != "seed"].set_index(["forecast", "obs", "gain", "rng"])
    seeds = (df[df.rng == "seed"].groupby(["forecast", "obs", "gain"])
             .agg(iou_full_mean=("iou_full", "mean"), iou_full_sd=("iou_full", "std"),
                  iou_20v_mean=("iou_20v", "mean"), iou_20v_sd=("iou_20v", "std"),
                  area_err_mean=("area_err_full", "mean")))
    seeds.to_csv(args.out / "e0_seed_summary.csv")
    floor = float(seeds["iou_full_sd"].median()) if args.seeds > 1 else float("nan")

    # ---- 3. the chain from the fixed arm as run to the baseline as run ---------
    def iou(f, o, g, r, col="iou_20v"):
        return float(exact.loc[(f, o, g, r), col])

    chain = [("fixed arm as run",            ("fixed", "double", "old", "fresh")),
             ("+ continued rng (patch 02)",  ("fixed", "double", "old", "continued")),
             ("+ single resample (patch 02)",("fixed", "single", "old", "continued")),
             ("+ baseline's forecast",       ("baseline", "single", "old", "continued"))]
    report.append("\n## From the fixed arm to the baseline, one factor at a time "
                  "(IoU vs 20-vertex truth, as published)\n")
    report.append("| step | IoU | change |")
    report.append("|---|---|---|")
    prev = None
    for label, key in chain:
        v = iou(*key)
        report.append(f"| {label} | {v:.3f} | {'' if prev is None else f'{v - prev:+.3f}'} |")
        prev = v
    report.append(f"\nThe update's own noise: the median SD of IoU over {args.seeds} random "
                  f"streams is **{floor:.3f}** (full-resolution truth). A step smaller than "
                  "about twice this is within noise. The order of the steps matters; the "
                  "full table below has every combination.\n")

    report.append("## Patch 03 (new gain), with patches 02 applied\n")
    report.append("| forecast | IoU old gain | IoU new gain | change | seeds: old mean±sd | new mean±sd |")
    report.append("|---|---|---|---|---|---|")
    for fk in forecasts:
        o = iou(fk, "single", "old", "continued", "iou_full")
        n = iou(fk, "single", "new", "continued", "iou_full")
        so, sn = seeds.loc[(fk, "single", "old")], seeds.loc[(fk, "single", "new")]
        report.append(f"| {fk} | {o:.3f} | {n:.3f} | {n - o:+.3f} | "
                      f"{so.iou_full_mean:.3f}±{so.iou_full_sd:.3f} | "
                      f"{sn.iou_full_mean:.3f}±{sn.iou_full_sd:.3f} |")
    report.append("\n(Scored against the full-resolution truth, which is how runs are "
                  "scored after patch 02.)\n")

    report.append("## Every combination on the as-run streams\n")
    report.append(_md(exact.round(3)))
    report.append("\n\n## Seed summary\n")
    report.append(_md(seeds.round(3)))

    text = "\n".join(report) + "\n"
    (args.out / "e0_report.md").write_text(text)
    print(text)
    print(f"written: {args.out}/e0_report.md, e0_rows.csv, e0_seed_summary.csv")
    return 0 if ok_all else 1


def _md(df: pd.DataFrame) -> str:
    """Markdown table without needing the optional `tabulate` package."""
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def truth_full_area(truth_vec) -> float:
    p = metrics.state_to_polygon(truth_vec)
    return (p.area if p is not None else float("nan")) / ACRE


if __name__ == "__main__":
    sys.exit(main())
