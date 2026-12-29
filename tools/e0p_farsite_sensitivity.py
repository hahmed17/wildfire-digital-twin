"""
E0' -- does fixing the FARSITE inputs change the forward model? Cycle 1 only, N=48.

    python tools/e0p_farsite_sensitivity.py --dry-run          # ~1 min, no FARSITE
    python tools/e0p_farsite_sensitivity.py                    # all variants, ~4-5 h
    python tools/e0p_farsite_sensitivity.py --variants new old # just the two ends
    python tools/e0p_farsite_sensitivity.py --table            # reprint the summary

Patch 04 changed four things at once. Each variant below switches some of them, with
everything else held identical: the same prior, the same weather pull (fetched once
and cached), the same seed, so the same member winds and perturbations.

    variant      RH    spotting  fuel moistures      output parser
    old          0.08  0.5       [0,7,4,7,30,60]     feature 0, Polygon(coords)
    new          8     0         [0,3,4,6,30,60]     largest polygon over all features
    rh_only      8     0.5       old                 old
    spot_only    0.08  0         old                 old
    fuel_only    0.08  0.5       new                 old
    parser_only  0.08  0.5       old                 new
    new_rh_old   0.08  0         new                 new     (new, but old RH)
    new_fuel_old 8     0         old                 new     (new, but old fuel)

Threads per FARSITE process are 1 in every variant: thread count changes speed,
not physics, and holding it fixed keeps the timing columns comparable.

Note on RH 0.08: since patch 04, enkf passes RH to FARSITE as an integer, so the old
setting goes in as 0. The RAWS weather line carries whole-percent RH, so 0.08 and 0
are almost certainly read the same way. Check that against your FARSITE build if
the old variant does not reproduce the old failure count (52 of 300, or about 8 of 48).

Per variant, the summary records:
  * valid members and the failure statuses
  * successful vs failed member wall time, and the ensemble wall time
  * forecast growth: the median member area and the ensemble-mean area over the
    observed area (the side finding had 4.2x on this cycle), plus the
    equivalent-radius spread rate in m/min (FARSITE 2.50 vs actual 0.95 before)
  * IoU of the ensemble-mean forecast against the true cycle-1 perimeter

Scratch space: by default FARSITE writes into src/tmp, under ~/work. --tmp-dir puts
those files, and a copy of the landscape that all members read, on another disk:

    python tools/e0p_farsite_sensitivity.py --tmp-dir /tmp/farsite_e0p

Use that when ~/work is a network volume that stalls under 12 concurrent writers
(workers sitting in state D in `ps`, with no TestFARSITE processes).

Outputs: outputs/e0p_farsite/<variant>/{members.csv, ensemble.npz, summary.json},
plus e0p_summary.csv and e0p_report.md in outputs/e0p_farsite/. A variant whose
summary.json exists is skipped, so an interrupted run resumes where it stopped.

To stop it: Ctrl+C, then `pkill -f e0p_farsite_sensitivity; pkill -f TestFARSITE`.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

import orchestrator  # noqa: F401  -- puts src/ on sys.path
import config
import farsite
from geometry import align_states
from orchestrator import adapter, checks, metrics, replay
from orchestrator.state import ForecastPlan, ObservationEvent

# The variants work by changing farsite's module constants and Farsite.output_geom
# in THIS process before enkf.run_ensemble creates its worker pool. Workers inherit
# them only through fork; spawn or forkserver would re-import farsite and quietly
# run the defaults. Python 3.14 changes the default start method, so set it here.
if sys.platform.startswith("linux"):
    mp.set_start_method("fork", force=True)

ACRE = 4046.86
OUT_ROOT = config.OUTPUT_DIR / "e0p_farsite"
N_DEFAULT, WORKERS_DEFAULT, RES_M, SEED = 48, 12, 150, 1234

OLD_FUEL = [[0, 7, 4, 7, 30, 60]]
NEW_FUEL = [list(r) for r in config.FUEL_MOISTURES_DATA]


def _old_output_geom(self):
    """Farsite.output_geom as it was before patch 04."""
    import os
    import geopandas as gpd
    from shapely.geometry import Polygon
    output_path = self.outpath + '_Perimeters.shp'
    if not os.path.exists(output_path):
        return None
    gdf = gpd.read_file(output_path)
    if len(gdf) == 0:
        return None
    geom = gdf['geometry'][0]
    return Polygon(geom.coords)


_NEW_OUTPUT_GEOM = farsite.Farsite.output_geom

# name: (RH %, spotting probability, fuel moistures, new parser?)
VARIANTS = {
    "new":         (8,    0.0, NEW_FUEL, True),
    "old":         (0.08, 0.5, OLD_FUEL, False),
    "rh_only":     (8,    0.5, OLD_FUEL, False),
    "spot_only":   (0.08, 0.0, OLD_FUEL, False),
    "fuel_only":   (0.08, 0.5, NEW_FUEL, False),
    "parser_only": (0.08, 0.5, OLD_FUEL, True),
    # One factor at a time against "new" (spotting off), where member failures no
    # longer blur the comparison. With RH ~0 FARSITE dries every fuel to the same
    # floor, so fuel moisture can only show up here, at RH 8.
    "new_rh_old":   (0.08, 0.0, NEW_FUEL, True),
    "new_fuel_old": (8,    0.0, OLD_FUEL, True),
}


def apply_variant(name: str) -> dict:
    rh, spot, fuel, new_parser = VARIANTS[name]
    farsite.FARSITE_SPOT_PROBABILITY = spot
    farsite.FUEL_MOISTURES_DATA = fuel
    farsite.Farsite.output_geom = _NEW_OUTPUT_GEOM if new_parser else _old_output_geom
    farsite.Farsite.run.__defaults__ = (20, 1)          # timeout 20 min, 1 thread
    return {"temperature": 66, "humidity": rh}


# ---------------------------------------------------------------------------
# Cycle-1 inputs, built the way the patched forecast node builds them
# ---------------------------------------------------------------------------

def cycle1_inputs(out_root: Path, dry_run: bool):
    t0, t1 = replay.OBS_TIMESTAMPS[0], replay.OBS_TIMESTAMPS[1]
    ev = lambda i, t: ObservationEvent(obs_time=t, arrival_time=t,
                                       source="mapped_perimeter",
                                       path=replay.PERIMETER_FILE,
                                       feature_id=str(replay.SELECTED_IDX[i]))
    prior_full = adapter.load_observation(ev(0, t0), n_vertex=None)
    obs_full = adapter.load_observation(ev(1, t1), n_vertex=None)
    prior, obs = align_states([prior_full, obs_full], vertex_count=20)

    wx_path = out_root / "weather_cycle1.json"
    if dry_run:
        weather = {"wind_speeds": [8.0, 9.5, 11.0, 7.0], "wind_directions": [70, 80, 90, 85],
                   "used_fallback": False, "n_readings_dropped": 0}
    elif wx_path.exists():
        weather = json.loads(wx_path.read_text())
    else:
        weather = adapter.fetch_weather(t0, t1, lat=replay.WX_LAT, lon=replay.WX_LON)
        if weather.get("used_fallback"):
            raise RuntimeError("the weather service returned its fallback; rerun when it "
                               "answers -- a fallback window would not be cycle 1's weather")
        wx_path.write_text(json.dumps(weather))
    return dict(t0=t0, t1=t1, prior=prior, prior_full=prior_full, obs_full=obs_full,
                weather=weather)


# ---------------------------------------------------------------------------
# One variant
# ---------------------------------------------------------------------------

def _req_radius(poly) -> float:
    return math.sqrt(poly.area / math.pi)


def run_variant(name: str, inp: dict, n: int, workers: int, out_root: Path,
                dry_run: bool) -> dict:
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    params = apply_variant(name)

    dt = inp["t1"] - inp["t0"]
    mean_wind = checks.mean_speed(inp["weather"]["wind_speeds"])
    farsite_dt = 15 if mean_wind >= 25.0 else 30           # as steps.make_forecast
    plan = ForecastPlan(ensemble_size=n, resolution_m=RES_M, workers=workers,
                        reason=f"E0' variant {name}")
    members_csv = out_dir / "members.csv"
    members_csv.unlink(missing_ok=True)

    t_start = time.time()
    ens = adapter.run_ensemble(
        state_vec=inp["prior"], cov_X=1000.0 * np.eye(40), plan=plan,
        weather=inp["weather"], start_time=inp["t0"], dt=dt,
        rng=np.random.default_rng(SEED), n_vertex=20, farsite_dt_minutes=farsite_dt,
        lcp_path=inp.get("lcp_path", adapter.LCP_PATH), params=params,
        members_csv=members_csv,
        fire_name="Border_2_E0p", step_idx=0, run_id=name)
    wall = time.time() - t_start

    raw = ens.raw
    Z = raw["zkphat_ensemble"]
    valid = ens.valid_mask
    np.savez(out_dir / "ensemble.npz", zkphat_ensemble=Z,
             zero_samples=np.asarray(raw["zero_samples"], dtype=int),
             wind_speeds=ens.wind_speeds, wind_directions=ens.wind_directions,
             aligned_prior=inp["prior"])

    res = raw["member_results"]
    status = Counter(("ok" if r["status"] == "ok" else
                      r["status"].split(":")[0]) for r in res)
    ok_wall = [r["wall_s"] for r in res if r["status"] == "ok"]
    bad_wall = [r["wall_s"] for r in res if r["status"] != "ok"]

    truth = metrics.state_to_polygon(inp["obs_full"])
    prior_poly = metrics.state_to_polygon(inp["prior_full"])
    dt_min = dt.total_seconds() / 60.0
    areas, rates = [], []
    for j in np.flatnonzero(valid):
        p = metrics.state_to_polygon(Z[:, j])
        if p is None:
            continue
        areas.append(p.area)
        rates.append(max(0.0, _req_radius(p) - _req_radius(prior_poly)) / dt_min)
    mean_poly = (metrics.state_to_polygon(Z[:, valid].mean(axis=1))
                 if valid.any() else None)
    obs_rate = max(0.0, _req_radius(truth) - _req_radius(prior_poly)) / dt_min

    summary = {
        "variant": name, "rh": params["humidity"],
        "spotting": farsite.FARSITE_SPOT_PROBABILITY,
        "fuel_moistures": farsite.FUEL_MOISTURES_DATA[0],
        "new_parser": VARIANTS[name][3],
        "N": n, "valid": int(valid.sum()), "failure_rate": 1 - valid.mean(),
        "statuses": dict(status),
        "ensemble_wall_s": round(wall, 1),
        "ok_member_wall_s_mean": float(np.mean(ok_wall)) if ok_wall else None,
        "failed_member_wall_s_mean": float(np.mean(bad_wall)) if bad_wall else None,
        "failed_over_ok_wall": (float(np.mean(bad_wall) / np.mean(ok_wall))
                                if ok_wall and bad_wall else None),
        "obs_area_ac": truth.area / ACRE,
        "median_member_area_ac": float(np.median(areas)) / ACRE if areas else None,
        "median_over_obs": float(np.median(areas)) / truth.area if areas else None,
        "ens_mean_over_obs": (mean_poly.area / truth.area) if mean_poly else None,
        "ens_mean_iou": (metrics.iou(mean_poly, truth) if mean_poly else None),
        "median_member_rate_m_min": float(np.median(rates)) if rates else None,
        "observed_rate_m_min": obs_rate,
        "farsite_dt_minutes": farsite_dt, "mean_wind_mph": round(mean_wind, 2),
        "dry_run": dry_run,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

COLUMNS = [("variant", "{}"), ("valid", "{}"), ("failure_rate", "{:.0%}"),
           ("ok_member_wall_s_mean", "{:.0f}"), ("failed_member_wall_s_mean", "{:.0f}"),
           ("failed_over_ok_wall", "{:.1f}x"), ("ensemble_wall_s", "{:.0f}"),
           ("median_over_obs", "{:.2f}x"), ("ens_mean_over_obs", "{:.2f}x"),
           ("median_member_rate_m_min", "{:.2f}"), ("ens_mean_iou", "{:.3f}")]


def write_report(out_root: Path) -> str:
    rows = []
    for name in VARIANTS:
        p = out_root / name / "summary.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
    if not rows:
        return "no completed variants yet"

    def fmt(v, f):
        return "—" if v is None else f.format(v)

    lines = ["# E0' — FARSITE input sensitivity, cycle 1\n",
             f"N={rows[0]['N']}, 150 m, seed {SEED}; observed area "
             f"{rows[0]['obs_area_ac']:,.0f} ac; observed equivalent-radius rate "
             f"{rows[0]['observed_rate_m_min']:.2f} m/min\n",
             "| " + " | ".join(c for c, _ in COLUMNS) + " | statuses |",
             "|" + "---|" * (len(COLUMNS) + 1)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c), f) for c, f in COLUMNS)
                     + f" | {r['statuses']} |")
    if any(r.get("dry_run") for r in rows):
        lines.append("\n**DRY RUN: FARSITE was stubbed; these numbers mean nothing.**")
    lines += ["",
              "How to read it:",
              "- **old** should resemble the published cycle 1: about 17% of members "
              "failed (52/300), failed members ran 3-4x longer, and the forecast was "
              "about 4.2x the observed area. If it does not, the comparison is not "
              "measuring what changed.",
              "- **new vs old** is the total effect of patch 04. The single-factor "
              "rows attribute it to RH, spotting, fuel moisture or the output parser.",
              "- A drop in failure rate or in failed/ok wall time changes the cost "
              "model (paper Exp. 3). A drop in median/obs changes the side finding. "
              "Either way the change carries into the E1 baseline."]
    text = "\n".join(lines) + "\n"
    (out_root / "e0p_report.md").write_text(text)
    import csv
    with open(out_root / "e0p_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items()})
    return text


# ---------------------------------------------------------------------------

def _stub_farsite():
    """--dry-run: replace FARSITE with a buffer that grows with wind, so every code
    path runs in seconds. Workers are forked after this, so they see the stub."""
    from shapely.geometry import Polygon

    def fake(poly, params, start_time, lcppath, dist_res=30, perim_res=60, debug=False):
        hours = params["dt"].total_seconds() / 3600
        grow = 20.0 * hours * (1 + float(params["windspeed"]) / 10)
        if farsite.FARSITE_SPOT_PROBABILITY > 0 and float(params["windspeed"]) >= 9:
            return None                                   # pretend spotting broke it
        return poly.buffer(grow)
    farsite.forward_pass_farsite_multistep = fake


def _other_runs() -> list[tuple[int, str]]:
    """Python processes executing this script, other than this one and its own
    workers. Matches argv (interpreter + script path), not free text, so a shell
    whose command line merely mentions the script does not count."""
    import os
    me = os.getpid()
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
            argv = [x.decode(errors="replace") for x in argv if x]
            stat = (d / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if (len(argv) >= 2 and Path(argv[0]).name.startswith("python")
                and any(Path(a).name == Path(__file__).name for a in argv[1:])
                and ppid != me):
            found.append((int(d.name), " ".join(argv)))
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS))
    ap.add_argument("-n", "--ensemble-size", type=int, default=N_DEFAULT)
    ap.add_argument("--workers", type=int, default=WORKERS_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true",
                    help="stub FARSITE and the weather service; checks the plumbing")
    ap.add_argument("--table", action="store_true", help="reprint the report only")
    ap.add_argument("--tmp-dir", type=Path, default=None,
                    help="FARSITE scratch directory (default src/tmp). A local disk "
                         "such as /tmp/farsite_e0p avoids network-volume stalls; the "
                         "landscape file is copied there too.")
    args = ap.parse_args(argv)

    out_root = args.out / "dry_run" if args.dry_run else args.out
    out_root.mkdir(parents=True, exist_ok=True)
    if args.table:
        print(write_report(out_root))
        return 0

    if args.dry_run:
        _stub_farsite()
        if args.ensemble_size == N_DEFAULT:
            args.ensemble_size = 8
        args.workers = min(args.workers, 2)
    elif not Path(adapter.LCP_PATH).exists():
        print(f"landscape file missing: {adapter.LCP_PATH}")
        return 1

    # One run at a time: a second run would share the scratch directory, and its
    # start-up check (or a manual clean) deletes the first run's live input files.
    others = _other_runs()
    if others and not args.dry_run:
        print("another e0p_farsite_sensitivity run is already going:\n  "
              + "\n  ".join(f"PID {pid}: {cmd}" for pid, cmd in others)
              + "\nstop it first:  pkill -f e0p_farsite_sensitivity; pkill -f TestFARSITE")
        return 1

    tmp = args.tmp_dir or (Path(config.SRC_DIR) / "tmp")
    if args.tmp_dir:
        tmp.mkdir(parents=True, exist_ok=True)
        farsite.FARSITE_TMP_DIR = tmp                     # read at call time; forked
    n_tmp = sum(1 for _ in tmp.rglob("*")) if tmp.exists() else 0
    if n_tmp > 100 and not args.dry_run:
        print(f"{tmp} holds {n_tmp:,} files from an earlier run; clear it first "
              f"(with no run going):\n    find {tmp} -mindepth 1 -delete")
        return 1

    inp = cycle1_inputs(args.out, args.dry_run)
    if args.tmp_dir and not args.dry_run:
        import shutil
        local_lcp = tmp / Path(adapter.LCP_PATH).name
        if not local_lcp.exists():
            shutil.copy2(adapter.LCP_PATH, local_lcp)
        inp["lcp_path"] = str(local_lcp)
    print(f"FARSITE scratch: {tmp}   landscape: {inp.get('lcp_path', adapter.LCP_PATH)}")
    rounds = math.ceil(args.ensemble_size / args.workers)
    est_h = rounds * 24.0 * 26.23 / 3600
    print(f"cycle 1: {inp['t0']} -> {inp['t1']}  ({(inp['t1'] - inp['t0'])})")
    print(f"N={args.ensemble_size}, {args.workers} workers = {rounds} rounds; "
          f"about {est_h:.1f} h per variant at the old cost (less if failures drop)\n")

    for name in args.variants:
        if (out_root / name / "summary.json").exists():
            print(f"  SKIP  {name:12s} already done")
            continue
        print(f"  RUN   {name:12s} RH={VARIANTS[name][0]} spot={VARIANTS[name][1]} "
              f"fuel={VARIANTS[name][2][0]} new_parser={VARIANTS[name][3]}", flush=True)
        t = time.time()
        s = run_variant(name, inp, args.ensemble_size, args.workers, out_root,
                        args.dry_run)
        print(f"  DONE  {name:12s} {timedelta(seconds=int(time.time() - t))}  "
              f"valid {s['valid']}/{s['N']}  median/obs "
              f"{(s['median_over_obs'] or float('nan')):.2f}x", flush=True)

    print("\n" + write_report(out_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())