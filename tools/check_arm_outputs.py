"""
Check that every arm actually wrote its perimeters, and that what it wrote agrees
with what it reported.

    python tools/check_arm_outputs.py                                  # outputs/Border_2_Revision
    python tools/check_arm_outputs.py --root outputs/Border_2_Revision -v

Read-only. Safe to run while run_arms is going: an arm still in progress (no
metrics.json yet) is listed as RUNNING and only its finished cycles are checked.

Per arm it checks:

  files      config.json, steps.csv, members.csv, decisions.csv, metrics.json,
             state.npz, and one ensembles/stepNN.npz and states/stepNN.npz per cycle.
             states/ is written inside a try/except that swallows every error, so a
             missing file there is exactly the kind of silent loss this looks for.
  perimeter  each states/stepNN.npz holds a finite 40-number vector that makes a
             valid polygon of plausible size (100 to 200,000 acres), stamped with
             the cycle's observation time.
  moved      the analysis differs from the prior it started from
             (ensembles/stepNN.npz aligned_prior). Equal means the update did not
             land -- the Experiment 1 checkpoint bug in another form.
  final      state.npz equals the last cycle's states/stepNN.npz.
  rescore    IoU recomputed from states/stepNN.npz against the true perimeter
             matches the IoU in metrics.json. Two records of the same analysis,
             written by different code, must agree.
  ensemble   each ensemble has the planned size and at least half its members valid.
  synthetic  an arm that rejected an observation has a synthetic/ perimeter.

Exit status 1 if any finished arm fails a check.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ACRE = 4046.86
N_STATES = 40
IOU_TOL = 0.02       # metrics.json may score a polygon, this scores the 20-vertex state
REQUIRED = ["config.json", "steps.csv", "members.csv", "decisions.csv"]


def check_arm(d: Path, truth: dict, obs_times: dict, verbose: bool) -> tuple[str, list[str], list[str]]:
    from orchestrator.metrics import score_perimeter, state_to_polygon

    problems: list[str] = []
    notes: list[str] = []
    finished = (d / "metrics.json").exists()
    status = "OK" if finished else "RUNNING"

    for f in REQUIRED:
        if not (d / f).exists():
            problems.append(f"missing {f}")
    if finished and not (d / "state.npz").exists():
        problems.append("missing state.npz")

    metrics = json.loads((d / "metrics.json").read_text()) if finished else {}
    reported = {c.get("step"): c.get("iou") for c in metrics.get("cycles", [])}
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    n_planned = cfg.get("ensemble_size_override")

    ens_steps = sorted((d / "ensembles").glob("step*.npz")) if (d / "ensembles").exists() else []
    st_steps = sorted((d / "states").glob("step*.npz")) if (d / "states").exists() else []
    cycles = sorted(truth) if finished else sorted(int(p.stem[4:]) for p in st_steps)

    last_state = None
    for c in cycles:
        ep = d / "ensembles" / f"step{c:02d}.npz"
        sp = d / "states" / f"step{c:02d}.npz"
        if not ep.exists():
            problems.append(f"cycle {c}: missing ensembles/{ep.name}")
        if not sp.exists():
            problems.append(f"cycle {c}: missing states/{sp.name}  (analysis perimeter not written)")
            continue

        s = np.load(sp, allow_pickle=True)
        vec = np.asarray(s["state"], dtype=float).ravel()
        last_state = vec
        if vec.size != N_STATES or not np.all(np.isfinite(vec)):
            problems.append(f"cycle {c}: analysis is not a finite {N_STATES}-vector (size {vec.size})")
            continue
        poly = state_to_polygon(vec)
        if poly is None or poly.is_empty:
            problems.append(f"cycle {c}: analysis does not form a polygon")
            continue
        acres = poly.area / ACRE
        if not 100 <= acres <= 200_000:
            problems.append(f"cycle {c}: analysis area {acres:,.0f} ac is implausible")

        t_obs = str(s["t_obs"]) if "t_obs" in s.files else ""
        want = obs_times.get(c)
        if want and t_obs[:16] != want[:16]:
            problems.append(f"cycle {c}: t_obs {t_obs!r} != observation time {want!r}")

        if ep.exists():
            e = np.load(ep, allow_pickle=True)
            prior = np.asarray(e["aligned_prior"], dtype=float).ravel()
            if prior.size == vec.size and np.allclose(prior, vec, atol=1.0):
                problems.append(f"cycle {c}: analysis equals the prior (update did not land)")
            n = int(e["ensemble_size"]) if "ensemble_size" in e.files else None
            failed = len(np.asarray(e["zero_samples"]).ravel())
            if n_planned and n != n_planned:
                problems.append(f"cycle {c}: ensemble size {n} != planned {n_planned}")
            if n and failed > n / 2:
                problems.append(f"cycle {c}: {failed}/{n} members failed")
            notes.append(f"c{c}: {acres:,.0f} ac, {n - failed if n else '?'}/{n} valid")

        if finished and c in truth:
            mine = score_perimeter(vec, truth[c]).get("iou")
            theirs = reported.get(c)
            if mine is None or theirs is None:
                problems.append(f"cycle {c}: IoU missing (recomputed {mine}, reported {theirs})")
            elif abs(mine - theirs) > IOU_TOL:
                problems.append(f"cycle {c}: recomputed IoU {mine:.3f} != reported {theirs:.3f}")
            else:
                notes[-1] += f", IoU {mine:.3f} (reported {theirs:.3f})"

    if finished and last_state is not None and (d / "state.npz").exists():
        fin = np.load(d / "state.npz", allow_pickle=True)
        key = "state" if "state" in fin.files else fin.files[0]
        if not np.allclose(np.asarray(fin[key], dtype=float).ravel(), last_state, atol=1e-6):
            problems.append("state.npz differs from the last cycle's analysis")

    if (d / "decisions.csv").exists():
        rows = list(csv.DictReader(open(d / "decisions.csv")))
        if any(r["node"] == "observation" and r["action"] == "reject" for r in rows):
            syn = d / "synthetic"
            if not syn.exists() or not any(syn.iterdir()):
                problems.append("an observation was rejected but synthetic/ is empty")

    if problems and finished:
        status = "FAIL"
    return status, problems, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--root", default="outputs/Border_2_Revision")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    from orchestrator import replay
    truth = replay._truth_perimeters(replay.PERIMETER_FILE)
    obs_times = {c: t.strftime("%Y-%m-%d %H:%M")
                 for c, t in enumerate(replay.OBS_TIMESTAMPS[1:], start=1)}
    if not truth:
        print("could not load the true perimeters; rescoring disabled")

    root = Path(args.root)
    arms = sorted(p for p in root.iterdir() if p.is_dir() and (p / "config.json").exists())
    if not arms:
        print(f"no arm directories under {root}")
        return 1

    bad = 0
    for d in arms:
        status, problems, notes = check_arm(d, truth, obs_times, args.verbose)
        bad += status == "FAIL"
        print(f"{status:8s} {d.name}")
        for p in problems:
            print(f"         ! {p}")
        if args.verbose:
            for n in notes:
                print(f"           {n}")
    print(f"\n{len(arms)} arm(s), {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
