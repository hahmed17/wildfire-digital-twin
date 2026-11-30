"""
Rebuild per-cycle analysis perimeters for a run that finished before steps.py
started saving them, and prove the rebuild is faithful before writing anything.

    python reconstruct_states.py                       # check only, writes nothing
    python reconstruct_states.py --write               # write states/stepNN.npz
    python reconstruct_states.py --run fixed_clean_510918dc --write

Why a check is needed. The analysis step adds model noise drawn from the run's
RNG (enkf.py: `Z_anom + rng.normal(0, wsize, ...)`), and the RNG state at each
cycle is not saved -- only the final one. So this cannot be bit-exact. Everything
else it needs was saved: `aligned_prior` and `aligned_obs` per cycle in
ensembles/, the vsize, wsize and inflation each cycle used in metrics.json, and
the seed covariance (cov_scale * I, cov_scale = 1000) for the first cycle, with
later cycles chained from the covariance this rebuild produces.

metrics.json records the IoU each cycle actually achieved, so the rebuild is
scored against it. Agreement to a few thousandths means the noise draw did not
move the answer and the geometry is safe to plot; a larger gap means it did, and
the figure should fall back to the forecast prior instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import orchestrator  # noqa: F401
import config
from orchestrator import adapter, metrics, replay

N_VERTEX = 20
COV_SCALE = 1000.0
TOLERANCE = 0.005          # IoU agreement required to call the rebuild faithful


@dataclass
class _Plan:
    ensemble_size: int


@dataclass
class _Ens:
    """Stand-in for EnsembleResult: enkf_update reads .raw and .plan.ensemble_size."""
    raw: dict
    plan: _Plan


def rebuild(run_dir: Path, seed: int | None, write: bool) -> int:
    ens_dir = run_dir / "ensembles"
    mpath = run_dir / "metrics.json"
    if not ens_dir.exists() or not mpath.exists():
        print(f"  {run_dir.name}: no ensembles/ or metrics.json -- skipped")
        return 1

    recorded = {c["step"]: c for c in json.loads(mpath.read_text()).get("cycles", [])}
    truth = replay._truth_perimeters(replay.PERIMETER_FILE, N_VERTEX)

    rng = np.random.default_rng(seed)
    cov = COV_SCALE * np.eye(2 * N_VERTEX)
    rows, out = [], {}

    for cycle in sorted(recorded):
        f = ens_dir / f"step{cycle:02d}.npz"
        if not f.exists():
            print(f"  cycle {cycle}: no {f.name} -- stopping "
                  "(later cycles depend on this one's covariance)")
            break
        z = np.load(f, allow_pickle=True)
        need = ("zkphat_ensemble", "ykhat_ensemble", "aligned_prior", "aligned_obs")
        missing = [k for k in need if k not in z.files]
        if missing:
            print(f"  cycle {cycle}: missing {missing} -- stopping")
            break

        rec = recorded[cycle]
        ens = _Ens(raw={k: z[k] for k in z.files
                        if k.endswith("_ensemble") or k == "zero_samples"},
                   plan=_Plan(ensemble_size=int(z["ensemble_size"])
                              if "ensemble_size" in z.files
                              else z["zkphat_ensemble"].shape[1]))

        analysis, cov = adapter.enkf_update(
            ens=ens,
            obs_vec=np.asarray(z["aligned_obs"]).reshape(-1, 1),
            prior_state=np.asarray(z["aligned_prior"]).reshape(-1, 1),
            prior_cov_X=cov,
            vsize_m=float(rec.get("vsize_m") or 300.0),
            wsize_m=float(rec.get("wsize_m") or 100.0),
            inflation=float(rec.get("inflation") or 1.0),
            n_vertex=N_VERTEX, rng=rng)

        got = metrics.score_perimeter(np.asarray(analysis).ravel(),
                                      truth[cycle]) if cycle in truth else {}
        iou_new, iou_rec = got.get("iou"), rec.get("iou")
        delta = (abs(iou_new - iou_rec)
                 if (iou_new is not None and iou_rec is not None) else None)
        rows.append((cycle, iou_rec, iou_new, delta, rec.get("assim_action")))
        out[cycle] = (analysis, cov, rec.get("obs_time"))

    if not rows:
        print("  nothing rebuilt")
        return 1

    print(f"\n  {run_dir.name}")
    print(f"  {'cycle':>5} {'recorded IoU':>13} {'rebuilt IoU':>12} "
          f"{'|diff|':>8}  action")
    for c, a, b, d, act in rows:
        fa = f"{a:13.4f}" if a is not None else f"{'-':>13}"
        fb = f"{b:12.4f}" if b is not None else f"{'-':>12}"
        fd = f"{d:8.4f}" if d is not None else f"{'-':>8}"
        print(f"  {c:5d} {fa} {fb} {fd}  {act}")

    deltas = [d for *_, d, _ in rows if d is not None]
    worst = max(deltas) if deltas else None
    if worst is None:
        print("\n  No recorded IoU to check against; not writing.")
        return 1
    print(f"\n  worst disagreement: {worst:.4f}  (tolerance {TOLERANCE})")
    if worst > TOLERANCE:
        print("  REBUILD REJECTED -- the unsaved noise draw moved the answer.\n"
              "  Plot the forecast prior instead, or re-run the arm with the\n"
              "  patched steps.py so the analyses are saved directly.")
        return 1
    print("  rebuild is faithful at this tolerance")

    if not write:
        print("\n  (check only; pass --write to save states/stepNN.npz)")
        return 0

    sdir = run_dir / "states"
    sdir.mkdir(parents=True, exist_ok=True)
    for c, (analysis, cov_c, t_obs) in out.items():
        np.savez(sdir / f"step{c:02d}.npz",
                 state=np.asarray(analysis).reshape(-1, 1), X=cov_c,
                 t_obs=str(t_obs or ""), reconstructed=True)
        print(f"  wrote {sdir.name}/step{c:02d}.npz")
    print("\n  Written with reconstructed=True, so a figure can say so.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run directory name")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)

    root = config.OUTPUT_DIR / "Border_2_Orchestrator"
    if args.run:
        dirs = [root / args.run]
    else:
        dirs = [d for d in sorted(root.glob("*"))
                if (d / "ensembles").exists() and (d / "metrics.json").exists()
                and not (d / "states").exists()]
    if not dirs:
        print("no runs with ensembles/ and no states/ -- nothing to rebuild")
        return 0

    rc = 0
    for d in dirs:
        cfg = d / "config.json"
        seed = json.loads(cfg.read_text()).get("seed") if cfg.exists() else None
        rc |= rebuild(d, seed, args.write)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
