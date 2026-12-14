"""
Compare the baseline's forecast ensemble against an orchestrated arm's, cycle by
cycle, over the same members on both sides.

    python tools/compare_forecasts.py outputs/Border_2_Orchestrator/fixed_clean_510918dc

Why this needs its own tool. The two runs store the forecast differently. An arm
writes `zkphat_ensemble` with a `zero_samples` index listing the members that
returned nothing; the baseline pickles `zkphat_ensemble` with no such index, only
a `valid_members` count. Taking a column mean of each and comparing them comes
out wrong in a way that looks like a real difference: the baseline's mean carries
its failed members as degenerate columns and is dragged down, the arm's does not.

So neither side is trusted to say which members are valid. Both are filtered the
same way -- a column is dropped when it does not describe a usable polygon --
and the per-member area distribution is printed alongside the mean, because a
mean that has been pulled by a handful of runaway members is a different fact
from an ensemble that grew uniformly.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ACRE = 4046.86


def _areas(Z: np.ndarray) -> np.ndarray:
    """Area in acres of every column that describes a usable polygon."""
    from shapely import make_valid
    from shapely.geometry import Polygon

    out = []
    for j in range(Z.shape[1]):
        v = np.asarray(Z[:, j]).ravel()
        if len(v) < 6 or not np.all(np.isfinite(v)) or np.allclose(v, 0):
            continue
        try:
            p = make_valid(Polygon(np.c_[v[0::2], v[1::2]]))
            if p.is_empty or p.area <= 0:
                continue
            out.append(p.area / ACRE)
        except Exception:                                        # noqa: BLE001
            continue
    return np.asarray(out)


def _mean_area(Z: np.ndarray) -> float | None:
    """Area of the ensemble MEAN over usable columns -- what the filter uses."""
    from shapely import make_valid
    from shapely.geometry import Polygon

    keep = []
    for j in range(Z.shape[1]):
        v = np.asarray(Z[:, j]).ravel()
        if len(v) >= 6 and np.all(np.isfinite(v)) and not np.allclose(v, 0):
            keep.append(j)
    if not keep:
        return None
    m = Z[:, keep].mean(axis=1)
    try:
        p = make_valid(Polygon(np.c_[m[0::2], m[1::2]]))
        return None if p.is_empty else p.area / ACRE
    except Exception:                                            # noqa: BLE001
        return None


def _row(label: str, Z: np.ndarray | None) -> None:
    if Z is None:
        print(f"  {label:<26}{'-':>10}{'-':>12}{'-':>10}{'-':>10}{'-':>10}{'-':>10}")
        return
    a = _areas(Z)
    mean_of_ens = _mean_area(Z)
    if a.size == 0:
        print(f"  {label:<26}{Z.shape[1]:>10}{0:>12}{'-':>10}{'-':>10}{'-':>10}{'-':>10}")
        return
    print(f"  {label:<26}{Z.shape[1]:>10}{a.size:>12}"
          f"{(mean_of_ens or 0):>10,.0f}{np.median(a):>10,.0f}"
          f"{a.max():>10,.0f}{(a > 4 * np.median(a)).sum():>10}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", help="an orchestrated run directory with ensembles/")
    ap.add_argument("--baseline", default="outputs/Border_2_Real")
    args = ap.parse_args(argv[1:])

    arm = Path(args.arm)
    base = Path(args.baseline)

    pkls = sorted(base.glob("*enkf_results*.pkl"))
    base_ens = []
    if pkls:
        res = pickle.load(open(pkls[0], "rb"))
        base_ens = res.get("zkphat_ensemble") or []
        valid = res.get("valid_members") or []
    else:
        valid = []

    arm_files = sorted((arm / "ensembles").glob("step*.npz")) if (arm / "ensembles").is_dir() else []

    print(f"baseline: {base}\narm:      {arm}\n")
    print(f"  {'':<26}{'columns':>10}{'usable':>12}{'mean ac':>10}"
          f"{'median':>10}{'max':>10}{'runaway':>10}")
    print("  " + "-" * 88)

    n = max(len(base_ens), len(arm_files))
    for i in range(n):
        print(f"  cycle {i + 1}")
        Zb = np.asarray(base_ens[i]) if i < len(base_ens) else None
        _row("baseline", Zb)
        Za = None
        if i < len(arm_files):
            try:
                d = np.load(arm_files[i], allow_pickle=True)
                if "zkphat_ensemble" in set(d.files):
                    Za = np.asarray(d["zkphat_ensemble"])
            except Exception as exc:                             # noqa: BLE001
                print(f"    ! {arm_files[i].name}: {exc}")
        _row(arm.name[:26], Za)
        if valid and i < len(valid):
            print(f"    (baseline recorded {valid[i]} valid members)")
    print("  " + "-" * 88)
    print("\n'mean ac' is the area of the ensemble mean over usable columns -- the")
    print("quantity the filter corrects. 'runaway' counts members more than 4x the")
    print("median: a mean pulled up by a few of those is a different problem from")
    print("an ensemble that grew too fast as a whole.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
