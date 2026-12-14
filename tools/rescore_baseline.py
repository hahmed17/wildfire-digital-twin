"""
Score the baseline's real analyses, and show what was scored instead.

    python tools/rescore_baseline.py
    python tools/rescore_baseline.py --run outputs/Border_2_Real

The baseline notebook checkpoints the wrong array:

    np.savez(log_dir / f'state_step{t}.npz',
         state=current_state, X=X, t_obs=str(t_end))   # cell 19

`current_state` is the state going INTO cycle t. `adjusted_state`, the analysis
coming out of it, is unpacked a few lines earlier and never written. So every
state_step{t}.npz holds cycle t's prior, and anything that read those files as
analyses was reading each cycle's input as its output -- scoring the initial
condition as cycle 1's result.

The analyses themselves survived, in Border_2_Real_enkf_results.pkl under
`analysis_geom`, written straight from the update's return value in the same
loop. This scores those against the same truth perimeters the arms are scored
against, and prints the state_step series beside them so the shift is visible
rather than asserted.

Nothing here re-runs the filter. Both series come off disk.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ACRE = 4046.86


def _ac(poly_or_vec) -> float | None:
    from orchestrator.metrics import state_to_polygon
    from shapely.geometry import Polygon
    p = (poly_or_vec if isinstance(poly_or_vec, Polygon)
         else state_to_polygon(poly_or_vec))
    return None if p is None or p.is_empty else p.area / ACRE


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/Border_2_Real")
    ap.add_argument("--n-vertex", type=int, default=20)
    args = ap.parse_args(argv[1:])

    run = Path(args.run)
    pkls = sorted(run.glob("*enkf_results*.pkl"))
    if not pkls:
        print(f"no enkf_results pickle in {run}")
        return 2

    res = pickle.load(open(pkls[0], "rb"))
    analyses = res.get("analysis_geom") or []
    if not analyses:
        print(f"{pkls[0].name} has no analysis_geom")
        return 2

    from orchestrator import metrics, replay

    truth = replay._truth_perimeters(replay.PERIMETER_FILE)   # full-resolution truth
    if not truth:
        print("could not load truth perimeters")
        return 2

    # The checkpoints, in the order anything reading them would have taken them.
    steps = sorted(run.glob("state_step*.npz"),
                   key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
    ckpt = []
    for p in steps:
        try:
            ckpt.append(np.load(p, allow_pickle=True)["state"])
        except Exception:                                        # noqa: BLE001
            ckpt.append(None)

    print(f"{run}\n")
    print(f"{'cycle':<7}{'what was scored':<34}{'what should be':<34}")
    print(f"{'':<7}{'(state_step[c-1], the prior)':<34}{'(analysis_geom, the analysis)':<34}")
    print("-" * 75)
    print(f"{'':<7}{'area ac':>10}{'IoU':>9}{'areaErr':>9}"
          f"{'area ac':>13}{'IoU':>9}{'areaErr':>9}")
    print("-" * 75)

    rows = []
    for cycle in sorted(truth):
        t = truth[cycle]
        old = ckpt[cycle - 1] if cycle - 1 < len(ckpt) else None
        new = analyses[cycle - 1] if cycle - 1 < len(analyses) else None

        so = metrics.score_perimeter(old, t) if old is not None else {}
        sn = metrics.score_perimeter(new, t) if new is not None else {}

        def f(d, k, w=9, p=3):
            v = d.get(k)
            return f"{'-':>{w}}" if v is None else f"{v:>{w}.{p}f}"

        print(f"{cycle:<7}{(_ac(old) or 0):>10,.0f}{f(so,'iou')}"
              f"{f(so,'area_error_frac')}"
              f"{(_ac(new) or 0):>13,.0f}{f(sn,'iou')}"
              f"{f(sn,'area_error_frac')}")
        rows.append((cycle, so.get("iou"), sn.get("iou")))

    print("-" * 75)
    good_old = [r[1] for r in rows if r[1] is not None]
    good_new = [r[2] for r in rows if r[2] is not None]
    if good_old:
        print(f"{'mean':<7}{'':>10}{sum(good_old)/len(good_old):>9.3f}"
              f"{'':>9}{'':>13}{sum(good_new)/len(good_new):>9.3f}")

    print("\nThe left column is what Experiment 1 reported for the baseline. "
          "The right\ncolumn is the same run's actual analyses, scored the same "
          "way, off the same\ndisk. Neither required re-running anything.")
    if good_old and good_new and sum(good_new) > sum(good_old):
        print("\nThe baseline tracked the fire. What was scored was its input, "
              "one cycle\nbehind, so the comparison measured a checkpointing "
              "bug rather than a filter.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
