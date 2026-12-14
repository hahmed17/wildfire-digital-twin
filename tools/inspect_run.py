"""
Recover a run's prior -> forecast -> analysis chain from what it left on disk,
without re-running it.

    python tools/inspect_run.py outputs/Border_2_Orchestrator/fixed_clean_510918dc
    python tools/inspect_run.py outputs/Border_2_Orchestrator/*/

Works on runs that died before writing metrics.json. Each cycle's ensemble file
holds `aligned_prior` and `aligned_obs` -- what the update was about to be given
-- and `zkphat_ensemble`, the forecast it was about to be applied to. The
analysis is not in that file, but it does not need to be: the prior of cycle N+1
IS the analysis of cycle N, so two consecutive ensemble files close the chain.
A final cycle with no successor falls back to states/stepNN.npz, then state.npz.

That matters because the analysis is built as `zkphat_mean + (Z_anom @ w)`, so a
cycle that ends near where it started is either a forecast that never grew or a
correction that undid it, and those two have different fixes. This prints both
numbers side by side for every cycle a run got through.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ACRE = 4046.86


def _poly(v):
    from shapely import make_valid
    from shapely.geometry import Polygon
    v = np.asarray(v).ravel()
    if len(v) < 6:
        return None
    return make_valid(Polygon(np.c_[v[0::2], v[1::2]]))


def _ac(v):
    p = _poly(v) if v is not None else None
    return None if p is None or p.is_empty else p.area / ACRE


def _fmt(a, w):
    return f"{'-':>{w}}" if a is None else f"{a:>{w},.0f}"


def _forecast_mean(z, zero):
    zero = set(np.asarray(zero, dtype=int).ravel().tolist())
    keep = [i for i in range(z.shape[1]) if i not in zero]
    zv = z[:, keep] if keep else z
    return zv.mean(axis=1, keepdims=True), len(keep), z.shape[1]


def inspect(run: Path) -> None:
    ens_dir = run / "ensembles"
    if not ens_dir.is_dir():
        print(f"{run.name}: no ensembles/ — nothing to recover")
        return

    steps = sorted(ens_dir.glob("step*.npz"))
    if not steps:
        print(f"{run.name}: ensembles/ is empty")
        return

    loaded = {}
    for p in steps:
        try:
            loaded[int(p.stem.replace("step", ""))] = np.load(p, allow_pickle=True)
        except Exception as exc:                                 # noqa: BLE001
            print(f"  ! {p.name}: {exc}")

    print(f"\n{run.name}")
    print(f"{'cyc':<5}{'prior':>8}{'forecast':>10}{'analysis':>10}{'obs':>9}"
          f"{'valid':>10}   where the analysis came from")
    print("-" * 78)

    for n in sorted(loaded):
        d = loaded[n]
        files = set(getattr(d, "files", []))
        prior = d["aligned_prior"] if "aligned_prior" in files else None
        obs = d["aligned_obs"] if "aligned_obs" in files else None
        fmean = valid = total = None
        if "zkphat_ensemble" in files:
            fmean, valid, total = _forecast_mean(
                np.asarray(d["zkphat_ensemble"]),
                d["zero_samples"] if "zero_samples" in files else [])

        # The next cycle's prior is this cycle's analysis.
        analysis, src = None, "—"
        nxt = loaded.get(n + 1)
        if nxt is not None and "aligned_prior" in set(getattr(nxt, "files", [])):
            analysis, src = nxt["aligned_prior"], f"prior of cycle {n + 1}"
        else:
            sp = run / "states" / f"step{n:02d}.npz"
            fin = run / "state.npz"
            if sp.exists():
                try:
                    analysis, src = np.load(sp, allow_pickle=True)["state"], sp.name
                except Exception:                                # noqa: BLE001
                    pass
            elif fin.exists():
                try:
                    z = np.load(fin, allow_pickle=True)
                    key = "state" if "state" in set(z.files) else z.files[0]
                    analysis, src = z[key], "state.npz (final cycle only)"
                except Exception:                                # noqa: BLE001
                    pass

        vt = "-" if valid is None else f"{valid}/{total}"
        print(f"{n:<5}{_fmt(_ac(prior), 8)}{_fmt(_ac(fmean), 10)}"
              f"{_fmt(_ac(analysis), 10)}{_fmt(_ac(obs), 9)}{vt:>10}   {src}")

    print("-" * 78)
    print("areas in acres; 'valid' is members that returned a perimeter")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    for a in argv[1:]:
        inspect(Path(a))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
