"""
Run the corrected baseline notebook (border2_experiment.ipynb) headless at several
seeds, for Experiment 1 of the revised URGE-CC paper.

    python tools/run_baseline_seeds.py                      # seeds 1234 2345 3456
    python tools/run_baseline_seeds.py --seeds 2345 3456
    python tools/run_baseline_seeds.py --dry-run            # show the edits, run nothing

Each seed runs the notebook's code cells as one script, with four edits:

  * FIRE_NAME 'Border_2_Real' -> 'Border_2_Baseline_s<seed>' (cells 3 and 7), so the
    outputs land in outputs/Border_2_Baseline_s<seed>/ and the published run's
    checkpoints and pickle are never touched or resumed from;
  * RANDOM_SEED = 1234 -> <seed> (cell 11);
  * WDT_FARSITE_TMP "/tmp/farsite_wdt" -> "/tmp/farsite_baseline" (cell 2). This one
    matters while run_arms is going: cell 3 deletes everything in the FARSITE scratch
    directory, and the arms use /tmp/farsite_wdt. Sharing it would wipe the running
    arm's working files;
  * matplotlib runs headless (MPLBACKEND=Agg), so plt.show() is a no-op.

Every edit must match exactly the expected number of times or nothing runs: if the
notebook has changed, this stops rather than running something else.

Seeds run one after another, each to its own log in outputs/. Score them with

    python tools/rescore_baseline.py --run outputs/Border_2_Baseline_s<seed>

(right-hand column: the analyses against full-resolution truth, the same scoring
the arms' metrics.json uses).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "border2_experiment.ipynb"
ARMS_SCRATCH = "/tmp/farsite_wdt"
BASELINE_SCRATCH = "/tmp/farsite_baseline"

# (old, new, expected count across all code cells)
def _edits(seed: int):
    return [
        ("FIRE_NAME = 'Border_2_Real'", f"FIRE_NAME = 'Border_2_Baseline_s{seed}'", 2),
        ("RANDOM_SEED = 1234", f"RANDOM_SEED = {seed}", 1),
        (f'os.environ["WDT_FARSITE_TMP"] = "{ARMS_SCRATCH}"',
         f'os.environ["WDT_FARSITE_TMP"] = "{BASELINE_SCRATCH}"', 1),
    ]


def build_script(seed: int) -> str:
    nb = json.loads(NOTEBOOK.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        for line in c.splitlines():
            s = line.strip()
            if s.startswith(("%", "!")) or "get_ipython" in s:
                raise SystemExit(f"notebook has IPython-only syntax, cannot run as a script: {line!r}")
    src = "\n\n# %% ----------------------------------------------------------------\n".join(cells)
    for old, new, n in _edits(seed):
        found = src.count(old)
        if found != n:
            raise SystemExit(f"expected {n} occurrence(s) of {old!r} in the notebook, "
                             f"found {found}; the notebook has changed, not running")
        src = src.replace(old, new)
    if ARMS_SCRATCH in src:
        raise SystemExit(f"{ARMS_SCRATCH} still appears in the script; refusing to "
                         "run (cell 3 would clear the arms' scratch directory)")
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 2345, 3456])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": f"src:.:{os.environ.get('PYTHONPATH', '')}"}
    env.pop("WDT_FARSITE_TMP", None)          # the script sets its own, in cell 2
    failed = []
    for seed in args.seeds:
        script = ROOT / "outputs" / f"baseline_s{seed}.py"
        log = ROOT / "outputs" / f"baseline_s{seed}.log"
        src = build_script(seed)
        if args.dry_run:
            print(f"seed {seed}: would write {script.relative_to(ROOT)}, log to "
                  f"{log.relative_to(ROOT)}, outputs to outputs/Border_2_Baseline_s{seed}/")
            for old, new, n in _edits(seed):
                print(f"    {n} x  {old}  ->  {new}")
            continue
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(src)
        print(f"seed {seed}: running, log {log.relative_to(ROOT)}", flush=True)
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "-u", str(script)], cwd=ROOT, env=env,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"seed {seed}: EXIT CODE {rc}", flush=True)
        if rc != 0:
            failed.append(seed)
    if failed:
        print(f"FAILED seeds: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
