"""
Inventory the arm directories under an output root, and optionally delete the
ones that would otherwise waste or corrupt the next batch.

    python tools/arm_status.py                      # list, delete nothing
    python tools/arm_status.py --delete-partial     # remove unfinished arms
    python tools/arm_status.py --delete-unscored    # remove finished-but-unscored
    python tools/arm_status.py --delete-partial --delete-unscored --yes

Why this is not just `rm -rf`. run_arms.py skips an arm when its directory holds
both metrics.json and config.json with a matching ensemble size and seed. It
does not look at whether the metrics are usable. That gives three states, and
only one of them is safe to leave alone:

  COMPLETE    metrics.json with per-cycle IoU. Skipped on the next run, and
              should be: that is what resumability is for.

  UNSCORED    metrics.json written, but accuracy is null -- the run finished its
              cycles and scoring failed. Also skipped on the next run, which is
              the dangerous case: the arm looks done and never runs again, and
              the batch quietly reports nothing for it. Delete these.

  PARTIAL     no metrics.json: the run died mid-flight. Not skipped, so leaving
              it costs nothing but disk. Delete them to keep the root readable.

Deleting is opt-in per state, prints every path first, and asks before it acts
unless --yes is given.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

COMPLETE, UNSCORED, PARTIAL = "COMPLETE", "UNSCORED", "PARTIAL"


def classify(d: Path) -> tuple[str, dict]:
    """One arm directory's state, with the facts behind it."""
    info: dict = {"cycles": 0, "mean_iou": None, "n": None, "seed": None,
                  "decisions": (d / "decisions.csv").exists()}
    cfg, met = d / "config.json", d / "metrics.json"

    if cfg.exists():
        try:
            c = json.loads(cfg.read_text())
            info["n"] = c.get("ensemble_size_override")
            info["seed"] = c.get("seed")
        except Exception:                                        # noqa: BLE001
            pass

    if not met.exists() or not cfg.exists():
        return PARTIAL, info

    try:
        m = json.loads(met.read_text())
    except Exception:                                            # noqa: BLE001
        return PARTIAL, info

    cycles = m.get("cycles", []) or []
    info["cycles"] = len(cycles)

    # The run-level key is `iou_mean`. Accept `mean_iou` too, and fall back to the
    # per-cycle scores: reading one spelling and trusting a null answer is how an
    # arm that scored perfectly well gets reported as unscored, and this tool
    # exists to tell people what to delete.
    acc = m.get("accuracy") or {}
    mean = acc.get("iou_mean", acc.get("mean_iou"))
    if mean is None:
        per = [c.get("iou") for c in cycles if c.get("iou") is not None]
        mean = sum(per) / len(per) if per else None
    info["mean_iou"] = mean
    return (COMPLETE if mean is not None else UNSCORED), info


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", default=None,
                    help="defaults to replay.OUTPUT_ROOT")
    ap.add_argument("--delete-partial", action="store_true")
    ap.add_argument("--delete-unscored", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation")
    args = ap.parse_args(argv[1:])

    root = Path(args.output_root) if args.output_root else None
    if root is None:
        try:
            from orchestrator import replay
            root = Path(replay.OUTPUT_ROOT)
        except Exception as exc:                                 # noqa: BLE001
            print(f"could not import replay for OUTPUT_ROOT ({exc}); "
                  "pass --output-root")
            return 2

    if not root.exists():
        print(f"no such output root: {root}")
        return 2

    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not dirs:
        print(f"{root}: no arm directories")
        return 0

    buckets: dict[str, list[Path]] = {COMPLETE: [], UNSCORED: [], PARTIAL: []}
    print(f"{root}\n")
    print(f"{'arm':<40}{'state':<10}{'N':>5}{'seed':>7}{'cyc':>5}{'mean IoU':>10}  dec")
    print("-" * 82)
    for d in dirs:
        state, i = classify(d)
        buckets[state].append(d)
        iou = "-" if i["mean_iou"] is None else f"{i['mean_iou']:.3f}"
        print(f"{d.name:<40}{state:<10}{str(i['n'] or '-'):>5}{str(i['seed'] or '-'):>7}"
              f"{i['cycles']:>5}{iou:>10}  {'y' if i['decisions'] else '-'}")

    print("-" * 82)
    print(f"{len(buckets[COMPLETE])} complete, {len(buckets[UNSCORED])} unscored, "
          f"{len(buckets[PARTIAL])} partial")

    if buckets[UNSCORED]:
        print(f"\n  ! {len(buckets[UNSCORED])} arm(s) finished without a score. "
              "run_arms will SKIP these,\n    so the next batch reports nothing "
              "for them. Delete them to make them run again.")

    targets: list[Path] = []
    if args.delete_partial:
        targets += buckets[PARTIAL]
    if args.delete_unscored:
        targets += buckets[UNSCORED]
    if not targets:
        if args.delete_partial or args.delete_unscored:
            print("\nnothing to delete.")
        return 0

    print(f"\nWould delete {len(targets)} directory(ies):")
    for t in targets:
        print(f"  {t}")
    if not args.yes:
        reply = input("\ndelete these? [y/N] ").strip().lower()
        if reply not in ("y", "yes"):
            print("nothing deleted.")
            return 0
    for t in targets:
        shutil.rmtree(t)
        print(f"deleted {t.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
