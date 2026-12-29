"""
Run the Fixed vs Rule experiment arms for Border 2.

    # from the repo root, after the baseline finishes (it holds all 12 workers)
    python -m orchestrator.run_arms --smoke          # ~1 h, proves the fault path too
    python -m orchestrator.run_arms                  # the 17 arms, ~52 h
    python -m orchestrator.run_arms --table          # just reprint the results table

Design
------
Two groups, because decisions and accuracy need different ensemble sizes:

  decisions  N=48, all five scenarios, fixed and rule       10 runs, ~1.9 h each
             The agents' choices barely depend on N -- containment, growth, obs age
             and wind shift never touch the ensemble, and normalized_innovation is
             stable across N -- so a small ensemble buys the full decision table
             cheaply.

  accuracy   N=300, clean only, fixed and rule only        2 runs, ~11.9 h each
             IoU against the true perimeter does depend on N, and N=300 is what the
             baseline used, so these are the runs that compare to it.

The cheap group runs first: it surfaces any problem in the FARSITE path in 2 hours
rather than 12, and leaves a useful result on disk if the long runs are interrupted.

N is a multiple of the worker count on purpose. Wall time per step is
ceil(N/workers) batches, so N=48 and N=60 both cost 5 batches at 12 workers --
48 wastes nothing, 50 leaves a batch almost idle.

Why N and resolution are pinned
-------------------------------
RulePolicy would otherwise size the ensemble itself from the operator deadline.
Both are overridden here so the ONLY difference between the Fixed and Rule arms is
the decisions the agents make; otherwise an accuracy gap could just as well be the
two arms having run different ensemble sizes. Deadline-driven plan sizing is worth
measuring, but as its own experiment (sweep deadline_min, hold the policy fixed).

Resumable: an arm whose directory already holds metrics.json is skipped, so a
failure part-way costs only the arm that failed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

from orchestrator import metrics, replay

# Matches border2_experiment.ipynb's RANDOM_SEED, so the arms draw their member
# winds from the same stream the baseline did.
SEED = 1234

WORKERS = 12
RESOLUTION_M = 150        # the baseline's DIST_RES / PERIM_RES
DEADLINE_MIN = 60.0

SCENARIOS = ["clean", "shifted_obs", "mislabeled_obs", "stale_obs", "weather_failure"]
FAULT_SCENARIOS = [s for s in SCENARIOS if s != "clean"]

# (label, policies, scenario, ensemble_size)
# `clean` is included in the N=48 group as a within-group control: it is what shows
# RulePolicy does NOT reject good observations. Without it the decision table only
# demonstrates true positives, and "does it cry wolf?" is the first thing a reader
# will ask. Two extra runs, ~4 h. Drop them with --no-clean-control if the budget
# is tight; the N=300 clean arms cover the same ground at a different N.
# The language-model policy was left out of the arms until there was a divergence
# invariant to contain it. In the four-member pilot it selected
# inflate_and_assimilate at all three cycles and the filter diverged -- the
# analysis ended 340 km from truth with an area three orders of magnitude too
# large, and no guardrail caught it, because the three invariants constrain how an
# OBSERVATION is used and none of them looks at what the filter produces.
# checks.analysis_diverged now does: steps.apply_assimilation measures every
# analysis against the prior it started from and falls back to the forecast mean
# when the centroid outruns the wind-scaled spread ceiling or the area moves by two
# orders of magnitude. That makes an LLM arm bounded rather than unusable, so the
# policy is back in the decision group -- which is where it belongs, since what is
# interesting about it is how it judges degraded observations, not what it does on
# a clean stream.
DECISION_POLICIES = ("fixed", "rule", "llm")

# The accuracy group deliberately stays at two policies. On the clean scenario at
# full ensemble size every policy should accept every observation and apply the
# standard update, so an LLM arm there spends 11.9 hours re-measuring what the rule
# arm already shows. What is interesting about the LLM is how it judges degraded
# observations, and the decision group covers all five scenarios at a sixth of the
# cost per arm.
ACCURACY_POLICIES = ("fixed", "rule")

DECISION_ARMS = [(f"{p}/{s}", p, s, 48, SEED)
                 for s in SCENARIOS for p in DECISION_POLICIES]
DECISION_ARMS_NO_CONTROL = [a for a in DECISION_ARMS if a[2] != "clean"]
ACCURACY_ARMS = [(f"{p}/clean@300", p, "clean", 300, SEED) for p in ACCURACY_POLICIES]

# Replicates of one configuration at other seeds, to measure run-to-run spread
# with the policy held fixed. The smoke run showed two replays with identical
# decisions and the same seed diverging -- members failed at different sub-steps
# and final IoU differed by 0.014 -- so FARSITE contributes variance of its own,
# and without an estimate of it there is no way to say whether a difference
# between configurations is real. rule/shifted_obs is the arm chosen because it is
# the one the headline comparison quotes: its variance includes fault handling,
# the synthesis path and member failure, so it bounds the others rather than
# understating them.
VARIANCE_SEEDS = (2345, 3456)

# --- Reruns for the revised URGE-CC paper (fixed code, corrected forward model) --
# With spotting off and the scratch directory on local disk, an N=300 replay of
# all three cycles takes roughly 1.5-2 h instead of ~12-15 h, so every experiment
# can run at full ensemble size. Ordered by what the paper needs first:
#   E1  fixed/clean at three seeds -- the equivalence check against the baseline
#       notebook (run separately at the same seeds) and the run-to-run floor that
#       every other comparison is measured against;
#   E4  clean controls for the rule and language-model policies, then every
#       policy against every fault, at full size, so the paper can report
#       detection AND accuracy against truth instead of path coverage;
#   E5  the four-member language-model pilot again, to see whether the 340 km
#       divergence survives the inflation and innovation fixes.
# Written to their own output root (Border_2_Revision): _already_done matches on
# policy/scenario/N/seed, so in the old root the buggy-code fixed_clean run would
# count as done and the rerun would be skipped.
REVISION_SEEDS = (1234, 2345, 3456)
REVISION_ROOT = replay.OUTPUT_ROOT.parent / "Border_2_Revision"
REVISION_ARMS = (
    [(f"fixed/clean@300 seed{sd}", "fixed", "clean", 300, sd) for sd in REVISION_SEEDS]
    + [(f"{p}/clean@300", p, "clean", 300, SEED) for p in ("rule", "llm")]
    + [(f"{p}/{s}@300", p, s, 300, SEED)
       for s in FAULT_SCENARIOS for p in ("fixed", "rule", "llm")]
    + [("llm/clean@4 (E5 pilot)", "llm", "clean", 4, SEED)]
    # Inflation controls, queued last. The rule and LLM policies inflated at every
    # clean cycle (innovation -2.5 to -3.4: FARSITE over-predicts spread), so their
    # gain over fixed/clean could be inflation itself rather than deciding when to
    # inflate. These inflate by the rule policy's factor and by the LLM's usual
    # one at every cycle, with no decision, at the rule/LLM arms' seed.
    + [(f"fixed-infl{f}/clean@300", f"fixed-infl{f}", "clean", 300, SEED)
       for f in ("1.4", "2.0")]
    # Seed replicates for Experiment 4. Every fault arm above is one seed, while
    # fixed/clean's cycle-2 IoU already spans 0.55-0.75 across REVISION_SEEDS, so
    # the fault-cost gap (about -0.15 under rule against -0.33 under fixed for a
    # shifted perimeter) needs a spread of its own. rule/clean is each seed's
    # reference for the rule arm; fixed/clean at these seeds is already above.
    + [(f"{p}/{s}@300 seed{sd}", p, s, 300, sd)
       for sd in REVISION_SEEDS if sd != SEED
       for p, s in (("rule", "clean"), ("rule", "shifted_obs"),
                    ("fixed", "shifted_obs"))]
)

# Hours per arm for the estimate printed before a run. Measured on the corrected
# forward model (E0', cycle 1, N=48: 304 s) and scaled by rounds and interval.
HOURS_PER_ARM = {4: 0.1, 48: 0.3, 300: 2.0}
VARIANCE_ARMS = [(f"rule/shifted_obs@seed{sd}", "rule", "shifted_obs", 48, sd)
                 for sd in VARIANCE_SEEDS]


def _already_done(out_root: Path, policies: str, scenario: str,
                  ensemble_size: int, seed: int) -> Path | None:
    """An arm's directory, if a completed run for it already exists."""
    for d in sorted(out_root.glob(f"{policies}_{scenario}_*")):
        mpath = d / "metrics.json"
        cpath = d / "config.json"
        if not (mpath.exists() and cpath.exists()):
            continue
        try:
            cfg = json.loads(cpath.read_text())
        except Exception:
            continue
        # The seed has to be part of the match. Without it a replicate run --
        # same policy, same scenario, different seed -- is indistinguishable from
        # the original and gets skipped, which silently defeats the point of
        # running it. config.json has recorded the seed all along.
        if (cfg.get("ensemble_size_override") == ensemble_size
                and cfg.get("seed") == seed):
            return d
    return None


def run_arm(label: str, policies: str, scenario: str, ensemble_size: int,
            out_root: Path, dry_run: bool = False,
            seed: int = SEED) -> dict | None:
    done = _already_done(out_root, policies, scenario, ensemble_size, seed)
    if done is not None:
        print(f"  SKIP  {label:24s} already complete -> {done.name}", flush=True)
        return metrics.load_metrics(done / "metrics.json")

    if dry_run:
        print(f"  PLAN  {label:24s} N={ensemble_size} res={RESOLUTION_M} "
              f"scenario={scenario}", flush=True)
        return None

    print(f"  RUN   {label:24s} N={ensemble_size} res={RESOLUTION_M} ...",
          flush=True)
    t0 = time.time()
    try:
        result = replay.replay(
            policies=policies, scenario=scenario,
            ensemble_size=ensemble_size, resolution_m=RESOLUTION_M,
            workers=WORKERS, deadline_min=DEADLINE_MIN,
            output_root=out_root, seed=seed)
    except Exception:
        print(f"  FAIL  {label:24s} after {timedelta(seconds=int(time.time()-t0))}",
              flush=True)
        traceback.print_exc()
        return None

    print(f"  DONE  {label:24s} {timedelta(seconds=int(time.time()-t0))}  "
          f"-> {result.out_dir.name}", flush=True)
    print(result.summary(), flush=True)
    return result.scored


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--smoke", action="store_true",
                    help="two tiny runs (N=4) covering the rule rejection path and the plain path, then stop (~1 h)")
    ap.add_argument("--decisions-only", action="store_true",
                    help="the 10 N=48 arms only (~19 h)")
    ap.add_argument("--accuracy-only", action="store_true",
                    help="the 2 N=300 arms only (~24 h)")
    ap.add_argument("--table", action="store_true",
                    help="reprint the table from completed runs, run nothing")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would run, without running it")
    ap.add_argument("--no-clean-control", action="store_true",
                    help="drop the two N=48 clean arms (10 runs instead of 12, ~41 h)")
    ap.add_argument("--variance", action="store_true",
                    help=f"also run {len(VARIANCE_ARMS)} replicate(s) of "
                         "rule/shifted_obs at other seeds (+1.9 h each)")
    ap.add_argument("--variance-only", action="store_true",
                    help="the replicate arms only")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the LLM arms without the deferral notice")
    ap.add_argument("--revision", action="store_true",
                    help=f"the {len(REVISION_ARMS)} arms for the revised URGE-CC paper "
                         "(all N=300, plus the N=4 LLM pilot), written to "
                         "outputs/Border_2_Revision unless --output-root is given")
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args(argv)

    out_root = Path(args.output_root or (REVISION_ROOT if args.revision
                                         else replay.OUTPUT_ROOT))
    out_root.mkdir(parents=True, exist_ok=True)

    # The LLM arms need a key that may not be in hand yet. Rather than failing on
    # the first decision of the first LLM arm -- which, in the default ordering,
    # happens a couple of hours in -- defer them and say so. Deferring is safe
    # because a completed arm is skipped on a later invocation, so adding the key
    # and re-running executes only the arms that are missing. It is announced
    # loudly on purpose: a quietly shortened experiment is worse than a failed one.
    deferred: list[tuple] = []
    if any(a[1] == "llm" for a in (DECISION_ARMS + ACCURACY_ARMS + REVISION_ARMS)):
        import os
        if not os.environ.get("NRP_LLM_API_KEY"):
            # Both files, in the same order llm.py uses. Loading only .env here
            # while llm.py also reads user_info.env means a key in the second file
            # works for the policies but not for this check, so the arms get
            # deferred with the key sitting right there. .env first: load_dotenv
            # does not overwrite a value already set.
            try:
                from dotenv import load_dotenv
                root = Path(__file__).resolve().parents[1]
                for candidate in (".env", "user_info.env"):
                    p_env = root / candidate
                    if p_env.exists():
                        load_dotenv(p_env)
            except ImportError:
                pass
        if not os.environ.get("NRP_LLM_API_KEY") and not args.no_llm:
            print("!" * 78)
            print("NRP_LLM_API_KEY is not set, so the LLM arms are DEFERRED, not run.")
            print("The fixed and rule arms proceed. When the key is available, re-run")
            print("the same command: completed arms are skipped and only the LLM arms")
            print("will execute. Pass --no-llm to silence this notice.")
            print("!" * 78)
            print(flush=True)

    decision = (DECISION_ARMS_NO_CONTROL if args.no_clean_control
                else DECISION_ARMS)
    if args.revision:
        arms = REVISION_ARMS
    elif args.smoke:
        # rule/shifted_obs is the one cheap arm worth an hour: it is the only
        # configuration that exercises the rule policy's rejection branch, the
        # materialised fault file, the never-skip-without-state guardrail and the
        # ground-truth scoring split all in the same run. fixed/clean follows as
        # the control -- it proves the plain path still completes when nothing is
        # wrong, which is what tells you a smoke failure is the fault handling
        # rather than FARSITE itself.
        arms = [("smoke rule/shifted", "rule", "shifted_obs", 4, SEED),
                ("smoke fixed/clean", "fixed", "clean", 4, SEED)]
    elif args.decisions_only:
        arms = decision
    elif args.accuracy_only:
        arms = ACCURACY_ARMS
    elif args.variance_only:
        arms = VARIANCE_ARMS
    else:
        arms = decision + ACCURACY_ARMS           # cheap group first, on purpose
        if args.variance:
            arms = arms + VARIANCE_ARMS

    # Measured on the baseline: 42,827 s of ensemble time at N=300 across three
    # cycles, and four rounds instead of twenty-five at N=48.
    import os as _os
    if not _os.environ.get("NRP_LLM_API_KEY"):
        before = len(arms)
        deferred = [a for a in arms if a[1] == "llm"]
        arms = [a for a in arms if a[1] != "llm"]
        if before != len(arms):
            print(f"deferred {len(deferred)} LLM arm(s): "
                  f"{', '.join(a[0] for a in deferred)}\n")

    est = sum(HOURS_PER_ARM.get(n, 2.0) for _, _, _, n, _ in arms)
    print(f"{len(arms)} arm(s), roughly {est:.0f} h if none are already complete")
    print(f"output root: {out_root}\n")

    scored: dict[str, dict] = {}
    if not args.table:
        for label, policies, scenario, n, sd in arms:
            got = run_arm(label, policies, scenario, n, out_root, seed=sd,
                          dry_run=args.dry_run)
            if got is not None:
                scored[label] = got
            print(flush=True)

    # Pick up every completed run, including ones from earlier invocations.
    for label, policies, scenario, n, sd in (
            REVISION_ARMS if args.revision else
            (decision + ACCURACY_ARMS
             + (VARIANCE_ARMS if args.variance or args.variance_only else []))):
        if label in scored:
            continue
        done = _already_done(out_root, policies, scenario, n, sd)
        if done is not None:
            scored[label] = metrics.load_metrics(done / "metrics.json")

    if not scored:
        print("No completed runs to tabulate.")
        return 0

    print("=" * 78)
    print("RESULTS")
    print("=" * 78)
    table = metrics.compare_runs(scored)
    try:
        import pandas as pd
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(table.to_string())
        table.to_csv(out_root / "arms_comparison.csv")
        print(f"\nwritten: {out_root / 'arms_comparison.csv'}")
    except ImportError:
        for row in table:
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())