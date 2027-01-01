"""Find where the notebook baseline and the orchestrated fixed policy part ways
at the same seed. Read-only. Run from the repo root:

    python tools/compare_baseline_orch.py            # seed 1234
    python tools/compare_baseline_orch.py --seed 2345

Compares, cycle by cycle: the wind each member was given, which members failed,
and the perimeter area each member produced. The first cycle and member where
they differ says which input differs.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1234)
a = ap.parse_args()

nb_dir = Path(f"outputs/Border_2_Baseline_s{a.seed}")
orch = None
for d in glob.glob("outputs/Border_2_Revision/fixed_clean_*/"):
    if json.load(open(d + "config.json")).get("seed") == a.seed:
        orch = Path(d)
if not nb_dir.exists() or orch is None:
    raise SystemExit(f"missing: {nb_dir} exists={nb_dir.exists()}  orchestrated fixed/clean seed {a.seed}={orch}")


def members(p):
    out = {}
    for r in csv.DictReader(open(p)):
        out.setdefault(int(r["step"]), {})[int(r["member"])] = r
    return out


nb, oc = members(nb_dir / "members.csv"), members(orch / "members.csv")
print(f"notebook: {nb_dir}\norchestrated: {orch}\n")

if (nb_dir / "prep.csv").exists():
    print("notebook weather per cycle (prep.csv):")
    for r in csv.DictReader(open(nb_dir / "prep.csv")):
        if r["action"] == "query_weather":
            print(f"  step {r['step']}: {r['detail']}  {r['status']}")
print("orchestrated weather per cycle (decisions.csv):")
for r in csv.DictReader(open(orch / "decisions.csv")):
    if r["node"] == "weather":
        print(f"  {r['sim_time'][:16]}: window from {r['window_start'][:16]}, {r['window_hours']} h; {r['reason'][:60]}")
print()

for step in sorted(set(nb) | set(oc)):
    a_, b_ = nb.get(step, {}), oc.get(step, {})
    common = sorted(set(a_) & set(b_))
    wind_diff = [m for m in common
                 if abs(float(a_[m]["wind_speed_mph"]) - float(b_[m]["wind_speed_mph"])) > 1e-6
                 or abs(float(a_[m]["wind_dir_deg"]) - float(b_[m]["wind_dir_deg"])) > 1e-6]
    fail_a = {m for m, r in a_.items() if r["status"] != "ok"}
    fail_b = {m for m, r in b_.items() if r["status"] != "ok"}
    both_ok = [m for m in common if m not in fail_a | fail_b]
    area_diff = [m for m in both_ok
                 if abs(float(a_[m]["perimeter_area_m2"] or 0) - float(b_[m]["perimeter_area_m2"] or 0)) > 1.0]
    print(f"cycle {step + 1}: members {len(a_)} / {len(b_)}")
    print(f"  wind differs for {len(wind_diff)} members" +
          (f", first m{wind_diff[0]}: notebook {a_[wind_diff[0]]['wind_speed_mph']} mph "
           f"{a_[wind_diff[0]]['wind_dir_deg']} deg, orchestrated {b_[wind_diff[0]]['wind_speed_mph']} mph "
           f"{b_[wind_diff[0]]['wind_dir_deg']} deg" if wind_diff else ""))
    print(f"  failed: notebook {len(fail_a)}, orchestrated {len(fail_b)}, in both {len(fail_a & fail_b)}")
    print(f"  area differs for {len(area_diff)} of {len(both_ok)} members that ran in both" +
          (f", first m{area_diff[0]}: {float(a_[area_diff[0]]['perimeter_area_m2'])/4046.86:.0f} ac vs "
           f"{float(b_[area_diff[0]]['perimeter_area_m2'])/4046.86:.0f} ac" if area_diff else ""))
    print(f"  forecast interval (min): notebook {a_[common[0]]['forecast_interval_min'] if common else '?'}, "
          f"orchestrated {b_[common[0]]['forecast_interval_min'] if common else '?'}")
    print()
