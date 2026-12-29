# E0' — FARSITE input sensitivity, cycle 1

N=8, 150 m, seed 1234; observed area 4,235 ac; observed equivalent-radius rate 0.94 m/min

| variant | valid | failure_rate | ok_member_wall_s_mean | failed_member_wall_s_mean | failed_over_ok_wall | ensemble_wall_s | median_over_obs | ens_mean_over_obs | median_member_rate_m_min | ens_mean_iou | statuses |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new | 8 | 0% | 0 | — | — | 0 | 0.60x | 0.61x | 0.61 | 0.228 | {'ok': 8} |
| old | 6 | 25% | 0 | 0 | 0.2x | 0 | 0.59x | 0.59x | 0.60 | 0.227 | {'ok': 6, 'farsite_failed': 2} |
| rh_only | 6 | 25% | 0 | 0 | 0.2x | 0 | 0.59x | 0.59x | 0.60 | 0.227 | {'ok': 6, 'farsite_failed': 2} |
| spot_only | 8 | 0% | 0 | — | — | 0 | 0.60x | 0.61x | 0.61 | 0.228 | {'ok': 8} |
| fuel_only | 6 | 25% | 0 | 0 | 0.1x | 0 | 0.59x | 0.59x | 0.60 | 0.227 | {'ok': 6, 'farsite_failed': 2} |
| parser_only | 6 | 25% | 0 | 0 | 0.1x | 0 | 0.59x | 0.59x | 0.60 | 0.227 | {'ok': 6, 'farsite_failed': 2} |

**DRY RUN: FARSITE was stubbed; these numbers mean nothing.**

How to read it:
- **old** should resemble the published cycle 1: about 17% of members failed (52/300), failed members ran 3-4x longer, and the forecast was about 4.2x the observed area. If it does not, the comparison is not measuring what changed.
- **new vs old** is the total effect of patch 04. The single-factor rows attribute it to RH, spotting, fuel moisture or the output parser.
- A drop in failure rate or in failed/ok wall time changes the cost model (paper Exp. 3). A drop in median/obs changes the side finding. Either way the change carries into the E1 baseline.
