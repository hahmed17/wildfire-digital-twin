# E0' — FARSITE input sensitivity, cycle 1

N=48, 150 m, seed 1234; observed area 4,235 ac; observed equivalent-radius rate 0.94 m/min

| variant | valid | failure_rate | ok_member_wall_s_mean | failed_member_wall_s_mean | failed_over_ok_wall | ensemble_wall_s | median_over_obs | ens_mean_over_obs | median_member_rate_m_min | ens_mean_iou | statuses |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new | 47 | 2% | 63 | 47 | 0.7x | 304 | 6.75x | 6.52x | 3.31 | 0.107 | {'ok': 47, 'farsite_failed': 1} |
| old | 35 | 27% | 51 | 1232 | 24.0x | 2517 | 3.52x | 2.78x | 2.24 | 0.128 | {'ok': 35, 'farsite_failed': 13} |
| rh_only | 36 | 25% | 54 | 1134 | 20.9x | 1503 | 3.99x | 3.72x | 2.42 | 0.120 | {'ok': 36, 'farsite_failed': 12} |
| spot_only | 47 | 2% | 36 | 43 | 1.2x | 170 | 3.40x | 3.30x | 2.19 | 0.104 | {'ok': 47, 'farsite_failed': 1} |
| fuel_only | 35 | 27% | 51 | 1232 | 24.0x | 2520 | 3.52x | 2.78x | 2.24 | 0.128 | {'ok': 35, 'farsite_failed': 13} |
| parser_only | 34 | 29% | 78 | 1180 | 15.1x | 2445 | 5.99x | 5.37x | 3.09 | 0.120 | {'ok': 34, 'farsite_failed': 14} |
| new_rh_old | 48 | 0% | 45 | — | — | 217 | 5.18x | 4.76x | 2.83 | 0.118 | {'ok': 48} |
| new_fuel_old | 47 | 2% | 90 | 75 | 0.8x | 419 | 6.75x | 6.52x | 3.31 | 0.107 | {'ok': 47, 'farsite_failed': 1} |

How to read it:
- **old** should resemble the published cycle 1: about 17% of members failed (52/300), failed members ran 3-4x longer, and the forecast was about 4.2x the observed area. If it does not, the comparison is not measuring what changed.
- **new vs old** is the total effect of patch 04. The single-factor rows attribute it to RH, spotting, fuel moisture or the output parser.
- A drop in failure rate or in failed/ok wall time changes the cost model (paper Exp. 3). A drop in median/obs changes the side finding. Either way the change carries into the E1 baseline.
