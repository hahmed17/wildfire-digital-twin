# E0 — offline re-analysis of cycle 1

## Forecasts

| forecast | members | valid | mean member area (ac) | median (ac) |
|---|---|---|---|---|
| baseline | 300 | 248 | 17,796 | 17,702 |
| fixed | 300 | 235 | 17,936 | 17,502 |

Truth (full resolution): 4,235 ac

## Reproduction checks

- baseline/single/continued/old vs pickle `xkphat_ensemble`: max |diff| = 0.0906 m → **FAIL**
- that analysis scores IoU 0.660 against the 20-vertex truth (published corrected baseline: 0.660)
- fixed/double/fresh/old: analysis area 15,484,164 m² vs metrics.json 15,484,164 m² → **PASS**; IoU(20-vertex truth) 0.552 vs published 0.552

**A check failed: the factor table below is not an exact decomposition of the published runs.** The most likely causes are a different --n-readings, or ensembles that were not written by the code at b44695f.


## From the fixed arm to the baseline, one factor at a time (IoU vs 20-vertex truth, as published)

| step | IoU | change |
|---|---|---|
| fixed arm as run | 0.552 |  |
| + continued rng (patch 02) | 0.594 | +0.043 |
| + single resample (patch 02) | 0.591 | -0.004 |
| + baseline's forecast | 0.660 | +0.069 |

The update's own noise: the median SD of IoU over 50 random streams is **0.010** (full-resolution truth). A step smaller than about twice this is within noise. The order of the steps matters; the full table below has every combination.

## Patch 03 (new gain), with patches 02 applied

| forecast | IoU old gain | IoU new gain | change | seeds: old mean±sd | new mean±sd |
|---|---|---|---|---|---|
| baseline | 0.600 | 0.654 | +0.054 | 0.577±0.015 | 0.649±0.004 |
| fixed | 0.556 | 0.608 | +0.052 | 0.538±0.019 | 0.610±0.006 |

(Scored against the full-resolution truth, which is how runs are scored after patch 02.)

## Every combination on the as-run streams

| forecast | obs | gain | rng | seed | iou_full | iou_20v | area_err_full | centroid_m | analysis_ac |
|---|---|---|---|---|---|---|---|---|---|
| baseline | single | old | continued |  | 0.6 | 0.66 | -0.055 | 364.185 | 4002.543 |
| baseline | single | old | fresh |  | 0.583 | 0.634 | -0.126 | 376.027 | 3702.833 |
| baseline | single | new | continued |  | 0.654 | 0.724 | -0.137 | 277.851 | 3653.088 |
| baseline | single | new | fresh |  | 0.643 | 0.712 | -0.14 | 286.506 | 3640.58 |
| baseline | double | old | continued |  | 0.588 | 0.647 | -0.071 | 346.803 | 3932.74 |
| baseline | double | old | fresh |  | 0.574 | 0.625 | -0.136 | 312.637 | 3657.866 |
| baseline | double | new | continued |  | 0.641 | 0.71 | -0.15 | 250.606 | 3599.532 |
| baseline | double | new | fresh |  | 0.632 | 0.699 | -0.152 | 253.597 | 3590.405 |
| fixed | single | old | continued |  | 0.556 | 0.591 | -0.048 | 713.311 | 4031.443 |
| fixed | single | old | fresh |  | 0.518 | 0.565 | -0.092 | 521.906 | 3847.155 |
| fixed | single | new | continued |  | 0.608 | 0.672 | -0.124 | 423.727 | 3710.525 |
| fixed | single | new | fresh |  | 0.608 | 0.674 | -0.126 | 420.491 | 3699.601 |
| fixed | double | old | continued |  | 0.558 | 0.594 | -0.052 | 640.864 | 4014.467 |
| fixed | double | old | fresh |  | 0.508 | 0.552 | -0.096 | 473.746 | 3826.217 |
| fixed | double | new | continued |  | 0.597 | 0.66 | -0.131 | 393.136 | 3680.945 |
| fixed | double | new | fresh |  | 0.595 | 0.659 | -0.134 | 389.398 | 3667.589 |


## Seed summary

| forecast | obs | gain | iou_full_mean | iou_full_sd | iou_20v_mean | iou_20v_sd | area_err_mean |
|---|---|---|---|---|---|---|---|
| baseline | double | new | 0.636 | 0.004 | 0.704 | 0.004 | -0.143 |
| baseline | double | old | 0.568 | 0.014 | 0.62 | 0.015 | -0.147 |
| baseline | single | new | 0.649 | 0.004 | 0.718 | 0.005 | -0.132 |
| baseline | single | old | 0.577 | 0.015 | 0.631 | 0.015 | -0.139 |
| fixed | double | new | 0.598 | 0.005 | 0.662 | 0.006 | -0.131 |
| fixed | double | old | 0.53 | 0.018 | 0.575 | 0.019 | -0.097 |
| fixed | single | new | 0.61 | 0.006 | 0.675 | 0.006 | -0.122 |
| fixed | single | old | 0.538 | 0.019 | 0.582 | 0.02 | -0.091 |
