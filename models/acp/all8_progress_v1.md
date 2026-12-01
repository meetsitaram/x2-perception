# Node all-routes run (s3_all8): deploy-sim scoring per export on the straight 4x4s

Same scoring as `straight4x4_progress.md` (3 fixed walks over the 10 straight solid 4x4s: pelvis 0.96 / 1.96 / 3.06 m before the first
face, perturbation seeds 11-13, perfect maps, strike perturbation on; grades by `grade4x4.py`; values are the mean over the 3 walks),
run on the desktop by `code/ops/node_score_loop.sh` on each node export (pulled read-only). Release baseline: 4 good / 4 mixed / 22 bad
of 30 (`straight4x4_baseline/`). Plots: `all8_progress_metrics.png`, `all8_progress_training.png`.

| iteration | good / mixed / bad | clean share | face before lift lead / trail (per beam) | last stance gap lead / trail (median) | lift-off gap lead / trail | clearance lead | approach speed | top touches per beam | strikes / holds per walk | approach score per beam | label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 23250 | 2 / 2 / 19 of 23 | 0.07 | 0.31 / 0.79 | 16.2 / 3.6 cm | 16.2 / 3.8 cm | -2.8 cm | 0.64 m/s | 0.74 | 12.7 / 6.0 | -47.5 | node s3_all8 (pre-restart code) |
