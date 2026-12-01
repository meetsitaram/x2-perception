# Node all-routes run (s3_all8): deploy-sim scoring per export on the straight 4x4s

Same scoring as `straight4x4_progress.md` (3 fixed walks over the 10 straight solid 4x4s: pelvis 0.96 / 1.96 / 3.06 m before the first
face, perturbation seeds 11-13, perfect maps, strike perturbation on; grades by `grade4x4.py`; values are the mean over the 3 walks),
run on the desktop by `code/ops/node_score_loop.sh` on each node export (pulled read-only). Release baseline: 4 good / 4 mixed / 22 bad
of 30 (`straight4x4_baseline/`). Plots: `all8_progress_metrics.png`, `all8_progress_training.png`.

Re-graded 2026-11-30 (v2, grade4x4.py): near-face contacts keep the old rules; far-face contacts and far-edge top touches while coming down are 'land short' (MIXED, not BAD). The table graded with the old rule is all8_progress_v1.md.

| iteration | good / mixed / bad | clean share | near-face hit before lift lead / trail (per beam) | land short lead / trail (per beam) | last stance gap lead / trail (median) | lift-off gap lead / trail | clearance lead | approach speed | top touches per beam | strikes / holds per walk | approach score per beam | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 23250 | 2 / 2 / 19 of 23 | 0.07 | 0.31 / 0.79 | 0.53 / 0.07 | 16.2 / 3.6 cm | 16.2 / 3.8 cm | -2.8 cm | 0.64 m/s | 0.68 | 12.7 / 6.0 | -47.5 | node s3_all8 (pre-restart code) |
| 23500 | 1 / 19 / 8 of 28 | 0.07 | 0.03 / 0.27 | 0.20 / 0.55 | 20.3 / 11.9 cm | 20.2 / 12.0 cm | 6.0 cm | 0.40 m/s | 0.46 | 7.3 / 3.7 | -10.2 | node s3_all8 |
| 23750 | 0 / 13 / 14 of 27 | 0.00 | 0.18 / 0.48 | 0.60 / 0.34 | 22.2 / 7.5 cm | 22.2 / 7.6 cm | -0.1 cm | 0.49 m/s | 0.71 | 12.3 / 4.7 | -27.1 | node s3_all8 |
| 24000 | 0 / 11 / 19 of 30 | 0.00 | 0.07 / 0.60 | 0.70 / 0.33 | 22.6 / 4.8 cm | 22.6 / 4.9 cm | -5.3 cm | 0.59 m/s | 0.83 | 15.0 / 6.0 | -33.9 | node s3_all8 |
| 24250 | 0 / 18 / 11 of 29 | 0.00 | 0.03 / 0.37 | 0.39 / 0.43 | 25.4 / 9.7 cm | 25.4 / 9.8 cm | -5.1 cm | 0.53 m/s | 0.87 | 12.7 / 5.0 | -56.6 | node s3_all8 |
| 24500 | 0 / 8 / 22 of 30 | 0.00 | 0.33 / 0.73 | 0.53 / 0.27 | 13.3 / 5.0 cm | 13.3 / 5.0 cm | -6.0 cm | 0.57 m/s | 0.83 | 20.3 / 8.3 | -88.7 | node s3_all8 |
| 24750 | 0 / 14 / 9 of 23 | 0.00 | 0.27 / 0.48 | 0.79 / 0.59 | 14.4 / 13.7 cm | 14.4 / 13.8 cm | -6.1 cm | 0.39 m/s | 0.75 | 7.7 / 3.3 | -47.2 | node s3_all8 |
| 25000 | 0 / 15 / 10 of 25 | 0.04 | 0.18 / 0.45 | 0.37 / 0.28 | 25.7 / 8.5 cm | 25.7 / 8.5 cm | -0.7 cm | 0.51 m/s | 0.36 | 14.3 / 6.3 | -69.5 | node s3_all8 |
| 25250 | 0 / 2 / 26 of 28 | 0.00 | 0.28 / 0.86 | 0.33 / 0.18 | 17.8 / 2.3 cm | 17.7 / 2.3 cm | -7.2 cm | 0.60 m/s | 0.93 | 23.0 / 10.0 | -97.4 | node s3_all8 |
| 25500 | 0 / 5 / 20 of 25 | 0.00 | 0.40 / 0.77 | 0.00 / 0.17 | 20.4 / 2.4 cm | 20.3 / 2.4 cm | -6.6 cm | 0.61 m/s | 0.63 | 21.0 / 8.3 | -99.4 | node s3_all8 |
| 25750 | 7 / 2 / 12 of 21 | 0.30 | 0.43 / 0.67 | 0.04 / 0.04 | 11.8 / 11.1 cm | 11.8 / 11.2 cm | -2.6 cm | 0.55 m/s | 0.71 | 11.7 / 4.3 | -79.5 | node s3_all8 |
| 26000 | 0 / 2 / 28 of 30 | 0.00 | 0.20 / 0.90 | 0.17 / 0.07 | 21.2 / 1.7 cm | 21.2 / 1.7 cm | -5.9 cm | 0.67 m/s | 0.73 | 26.3 / 10.3 | -95.7 | node s3_all8 |
| 26250 | 0 / 6 / 12 of 18 | 0.00 | 0.26 / 0.60 | 0.09 / 0.12 | 26.8 / 5.8 cm | 26.8 / 5.8 cm | -3.9 cm | 0.74 m/s | 0.79 | 14.0 / 6.3 | -88.9 | node s3_all8 |
| 26500 | 0 / 6 / 8 of 14 | 0.00 | 0.17 / 0.49 | 0.50 / 0.40 | 23.8 / 6.5 cm | 23.8 / 6.6 cm | -5.9 cm | 0.77 m/s | 0.87 | 8.0 / 3.7 | -119.2 | node s3_all8 |
| 26750 | 0 / 11 / 10 of 21 | 0.00 | 0.00 / 0.33 | 0.40 / 0.00 | 43.4 / 5.0 cm | 43.4 / 4.8 cm | -7.4 cm | 0.75 m/s | 0.67 | 11.7 / 5.3 | -70.8 | node s3_all8 |
