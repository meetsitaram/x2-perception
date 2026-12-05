# Straight-4x4 run: deploy-sim scoring per export

3 fixed walks over the 10 straight solid 4x4s (pelvis 0.96 / 1.96 / 3.06 m before the first face, perturbation seeds 11-13), perfect maps, strike perturbation on; grades by models/acp/grade4x4.py; values are the mean over the 3 walks.

| iteration | good / mixed / bad | clean share | face before lift lead / trail (per beam) | last stance gap lead / trail (median) | lift-off gap lead / trail | clearance lead | approach speed | top touches per beam | strikes / holds per walk | approach score per beam | label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 23000 | 4 / 4 / 22 of 30 | 0.17 | 0.33 / 0.73 | 10.4 / 1.6 cm | 10.4 / 1.6 cm | 2.5 cm | 0.62 m/s | 0.27 | 14.0 / 6.0 | -33.5 | release s3_v2 23,000 (baseline) |
