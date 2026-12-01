# Straight-4x4 run: deploy-sim scoring per export

3 fixed walks over the 10 straight solid 4x4s (pelvis 0.96 / 1.96 / 3.06 m before the first face, perturbation seeds 11-13), perfect maps, strike perturbation on; grades by models/acp/grade4x4.py; values are the mean over the 3 walks.

| iteration | good / mixed / bad | clean share | face before lift lead / trail (per beam) | last stance gap lead / trail (median) | lift-off gap lead / trail | clearance lead | approach speed | top touches per beam | strikes / holds per walk | approach score per beam | label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 23250 | 3 / 1 / 26 of 30 | 0.10 | 0.00 / 0.83 | 11.8 / -1.1 cm | 11.9 / -1.1 cm | 11.7 cm | 0.81 m/s | 0.67 | 1.0 / 0.7 | -8.7 | s4x4 desktop |
| 23500 | 7 / 3 / 20 of 30 | 0.23 | 0.00 / 0.57 | 26.6 / 0.7 cm | 26.6 / 0.8 cm | 7.9 cm | 0.93 m/s | 0.73 | 1.0 / 0.7 | -3.1 | s4x4 desktop |
| 23750 | 0 / 27 / 2 of 29 | 0.07 | 0.03 / 0.03 | 15.9 / 21.3 cm | 15.9 / 21.5 cm | 3.3 cm | 0.31 m/s | 1.04 | 2.0 / 1.0 | +4.2 | s4x4 desktop |
