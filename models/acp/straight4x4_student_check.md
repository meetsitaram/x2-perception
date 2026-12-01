# Straight-4x4 deploy-sim check with the waist depth student in the loop (2026-11-30)

The setup is the same as `models/acp/code/ops/desk_score_export.sh`: 3 fixed walks over the 10 straight solid 4x4s (pelvis 0.96 / 1.96 / 3.06 m
before the first face, strike seeds 11-13), strike perturbation on, pad `beams10_up_walk.txt`, graded by `grade4x4.py`, with approach metrics.
Unlike that script, it runs **without ACP_TRUTH / --truth-scans**: the student draws the map from the simulated waist camera
(SIM_DEPTH_LATENCY_MS 80, the default). I checked in each walk's depth log that no truth scans were used. The shared deploy-sim
lock was held for every walk. Script: `$HOME/acp_local_runs/student_check/run.sh`. Outputs (per walk: `grades.json`,
`approach_metrics.json`, `strikes.txt`; per pair: `summary.json`, `approach_score.json`):
`$HOME/acp_local_runs/student_check/<pair>__<student>/`.

Each value is the mean over the 3 walks. Near-face hits before lift, land-short and top touches are counted per beam.

| pair + student | good / mixed / bad | near-face hit before lift lead / trail | land short lead / trail | last stance gap lead / trail (median) | approach speed | top touches | strikes / holds per walk | approach score per beam |
|---|---|---|---|---|---|---|---|---|
| s4x4 25,250 + PERFECT maps (reference, scores/025250) | 30 / 0 / 0 | 0.00 / 0.00 | 0.00 / 0.00 | 20.5 / 24.6 cm | 0.35 m/s | 0.00 | 0 / 0 | +14.9 |
| s4x4 25,250 + fine_y3_last (on the robot) | **30 / 0 / 0** | 0.00 / 0.00 | 0.00 / 0.00 | 22.2 / 26.4 cm | 0.35 m/s | 0.00 | 0 / 0 | +14.7 |
| s4x4 25,250 + fine_w3 | **30 / 0 / 0** | 0.00 / 0.00 | 0.00 / 0.00 | 17.5 / 22.4 cm | 0.36 m/s | 0.00 | 0 / 0 | +14.9 |
| release (robot pair) + fine_y3_last | 3 / 3 / 19 of 25 (walk 1 fell after beam 5: WALK -> SAFE, tilt) | 0.47 / 0.70 | 0.20 / 0.17 | 4.2 / 2.8 cm | 0.64 m/s | 0.40 | 11.3 / 4.3 | -95.5 |
| release (robot pair) + fine_w3 | 2 / 4 / 24 | 0.13 / 0.73 | 0.07 / 0.13 | 9.4 / 1.4 cm | 0.66 m/s | 0.33 | 11.0 / 4.7 | -92.0 |

## Charts (walk 1, both reference crossings in the top row; I checked each one)
- `$HOME/acp_local_runs/student_check/s4x4_25250__fine_y3_last/walk1/approach.png`: 10 of 10 GOOD. The lead stance is 20-25 cm and the
  trail stance about 24-27 cm from the face, with swings 0.30 m high. No marks on any beam.
- `$HOME/acp_local_runs/student_check/s4x4_25250__fine_w3/walk1/approach.png`: 10 of 10 GOOD. The stances are slightly closer (lead 17-21 cm,
  trail 20-23 cm) and the swings are just as high. No marks.
- `$HOME/acp_local_runs/student_check/release__fine_y3_last/walk1/approach.png`: beams 1-4 have near-face X marks, top touches and land-shorts.
  The robot falls after beam 5, so panels 5-10 are empty.
- `$HOME/acp_local_runs/student_check/release__fine_w3/walk1/approach.png`: the trail foot plants at -0.5 cm (touching the face) and strikes it
  on most beams. Swings are about 0.20-0.25 m high. Only beams 7 and 10 are GOOD.

## Meaning
- On these straight solid 4x4s, the s4x4 25,250 pair loses nothing when the student replaces the perfect maps, with either student.
  Its stance-gap margin (about 20 cm before the face) leaves room for the 80 ms map delay and the student's errors.
- The release pair (on the robot now) fails with either student in the sim (2-3 good of 30). It approaches at 0.65 m/s and the trail
  foot plants at the face. This agrees with the user's real-robot report ("not a single good step").
- Not covered: real-camera noise beyond what the student meets in the sim, the real robot's dynamics, beams that are angled, hollow
  or of other heights, and the routes or apparatus.
