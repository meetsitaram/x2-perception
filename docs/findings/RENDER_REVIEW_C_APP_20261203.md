# Render review of C_app 35,500 (user, 2026-12-03): turns, wedges, right arm

User, after watching the two success renders (`eval/out/renders_C_app_035500/`, ours_v2, perfect maps, seeds 2005 fixed / 2006 vary):
"in place turns are so aggressive and abrupt"; "wedges are messed up - check if that bug exists in training as well"; "during stair
climbing or crossing over, the right hand seems to move too much". Diagnosis only; nothing trained, launched or committed.

Data: the saved 50 Hz trajectories of the two rendered runs plus the same route and seeds replayed on the desktop CPU for
23,000 (release), 31,000 (baseline), C 32,000 / 33,000 / 34,000 (gaitall), C_tg 34,500, C_app 36,000 (same adapter, same env as the
scored eval). 1 trial per seed and checkpoint: these are measurements of single runs, not rates. C_tg 34,500 seed 2005 fell at the
A2 turn (10 of 32 waypoints); every other run finished 32 / 32.
Everything is in git-ignored `eval/out/render_review_C_app/` (tools/, plots, tables, json).

## One line per item

| Item | Cause | Evidence | Proposed fix | Owner |
|---|---|---|---|---|
| 1 Turns | Learned, since C_tg 34,500 (turn gate), stronger in C_app; the eval adds two commanded steps | mean yaw rate in the 3-part station turns 0.40-0.42 rad/s at 31,000 -> 0.78-1.04 at C_tg -> 1.06-1.44 at C_app, same adapter and route | cap the yaw rate at station turns in training (the 0.4-0.8 band pays only in gamepad turn phases); rate-limit the eval's heading target; latch the station heading | ACP track (reward), eval monitor (adapter) |
| 2 Wedges | Real, not a render artefact: riser boxes with flat tops stick out of the sloped ramp faces in the eval physics; in the training apparatus tiles the same slabs are drawn into the MAP instead | eval ours_v2: 10.5 % of sloped cells > 2 cm above the CAD (max 3.7 cm inside a face); training app_nist map: 7.5 % of sloped cells > 3 cm above the CAD, max 12.3 cm, physics clean | riser tops must follow the slope; build the tile map from the CAD raster; add a slope gate | eval monitor (solid_course, tile build), ACP track (retrain on fixed tiles) |
| 3 Right arm | Learned asymmetry, cause not found; the eval's arm command and the arm rewards are symmetric by construction | right shoulder pitch range 1.0-1.1 rad vs left 0.25-0.47 on flat (2.3-4.4x), right hand held 12 cm higher and 15-25 cm further forward on stairs; 1.1-1.3x at 23,000 / 31,000 | penalise forward shoulder-pitch excess (pose term leaves it free), add a left-right symmetry term, complete the style library's mirrors, track an arm-asymmetry number per checkpoint | ACP track |

## 1. Turns

Multi-step station turns (A1 180 deg in 3 parts, B1 133, B2 131), |yaw rate| smoothed over 0.1 s, both seeds
(`onset_table.txt`, `turn_table.txt`, `turns_yaw_rate.png`):

| Checkpoint | mean rad/s | 95th pct | peak | share of turn time over 1.2 rad/s | yaw accel 95th pct rad/s2 | time in these turns s | touchdowns / s |
|---|---|---|---|---|---|---|---|
| 23,000 release | 0.26-0.34 | 0.9-1.2 | 1.7-2.1 | 2-5 % | 5.7-6.0 | 21-31 | 1.6-2.0 |
| 31,000 baseline | 0.40-0.42 | 1.1 | 1.5-2.3 | 3-4 % | 6.7-8.9 | 19-21 | 2.4-2.6 |
| C 32,000 | 0.16-0.22 | 0.9 | 1.7-1.9 | 2-3 % | 4.9-6.1 | 33-50 | 1.4-1.7 |
| C 33,000 | 0.16-0.19 | 0.9-1.2 | 1.9-4.3 | 2-4 % | 4.5-6.2 | 49-63 | 0.8-1.1 |
| C 34,000 | 0.41-0.47 | 1.5-1.6 | 2.2-3.1 | 10-12 % | 7.0-8.9 | 18-19 | 2.2-2.4 |
| C_tg 34,500 | 0.78-1.04 | 1.8-2.0 | 2.3-2.5 | 24-44 % | 8.7-11.1 | 3-10 | 5.3-5.4 |
| C_app 35,500 | 1.06-1.35 | 2.4-2.8 | 3.0-3.4 | 36-52 % | 13.9-17.6 | 7.7-8.0 | 5.5-5.6 |
| C_app 36,000 | 1.21-1.44 | 2.5-2.7 | 3.1 | 49-59 % | 16.9-22.4 | 5.1-6.4 | 4.9-5.1 |

Per turn at C_app 35,500: A1 180 deg in 1.6-1.9 s (31,000: 4.1-7.9 s), peak 3.0-3.3 rad/s, peak yaw acceleration 20-23 rad/s2
(31,000: 8-10), 4.7-6.2 touchdowns / s, pitch peaks 9-14 deg, roll 4-13 deg, stance-foot slide 27-64 cm summed over a turn
(31,000: 21-64 cm, so slip did not get worse), overshoot past the final heading 0-16 deg (B1 seed 2005: 15.8). The A1 overshoot
column in `turn_table.txt` is a wrap-around artefact of a 180 deg turn; ignore it.

Commanded or learned:
- **Learned.** Adapter, route, seeds and command are identical for all eight checkpoints; the rate tripled between 31,000 and C_app.
  Onset: C 34,000 (95th pct 1.5), clear at C_tg 34,500, which added `ACP_TURN_GATE=1` (hold counts only within 15 deg; the episode
  fails 8 s after entering the disc). The station-turn rewards (`turn_prog` 25 / rad, potential-based; `turn_head`; `turn_alt`) pay the
  same however fast the turn is, the gate adds a deadline, and the 0.4-0.8 rad/s band (`next_terms.turn_rate_band`, zero at 1.2)
  is applied only in gamepad turn phases (`pad_routes.py`), not at route stations. Nothing in training caps the rate there.
- **Commanded part 1 (eval route):** each turn waypoint steps the heading target by 44-60 deg with a 0.3 s hold inside 20 deg, and the
  adapter passes the full heading error to the policy (`eval/adapters/acp.py`, `dpsi = want - yaw`, no rate limit). A 180 deg turn
  is three step commands. The slow checkpoints got the same steps, so this is not what changed, but it is abrupt by construction.
- **Commanded part 2 (eval adapter, the back-and-forth at waypoint 13):** B1 is a station on the 15 deg down ramp. C_app drifts out
  of the 0.20 m disc there (max 0.27 m seed 2005, 0.39 m seed 2006; 31,000 never left it: max 0.19 m). When the disc is left the
  harness drops `hold`, and the adapter then faces the bearing of the waypoint, which is 162-164 deg away from the station heading.
  Seed 2006: 26.2 s at the station, hold lost 33 % of the time, 16 hold flips, 52 yaw-rate reversals, yaw span 251 deg, peak
  6.2 rad/s. Seed 2005: 13.5 s, 2 flips, span 140 deg. C_tg 34,500 seed 2006: 11.6 s, 4 flips, span 167 deg. This is the same
  defect as the `ACP_HOLD_LATCH` fix of 2026-12-03, which covers only stations without a heading; stations with a heading are not latched.
  The policy's part is that it does not stand still on the slope.

Proposed: (a) ACP track: apply the yaw-rate band (or a cap near 1.0 rad/s) to station turns, or pay `turn_prog` only up to a rate;
(b) eval monitor: extend the hold latch to stations with a heading (keep the station heading while on the same waypoint), and
report it as an eval change with a before / after on C_app 35,500 x 50; (c) decide with the user whether the route's 44-60 deg heading
steps should be rate-limited (it changes what every track is asked to do, so it needs the user's yes).

## 2. Wedges (ramp section, ours_v2 x 3.66-6.11 m)

What the user saw is real geometry. `eval/render.py` draws the physics (height field plus solid boxes) for ours_v2; there is no
separate visual mesh. Checked on the user's screenshot (RGB) and on thresholded height maps.

Plots (looked at): `wedge_eval_ours_v2.png`, `wedge_compare_app_nist.png` (design / eval physics / training map / training physics,
top-down, difference, 3 cm threshold, side profiles), `wedge_train_zoom_app_nist.png`; also `wedge_compare_app_ours.png`,
`wedge_eval_ours.png`, `wedge_train_*.png` (numbers read, pictures not all opened).

| Surface | vs design on sloped faces | Verdict |
|---|---|---|
| Design: ours_v2 CAD raster (2 cm) | slopes 15.0 deg, continuous | reference |
| Eval physics ours_v2 (height field + 85 riser boxes + 23 CAD solids in the zone) | 2 cm grid: 1,417 of 13,537 sloped cells (10.5 %) more than 2 cm above the CAD, 571 (4.2 %) more than 3 cm. 4 cm grid, face interiors: 163 of 2,209 over 2 cm, 32 over 3 cm, max 3.7 cm | **broken**: stepped slabs along every ramp side edge |
| Eval physics ours (old apparatus, 184 risers) | 145 of 13,930 over 2 cm, 53 over 3 cm | same defect, smaller |
| Training tile ext_app_nist, physics (phys map + boxes) | 34 of 2,209 over 2 cm, 0 over 3 cm, max 2.8 cm | clean |
| Training tile ext_app_nist, **map the planner sees** | 210 over 2 cm, **165 (7.5 %) over 3 cm, 106 over 5 cm, max 12.3 cm**; map above physics by over 3 cm on 167 sloped cells | **broken**: flat slabs 16-25 cm wide drawn on the ramps |
| Training tile ext_app_ours, map | 38 of 2,306 over 3 cm, max 10.6 cm (physics: 1 cell) | same defect, smaller |
| Training ext_wedges (10 tiles) / ext_wedge_field (30 tiles) | map vs physics: 0 of 75,184 and 0 of 107,078 sloped cells differ by 2 cm (max 0.4 cm) | no slab between map and physics; not compared with a design and no RGB looked at, so not cleared |

Cause: `eval/solid_course.py` turns every raster step into a riser box (`solid_prims.raster_risers`, 16 cm deep into the upper surface,
flat top). Where the upper surface is a ramp, a flat-topped box sticks out of the slope by up to 16 cm x tan 15 deg = 4.3 cm. The gates
that passed check other things: `riser_reach` is horizontal, the seen-map gate samples route points only, the solid audit checks that faces are
covered. The apparatus training tiles carry the same slabs in the height map the planner and tracker scan (it looks as if the riser tops were drawn
into the map; the tile build was not read), while their physics is clean.

**Training is affected**: on ext_app_nist (131 tiles) and ext_app_ours (124 tiles) the policy sees slabs up to 12 cm high on the ramps
that are not there in the physics. The regular wedge families show no map / physics slab. In the eval the error is the other way
round (physics has the slabs, the map is the clean CAD), so C_app ramp scores on ours_v2 were measured on stepped ramps with a
map that did not show the steps. Not checked: the deploy sim scene park_all_v2 (built from ours_v2; `deploy/hiking/STATUS.md` records the earlier
spike bug) probably inherits the eval slabs.

Proposed: (a) solid_course: a riser under a sloped upper surface gets its top lowered to the lowest source height under its
footprint (or is tilted to the slope); (b) rebuild ours_v2 / ours solid caches and the two apparatus tiles with the map taken from the CAD
raster; (c) new gate for every course and tile: built surface minus source on sloped cells under 2 cm, and map minus physics under
2 cm on all walkable cells, not only at route points; (d) re-score C_app 35,500 / 36,000 on the fixed course and say how the ramp
section number moves; (e) C_app trained on these tile maps: retrain or continue on fixed tiles (ACP track).

## 3. Right arm

Shoulder pitch, 1st-99th percentile range in rad, left / right (`onset_table.txt`, `arm_table.txt`, `arms_joints.png`):

| Checkpoint | flat | 4x4 crossings | stairs up | mean on stairs L / R |
|---|---|---|---|---|
| 23,000 | 0.50-0.51 / 0.61-0.62 | 0.37-0.53 / 0.51-0.60 | 0.26-0.29 / 0.41-0.48 | -0.09 / -0.26..-0.32 |
| 31,000 | 0.48-0.51 / 0.58-0.67 | 0.25-0.36 / 0.31-0.48 | 0.30-0.37 / 0.34-0.51 | -0.07..-0.14 / -0.20..-0.29 |
| C 32,000 | 0.79-0.96 / 0.65-0.99 | 0.30-0.53 / 0.43-0.44 | 0.57-0.65 / 0.59-0.73 | -0.08 / -0.17..-0.25 |
| C 34,000 | 0.75-0.82 / 0.79-0.89 | 0.44-0.65 / 0.45-0.59 | 0.78-0.92 / 1.03-1.16 | 0.02..0.05 / -0.49..-0.53 |
| C_tg 34,500 | 0.27-0.44 / 0.73-0.97 | 0.28-0.35 / 0.75-0.77 | 0.66 / 1.41 | 0.13 / -0.32 |
| C_app 35,500 | 0.25-0.43 / 1.01-1.10 | 0.27-0.48 / 0.96-0.97 | 0.65-0.95 / 1.35-1.51 | -0.04..0.16 / -0.56..-0.66 |
| C_app 36,000 | 0.36-0.47 / 1.12-1.13 | 0.35-0.37 / 0.89-0.94 | 0.50-0.73 / 1.53-1.67 | -0.04..0.01 / -0.82..-0.90 |

C_app 35,500, other numbers: elbow range L 0.23-0.32 / R 0.48-0.76 on flat and 4x4s; shoulder roll on stairs 0.33 / 0.51-0.55;
hand path length right 1.45-1.8x left in every walking phase; hand height range in the torso frame on stairs right 33-44 cm vs left
9-10 cm, on 4x4s 19-20 cm vs 1.6-1.7 cm; right hand mean 24-27 cm forward and at -2..+1 cm, left 1-9 cm forward at -13 cm.
During turns the two arms are close (shoulder pitch 0.65-0.68 / 0.80-0.83). So the user is right: the right arm moves 2-4x more, in
shoulder pitch and elbow, and is held raised forward on stairs. It is small at 23,000 / 31,000 (1.1-1.3x), the forward offset
starts at C 34,000 and the range asymmetry at C_tg 34,500, and both grow to C_app 36,000.

Ruled out:
- Eval arm command (`ACP_ARM_MODE=swing`, `eval/adapters/acp.py` `_arm_obs`): shoulder pitch = default + 0.7 x opposite hip pitch
  offset, the same formula for both arms. Its mean is the same left and right (0.29-0.35 / 0.31-0.34 rad on flat). Its range is
  1.2-1.8x larger on the right (0.80-0.86 vs 0.45-0.69) because the left hip swings more (1.14-1.22 vs 0.64-0.99 rad), which explains a
  small part. The policy does not track it: mean error right 0.50-0.75 rad (C_app 35,500), 0.64-1.01 (36,000), left 0.29-0.34;
  at 31,000 both 0.14-0.32.
- Arm rewards (run code on the node): `ACP_ARM_SWING` target = 0.05 + 0.31 x (opposite hip - its 1 s mean), mean over the two arms,
  symmetric; on since C 31,500, so not what changed at 34,000 / 34,500. Weights in the C line: swing 4, style 3, pose 3, wall 2.
- Arm style library (708 steps): shoulder pitch left / right mean 0.050 / 0.051, std 0.144 / 0.137; elbow -0.45 / -0.49: symmetric.

Not symmetric, and the likely openings:
- `ACP_ARM_POSE` penalises shoulder pitch only behind the Pico range; forward is free. `ACP_ARM_STYLE` weighs shoulder pitch 0.1.
  `ACP_ARM_SWING` pays 0 at obstacles and on stairs (level gate). So on stairs and crossings nothing constrains a raised arm.
- The style library is not fully mirrored: 57 of 156 base clips have a mirror (185 of 708 steps); shoulder yaw left -0.44 +- 0.57,
  right +0.26 +- 0.41 (a full mirror would give +0.44).
- The gait itself is asymmetric (left hip range 1.2-1.8x the right on flat at C_app); the arm may be compensating.
Not checked: the tracker clip sets' mirrored coverage for stairs / crossings (the run config did not list clips in a form I could
count within the budget), and whether the Pico stair captures themselves raise the right arm.

Proposed (ACP track): (a) pose term: penalise shoulder-pitch excess forward as well as backward (beyond the Pico 1-99 % range plus
margin); (b) a mirror-symmetry term or mirrored-observation augmentation in the tracker update; (c) complete the mirrors in the style
library; (d) eval monitor adds "shoulder pitch range right / left" and "arm command tracking error" to the per-checkpoint table.

## FINDINGS lines (paste)

- 2026-12-03 Turns too fast (C line). Station turns at C_app 35,500 / 36,000 average 1.1-1.4 rad/s (peak 3.0-3.4, 36-59 % of turn
  time over 1.2 rad/s, 5-6 touchdowns / s) against 0.40-0.42 at 31,000 on the same route, seeds and adapter; onset C_tg 34,500
  (turn gate). The 0.4-0.8 rad/s band does not apply to route stations. Open: rate cap at station turns. Owner ACP track.
- 2026-12-03 Eval adapter: station with a heading loses its heading when the robot leaves the 0.20 m disc; the command jumps
  ~160 deg (waypoint 13, seed 2006: 26 s, 16 hold flips, yaw span 251 deg). Open: latch as for heading-less stations. Owner eval monitor.
- 2026-12-03 Ramps: riser boxes stick out of the sloped faces in the eval physics of ours_v2 (10.5 % of sloped cells > 2 cm, max
  3.7 cm inside a face) and are drawn into the MAP of the training tiles ext_app_nist / ext_app_ours (7.5 % of sloped cells > 3 cm,
  max 12.3 cm; physics clean). Regular wedge families: no map / physics slab. Open: riser tops follow the slope, rebuild, slope gate,
  re-score, retrain C_app on fixed tiles. Owner eval monitor + ACP track.
- 2026-12-03 Right arm asymmetry (C line): right shoulder pitch range 2.3-4.4x the left on flat, hand raised on stairs; 1.1-1.3x
  at 23,000 / 31,000; onset C 34,000 / C_tg 34,500. Eval arm command and arm rewards are symmetric; forward shoulder pitch is
  unpenalised and the style library is 37 % mirrored. Cause not found. Owner ACP track.

Detail: `eval/out/render_review_C_app/` (`onset_table.txt`, `turn_table.txt`, `arm_table.txt`, `turn_arm_numbers.json`,
`wedge_compare_report.json`, `wedge_eval_*_report.json`, `wedge_train_report.json`, tools/).
