# Short steps on the real robot, and the ramp start (2026-12-04, diagnosis only)

User, 2026-12-03 about 10:20 pm PT: "figuring out why our stride turns into small steps, and why I didn't see them myself.. and why ramp
up walk didn't go well while in the past, at 28k I believe, it worked fine". This file answers the second and third questions with data.
Nothing was changed: no fix, no training, no robot contact. The training-side cause of the stride loss is another agent's work.

**Verdicts**
1. **The robot did take short steps on 2026-12-03, almost everywhere: median 0.13 m, 59 % of 1,041 steps under 0.15 m, 10 % of 0.25 m or
   more.** They came at 2.2-3.2 steps a second (about 0.3 m/s), not at the 4.5 a second of the route eval, so the walk looked slow and
   careful, not like a fast shuffle. The gamepad command does not keep it out of short steps. In the gamepad-stack simulator the same pair
   on an open flat floor strides 0.39 m at 0.87 m/s (3 of 3 drives), so the short steps do not show there either.
2. **The standing-start stall on a 6 deg ramp is not reproduced in the simulator for the robot's pair (C 32,500): 6 of 6 drives walk off and
   cover 2 m in 6.2-7.0 s.** 23,000, 28,000 and 31,000 take 5.7-6.0 s (6 of 6). What does change after 31,000, in all 16 checkpoints from the restarts:
   with the stick released on a ramp the robot no longer stands, it steps back down the slope (0.10 to 2.0 m in 6 s; 23,000-31,000 move
   0.03 m or less), which is what the robot did at the ramp foot seconds before the stall; and the planner asks for shorter steps from a
   standing body (0.14 m at 28,000-31,000, 0.09 m at C 32,500 on the robot's own logged stall inputs).

Figures: `docs/findings/STRIDE_ROBOT_20261204.png` (question 1), `docs/findings/RAMP_START_20261204.png` (question 2). I looked at both
and checked them against the tables below.

> 2026-12-04 update: the stride root cause is in M_GAIT_STRIDE_DROP_20261204.md ("ROOT CAUSE"); the slope stand is a separate, still open problem.

## Question 1 - why the user did not see small steps on the real robot

### Data and method
- Run: `~/acp_robot_logs/20261203_live_c_a/run_20261204_113259` (black box; pair C 32,500 = gaitall_1gpu, student c_a, goal length 1.0).
- Steps come from joint angles and the IMU only (forward kinematics, no odometry, no simulator): one step = one half-cycle of the fore-aft
  distance between the feet; step length = half the change of that distance (the body's advance per step when the stance foot holds).
  Script `eval/out/stride_robot_20261204/steps.py`; per step `steps.csv`, per bout `bouts_steps.csv`, summary `summary.txt`.
- Check of the step count: stance switches from the earlier analysis (lowest sole corner) agree (19 / 42 / 27 against 21 / 43 / 27 in
  three windows).
- Check of the distance scale against a known distance: five straight approaches to an obstacle, measured by how far the obstacle's edge
  moved in the depth student's map (2.33 m in all). Leg odometry reads 1.03 x that, the sum of step lengths 1.15 x
  (`odo_check.py`, `odo_check.csv`). So the earlier speeds (about 0.3 m/s) were not low, and my step lengths are if anything 15 % too long.
  The camera videos were not used: no marked distance is visible in them. Five events is a thin check.
- Terrain per step from the map the planner saw (0.1-0.8 m ahead): obstacle = a bump over 4 cm above the fitted ground; ramp = fitted
  slope over 4 deg. "Turning" = goal bearing over 0.3 rad or yaw rate over 0.35 rad/s.

### Distribution (steps with the walk goal on)
| condition | steps | median length | step rate | under 0.15 m | 0.25 m or more |
|---|---|---|---|---|---|
| all | 1,041 | 0.130 m | 2.6 /s | 59 % | 10 % |
| while turning (60 % of all steps) | 620 | 0.128 m | 2.9 /s | 60 % | 9 % |
| straight, flat, nothing within 0.8 m | 237 | 0.163 m | 2.3 /s | 44 % | 15 % |
| straight, obstacle 0.1-0.5 m ahead | 90 | 0.09 m | 2.7-3.1 /s | 78 % | 2-7 % |
| straight, obstacle 0.5-0.8 m ahead | 25 | 0.154 m | 2.5 /s | 48 % | 8 % |
| straight, ramp up | 100 | 0.115 m | 2.2 /s | 76 % | 4 % |
| straight flat, first 1.5 s of a bout | 28 | 0.118 m | 1.8 /s | 61 % | 7 % |
| straight flat, later in the bout | 209 | 0.165 m | 2.4 /s | 41 % | 16 % |
| straight flat, bout began after a turn / after a stand | 67 / 142 | 0.151 / 0.170 m | 2.6 / 2.4 /s | 49 / 37 % | 13 / 18 % |

By place: garage with 4x4s (270-446 s) 0.121 m at 3.2 /s; street and driveway 0.152 m; ramp ascent (837-897 s) 0.123 m at 2.2 /s; house
front 0.140 m. Of the 42 goal-on bouts with six or more steps, 28 have a median under 0.15 m and 2 reach 0.25 m. The one long-stride bout
is the last walk back into the garage (1,057 s, 17 s long): 0.28 m steps at 2.2 /s, 0.60 m/s.

### Against the simulator
| where | pair | step length | step rate | speed |
|---|---|---|---|---|
| real robot, all walking | C 32,500 + c_a | 0.13 m | 2.6 /s | about 0.3 m/s |
| real robot, 6 deg driveway ramp | C 32,500 + c_a | 0.12 m | 2.2 /s | 0.23-0.29 m/s |
| route eval, flat pieces of 4x4 / stair routes and the hill route (`HILL_SLIP_20261203.md`) | C line | 0.14-0.16 m | 4-5 /s | about 0.65 m/s |
| route eval, same | 31,000 | 0.315 m | 2.6 /s | about 0.8 m/s |
| gamepad-stack sim, open flat floor, full stick (this study) | C 32,500, perfect maps x 2, student x 1 | 0.39-0.40 m | 2.2 /s | 0.87 m/s |
| gamepad-stack sim, open flat floor | 28,000 / 31,000 / 23,000 (1 drive each) | 0.26 / 0.24 / 0.25 m | 2.0-2.3 /s | 0.57 / 0.54 / 0.51 m/s |
| gamepad-stack sim, 6 deg ramp | C 32,500 (6 drives) | 0.134-0.145 m | 2.2-2.4 /s | 0.30 m/s |

- Goal distance is not the difference. The eval adapter sends a unit goal toward the waypoint (`bounded_goal`, d / max(|d|, r); the 0.3 m
  look-ahead and radius only matter within 0.3 m of a waypoint); the gamepad sends (cos b, sin b) x goal length 1.0. Both are length 1.
- The robot's step length matches the eval's shuffle; its step rate is half. The sim ramp matches the robot's ramp (0.14 against 0.12 m,
  2.2 /s both).
- Planner re-run on the robot's logged inputs (`planner_replay.py`, exact parity with the log, difference 0.0000 m): what sets the planned
  step is the body's recent motion, not the map. C 32,500 plans 0.19-0.20 m ahead for the garage-walk body state with either the garage
  map or the clean map of the fast bout, and 0.40-0.44 m for the fast-bout body state with either map. 31,000 plans 0.26 and 0.36 m for
  the same two states, 28,000 0.25 and 0.38 m. So C has a slow mode and a fast mode that each keep themselves going, further apart than
  at 31,000; the robot spent the run in the slow one.

### Answer
The robot took short steps on the robot and they were there to be seen, but as a slow walk: about the eval's shuffle length at half its
step rate. The gamepad's 1.0 m goal does not keep the pair out of that regime. Short steps were everywhere; shortest within 0.5 m of an
obstacle (0.09 m), on the ramp (0.115 m), while turning (0.13 m) and in the first 1.5 s of a bout (0.12 m). Even straight on flat ground
the median was 0.16 m. The user drove 60 % of the steps in turns and most bouts were short, which is where steps are short for any pair.
In the gamepad sim on an open floor the same pair strides 0.39 m, so the place where the user watches it most shows a long stride.

### Not determined
- Why the real robot stays in the slow mode on flat ground when the simulator, with the same pair and command, goes to 0.87 m/s. The
  planner follows the body; what keeps the real body slow (the tracker on real maps, real actuators, the many turns) is not separated.
- Why the route eval gives 4.5 steps/s on flat pieces when the gamepad-stack sim gives 2.2 /s on an open floor. The eval's flat pieces
  lie between obstacles; I did not run the route eval on an open floor.
- What the user saw: this is from logs. Flat-floor sim figures are 1-3 drives per pair.

## Question 2 - the ramp climb from a standing start

### Test
- Simulator: MuJoCo deploy sim, the gamepad stack as `eval/out/beam_bump_20261204/run_one.sh` drives it (bridge, depth publisher, C++ relay,
  `acp_deploy.node`, scripted pad, goal length 1.0, depth delay 80 ms, no actuator lag), each drive in its own container without network.
- Ramps: `make_scene.py`'s `beams10_up:DEG` ramp with the ten 4x4s removed (`eval/out/ramp_start_20261204/make_ramp.py`; flat for 0.5 m,
  then a straight slope, 10 m wide), 6 deg and 12 deg. These are not the terrain-park slope tiles and not the apparatus ramp.
- Stick: full forward for 8 s from the flat (the walking start onto the ramp), released for 7 s (STAND on the ramp), full forward for
  15 s (the standing start). The reset code will not spawn on a slope, so every standing start follows a walk and a stand, as on the robot.
- Perfect maps (`--truth-scans`) for all pairs; student c_a for C 32,500. Analysis from the simulator's own recorder
  (`analyse_ramp.py`, `table.md`, 77 drives, 10 of them re-runs). One drive per cell unless a count is given; repeats agree to 0.1-0.5 s.

### Standing start, 6 deg ramp
| pair | 2 m in (s) | first 5 s (m) | step length, rate | planned step, first 2 s | stand before it: drift in 6 s |
|---|---|---|---|---|---|
| 23,000 release | 6.0 | 1.60 | 0.180 m, 2.0 /s | 0.30 m | -0.02 m |
| 28,000 (3 drives) | 5.7-5.8 | 1.71 | 0.173 m, 2.1 /s | 0.25 m | -0.03 m |
| 31,000 (2) | 5.8 | 1.68 | 0.172 m, 2.1 /s | 0.25 m | -0.02 m |
| C 31,500 / 32,000 / 34,000 | 5.7 / 6.9 / 6.0 | 1.74 / 1.41 / 1.66 | 0.10-0.14 m, 2.2-3.3 /s | 0.15-0.25 m | -0.74 / -0.59 / -0.43 m |
| C 32,500, the robot's pair, perfect maps (3) | 6.2-6.4 | 1.52-1.57 | 0.143 m, 2.2 /s | 0.20-0.25 m | -0.11 to -0.20 m |
| C 32,500 + student c_a (3) | 6.5-7.0 | 1.39-1.54 | 0.135 m, 2.2 /s | 0.25 m | -0.10 to -0.35 m |
| C_tg 34,500 (2) | 8.9-9.2 | 1.10-1.15 | 0.077 m, 2.7 /s | 0.15 m | -0.98 m |
| C_app 36,000 (2) | 13.8 / 6.9 | 0.54 / 1.40 | 0.045 / 0.112 m | 0.10 / 0.20 m | -0.12 / -0.63 m |
| A fix31ol 34,000 | 5.4 | 1.85 | 0.133 m, 2.6 /s | 0.25 m | -0.76 m |
| B gait2 33,500 (3) | 13.1 / 10.6 / not in 15 s | 0.51 / 0.68 / 0.22 | 0.06-0.09 m | 0.10-0.15 m | -0.45 to -0.67 m |
| REAL robot, C 32,500 + c_a, driveway | not reached: 0.3 m in 15 s | about 0.1 | 0-1 steps per 1.5 s | 0.098 m | 1.2 m back in 11 s |

12 deg ramp: every pair starts (2 m in 4.3-7.8 s), nobody falls. Stand drift: 23,000 / 28,000 / 31,000 0.00 / +0.01 / 0.00 m; C 31,500 to
34,000 -0.40 to -1.37 m; C_tg -2.03 m; C_app -0.91 m; A -1.34 m; B -1.57 m. Pitch during the climb -5 to +7 deg (C_tg and C_app lean back 4 deg on the 6 deg ramp).
Walking start (already walking when the ramp begins): 23,000-31,000 cover 2 m of the 6 deg ramp in 5.1-5.2 s; the C pairs do not reach
2 m inside the 8 s phase at their 0.3 m/s. No fall in any ramp drive.

### Where the change appears
- The stall itself: only B 33,500 (3 of 3 slower than 10 s, one not in 15 s) and partly C_tg 34,500 and C_app 36,000. Not C 32,500
  (0 of 6), not 23,000-31,000 (0 of 6).
- The stand on a slope: first at the first checkpoints after 31,000 and in all of them. Drift 6 deg / 12 deg: fix31 31,500 -0.14 / -1.40 m;
  C 31,500 -0.74 / -1.30 m; the single-switch tests from 31,000 at 31,500 (run C with one item off): E1 stability multiplier off -0.14 /
  -1.06, E2 planner step marks off -0.43 / -0.88, E3 face-contact weight 0 -0.24 / -1.15, E6 arm style off -1.11 / -0.82, E7 speed band and cap on -0.70 / -1.18.
  None of the five removes it. (E4 and E5 drives were discarded: the simulator fell behind the clock under load.)
- The other line shows the same step at a different place: smpf 34,500 (before its limits were loosened) -0.22 m at 12 deg; smpf 36,000
  and 37,000 (after, LEDGER row 54) -1.49 and -0.67 m; s3_v6z4 35,500 (tight limits) -0.02 m at 12 deg, -0.17 m at 6 deg.
- Planner on the robot's logged stall inputs (standing on the ramp, goal on; open loop, the body state is C 32,500's): 23,000 0.217 m;
  28,000 0.141; 29,500 0.144; 31,000 0.139; C 31,500 0.118; C 32,000 0.099; C 32,500 0.093; C 34,000 0.082; C_tg 0.089; A 0.117; B 0.121;
  C_app 36,000 0.067. With a flat map in place of the ramp map: 0.25 / 0.16 / 0.15 (23,000 / 28,000 / 31,000) and 0.11-0.14 (C line).

### What changed in training at that point
Everything after 31,000 was a restart from `ckpt_031000` (fix31, A, B, C, the E tests) with a bundle of changes
(`agentic/dashboard/night_ledger/tweaks.json`, shortlist): learning limits loosened (target KL 0.004 to 0.01-0.02, the 2.5e-5 learning-rate
ceiling removed, clip 0.1 to 0.2), the anchor to the release policy removed, speed band and 0.5 m/s cap off, the slow-near-obstacles
term with the padded foot ring, stand-back approach terms off, strike perturbation off, planner pool emptied and planner learning rate
x 4, and for B and C the stride reward and arm terms (LEDGER rows 59-B, 60-C). The stand drift is in fix31 31,500 already, so it does not
need B's or C's gait terms, and five single switches of C do not remove it. In the smpf line it appears between 34,500 and 36,000, where
the limits were loosened and the anchor removed (row 54). Loosened limits plus no anchor is the one item common to both lines; that is a
correlation over two lines, not a test.

### Answer
In the simulator 28,000 and today's C 32,500 both climb a 6 deg and a 12 deg ramp from a standing start; C does it with 0.14 m steps at
0.30 m/s against 0.17 m at 0.35 m/s. The robot's 15 s stall is not reproduced for its own pair, with perfect maps or the student. Two
things did get worse after 31,000 and both were in the robot's stall: the zero-goal stand on a slope turned into stepping back downhill
(all 16 checkpoints from the restarts and from smpf after its limits were loosened, none of the three earlier ones), and the planner's step from a standing body on the ramp shrank from
0.14 m to 0.09 m. B 33,500, the same reward code on a narrower terrain mix, does creep and stall on the 6 deg ramp in sim.

### Not determined
- Why the real robot stalled when the sim does not, for the same pair. On the robot the stall came 7 s after a 1.2 m backward drift and
  0.5 m over the ramp lip; the sim's stand drift for this pair is smaller (0.1-0.35 m). Not tested: a ramp with the driveway's lip, real
  actuator lag, foot slip on concrete, a start right after a backward drift of 1 m.
- Whether 28,000 or 23,000 would have climbed the real driveway from rest. No robot log of either on that ramp was found; the planner
  re-run says they would have planned 0.14 and 0.22 m there instead of 0.09 m.
- Which single training change causes the downhill drift at zero goal. Not tested: the T_lim checkpoint (31,000 with the old limits) and
  an anchor-only run, which have no local pair yet; whether training has zero-goal stands on slopes at all.
- The user's "steep hill that older policies climbed" (28-31 deg, `HILL_SLIP_20261203.md`) is steeper than anything here.
- Run-to-run spread: the sim is repeatable for the same drive (28,000 x 3 identical), so one drive per cell shows the pair, not noise;
  B, C_app and C_tg sit near a threshold and vary (C_app 13.8 and 6.9 s).

## Slope stand on the single-change pairs from 31,000 (added 2026-12-04 10:20 UTC)

Question: does the zero-goal slide on a slope follow the stride drift in training? Same test as above (`run_ramp.sh`, perfect maps, three
drives at a time), pairs at 31,500 of the diagnostic runs of `M_GAIT_STRIDE_DROP_20261204.md` sections 7-10, plus 31,000 again in the same
session. 49 drives; 2 dropped (clock slip). Figure `docs/findings/RAMP_SLOPE_STAND_S10_20261204.png`; I looked at it and checked it against this table.

| pair | stride in training at 31,500 | 6 deg stand: drift in 6 s (m), each drive | 12 deg stand: drift (m), each drive | standing start, 2 m in (s), 6 deg / 12 deg | step length in the climb, 6 / 12 deg (m) | planned first step, robot stall inputs (m) |
|---|---|---|---|---|---|---|
| 31,000 baseline | 0.255 m (held) | -0.02, -0.02, -0.02, -0.03 | 0.00, 0.00, 0.00, -0.01, -0.02, -0.31, -0.41 | 5.7-5.8 / 5.3-6.1 | 0.17 / 0.19-0.29 | 0.139 |
| C_ft1 (exact s3_ft1 recipe) | 0.254 (held) | -0.03, -0.03 | +0.02, -0.20, -0.27, -0.58, -0.66, -0.80 | 5.7 / 4.9-6.6 | 0.18 / 0.18-0.31 | 0.126 |
| T_anchor (anchor only) | 0.229 (held) | -0.02, -0.02 | -0.02, -0.02, -0.03, -0.03, -0.07, -0.98 | 5.7 / 6.5-12.0 | 0.17 / 0.10-0.18 | 0.134 |
| T_lim (s3_ft1 limits + anchor) | 0.230 (held) | -0.02, -0.02 | 0.00, -0.01, -0.02, -1.19, -1.30 | 5.8 / 4.6-7.8 | 0.17 / 0.16-0.33 | 0.133 |
| T_pace (pace term off) | 0.242 (held) | -0.18, -0.69 | -1.05, -1.06, -1.07, -1.16, -1.19, -1.26 | 5.3-5.6 / 5.2-5.4 | 0.17 / 0.24-0.25 | 0.148 |
| T_ctrl (no change) | 0.187 (lost) | -0.10, -0.10 | -0.14, -0.26, -0.29, -0.57, -0.69, -0.92 | 5.4-5.6 / 5.8-6.4 | 0.11-0.12 / 0.11-0.15 | 0.131 |

- **The slide does not follow the stride.** T_pace holds its stride and slides most; C_ft1 holds its stride completely and slides on 12 deg in
  5 of 6 drives, like T_ctrl. Only on 6 deg do the stride-holding runs with the anchor (C_ft1, T_anchor, T_lim) stand like 23,000-31,000.
- **Correction to the table above:** at 12 deg the 31,000 pair itself steps back 0.3-0.4 m in 2 of 7 drives; the study's single 12 deg drive
  per early pair (0.00 m) under-stated the spread. At 6 deg the early pairs hold in 8 of 8 drives. The 12 deg stand is two-valued in every
  pair that has the anchor: it either holds within 0.07 m or goes 0.2-1.3 m.
- The anchor to 23,000 goes with a good stand (T_anchor, T_lim), no anchor with a bad one (T_ctrl, T_pace, fix31, C, E7); C_ft1 shows the
  anchor is not enough on 12 deg. This answers the open item "T_lim checkpoint and an anchor-only run" of the list above: both mostly keep the stand.
- The planned first step from standing is 0.126-0.148 m in all five (31,000: 0.139 m, reproduced), so the shrink to 0.09 m at C 32,500 is not
  explained by any of these 500-iteration runs.
- No pair stalls on 6 deg. The short step of the lost-stride run shows in the climb (T_ctrl 0.11-0.13 m).

## What went wrong in this study
- The first analysis pass of one wave ran before its drives had finished and gave truncated numbers; re-run after the DONE marker.
- With five drives in parallel plus the analysis, ten drives lost their last recorder chunk and a few fell behind the clock (the stand
  window then overlapped the walk, drift read as positive). Those were re-run three at a time; drives with a positive drift over 0.15 m
  are excluded from the tables. The scripted-pad phases use the node's clock, the motion the simulator's: keep to three drives at a time.
- The flat-floor drives with perfect maps dropped out of WALK for a moment in two cases (late depth frame); only the first 8 s walk of
  those is used.

## Files
- Question 1: `eval/out/stride_robot_20261204/` (steps.py, odo_check.py, planner_replay.py, fig_q1.py, steps.csv, bouts_steps.csv,
  summary.txt, planner_replay.json). The derived arrays come from `eval/out/robot_20261203/scripts/load.py`, `der.py`, `bouts.py`.
- Question 2: `eval/out/ramp_start_20261204/` (make_ramp.py, run_ramp.sh, wave.sh, analyse_ramp.py, table.py, fig_q2.py, table.md,
  runs/<tag>/ramp.json, scenes/ramp6, scenes/ramp12).
