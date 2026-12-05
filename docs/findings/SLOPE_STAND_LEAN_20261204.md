# Why it cannot stand still on a slope: waist pitch, lean and centre of mass (2026-12-04, diagnosis only)

User (2026-12-04, ~3 am PT): "why it can't stand still on a slope - check how the waist pitch is behaving and what KP/kd it is operating
and if the center of mass is tilted a bit backward - which can also make walking up the ramp slow and stall. Or something that doesn't
encourage it to lean forward to compensate, and encourages it to stay straight."

## Answer

1. **Yes, it stands "straight", not into the hill, and the centre of mass ends up near the heels.** On a slope every pair keeps the pelvis
   vertical to gravity (-0.5 to +2 deg) exactly as on flat ground. The CoM then sits 6 cm (6 deg) and 8 cm (12 deg) behind the middle of
   the soles, against 3 cm on flat: 5-7 cm in front of the rear heel contact point instead of 10 cm. Standers and sliders share this
   posture; the sliders have 1-4 cm less heel margin and are still moving backward when the stop ends (extrapolated CoM 10-16 cm behind the
   sole centre, the heel is at 10-12 cm), so they step back.
2. **The robot's pair (C 32,500) holds the torso tilted back**: -2.6 deg from gravity on the 6 deg ramp in the simulator and -3.2 deg on the
   real robot at the ramp foot (-2.4 deg in the stall), where 31,000 has the torso +5.7 deg forward. C's policy commands the waist pitch
   backward (target -0.04 to -0.08 rad in sim, -0.12 to -0.21 rad on the robot).
3. **The waist pitch is not saturated and not at its range limit while standing.** Gains kp 40, kd 5, action scale 0.485 rad (ACP card; the
   0.439 in FINDINGS line 826 is the Hiking track's), torque limit 24 N m, range +-0.349 rad. In the settled stand it uses 3-8 N m (0 % of
   time at the limit); it peaks at 17-24 N m only in the half second of the stop. But kp 40 is soft: in the standers the torso droops
   0.10 rad (6 deg) forward of its target under 4 N m of gravity load. That droop is the only forward lean they have; nothing commands it.
4. **Ankles**: kp 40, kd 3, scale 0.258, limit 36 N m. Settled stand 3-6 N m. They hit 36 N m for 1-4 % of the 6 s on 12 deg and in the
   steppers on 6 deg (stop transient and back steps). The limit that matters is the heel, not the motor: the ankle is only 6.5 cm in front
   of the heel contact point, so the feet tip back at roughly 14 N m per ankle (estimate: 43.5 kg x 9.81 x 0.065 m / 2), and the sliders
   ask for 10 N m mean, 16-27 N m peak, of toes-up torque just before they step back.
5. **Training rewards a gravity-vertical, flat-ground stand; nothing rewards leaning into a slope** (section D). One term in the run that
   made 31,000 (the stability multiplier, target torso pitch -4.2 deg, i.e. back) even pays most for a torso tilted back.

What is not shown: no ground-reaction centre of pressure was recorded (CoM and extrapolated CoM only); the robot has no CoM measurement
(IMU pitch and joints only); the sim ramps are plain planes, not the driveway; training-side torque saturation was read from the deploy
simulator, not from a training rollout.

## Method

- Simulator: MuJoCo deploy sim (bridge), the 54 existing drives of the slope-stand study (`eval/out/ramp_start_20261204/runs`, perfect
  maps, 6 and 12 deg, facing uphill, stick forward 8 s, released 7 s, forward 15 s). No new drives were needed: the recorder has qpos /
  qvel at 1 kHz and the black box has joint position, target, kp, kd and applied torque at 50 Hz. 3 runs had no usable stand window.
- `eval/out/slope_lean_20261204/lean.py` (per drive), `table.py` (medians over drives, full table in `table.txt`), `fig.py`, `robot.py`.
- Lean = tilt of the body's up axis forward of gravity-vertical along the heading (deg). The slope normal is at -6 / -12 deg.
  CoM = whole-body centre of mass, horizontal, along the heading, relative to the mean of the two sole centres (cm; negative = behind,
  downhill). Heel = rearmost heel sphere centre (sole centre - 10.2 cm for level feet); heel to toe points 20.4 cm.
  Extrapolated CoM = CoM + velocity / sqrt(g / height) (where the CoM will come to rest without a step).
- Windows: "settled" = 1 s after release until 6 s or the first foot lift; "before the step" = the 0.5 s before the first foot lift after
  release + 1 s; "start" = first second after the stick goes forward again. Medians over the drives of a pair.
- IMU sign check: in a sim drive the black-box IMU gives the pelvis lean -0.45 deg against -0.46 deg from the simulator state.

## A / B. Simulator, stand with the stick released

6 deg ramp (flat 31,000 for reference: torso +2.1, pelvis -0.9, CoM -2.9 cm, 10.1 cm in front of the heel, waist 0.051 rad, -2.2 N m).

| pair | drives | drift in 6 s (m) | first back step (s) | torso / pelvis lean (deg) | CoM vs sole centre (cm) | CoM in front of heel (cm) | extrap. CoM (cm) | waist pitch angle / target (rad) | waist torque mean / peak (N m) | ankle pitch torque mean / peak (N m) | time at limit, waist / ankle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 31,000 | 4 | 0.00 -0.01 0.02 0.01 | none | +5.7 / -0.5 | -6.3 | 7.2 | -6.4 | 0.107 / 0.004 | -4.2 / 4.8 | -4.2 / 5.8 | 0 / 0 |
| T_anchor 31,500 | 2 | 0.04 0.05 | none | +5.6 / -0.2 | -5.8 | 7.3 | -5.9 | 0.102 / 0.000 | -4.1 / 4.3 | -3.0 / 4.6 | 0 / 0 |
| T_lim 31,500 | 2 | 0.04 0.03 | none | +6.1 / 0.0 | -6.0 | 6.0 | -6.1 | 0.106 / 0.000 | -4.2 / 4.7 | -4.1 / 6.2 | 0 / 0 |
| C_ft1 31,500 | 2 | 0.03 0.03 | none | +8.0 / +0.2 | -6.4 | 5.0 | -6.5 | 0.137 / -0.004 | -5.7 / 7.2 | -5.0 / 8.2 | 0 / 0 |
| T_pace 31,500, before the step | 2 | -0.23 -0.67 | 1.1 | +6.4 / -2.1 | -7.5 | 3.6 | -12.9 | 0.150 / -0.047 | -7.6 / 14.2 | -6.1 / 20.0 | 0 / 0 |
| T_ctrl 31,500, before the step | 2 | -0.05 -0.05 | 1.1-1.2 | +9.1 / +1.0 | -7.1 | 6.1 | -10.6 | 0.088 / -0.116 | -6.8 / 14.7 | -10.8 / 27.3 | 0 / 0 |
| fix31 31,500, before the step | 2 | +0.92 -0.17 | 1.3-2.3 | +5.7 / +0.2 | -10.5 | 0.7 | -13.0 | 0.095 / -0.061 | -6.1 / 7.8 | -9.8 / 16.1 | 0 / 0 |
| C 32,500 (robot's pair), before the step | 3 | -0.20 -0.12 -0.14 | 1.0 | **-1.2** / +0.8 | -7.7 | 3.0 | -9.8 | **-0.036** / -0.077 | -1.0 / 3.0 | -10.4 / 17.5 | 0 / 0 |

Over the whole 6 s (stop transient and back steps included) the waist peaks at 16-22 N m and never reaches 24 N m on 6 deg; the ankles
reach 36 N m in fix31 (2.5 % of the time) and C 32,500 (0.7 %). Waist tracking error in the settled stand: -0.10 rad (31,000, T_anchor,
T_lim), -0.14 rad (C_ft1), +0.03 rad (C 32,500, which pushes the torso back instead).

12 deg ramp, settled window (the stand is two-valued for every pair, see the stride note):

| pair | drives | drift in 6 s (m) | torso / pelvis lean (deg) | CoM vs sole centre (cm) | CoM in front of heel (cm) | waist angle / target (rad) | waist torque mean (N m) | ankle torque mean (N m) | time at limit over 6 s, waist / ankle |
|---|---|---|---|---|---|---|---|---|---|
| 31,000 | 7 | 5 hold, 2 slide (-0.35, -0.32) | +5.7 / -0.3 | -8.1 | 5.6 | 0.102 / -0.011 | -4.6 | -4.8 | 0 / 1.7 % |
| T_anchor 31,500 | 6 | 4 hold, 2 slide | +4.5 / +1.1 | -7.9 | 4.0 | 0.054 / -0.015 | -2.7 | -6.6 | 0 / 2.3 % |
| T_lim 31,500 | 5 | 3 hold, 2 slide | +6.4 / +0.2 | -8.5 | 6.8 | 0.107 / -0.009 | -4.2 | -4.5 | 0 / 2.0 % |
| T_pace 31,500 | 6 | all slide (-0.74 to -1.13) | +7.5 / -0.1 | -7.2 | 5.5 | 0.124 / -0.045 | -7.8 | -1.6 | 1.2 % / 1.2 % |
| T_ctrl 31,500 | 6 | all slide (-0.16 to -0.95) | +1.9 / +2.4 | -6.5 | 8.0 | 0.015 / -0.020 | -2.7 | -4.6 | 0 / 1.8 % |
| C 32,500 | 1 | -0.43 | -2.4 / +1.8 | -5.0 | 10.7 | -0.071 / -0.045 | +0.1 | +3.0 | 0 / 2.7 % |

Before the two 31,000 slides on 12 deg the CoM was 2.9 cm from the heel (holding drives 5.6 cm) and the pelvis had tipped back to -4.1 deg.

Reading:
- The posture on a slope is the flat posture with the ankles bent to the slope: pelvis vertical, CoM over the ankle joint (7 cm in front of
  the heel point = 0.7 cm in front of the ankle on 6 deg; on flat it is 3.6 cm in front of the ankle). The CoM moves back 3.4 cm on 6 deg
  and 5.2 cm on 12 deg. A body kept perpendicular to the slope would move it 6.8 / 13.5 cm, so about half is compensated, by the ankles.
- Does the CoM get further back before a back step? Yes in three of the four sliding pairs: 3.0-3.6 cm from the heel (T_pace, C 32,500)
  and 0.7 cm (fix31) against 5.0-7.3 cm in the standers; T_ctrl steps at 6.1 cm, with the extrapolated CoM already past the heel.
- Torso lean does not separate standers from sliders (T_ctrl leans +9 deg and slides; 31,000 +5.7 deg and stands). What separates them is
  whether the stop comes to rest: the standers' extrapolated CoM equals the CoM within 0.1 cm from 1 s after release.
- Figures (looked at, checked against the tables): `SLOPE_STAND_LEAN_SIM_6DEG_20261204.png`, `SLOPE_STAND_LEAN_SIM_12DEG_20261204.png`
  (one drive per pair: travel, CoM and extrapolated CoM against the heel line, torso / pelvis lean, waist angle and target, waist and ankle
  torque with their limits). They show one drive each, not the spread.

## C. Standing-start climb, first second after the stick goes forward

| pair, slope | torso / pelvis lean (deg) | CoM vs sole centre (cm) | extrap. CoM (cm) | waist angle / target (rad) | hip pitch / knee (rad) | ankle torque peak (N m) |
|---|---|---|---|---|---|---|
| 31,000, 6 deg | +6.4 / +1.0 | -3.2 | +0.9 | 0.093 / -0.014 | -0.210 / 0.284 | 12.8 |
| T_ctrl 31,500, 6 deg | +7.2 / +2.5 | -4.2 | +0.9 | 0.083 / -0.065 | -0.302 / 0.365 | 17.0 |
| C 32,500, 6 deg | +0.1 / +2.5 | -3.0 | +1.4 | -0.041 / -0.086 | -0.242 / 0.325 | 25.7 |
| 31,000, 12 deg | -0.5 / +0.3 | -4.2 | -0.4 | 0.037 / -0.002 | -0.189 / 0.272 | 25.7 |
| T_ctrl 31,500, 12 deg | +0.7 / +2.4 | -3.7 | +1.2 | -0.021 / -0.022 | -0.338 / 0.527 | 28.6 |
| C 32,500, 12 deg | -2.9 / +2.3 | -1.6 | -0.1 | -0.089 / -0.065 | -0.226 / 0.401 | 24.1 |

The start does not differ in lean or CoM between the fast starter (31,000) and the slow one (T_ctrl): both bring the CoM forward by about
3 cm and the extrapolated CoM to +1 cm in the first second. T_ctrl starts more crouched (knee 0.37 / 0.53 rad against 0.28 / 0.27) and C
32,500 with the torso upright or back. In the first second nobody leans into the hill: the extrapolated CoM is 0-1 cm in front of the
sole centre on both slopes, against +6 to +8 cm in the first second on flat ground. A backward-sitting CoM is therefore a plausible
contributor to the short first steps on a ramp; this study does not prove it (no intervention was run).

## D. Training side

- Posture terms in the goal (stage 3) environments, `models/acp/code/acp/env.py`:
  - `flat_orientation`, weight -10: `R[2,0]^2 + R[2,1]^2` of the pelvis (line 989). Gravity-relative, not terrain-relative.
  - `standatgoal`, weight 20: `g_xy * g_h * g_psi * exp(-(d_foot + d_tilt + d_q) / 3)` at stations (line 956), with
    `d_tilt = 1 - R[2,2]^2` (pelvis tilt from gravity) and `d_q = mean |q - default_q|` (distance from the flat-ground default pose).
    So the stand reward pays for the flat stand pose and a vertical pelvis on any ground.
  - Stability multiplier (`ACP_STABLE_MULT`, `next_terms.stab_score`): multiplies move2goal and standatgoal by 0.5 + 0.5 s, s falling with
    torso_link roll and pitch about `ACP_SW_P0 = -0.074 rad` (-4.2 deg, i.e. the torso tilted BACK; scale 6 deg), also while standing.
    On in s3_ft1 (the run behind 23,000-31,000), off in every restart since 2026-12-03. With 31,000's +5.7 deg torso on 6 deg this
    multiplier is 0.63, so it charged the forward lean. Not checked: why the preflight measured -4.2 deg while this study measures +2 to +11 deg
    for the same link in the deploy simulator.
  - Nothing rewards leaning into a slope, the CoM over the feet, or a terrain-relative pose. `torque_limits` -1e-3 and `joint_torque` -1e-5
    are too small to shape posture.
- Zero-goal stands on slopes: the goal tile families are stairs_up, stairs_down, logs, corridor, blocks, flat_turns (`goals.py` line 33):
  no slope family, so no station of those tiles is on a slope. Pad routes (`pad_routes.py`, 25 % of eligible goal episodes, stop phase
  probability 0.2) run on flat_turns, corridor and ext_slopes at every level, so a stick-released stop can fall on a slope there. How often
  it does, and the slope under it, is not logged. Open.
- Waist torque clamp in training (`env.py` line 892, `tau_app = clamp(kp (q_tgt - q) - kd qd, +-effort)`): same clamp as the deploy
  simulator, where the waist is at 24 N m 0 % of the settled stand and at most 1.2 % of the 6 s (T_pace, 12 deg). Not measured in a
  training rollout.
- Restart flags against s3_ft1 that act on posture (`M_GAIT_STRIDE_DROP_20261204.md` lines 344-362, `night_ledger/tweaks.json`): stability
  multiplier 1 -> 0; anchor to 23,000 0.1 -> none (the pairs with the anchor, T_anchor / T_lim / C_ft1, are the ones that still stand on
  6 deg); gait style score (includes an "upright torso" part) absent -> weight 200; arm terms raised. No flag acts on the waist joint itself.
- Reference motions: the terrain-park ramp set (`terrain-park/data/train_sets/tp_ramp_base_x30_mir.pkl`, 15 clips, 127 s) leans into the
  slope: torso 11.3 deg forward walking on flat, 16.1 deg uphill at 4-9 deg, 13.5 deg uphill above 9 deg (pelvis 3.4 / 6.8 / 5.9 deg).
  The policies stand with the torso at +5.7 deg (31,000) to -2.6 deg (C 32,500). Slope here is estimated from the root's rise over 1 s;
  the clips' standing frames are on the flat ends, so there is no reference of standing on a slope. Not checked: whether these clips are
  in the restarts' data cfg and their sampling weight.

## E. Real robot (black box `run_20261204_113259`, C 32,500, 50 Hz)

| window | pelvis lean, IMU (deg) | torso lean (deg) | waist pitch angle / target (rad) | waist effort median / peak (N m) | ankle pitch effort peak L / R (N m) | time over limit, waist / ankle L / R | hip pitch / knee (rad) |
|---|---|---|---|---|---|---|---|
| flat quiet stand (314 s) | -0.3 | -2.3 | -0.034 / -0.050 | -1.5 / 6.2 | 10.3 / 10.5 | 0 / 0 / 0 | -0.115 / 0.161 |
| stand at the ramp foot, 786-797 s (1.2 m back) | -2.6 | -3.2 | -0.011 / -0.123 | -4.8 / 20.7 | 37.9 / 36.5 | 0 / 0.7 % / 0.2 % | -0.248 / 0.287 |
| its first 1.5 s | +0.1 | -1.8 | -0.033 / -0.213 | -7.4 / 15.1 | 37.9 / 30.5 | 0 / 5.5 % / 0 | -0.229 / 0.288 |
| driveway stall, 804-823 s | -2.7 | -2.4 | 0.005 / -0.068 | -3.5 / 23.9 | 38.9 / 38.1 | 0 / 1.1 % / 2.0 % | -0.057 / 0.034 |
| ramp walk, 837-871 s | -1.5 | -2.0 | -0.009 / -0.176 | -6.9 / 24.1 | 37.5 / 38.4 | 0.1 % / 0.3 % / 0.4 % | -0.300 / 0.313 |

- kp 40, kd 5 on the waist pitch in every window (logged gains). The robot's waist is not saturated in the stand or the stall.
- On the ramp the robot's pelvis and torso are tilted 2-3 deg BACK from gravity (flat stand: pelvis -0.3 deg). The simulator shows the same
  for this pair (torso -2.6 deg settled, -1.2 deg before the step). The waist target is 0.1-0.2 rad behind the angle the whole time: the
  policy pulls the torso back with 5-7 N m.
- In the stall the legs are nearly straight (knee 0.03 rad, hip -0.06 rad; default pose knee 0.67): the robot stands tall and tilted back
  with the goal on.
- Figure (looked at): `SLOPE_STAND_LEAN_ROBOT_20261204.png`, 780-830 s: pelvis and torso lean, waist angle / target / effort, ankle
  efforts. It shows no position or CoM (not measured on the robot).

## FINDINGS lines (for the coordinator)

- SL1 (2026-12-04, slope stand, sim + robot): on a slope every ACP pair keeps the flat-ground stand (pelvis vertical to gravity within
  2 deg); the CoM sits 6 cm (6 deg) / 8 cm (12 deg) behind the sole centre against 3 cm on flat, 5-7 cm from the heel point. Sliders step
  back with the CoM 0.7-3.6 cm from the heel and the extrapolated CoM past it (54 drives, `docs/findings/SLOPE_STAND_LEAN_20261204.md`).
- SL2: waist pitch is not the limiter in the stand: kp 40, kd 5, scale 0.485, 3-8 N m of 24, 0 % saturated, angle 0.10-0.15 rad of
  +-0.349. Its softness lets the torso droop 6 deg forward of target, which is the only forward lean the standers have. Ankles 3-6 N m
  settled, at 36 N m 1-4 % of the time in stops and back steps; the heel (6.5 cm behind the ankle) limits before the motor does.
- SL3: C 32,500 holds the torso back: -2.6 deg in sim, -3.2 deg on the robot at the ramp foot, -2.4 deg in the stall with straight knees;
  the waist target is 0.1-0.2 rad behind the joint on the robot.
- SL4 (training): stand and orientation rewards are gravity- and default-pose-relative (`flat_orientation`, `standatgoal` d_tilt and d_q);
  the stability multiplier's torso target is -4.2 deg (back); no term rewards leaning into a slope; goal-tile stations are never on a
  slope (only pad-route stops on ext_slopes can be, share not logged). Ramp reference clips lean 16 deg forward uphill.
- Open, owner ACP track: share and slope of pad-route stops on ext_slopes; torso-pitch sign of the preflight that set ACP_SW_P0; whether
  tp_ramp clips are in the restart data cfg; an intervention test (terrain-relative stand term, or a stand target with the CoM over the
  sole centre) has not been run - this note is diagnosis only.

## Stairs (2026-12-04, diagnosis only)

User (2026-12-04): "what about when climbing up the stairs? And leaning back when going down?"

**Answer.** Going up, the policies lean the torso forward 11-13 deg, but through the waist joint (0.17-0.20 rad); the pelvis stays within
2 deg of gravity-vertical. That is the posture of the fitted stair clips (pelvis +2 deg, waist at its 0.31 rad stop), not of the captured
human stair walks (pelvis +6 to +10 deg). Going down, the policies tip the pelvis back 5 deg, as the fitted descents do (-7.5 deg), and
hold the torso about vertical (0 to +1 deg; C 32,500 -2.8 deg), where every reference keeps the torso forward (+7 to +15 deg). C 32,500
(the robot's pair) leans least going up (torso +7 deg, waist 0.07 rad) and walks flat with the pelvis 5.5 deg back.

Lean while walking, deg forward of gravity-vertical along the heading, mean (p10 to p90); waist pitch angle in rad, mean:

| source | n | up: torso | up: pelvis | up: waist | down: torso | down: pelvis | down: waist | flat: torso | flat: pelvis | flat: waist |
|---|---|---|---|---|---|---|---|---|---|---|
| ref, captured stairs `tp_stairs_x10_sh2_hs` | 88 clips | +9.8 (7.3 to 13.5) | +6.2 (1.4 to 11.1) | 0.07 | +13.2 (4.1 to 27.0) | +1.6 (-4.7 to 8.8) | 0.21 | +7.7 (5.0 to 10.2) | +0.1 (-4.2 to 3.1) | 0.14 |
| ref, captured stairs `tp_stairs_all_v1_1_hs` | 44 | +13.2 (6.2 to 21.6) | +9.9 (2.6 to 17.3) | 0.06 | +15.3 (6.4 to 27.7) | +3.3 (-2.7 to 10.1) | 0.21 | +8.0 (2.2 to 13.8) | +1.7 (-2.6 to 5.6) | 0.11 |
| ref, fitted climbs `gst_v1_hs` | 113 | +19.8 (16.5 to 22.6) | +2.3 (-0.9 to 5.5) | 0.31 | - | - | - | - | - | - |
| ref, fitted low risers `gs2lo_v1_hs` | 82 | +20.1 (17.5 to 22.5) | +2.5 (-0.3 to 5.3) | 0.31 | +7.4 (3.9 to 10.3) | -7.4 (-9.9 to -5.1) | 0.26 | - | - | - |
| ref, fitted descents `gs2dn_v2_hs` | 57 | - | - | - | +7.5 (4.2 to 10.3) | -7.5 (-10.0 to -5.1) | 0.26 | - | - | - |
| ref, box chains `x2_chains_far_hs` | 96 | +20.2 (4.7 to 28.6) | +1.3 (-11.7 to 7.9) | 0.33 | +10.5 (-0.3 to 15.7) | -4.3 (-8.8 to -0.1) | 0.25 | +12.2 (7.5 to 17.9) | +1.1 (-3.6 to 5.7) | 0.19 |
| ref, flat `x2_loco_flat_train_hold` | 48 | - | - | - | - | - | - | +11.8 (6.7 to 17.4) | -1.8 (-6.9 to 3.3) | 0.24 |
| ref, captured flat `pico1128_cross_flat` | 50 | - | - | - | - | - | - | +10.1 (5.4 to 15.1) | +8.7 (2.2 to 15.8) | 0.02 |
| policy 23,000 (`hist_s3_v2_023000`) | 80 routes | +11.8 (1.0 to 21.4) | +1.6 (-0.8 to 4.0) | 0.18 | +0.2 (-8.4 to 10.8) | -5.1 (-10.9 to 0.6) | 0.09 | -0.8 (-9.3 to 6.6) | 0.0 (-1.3 to 1.3) | -0.01 |
| policy 31,000 (`ft1_031000`) | 80 | +13.1 (3.0 to 21.9) | +1.9 (-0.5 to 4.2) | 0.20 | +1.2 (-6.2 to 11.9) | -4.6 (-11.0 to 1.6) | 0.10 | +0.4 (-5.0 to 6.6) | -0.1 (-1.6 to 1.4) | 0.01 |
| policy T_anchor 31,500 | 28 | +11.2 (-1.2 to 21.8) | +1.3 (-1.6 to 3.7) | 0.17 | -1.8 (-17.8 to 11.1) | -5.5 (-10.8 to 0.9) | 0.07 | -0.2 (-8.3 to 8.2) | -0.8 (-2.9 to 1.4) | 0.01 |
| policy C 32,500 (`gaitall_032500`, robot's pair) | 80 | +7.2 (-3.6 to 19.8) | +3.2 (-0.2 to 6.4) | 0.07 | -2.8 (-7.6 to 2.4) | -4.9 (-9.6 to 0.1) | 0.04 | -2.7 (-4.0 to -1.1) | -5.5 (-8.5 to -0.6) | 0.05 |

Method and limits:
- `eval/out/stairs_lean_20261204/stairs_lean.py` (results `refs.json`, `pol_*.json` with the split by tile type stairs / real_stairs /
  nosed_stairs). Body rotations from MuJoCo kinematics on `x2_ultra.xml`; lean defined as in the slope study. Phase from the root's
  rise over a centred 1 s window: up > +0.08 m/s, down < -0.08 m/s, flat = |rise| < 0.02 m/s and speed > 0.30 m/s. The phase is therefore
  not read from the terrain; frames with the body fallen are dropped; a group under 8 s is shown as "-".
- Policies: saved trajectories (50 Hz, full joint state) of the desktop route evals, MuJoCo, perfect maps, extended_v5 stair tiles
  (stairs, real_stairs, nosed_stairs; levels 0-9), all trials, failures included. 23,000 and C 32,500: the 80 stair routes of
  `routes_plan_20261202_4x4_stairs.json`; 31,000: the 80 stair routes of `routes_plan_20261201.json` (a different draw); T_anchor 31,500:
  a fresh 30-route run from the first plan (28 scored, 2 did not finish). Headline success on these routes: 68 of 80, 64 of 80, 71 of 80,
  24 of 28. "Flat" for the policies is the flat part of the same stair routes. Seconds per cell: 139-205 s up / down, 427-568 s flat
  (T_anchor 65 / 33 / 63 s). No render was made for this section.
- References: the clip files of the tracker's data cfg as copied on the desktop (`$HOME/Projects/x2-acp-reference-sets/clips`), every clip
  of each set (an even subsample where a set has more than 150); the cfg's exclusion lists were applied only for flipped legs and style names. The 2026-11-28
  Pico sets in the data (`pico1128*`) are stones, turns and flat crossings; there is no stairs capture among them.
- Not measured: the centre of mass and foot placement on the steps; the lean in training rollouts; the real robot on stairs.

Which terms push which way on stairs (`models/acp/code/acp/env.py`):
- Goal episodes (half of the environments, `--goal-share 0.5`, and the only ones on the extended stair tiles): `flat_orientation`
  (-10 x sin^2 of the pelvis tilt, line 989) charges 0.08 per step at 5 deg, 0.17 at 7.5 deg and 0.30 at 10 deg against up to 40 for
  `move2goal`. It is small, but it is the only posture term while walking, it always points to a gravity-vertical pelvis, and it does
  not see the waist. So leaning with the waist is free and leaning with the pelvis (what the captured stair walks do) is charged.
  `standatgoal` pays the flat stand pose at stations (section D). No term asks for a lean on stairs, forward or back.
- Reference episodes (the other half): the root orientation enters only through `track_base_pos = exp(-e_pos^2 / 0.25 - th^2 / 1.0)`
  (line 894, `SIG_R` = 1.0 rad). A pelvis 10 deg off the clip loses 3 % of that term (0.09 of 3.0); a waist 0.2 rad off loses 1 % of
  `track_joint_pos` (`SIG_Q` = 2.0). The clips' lean is tracked very loosely; contacts and position dominate.
- Share of stairs references (gait2 / C cfg `ft_s3_df_v5z_nh.json`, weights normalised by the loader): stairs sets 13.3 % of reference
  episodes = 6.6 % of all environments (fitted gst / gs2dn / gs2lo 8.7 %, captured tp_stairs 4.6 %), box chains another 7.7 %, ramps
  2.6 %. The fitted sets outweigh the captured ones 2 to 1, and they hold the pelvis upright (up) or tipped back (down). The same sets
  and weights are in `ft_s3_df_v5zb_nh.json` (gaitall_tg). s3_ft1's own data cfg (`ft_s3_mix_rs.json`) is not on the desktop (the backup
  holds a dangling link), so the comparison with s3_ft1 is open.
- The fitted climbs hold the waist pitch at 0.30-0.31 rad on every frame (range limit 0.349 in this study's gains table): the forward lean of
  those clips is a product of the fit, not a captured human lean.

### FINDINGS lines, stairs (for the coordinator)

- ST1 (2026-12-04, stairs lean, MuJoCo route evals, 268 routes over 4 pairs): going up stairs the policies lean the torso +11 to +13 deg
  (C 32,500 +7 deg) with the pelvis within 2-3 deg of vertical; the lean is made by the waist pitch (0.17-0.20 rad; C 32,500 0.07). The
  captured human stair walks lean the pelvis +6 to +10 deg; the fitted climbs +2 deg with the waist at 0.31 rad. The policies follow the
  fitted pattern.
- ST2: going down, the policies tip the pelvis back 5 deg (fitted descents -7.5 deg, captured +2 to +3 deg) and hold the torso at -3 to
  +1 deg, where every reference set keeps it forward (+7 to +15 deg). So "leaning back going down" is present in the pelvis and comes
  from the fitted descents; the forward torso of the references is not reproduced.
- ST3 (training): in goal episodes the only walking posture term is `flat_orientation` on the pelvis (0.08 per step at 5 deg, 0.30 at
  10 deg, against 40 for move2goal); it does not see the waist. In reference episodes the root orientation is tracked with a 1.0 rad
  tolerance (10 deg off costs 3 % of one term). Stairs references are 13 % of reference episodes, 6.6 % of all environments, two thirds
  of them fitted clips.
- ST4: C 32,500 walks flat with the pelvis 5.5 deg back and the torso 2.7 deg back (31,000: -0.1 / +0.4 deg), consistent with SL3.
- Open, owner ACP track: s3_ft1's data cfg for the comparison of stairs shares; lean in a training rollout; whether a pelvis-forward
  climb (as captured) changes stair success - no intervention was run; the fitted climbs' waist-at-limit pose as a data defect.
