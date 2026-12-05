# 4x4 bumps: sim-to-real gap or the policy? (deploy sim against the 2026-12-03 robot run), 2026-12-04

**Verdict: (a). The deploy sim reproduces the bumps with the robot's own stack and no added delay: a foot touched the near face of
the 4x4 in 30 of 30 crossings at the sim's own pace (0.7 m/s) and in 43 of 43 at the robot's pace (0.25-0.34 m/s). It is the
planner's foothold placement (a foot is put down against the face), not a sim-to-real gap.** Lag, late steps and depth delay change
nothing in the rate; they only decide whether the bump becomes a fall.

## What was run
- Stack: bundle `~/acp_deploy_bundles/student_C_c_a_20261203` (ACP run C = gaitall_1gpu 32,500 planner + tracker, waist student C_c_a),
  the bundle's node arguments (`--cam-pitch -2 --imu-on-pelvis --goal-len 1.0 --bearing-max 1.0 --turn-expo 2.0 --turn-dead 0.12`),
  C++ relay in the loop, IMU on the pelvis, depth delay 80 ms, solid 4x4s, strike perturbation as the realism config (p 0.4, seed 1).
  Gantry start with `--assist-on-start`; the band is released when the policy runs, the robot then walks free.
- Scene `beams10`: ten solid 8.9 x 8.9 cm beams 1.5 m apart, square-on. Each drive is ten approaches of 1.5 m at walking pace; the
  start was moved by 0 / 0.2 / 0.3 / 0.4 m so the step phase at each beam differs. Not the "single beam from 1.5-2.5 m" of the brief:
  ten beams per drive gave 30 crossings per condition in the call budget. Beam 1 is a 1 m approach from standing.
- Each drive ran in a container of its own without network (`eval/out/beam_bump_20261204/run_one.sh`), because a gamepad sim
  (container x2hiking, up 2 h) was running and was left untouched.
- Pace. The pair walks at its own pace (0.6-0.7 m/s in sim); the stick does not set it. The robot's 0.29-0.43 m/s was matched with
  `--goal-len 0.85` (0.34 m/s) and 0.80 (0.25 m/s), and with a stop-and-go stick (1 s on, 1 s off, 0.17 m/s). Goal length 0.7 and
  below: the robot stands and does not walk. So "slow" in sim is not the robot's configuration; why the real robot is 2x slower
  at goal length 1.0 is still open.
- Measured from the simulator: every physics step (1 kHz) qpos, foot-on-4x4 contact flags (face / top), the contact normal force
  (new), any other robot body on a 4x4 (new); foot paths and near / far face split from the 2026-11-30 replay tools
  (`models/acp/sim_drive_beams10_20261130/`, checked against renders then); planner targets from the node's black box, aligned
  on the knee angles.
- New sim-only switches in `deploy/hiking/sim/bridge_run.py`, default off: `SIM_ACT_LAG_MS` (every joint command acts that much
  later), `SIM_LATE_STEP_P` (that share of 20 ms control ticks acts one tick late). The recorder also writes `f_beam`,
  `other_body`, `other_force`. Uncommitted.

## Table (per condition; a crossing = one 4x4 crossed by both feet)
| condition | runs / falls | 4x4s crossed | speed m/s | foot on near face (either / both feet) | on the face before lift-off | any beam contact | shin | face impulse N s (median) / peak N | lowest foot point at the face plane cm: lead median (under 8.9) / trail median | nearest stance toe to face cm: median (<5 / <15) | lead foot stance to face cm | floor targets at the face, last 1 s % | toe to face when first target beyond appears cm | raised target seen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A fast: node args as on the robot, sim's own pace | 3 / 0 | 30 | 0.7 | 30 / 28 of 30 | 22 | 30 | 0 | 23.4 / 1219.0 | 8.7 (19) / 9.4 | 1.4 (27 / 30) | 21.4 | 39.0 | 25.8 | 0 of 30 |
| B slow: goal length 0.85 | 3 / 0 | 30 | 0.3 | 30 / 30 of 30 | 29 | 30 | 0 | 15.1 / 657.5 | 8.2 (25) / 8.6 | 0.3 (30 / 30) | 4.3 | 54.0 | 9.0 | 2 of 30 |
| B2 slow: goal length 0.80 | 2 / 0 | 13 | 0.2 | 13 / 12 of 13 | 12 | 13 | 0 | 16.4 / 582.0 | 8.1 (13) / 8.6 | 0.1 (12 / 13) | 0.5 | 60.0 | 4.6 | 1 of 13 |
| C stop-and-go: stick 1 s on / 1 s off | 1 / 0 | 9 | 0.2 | 9 / 9 of 9 | 6 | 9 | 0 | 25.7 / 808.0 | 8.0 (9) / 8.9 | 0.8 (9 / 9) | 6.2 | 62.0 | 30.6 | 1 of 9 |
| D fast, depth delay 0 ms (others 80) | 1 / 0 | 10 | 0.6 | 10 / 10 of 10 | 10 | 10 | 0 | 20.9 / 1095.0 | 8.4 (10) / 9.2 | 1.1 (10 / 10) | 20.8 | 39.0 | 23.2 | 0 of 10 |
| E fast + 7 % late control steps | 1 / 0 | 10 | 0.7 | 10 / 10 of 10 | 6 | 10 | 0 | 17.3 / 1204.0 | 8.6 (6) / 10.5 | 1.5 (9 / 10) | 22.6 | 37.5 | 26.4 | 0 of 10 |
| F fast + 20 ms command delay + late steps | 1 / 0 | 10 | 0.7 | 10 / 10 of 10 | 7 | 10 | 0 | 22.0 / 1343.0 | 8.7 (6) / 10.8 | 1.8 (9 / 10) | 24.2 | 39.5 | 27.5 | 0 of 10 |
| G fast + 40 ms command delay + late steps | 1 / 0 | 10 | 0.6 | 10 / 10 of 10 | 7 | 10 | 0 | 27.5 / 1322.0 | 10.2 (2) / 12.8 | 2.4 (8 / 10) | 15.2 | 35.0 | 25.7 | 0 of 10 |
| H fast + 60 ms command delay + late steps | 2 / 2 | 2 | 0.6 | 2 / 2 of 2 | 2 | 2 | 2 | 80.2 / 1499.0 | 8.7 (2) / 14.2 | 2.7 (2 / 2) | 22.3 | 8.0 | 31.0 | 0 of 2 |
| I fast + 100 ms command delay + late steps | 1 / 1 | 1 | 0.7 | 1 / 1 of 1 | 1 | 1 | 1 | 25.5 / 1210.0 | 14.8 (0) / 14.4 | 0.5 (1 / 1) | 0.5 | 10.0 | 12.7 | 0 of 1 |
| J slow 0.85 + 20 ms delay + late steps | 1 / 0 | 10 | 0.3 | 10 / 10 of 10 | 9 | 10 | 0 | 16.3 / 723.5 | 8.1 (8) / 9.0 | 0.6 (10 / 10) | 3.0 | 45.5 | 5.3 | 0 of 10 |

Reading the columns: "lowest foot point at the face plane" is the lowest point of the foot's collision spheres when its front
passes the near face (the beam top is 8.9 cm; under 7 cm in none of the 30 fast crossings: the foot arrives at about the top's height
and clips the top edge, it does not run in low). "Nearest stance toe to face" is the foot that stands closest to the beam
before it lifts. "Floor targets at the face" is the share of the planner's planned contacts in the last 1 s that lie on the floor
with the toe front within 15 cm of the face or inside the beam. Shin contact: none except in the two delayed runs that fell.
The 4x4s are fixed boxes in this scene, so "beam displaced" cannot be measured; on the real floor a loose 4x4 moves when bumped.

Figure: `docs/findings/BEAM_BUMP_SIM_VS_REAL_20261204.png` (left: where the planner's targets sit; right: stance distance per
crossing, all red). It is a chart of run data, not a render; no render was made. The right x-label is cut at the edge.

## 1. Same stack, no added realism
- Fast (A, 0.7 m/s, 3 drives): near-face contact in 30 of 30 crossings, both feet in 28; already touching the face before lift-off
  in 22. Median face impulse 23 N s per crossing, median peak 1,219 N. The trailing foot stands 1.4 cm from the face (27 of 30
  under 5 cm, 30 of 30 under 15 cm); the leading foot lifts from 21 cm back and clips the top edge (lowest point 8.7 cm at the face
  plane, under the 8.9 cm top in 19 of 30).
- Robot pace (B + B2, 0.25-0.34 m/s, 5 drives): 43 of 43, before lift-off in 41. Both feet now stand at the face: nearest foot
  0.1-0.3 cm, leading foot 0.5-4.3 cm (fast: 21 cm). Slower is worse, not better: with shorter steps both feet shuffle up to the face.
  Peak force halves (about 600 N), impulse 15-16 N s.
- Stop-and-go (C): 9 of 9.
- Planner targets, last 1 s: 39 % (fast) to 54-60 % (slow) of planned contacts are floor targets with the toe within 15 cm of the
  face or inside the beam; a raised target (4 cm or more above the floor) appears in 4 of 82 crossings. The first target beyond the
  beam appears when the toe is 26 cm from the face at 0.7 m/s but only 5-9 cm at the robot's pace. This is the robot's picture
  (targets on the floor against the face, the step over decided at the crossing in 9 of 15).

## 2. With the robot's timing
- Depth delay 0 instead of 80 ms: 10 of 10. Late control steps (7 %): 10 of 10. Command delay 20 ms and 40 ms plus late steps:
  10 of 10 each, no fall. Slow + 20 ms + late steps: 10 of 10. None of these changes the contact rate or the stance distance.
- Command delay 60 ms and 100 ms (the X6 figure, 60-112 ms; OUTDATED: measured before the C++ relay, see X11): the robot stands and walks the first metre, bumps beam 1 and falls
  within 0.5 m after it (3 of 3 drives, shin on the beam). The real robot did not fall at the 4x4s, so the X6 lag is not a pure
  60 ms transport delay on top of the sim's own joint response (X6 measured command to motion, which includes the PD response the
  sim already has). Delay is a fall risk after a bump, not the cause of the bump.
- Foot. Sim collision foot: 22 spheres, 24.4 cm long and 16.0 cm wide over all (padded ring). The robot model's visual foot mesh is
  22.0 x 12.9 cm. The real foot with its yellow rubber sole: no dimension found in docs or the repo - unknown; measure it (toe to
  heel, width, toe-front to ankle axis). The sim foot is about 1 cm longer at each end than the mesh, which can turn a 1 cm
  near-miss into a touch, but the stance distances here are 0.1-1.4 cm with contact before lift-off in 63 of 73, so foot size
  does not explain it.

## 3. Teacher path (perfect maps, route eval harness, single_beams, 29 routes x 1 seed)
| checkpoint | success | foot crossings | any face contact (stance / swing strike) | toe to face at lift-off, median (under 5 cm) | landed on top | harness side hits per trial |
|---|---|---|---|---|---|---|
| s3_v2 21,000 | 28 of 29 | strict grading failed on the old trajectories | - | - | - | 4.52 |
| s3_v2 23,000 | 27 of 29 | same | - | - | - | 3.76 |
| ft1 31,000 | 28 of 29 | 99 | 66 = 67 % (22 / 49) | 2.3 cm (56) | 57 | 4.72 |
| C gaitall 32,500 | 29 of 29 | 102 | 62 = 61 % (20 / 44) | 0.8 cm (78) | 60 | 5.86 |
| C_tg gaitall_tg 34,500 | 29 of 29 | 103 | 35 = 34 % (18 / 19) | 1.4 cm (63) | 52 | 5.45 |

What the face-contact reward work bought in simulation: swing strikes fell (49 -> 44 -> 19), contacts in stance did not (22 -> 20 -> 18),
the toe still stands 1-2 cm from the face and side hits per trial did not fall (3.8-5.9 across all five). The rewards taught the
swing to clear more often; they did not move the foothold back. Source: `strict.json` per route in `eval/out/<run>_routes`,
summary `eval/out/beam_bump_20261204/teacher_trend.json`.

## 4. Verdict and fix
(a) The sim reproduces the bump with the deploy stack in 73 of 73 crossings without lag, and the teacher path with perfect maps
shows the same stance at the face. Not perception, not timing, not foot size. The policy was never short of this signal in sim: the
route eval has shown 34-67 % face contact and 1-2 cm stance all along; the deploy sim dry run crossed one 4x4 and did not score contacts.
Proposed fix (owner ACP track, gate owner eval monitor):
1. Train the foothold, not the swing: a keep-out band for planner targets and stance feet in front of a 4x4 face (toe front
   15 cm or more from the face at lift-off, both feet), graded on the planner's targets as well as on the feet, at slow commands
   too (0.25-0.35 m/s is where both feet shuffle up to the face).
2. Gate every candidate pair on this drive before it goes to the robot: `beams10` at goal length 1.0 and 0.85, pass = no near-face
   contact before lift-off and nearest stance toe 15 cm or more in 27 of 30. C 32,500 scores 0 of 30 and 0 of 30.
3. Open: why the real robot walks 2x slower than the sim at the same goal length; the real foot's dimensions.

## Limits
One pair, one student, one scene (square-on beams, flat floor, 1.5 m spacing so a crossing can carry over from the one before);
strike perturbation on in every drive (it holds a foot that has already struck, so it lengthens contacts and raises impulses, it
does not create them); 1-3 drives per condition; slow pace made with goal length, which the robot did not use; fixed beams.

## FINDINGS lines to paste
- X21 (2026-12-04, 4x4 bumps, deploy sim vs robot): the bump is reproduced in the deploy sim with the robot's bundle (C 32,500 + C_c_a, bundle node args, relay, 80 ms depth delay, solid 4x4s) and no added lag: near-face foot contact in 30 of 30 crossings at 0.7 m/s and 43 of 43 at 0.25-0.34 m/s; contact before lift-off 22 of 30 and 41 of 43; nearest stance toe 1.4 cm (fast) and 0.1-0.3 cm (slow) from the face; 39-60 % of the planner's last-second targets are floor targets at or inside the face; raised target in 4 of 82. Cause: planner foothold placement. Not a sim-to-real gap. Detail `docs/findings/BEAM_BUMP_SIM_VS_REAL_20261204.md`, data `eval/out/beam_bump_20261204/`.
- X22 (2026-12-04): depth delay 0 vs 80 ms, 7 % late control steps and 20-40 ms command delay do not change the bump rate (10 of 10 each). A pure 60 or 100 ms command delay makes the first bumped 4x4 a fall (3 of 3 drives); the robot did not fall, so X6's 60-112 ms (OUTDATED, pre-relay) is not a pure transport delay on top of the sim's joint response.
- X23 (2026-12-04, teacher path, single_beams, perfect maps): any face contact per foot crossing 67 % (31,000) -> 61 % (C 32,500) -> 34 % (C_tg 34,500), all of the gain in swing strikes (49 -> 44 -> 19); stance contacts 22 -> 20 -> 18, toe to face at lift-off 2.3 / 0.8 / 1.4 cm, side hits per trial 3.8-5.9 unchanged since 21,000. The reward work improved the swing, not the foothold. strict_clean could not grade the 21,000 / 23,000 trajectories (open, eval monitor).
- X24 (2026-12-04): the pair does not walk at goal length 0.7 or less in the deploy sim (stands in WALK); 0.80 gives 0.25 m/s, 0.85 gives 0.34, 1.0 gives 0.7. The robot's 0.29-0.43 m/s at goal length 1.0 is unexplained (open, owner deploy). Sim foot collider 24.4 x 16.0 cm against a 22.0 x 12.9 cm visual mesh; real rubber foot not measured (open, user / deploy).
- Process: the 2026-12-03 dry run crossed one 4x4 and did not score contacts; a contact-scored beams10 drive is now the pre-robot gate (owner eval monitor). New sim-only switches SIM_ACT_LAG_MS / SIM_LATE_STEP_P in bridge_run.py, default off, uncommitted.
