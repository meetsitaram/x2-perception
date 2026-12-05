# Sim-to-real gap: what the robot showed, and what to do later (started 2026-12-04)

User, 2026-12-04: "Keep these in a separate sim real gap bridging doc for later work." Nothing here is scheduled. It collects the gaps
seen on the real X2 and the decision for each. Add new robot sessions to the table.

Source session: real X2, 2026-12-03 evening, C 32,500 planner / tracker + waist student C_c_a, about 19 min live (551 s walking).
Detail: docs/findings/ROBOT_LIVE_C_A_20261203.md, BEAM_BUMP_SIM_VS_REAL_20261204.md, STRIDE_ROBOT_AND_RAMP_20261204.md,
SLOPE_STAND_LEAN_20261204.md; recordings ~/acp_robot_logs/20261203_live_c_a/ (not in the repo).

## Not sim-to-real (reproduced in sim with the robot's own set; fix in training, not with randomisation)
- 4x4 bumps: the planner stands the robot 0.1-1.4 cm from the beam; deploy sim 30/30, 43/43, 9/9 crossings hit the face.
- Slow, short steps (median 0.13 m at 2.6 steps/s): the stride root cause (FINDINGS 2026-12-04 "ROOT CAUSE") plus the planner sizing steps
  from the body's recent speed.
- Stepping back while standing on a slope: every checkpoint after the restarts slides in sim too; CoM 6-8 cm behind the sole centre.

## Gaps to bridge, with the plan

| # | Gap seen on the robot | Evidence | Proposed bridge | Where | Status |
|---|---|---|---|---|---|
| G1 | Waist and ankle torque past the sim's limits | waist pitch up to 47 N m (limit 24), waist roll 55 (24), ankle pitch 52 (36); 1-2 % of walking time, spikes under 0.3 s; the sim clamps at the URDF limits (acp/env.py ~line 892); joint_effort tracks our PD torque (slope 0.82-0.90) | randomise those limits about 0.8-1.4x nominal and charge running near them (train against ~0.8x with a higher limit cost); hip-led lean test H_lean addresses the waist load | main run (teacher) | proposed; recommended first |
| G2 | Depth holes near the feet on wet asphalt at night | valid depth 82-91 % of the view, 71-85 % near the feet, brief drops to 11-40 %; curb still seen at 0.15 m | random dropout patches in the student's depth input | next student | proposed |
| G2b | Depth minimum range | student noise model blanks depth < 0.3 m (models/acp_depth/train.py:57); the real waist D435 returned depth down to 0.17 m (2026-11-27 captures; Intel Min-Z ~0.28 m at 1280x720, lower at reduced resolution) | lower the student cutoff to ~0.17 m to match the robot | next student | proposed (2026-12-05) |
| G3 | Camera mount moved / broke | the mount broke in transport on 2026-12-03 and the robot jittered standing; a re-seated mount can sit 1-2 deg off, which reads as a slope | small camera pose jitter (pitch / roll about 2 deg, height about 1 cm); first check whether the student already has it; always re-check the floor plane after a mount change | next student; procedure | proposed |
| G4 | Command-to-motion lag / joint stiffness | 60-112 ms per leg joint (FINDINGS X6) was measured with the old Python command writer; the X8 "0.55-0.65 stiffness" fit was WITHDRAWN (X11: fit misaligned; with the C++ relay the delivered stiffness is 0.98 median, = MC 0.96-0.98, = SONIC 0.97). A pure 60-100 ms delay in the deploy sim makes the robot fall at the first 4x4, the real robot did not (X22) | no gain compensation needed; training already randomises kp 0.75-1.15, kd 0.6-1.4 (ACP_DR2). Open: ACP trains the MC gain set (hip 100/3-4, knee 150/5, ankle 40/3, 30/2), less damped than SONIC's armature-rule set (hip/knee 114.8/7.31, ankle 34.9/2.22, 12.4/0.79); the ACP policy is ~2x jumpier at rest than SONIC (X12). Re-measure the lag with the relay before modelling any delay | tracker retrain (after the competition) | open (corrected 2026-12-05) |
| G5 | Late control steps | 7.1 % of steps over 20 ms (node 3.7 + planner 4.5 + tracker 1.9 ms on the Orin CPU); adding the same lateness in sim changed nothing in the 4x4 test | low priority; possibly core pinning on PC2 (deploy) | deploy | parked |
| G6 | Foot size | (check 2026-12-05: the TRAINING model has a 22 x 13 cm foot shell + a 10-sphere foot ring, not a 24.4 x 16 cm box - the 24.4 x 16 figure is the eval x2.py collider; see X2_ROBOT_MODEL_SOURCES_20261205.md) visual mesh 22.0 x 12.9 cm; the real rubber foot was never measured | measure the real foot with a ruler; then match the collider | measurement first | open |
| G7 | Surface grip | wet asphalt, driveway; no slip sensing on the robot | check what friction range training already randomises; widen only with evidence | check first | open |
| G8 | Real speed vs sim | robot 0.29-0.43 m/s (best 0.60) vs 0.87-0.92 m/s in the deploy sim on open flat; leg odometry matched map travel 1.03x on five approaches; the user felt the robot was "pretty fast" | mostly the stride / pace cause, not a sim gap; re-check after the pace-zone fix | after the stride fix | open |

## Existing randomisation to check before adding anything
- A second domain-randomisation round exists (ACP_DR2; culprit test E4 switched it off: routes 136/156, stride not recorded). List exactly what it
  and the first round randomise (masses, friction, gains, delays, pushes, sensor noise) before adding G1-G3, so nothing is duplicated.

## Procedure rules learned
- After any camera mount change: floor-plane check (camera height and pitch from the depth image on flat floor) against the trained pose before
  walking (FINDINGS 2026-11-27 waist camera checks).
- Robot face screen "height above floor" is display-only (its own RANSAC floor fit): it cannot judge what the policy sees.

## G1 addendum (2026-12-04 8:30 am PT): motor temperature and current in the recordings
- The 2026-12-03 black box has no temperature because the node never read it; the bus does carry it: `/aima/hal/joint/<group>/state`,
  `JointState.coil_temp`, `motor_temp` (uint8, deg C) and `motor_vol` (V). It carries **no per-joint motor current** (no field in any aimdk_msgs
  copy or the vendor SDK); the only currents are the power board's totals (`/aima/hal/pmu/state`, `PmuState.bus_48v_current`, `battery_current`, A).
- Now logged at 10 Hz by the deploy node (built and tested on the desktop, 24 / 24 checks, step time unchanged within 0.1-0.3 ms of a 20 ms budget;
  NOT yet on PC2): joint_temp_coil.csv, joint_temp_motor.csv, joint_volt.csv, joint_status.csv, power.csv, and a 10 s summary line in deploy.log.
  Report script: `deploy/acp/robot/temp_report.py`. Detail and the install steps: `agentic/state/robot_deploy.md` (2026-12-04).
- So the question "did the over-limit torque heat the waist and ankles on 2026-12-03" cannot be answered from that run; the next run answers it.
  Open: vendor temperature / torque limits (user).

