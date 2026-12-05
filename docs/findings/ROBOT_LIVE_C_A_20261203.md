# Real-robot live run of C 32,500 + waist-camera student C_c_a, 2026-12-03 (evening, PT)

Analysis of the recordings only (desktop CPU, no robot contact). Raw data stays outside the repo: `~/acp_robot_logs/20261203_live_c_a/`
(black box `run_20261204_113259`, camera recorder `run_20261204_113249`). Derived tables, figures and the scripts that made them:
`eval/out/robot_20261203/` (git-ignored). Times below are seconds since the policy took over (t = 0 is 7:33:04 pm PT; add t).

## How the numbers were made, and their limits
- Map the policy saw: `policy.csv` logs the student's 17 x 11 planner map every control step (columns `plan*`), so the student was NOT
  re-run offline. It was checked against geometry rebuilt from the recorded depth frames with the node's own camera pose
  (`core.cam_T`, pitch offset -2 deg): the two agree within 1-2 cm at the curb, the 4x4s and the ramp.
- Speed and distance: leg odometry (model kinematics + IMU, lowest sole corner = contact). No ground truth; foot slip is invisible to it;
  its height channel is wrong on steps and is not used. Step rate comes from the hip-pitch spectrum.
- Ground slope: line fit to the raw-depth ground profile 0.2-0.9 m ahead. It reads +2.1 deg on the flat garage floor, so subtract about 2 deg.
- Planner replay: `planner_attn.onnx` re-run on the logged inputs reproduces the logged targets exactly (max difference 0.0000 m).

## Timeline (78 WALK bouts, 549 s; full table `eval/out/robot_20261203/bouts.csv`)
| t (s) | PT | Where | What happened |
|---|---|---|---|
| 0-270 | 7:33-7:37 | garage | 21 short bouts: turns in place, first 4x4 crossings (44, 53, 106, 111 s) |
| 270-446 | 7:37-7:40 | garage | long bouts 21-25 (35, 58, 19, 10 s; 32 m at 0.29 m/s): 4x4s and clutter, about 20 obstacle crossings |
| 446-605 | 7:40-7:43 | garage | standing 159 s (trimmed) |
| 605-645 | 7:43 | garage door, driveway down | bout 34: 6.9 m at 0.43 m/s, no event |
| 645-722 | 7:43-7:45 | street | walk and turns; 709.7-715.4 stand in the gutter slope, 6 steps in place; 715.4-722 walk into the curb |
| 722-761 | 7:45 | at the curb | STAND 39 s with the toes at the curb face (the photo), no step, drift under 1 cm |
| 762-764 | 7:45:46 | curb | walk goal on: climbs the curb in about 1.5 s (knee 114 N m) |
| 786-797 | 7:46:10 | foot of the driveway ramp | STAND, zero command: 13 steps, 1.2 m BACKWARD down the slope |
| 798-803 | 7:46:22 | ramp lip | walks 0.5 m over the lip |
| 804-823 | 7:46:28 | ramp | STALL: walk goal on for 15 of 19 s, 0-1 steps per 1.5 s, 0.02 m/s |
| 823-837 | 7:46:47 | ramp | walks again, turns round (the user's "go down and come back up") |
| 837-897 | 7:47-7:48 | ramp up to the garage | bout 59: 12.8 m at 0.22 m/s, 0.10 m steps |
| 900-1060 | 7:48-7:50 | house front | front step crossed at 914.5, 973.7, 989, 1002 s |
| 1060-1115 | 7:50-7:51 | back into the garage | fastest bout (74): 10.2 m at 0.60 m/s; e-stop at 1,115 s |

## Item 6 - "it was not able to see the curb height": it saw it, at the right height
- Standing at the curb (722-761 s) the map shows a diagonal edge 0.3 m ahead, 0.15 m above the floor at the edge and 0.19-0.20 m further
  in (the sidewalk rises). Raw depth at the same moment: street -0.64 m, curb top -0.52 to -0.49 m below the pelvis = 0.12-0.15 m.
- Depth quality on the wet street at night: valid pixels p50 84 % (p10 78 %); lower half of the image 72 % (garage: 87 % / 79 %). The
  missing lower-half pixels are mostly the robot's own legs. No large no-return patch on the ground in the frames at the curb (80-92 % valid).
- What was late is the first sight: the curb entered the map at 721.2 s, about 1 s and under 0.5 m before the toes reached it, coming in
  from the right while the robot was turning right at 0.39 m/s. The map reaches 0.8 m ahead and +-0.5 m sideways; depth coverage ends
  at about 0.9-1.0 m. Before 721 s neither the map nor the raw depth contains the curb.
- Figure: `eval/out/robot_20261203/curb.png`. Cause: field of view and approach in a turn, not the student. The face screen cannot show
  this (floor-plane fit, display only).
- Fix / owner: none needed in the student. Deploy (owner: deploy): show the planner map itself on the face screen instead of the
  plane-fit picture, so the operator sees what the policy sees.

## Item 5 - "unable to hold its position ... bumped into the curb"
- STAND is the policy itself with a zero walk goal and a heading hold (`PadGoal`: goal (0, 0, heading error)); there is no position hold.
- Of 72 STAND periods, 16 had 2 or more steps after the first 0.5 s. The large ones: 786-797 s, 13 steps and 1.2 m backward with the
  ramp rising about 6 deg ahead (reads 7.8); 683.5 s, 8 steps, 0.33 m back; 82.8 s (garage, flat), 8 steps, 0.39 m back; 1,028.7 s, 0.28 m back.
- At the curb itself the robot did not drift: the contact came from the commanded walk 715.4-722 s (goal on, 0.39 m/s, turning right);
  the stick was released at 722.0 s with the toes at the face, and the robot then stood still for 39 s.
- Cause: on a slope the zero-goal stand keeps stepping and gives ground downhill. Not established: which stand the user meant (the curb
  stand was quiet; the 1.2 m back-off was 25 s later at the ramp foot), and whether C's training had zero-goal stands on slopes (the
  `ext_slopes` family exists in `acp/pad_routes.py`; its share of stand phases for C 32,500 was not checked).
- Fix / owner (ACP track): measure in sim a 20 s zero-goal stand on 4, 6 and 8 deg up, down and cross slopes (drift, steps); if it
  reproduces, add stand phases on slopes to the pad-route sets. Reward-hacking table first (standing still on a slope must pay more than stepping).

## Item 4 - driveway ramp stall (804-823 s): planner / tracker stall, made worse by the ramp map
- Command path: fine. `goal_x` is 0.8-1.0 for 15 of the 19 s; the user wiggled the turn stick. Step timing as everywhere else.
- Torque: not a limit. Knee at most 23 N m (limit 120), ankle pitch at most 33 (36), hips at most 41.
- Planner: its contact targets are 0.06-0.10 m ahead (walking: 0.2-0.3 m; standing: 0.05 m), 2 targets active; the robot rocks +-0.1 m/s
  and takes 0-1 steps per 1.5 s. The map shows the ramp as a smooth rise of 0.10-0.13 m within 0.8 m (reads 8.0 deg, p10-p90 7.3-8.6).
- Planner replay on the logged stall inputs (mean forward distance of the planned contacts): logged map 0.098 m; same body state with a
  flat map 0.166 m; flat-walk body state with the ramp map 0.230 m; flat walking 0.315 m. So the ramp map shortens the plan by about a
  third, and a body that is standing shortens it again: once stopped on the ramp the pair stays stopped.
- The same ramp was then climbed from a walking start (837-871 s, reads 6.5 deg) at 0.22 m/s with 0.10 m steps, against 0.29-0.43 m/s and
  0.2 m steps on the flat. Slip could not be measured.
- Figure: `eval/out/robot_20261203/ramp_stall.png`. Fix / owner (ACP track): reproduce in sim (start from rest on a 6-8 deg ramp, goal 1.0)
  and score time-to-first-step; add starts from rest on slopes. Deploy stopgap (owner: deploy, sim test first): none proposed without the sim result.

## Items 1 and 2 - 4x4s are bumped, the bigger house step is taken cleanly
- Both are seen in time and at the right height. 4x4s (14 clean crossings): first seen typically 0.64-0.88 m ahead (the edge of the map; three were picked up again closer after a turn), student
  height 0.096-0.118 m against 0.089 m real, raw depth 0.084-0.098. House step (914.5, 973.7, 989, 1,002 s): first seen 0.68-0.88 m ahead,
  student 0.23-0.27 m, raw 0.13-0.28 (the raw estimate is poor for a full step; real height not measured).
- Approach speed is not the difference: 0.15-0.33 m/s at the 4x4s, 0.23-0.41 at the step.
- The plan is the difference. At the house step the planner puts a contact target on top of the step (0.21 m above the floor, 0.5 m
  ahead) during the whole approach, and the feet lift 0.20-0.25 m. At a 4x4 the targets stay on the floor 0.2 m ahead, directly in
  front of the beam face, until the beam is at the toes; in 9 of 15 crossings the raised target (0.08-0.09 m) appears only during the
  crossing. Foot lift on the approach is 0.03-0.05 m, then 0.16-0.30 m.
- Kinematic estimate of the toe when it reaches the near face of the beam: under 0.07 m in 5 of 14 crossings (median 0.117 m). This is an
  estimate (odometry carried over the last 0.25 m, no contact sensing); it supports the user's observation but does not prove each bump.
- Figures: `eval/out/robot_20261203/beam_4x4.png`, `house_step.png`. Cause: the planner's footholds at a narrow 9 cm beam (a last step
  placed against the face, the lift decided late), not perception. Fix / owner (ACP track): the solid-4x4 strike work already open
  (strict contact counts, padded ring) is the same defect; add to its score "contact target at the beam face within 0.15 m" and compare
  the 31,000 A/B runs on it. Not established: whether the robot's 3x lower speed than the sim (below) changes the foothold phase at the beam.

## Item 3 - "overall walk looks a bit not very stable"
- Tilt (pelvis IMU): walking roll sd 3.4 deg, pitch sd 3.2 deg, tilt p95 8.9, max 28.9 deg; gyro p95 2.2 rad/s. Quiet standing: tilt
  p50 0.9, p90 5.7 deg (X14 on 2026-11-19: p90 2.9; tonight much of the standing was on slopes), gyro p95 0.06 rad/s.
- Gait: 0.29 m/s in the garage (1.4 steps/s, 0.21 m steps), 0.43 m/s down the driveway (2.3 steps/s, 0.19 m), 0.22 m/s up the ramp
  (2.2 steps/s, 0.10 m), best 0.60-0.62 m/s (2.3 steps/s, 0.27 m). The sim dry run of the same set walked 0.92 m/s peak with 0.3 m steps:
  the robot walks at a third to two thirds of the sim speed with short quick steps.
- Action limit: `|a|max = 20.0` is ONE joint, head pitch, at the +-20 clip 99.4 % of the time. No leg, waist or arm action is near it
  (p99: ankle pitch 4.1-4.4, shoulder roll 5.5, head yaw 10). `|a|max` is the largest clipped action of the window; `clipped` is a
  counter of Hiking's action map that the ACP node never updates, so "clipped 0" carries no information.
- Tracking (walking): knee follows its target (lag 80 ms, r 0.92-0.95, error rms 0.14 rad). Ankle pitch, waist pitch and waist roll do
  not (target sd 0.29-0.33 / 0.15 / 0.26 rad against motion sd 0.12 / 0.06 / 0.06 rad, r 0.1-0.4): the policy uses those targets as
  torque commands through the soft gains (kp 40).
- Step timing against tilt: gyro peak in the 0.3 s after a step over 20 ms is the same as for all walking (p50 1.18 / 1.18, p95 3.24 /
  3.14 rad/s). Overruns do not line up with tilt spikes.
- Not determined: the sim's roll / pitch sd for the same set (the dry-run folder has only the pelvis pose, no IMU or joint log).
- Fix / owner: eval monitor: log IMU, joints and torques in the deploy-sim dry run so the same table exists for sim; ACP track: the
  speed gap (0.3 against 0.9 m/s for the same goal) is the first thing to explain - compare step rate and step length sim against real.

## Torque against the rated limits (user, 2026-12-03)
- What `joint_effort` is: the drive's reported effort from the joint-state topic, not our command. Against the PD torque computed from
  the logged target, position, velocity and gains it fits with slope 0.82-0.90 and r 0.91-0.95 on hips, ankle pitch and waist; knees
  0.61-0.67. Knees stop at exactly 120.0 while the PD asks up to 305: the drive clamps knees at the model limit.
- Ankle pitch and waist are NOT clamped at the model limit: readings reach 51.7 / 42.8 (ankle pitch, limit 36), 55.4 (waist roll, 24),
  47.2 (waist pitch, 24), following the PD demand (PD over the limit: ankle pitch 0.9-1.6 %, waist roll 1.2 %, waist pitch 0.7 % of
  policy time). Longest run over the limit: ankle 0.42 s, waist roll 0.26 s, waist pitch 0.18 s. Ankle roll max 26.9 (24).
- Training clamps every joint at the model limit (`acp/env.py` 892: torque = clamp(PD, +-effort)), with costs `torque_limits` -1e-3 on
  the clipped amount and `joint_torque` -1e-5 on torque squared: both small. So for 1-2 % of walking time the real ankle and waist
  drives delivered (or reported) up to 1.4-2.3 x what the sim allows. Whether the reading is true output torque is not established
  (the ankles are driven through a linkage; the reading is the drive's estimate).
- When (share of each context's time over the limit, ankle pitch / waist roll / waist pitch): walking with an obstacle or step within
  0.8 m 5.7 / 1.6 / 0.9 %; flat walking 2.6 / 1.6 / 1.2 %; ramp 2.1 / 0.6 / 0.7 %; standing 1.0 / 0.4 / 0.2 %; turn in place 0.8 / 0.2 /
  0 %; first 3 s 3.3 / 0 / 0 %; last 3 s before the e-stop 0. Densest 10 s windows: 390-420 s (garage clutter, 0.25-0.4 m objects),
  1,010-1,020 s (house step, knee 119 N m), 270-280 s. Not the start or stop transients; ankles peak at obstacles, the waist in ordinary walking.
- Not determined: the share of sim walking time at the limit for this pair (no torque log in the dry run); the motors' continuous ratings.
- Proposal (ACP track, with the reward-hacking table first): (1) measure the sim share at the limit per joint for C 32,500 on flat and
  4x4; (2) train the ankle pitch, ankle roll and waist joints against a limit below the model's (for example 0.8 x) and raise
  `torque_limits` for those joints only; (3) penalise the waist pitch / roll target's distance from the joint position (the policy
  pins a +-0.31 rad joint with targets far outside it, FINDINGS line 826); (4) domain-randomise the ankle and waist limit 0.8-1.4 x so
  the real drive's extra torque is inside training.

## Item E - timing: 11.8 ms per step against 0.8 ms in the dry run
- Per step on PC2 (p50 / p99): planner 4.5 / 15.1 ms, tracker 1.9 / 10.1 ms, everything else 4.8 / 16.1 ms. The node without the policy
  (SAFE, same loop: pad, state copy, command publish, black box) already takes 3.7 ms (p99 12).
- So: about 3.7 ms node overhead + 4.5 ms planner + 1.9 ms tracker + about 1.5 ms policy bookkeeping. The desktop does all of it in 0.8 ms;
  the gap is the Orin's CPU with one thread per model.
- Overruns: 7.1 % of policy steps over 20 ms; loop period p99 34 ms, worst 77 ms. They track the planner (r 0.60) and the tracker (r 0.50)
  alike and are the same in WALK, in STAND and in a 2-minute stand with the recorder idle (6.7-7.3 %): general CPU contention (student
  thread and Python GIL, ROS callbacks), not planner calls (the planner runs every step) and not the camera recorder.
- Map age at use p50 40 ms, p99 76 ms (trained 60-120 ms camera delay): fine.
- Fix / owner (deploy): pin the control loop and the student thread to separate cores, raise the loop's priority, and test the planner
  with 2 threads; target p99 under 15 ms. No effect on balance was found tonight, so this is hygiene, not the cause of item 3.

## Could not be determined from the recordings
True speed and slip (no ground truth); each individual 4x4 bump (no contact sensing); the real heights of the house step and curb
(depth estimates only: curb 0.12-0.15 m); the true ramp angle (about 6 deg, +-2); the sim's tilt and torque-limit shares for the same
set; whether `joint_effort` above the model limit is real output torque; which stand the user meant in item 5.

## FINDINGS lines to paste
- X17 (2026-12-03, live C 32,500 + C_c_a, perception): the student's map is right outdoors at night on wet asphalt. Curb seen 0.15 m at the edge (raw depth 0.12-0.15), 4x4s 0.096-0.118 m (real 0.089), agreement with raw depth 1-2 cm; valid depth 84 % (lower half 72 %, mostly own legs). The curb was first seen about 1 s / under 0.5 m before contact because it entered the 0.8 m x +-0.5 m map from the side in a turn. The face screen's plane fit cannot show this. Detail: docs/findings/ROBOT_LIVE_C_A_20261203.md. Open: face screen should show the planner map (deploy).
- X18 (2026-12-03, ramp stall): on the driveway ramp (about 6 deg) the pair stood 15 s under a full walk goal; torques far below limits, command path fine. Planner replay (exact parity): ramp map shortens the planned contacts by a third, a standing body shortens them again (0.098 m against 0.315 m walking). Climbed at 0.22 m/s from a walking start. Open: sim repro from rest on 6-8 deg, starts from rest on slopes in training (ACP).
- X19 (2026-12-03, zero-goal stand on a slope): STAND is the policy with a zero goal, no position hold; 16 of 72 stands kept stepping, the worst 13 steps and 1.2 m backward at the ramp foot. At the curb the robot stood still 39 s; the curb contact was a commanded walk. Open: sim stand test on slopes, stand phases on slopes (ACP).
- X20 (2026-12-03, 4x4 bumps against the clean house step): both seen from 0.7-0.9 m at the right height. At the step the planner holds a raised target on top during the approach; at a 4x4 the targets sit on the floor 0.2 m ahead, against the beam face, and the raised target comes only at the crossing in 9 of 15; toe estimate under 7 cm at the face in 5 of 14. Same defect as the solid-4x4 strikes (ACP).
- X21 (2026-12-03, gait): real walk 0.29-0.43 m/s (best 0.60) with 0.10-0.27 m steps at 1.4-2.3 steps/s against 0.92 m/s and 0.3 m steps in the sim dry run; walking tilt p95 8.9 deg, roll / pitch sd 3.4 / 3.2 deg. `|a|max 20` is head pitch only (99.4 % of steps at the clip); "clipped 0" is a counter the ACP node never updates. Open: sim IMU / joint log in the dry run (eval), explain the speed gap (ACP).
- X22 (2026-12-03, torque): robot-reported effort follows our PD torque (slope 0.82-0.90, r over 0.9); knees clamp at exactly 120, ankle pitch and waist do not clamp at the model's 36 / 24 N m (max 51.7 / 55.4 / 47.2) while training clamps them there; over-limit 1-2 % of walking time, worst at obstacles for the ankles (5.7 %), not at start or stop. Open: sim share at the limit, lower trained limit and limit randomisation for ankles and waist (ACP).
- X23 (2026-12-03, timing): PC2 step p50 11.8 ms = node overhead 3.7 + planner 4.5 + tracker 1.9 + rest; 7.1 % of steps over 20 ms from CPU contention, the same in WALK, STAND and with the recorder idle; no link to tilt spikes. Open: core pinning and priority (deploy).
