# Waist camera misaligned by a weak, worn mount (2026-12-05 to 2026-12-08)

Deploy-time issue, with `D435_FREEZES_20261208.md`, `GAMEPAD_PAIRING_RESET_20261208.md` and `GANTRY_CHAIN_PULL_20261209.md`.
Times Pacific.

## Main impact (user, 2026-12-09: "that is the main impact, and those steps didn't match how they looked in sim")

On the old, worn mount the robot took **short steps that did not look like the sim**:

| | Planner foot-target reach (p50 / p90) | Foot fore-aft swing | Depth holes in the leg region |
|---|---|---|---|
| sim (deploy loop, same model) | 0.5 m | ~61 cm | 0 % |
| robot, old mount (6.5 deg off), 12-08 morning outdoors, 38,000 | 0.2 / 0.3 m | 31.2 cm | 54-62 % |
| robot, new sturdy mount (~2 deg off), 12-08 12:20 indoors, 37,500 | 0.3 / 0.5-0.6 m | 43.5 cm | 27-37 % |

On the new mount the user saw "step matches sim". The wrong camera angle made the student report bumps on flat ground
(38 % of the cells ahead vs 0.7 % in sim) and a rising floor, and the planner answered with short, careful steps. Caveat:
the new-mount walk also changed the checkpoint and went indoors, and correcting the angle in a replay of the old-mount
data removed the bumps but not all of the shortening (the robot's own short-step history feeds the planner and keeps the
plan short), so the camera angle is the main but not the only cause.

## Verdict

The depth student assumes the D435 sits at the trained pose on the waist (65 deg down) with the node's offsets
`--cam-pitch / --cam-roll` (the robot runs -2.0 / 0.0). The first waist mount (v1, printed 2026-11-27) did not hold that pose: its
finger was 1.1 mm short of the waist vent window (12-05, the camera wiggled by hand and moved the read step height by
1.5 cm), and by 12-08 the camera sat **6.5 deg off** (pitch +4.5, roll -1.5 vs the -2.0 / 0.0 the robot used). Effect: the
student read the floor tilted 6.8 deg (a "rising floor", 3.9 cm per m ahead) and the legs did not appear where the model
expects them (leg-mask overlap 0.00). A wrong camera angle makes every step height and every distance ahead wrong.

The new sturdy mount (v2, `cad/waist_camera_mount/`, installed 12-08 ~11:45) measured **pitch 0.0 / -0.5, roll -0.5 / -1.5** (two methods); at the
robot's -2.0 / 0.0 the error is ~2 deg (leg-mask overlap 0.47, floor tilt 1.6 deg). The robot walked well on it the same
day (user: "step matches sim"; foot swing 43.5 cm vs 31.2 cm on the old mount; the planner's foot targets reached 0.3 / 0.5-0.6 m
vs 0.2 / 0.3 m; holes in the depth image's leg region 27-37 % vs 54-62 %). Three things changed at once (mount, checkpoint,
indoors), so not all of that gain is the mount.

## How it was found and measured

- 12-05 (finding X4 in `docs/FINDINGS.md`): the live wiggle test; v2 mount with jaws and inserts built.
- 12-08 11:36-11:45: a standing capture on the old mount; fit of the camera's pitch / roll by two methods:
  (a) the robot's own legs as the depth camera sees them vs the legs rendered from the joint angles at each candidate offset,
  (b) the floor plane, which must come out level. Result +4.5 / -1.5 (agree within 1.5 deg).
  Figure: `waist_camera_misalignment_20261208/calib_old_mount.png`.
- 12-08 12:03: the same on the new mount: 0.0 / -1.0 recommended. Figure `waist_camera_misalignment_20261208/calib_new_mount.png`.
- Tool: `models/acp_depth/kit_S/s6/calib/calib_waist.py` (one command, < 3 min on a CPU; prints the `--cam-pitch / --cam-roll`
  to use). Note: it has the desktop's repo and robot-model paths written in (`REPO`, `ROBOT` at the top); edit them on another PC.

## Notes from the real-depth study before the calibration script (12-08, 10:58-11:45, `agentic/state/student.md`)

User's baby steps outdoors with S4 + R3 38,000 on the old mount; code `models/acp_depth/kit_S/s6/realdepth/`, outputs
`~/acp_local/student_S/realdepth/` (`legs_real_vs_sim.png`, `realdepth_verdict.png`).
- The replays are exact: the planner on the logged inputs reproduces the logged targets (6e-08); the student ONNX on the
  recorded depth + IMU / waist reproduces the logged maps (p50 0.3 cm). So the stack ran as designed; the input was off.
- The real map ahead (0.4-0.8 m) had 38 % of its cells more than 4 cm above the floor (the sim student on flat ground:
  0.7 %), and the floor rose 3.9 cm per m.
- Real depth vs the flat-floor geometry at cam pitch -2: the top rows read 11 cm nearer (ratio 0.89); the fit is 1.00 at
  +4 deg: a ~6 deg pitch / attitude discrepancy. Re-running the student at +4: tilt 0.3 cm/m, bumps ahead 19 %.
- The planner's foot-target reach on the robot stayed 0.20 m (sim deploy 0.5 m) even with the corrected map: with the
  robot's own short-step history the plan stays short (ahead band set to floor 0.30 m, bumps clipped 0.30 m, all floor
  0.40 m). The camera angle explains the bumps, not all of the short steps.
- The robot's legs: sim renders them as valid near depth (bottom third 49 % near, 0 % invalid), the real D435 gives
  holes there (56 % invalid, 12 % near). In sim tests the holes did not change the walk (planner reach 0.40 m either way;
  flat 15 s: same steps / s and distance).
- These numbers led to the calibration fit (+4.5 / -1.5) at 11:45 and the user's rule to calibrate every new mount.

## Rule (user, 2026-12-08: "its better to have a calibration script on every new cam mount to align these discrepancies")

After any camera-mount change, a knock to the camera or a hard fall: record ~20 s standing still (recording on), run
`calib_waist.py` on that capture, and set the offsets before walking. On the robot they are environment variables of the
start script: `X2P_CAM_PITCH` / `X2P_CAM_ROLL` (default -2.0 / 0.0, `deploy/acp/robot/ritual_start_x2perception.sh`).

## Open (2026-12-09)

- The robot still runs -2.0 / 0.0, not the new mount's measured 0.0 / -1.0 (a change the user did not make before the
  competition; the stairs and house walks on 12-08 went well with -2.0 / 0.0).
- If the mount takes a knock at the venue (or the camera looks tilted), re-run the calibration before the next run.
- Watch for the mount loosening over time: the old mount's error grew from "wiggles" (12-05) to 6.5 deg (12-08).
