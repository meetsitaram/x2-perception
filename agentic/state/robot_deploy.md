# Robot deploy bundles (desktop only; nothing copied to the robot, robot not contacted)

## 2026-12-03 18:30 PT: bundle student_C_c_a_20261203 (ACP run C pair 32,500 + waist student C_c_a)
- Path: `$HOME/acp_deploy_bundles/student_C_c_a_20261203/` (outside the repo): MANIFEST.md, DEPLOY_CHECKLIST.md, SHA256SUMS,
  models/, config/obs_config.json, NODE_ARGS.txt, code/ (node.py, pad.py, start script variant, install_pair.sh), reference/, dry_run/.
- Which set the morning gamepad sim ran: `deploy/hiking/logs/acp_pad_sim.sh` and its status line say pair gaitall_032500 + student
  **C_c_a** (not c_b). c_b reached the desktop at 09:01 PT, after the 08:30 PT sim; it was scored (139/156, 138/144, apparatus
  34 / 36 / 33) but never driven, and has no ONNX export (desktop venv lacks the onnx module; export on the node kit:
  `models/acp_depth/export_onnx.py student.pt student.onnx`). The bundle holds c_a (137/156, 137/144, apparatus 29 / 36 / 30).
  sha256: student.onnx 4500da45, planner 67fbb57e, tracker 17ff0d3e, actor c17a3171 (pair identical to
  `$HOME/acp_robot_candidates/gaitall_032500`).
- Compatibility with PC2's set (s3_v2 23,000 + fine_w3, code as audited 2026-11-29): model inputs / outputs, joint order, default
  pose, gains, action scale, control step, camera mount and offsets all the same. Needs on the robot: (1) the bundle's node.py
  (--turn-expo / --turn-dead are new on 2026-12-03 and uncommitted), (2) the start script variant that passes them (and --goal-len if
  PC2 still has the audit-state script), (3) student installed as models/student_waist.onnx (fine_w3 stays as models/student.onnx).
  Data only: goal_r 0.3 (was 0.2); stage-2 pair instead of stage 3.
- Dry run (deploy sim, gantry hang, damped start, ritual Y, IMU on pelvis, C++ relay, scene beam:6.5, headless, MemoryMax 24 GB):
  loads clean; step compute p50 0.8 ms, p99 1.3 ms (worst 1 s window 2.4); student 25 Hz at 3.2 ms on the desktop CPU; stands;
  5 m flat in 6.8 s (0.9 m/s at half stick); crossed one 4x4, no fall; turns uneven: right -344 deg in 12 s (peak 54 deg/s), left
  +122 deg in 12 s with a stall; in run 1 left +104 deg in 8 s, right -10 deg in 8 s. Detail: `dry_run/RESULTS.md`.
- deploy/acp/tests/test_a1_parity.py 20 s: PASS (action error 1.7e-05).
- What went wrong / found: (a) the brief named c_b as the sim-driven student; the launch script says c_a. (b) test_a1_parity.py
  still loads the old course "ours", refused by today's realism gate; run with COURSE_SLOPE_GATE=off. Fix: point it at ours_s (not
  done, no code changed). (c) packaging check on the node (`reference/checks.txt`) ends "CHECK FAILED": its A1 step could not find
  eval/data/apparatus/ours/route.json in the kit; the same test passes here. (d) turn in place is erratic with this set (above).
  (e) PC2 GPU timing of the student is not measured; first item of the robot dry run.
- Open, needs the user: which student (c_a as driven, or c_b as better scored: needs ONNX export + its own dry run); go-ahead for
  a read-only look at PC2 (checklist step 1) and for each copy step; who is at the robot for the gantry test.

## HOW TO RESUME
- Nothing is running. The sim stack was stopped (`deploy/hiking/sim/run_sim.sh --stop`); units acp-bundle-dryrun / dryrun2 finished.
- Re-run the dry run: `systemd-run --user --unit acp-bundle-dryrun3 --collect -p MemoryMax=24G bash $HOME/acp_deploy_bundles/student_C_c_a_20261203/dry_run/run_dry_run.sh`,
  then `dry_run/status.txt` (DONE / FAILED) and `python3 dry_run/analyse.py` in that folder (about 2 minutes).
- If the user picks c_b: export its ONNX on the node kit, check parity as in reference/checks.txt, copy the bundle folder to
  `student_C_c_b_20261203`, swap models/student_waist.onnx, redo SHA256SUMS, dry run, update MANIFEST and the checklist scores.
- Next cheap comparison (not done): the same dry-run script with the robot's current pair
  (`$HOME/acp_robot_candidates/release_s3v2_023000`) for turn rate and pace side by side.
- No commits were made. The robot rules: memory files robot-no-process-changes and x2-pc2-realsense-access.

## 2026-12-03 7:01 pm PT: PC2 read-only look; install stopped at checklist step 1 (nothing copied, nothing started)
What PC2 has (differs from what this checklist and the brief assumed):
- Pair in models/acp = **s3all8_027000** (planner 5fd041e0..., tracker daf98ac2..., actor 3dc6e445...), not s3_v2 23,000.
  Older pairs: models/acp_bak_20261130_071603, models/acp_bak_20261130_074046.
- **models/student_waist.onnx already exists** = fine_y3_last (3d0d21c5...). With ~/.x2p_cam_mount = waist the start script uses THIS file,
  so the active student is fine_y3_last. fine_w3 (ce69a3e0...) is models/student.onnx and models/student_waist_fine_w3.onnx, inactive.
- acp_deploy/node.py = 8653c980... = git commit 06b1420 (2026-11-30), neither the audit state nor HEAD. The bundle's node.py is that file
  plus the turn-stick arguments (3 lines changed, 20 added; nothing on the robot is missing from the bundle's).
- pad.py = audit state (a5c94553...); start script = HEAD (44c453ad...); core.py, hiking node.py, d435_pub.py, gate.py = bundle's. OK.
- ~/.x2p_cam_mount = waist, ~/.x2p_goal_len = 1.0, no DRY_RUN file (DRY_RUN.off_20261130 exists). Disk 296 GB free.
- No policy node, pad.py, depth publisher, gate or tmux session running. The gamepad daemon (x2-pad-autopair.service, active) is running
  and calls the fixed path <X2P>/deploy/acp/robot/ritual_start_x2perception.sh at every ritual.
Consequences:
- Step 4's roll-back is wrong as written: renaming student_waist.onnx away would fall back to fine_w3, not to the student now active
  (fine_y3_last). Roll-back must restore student_waist.onnx 3d0d21c5... and pair s3all8_027000.
- Files under new names cannot be started with the gamepad: the daemon only runs the fixed start-script path. A test needs either the
  in-place swap of step 2 (start script, node.py, pad.py, models/acp, student_waist.onnx, each backed up first), or a change to the
  daemon's unit plus a daemon restart (a process change on the robot; not ours to do).
Proposed, each line on the user's word (same SSH / scp options as above; nothing below has been run):
  A. Stage only (touches no existing file):
     $SSH <ROBOT_USER>@<ROBOT_IP> 'mkdir <X2P>/staged_c_a_20261203'
     rsync -a --ignore-existing -e "$SSH" ~/acp_deploy_bundles/student_C_c_a_20261203/models ~/acp_deploy_bundles/student_C_c_a_20261203/code ~/acp_deploy_bundles/student_C_c_a_20261203/config ~/acp_deploy_bundles/student_C_c_a_20261203/SHA256SUMS ~/acp_deploy_bundles/student_C_c_a_20261203/NODE_ARGS.txt <ROBOT_USER>@<ROBOT_IP>:<X2P>/staged_c_a_20261203/
     $SSH <ROBOT_USER>@<ROBOT_IP> 'cd <X2P>/staged_c_a_20261203 && grep -E " ./(models|code|config)/| ./NODE_ARGS" SHA256SUMS | sha256sum -c'
  B. Switch in (stack not running; backs up, then replaces five things; takes effect at the next gamepad ritual):
     $SSH <ROBOT_USER>@<ROBOT_IP> 'cd <X2P> && S=staged_c_a_20261203 && T=bak_before_c_a_20261203 && mkdir $T && cp -a models/acp $T/acp && cp -a models/student_waist.onnx deploy/acp/acp_deploy/node.py deploy/hiking/hiking_deploy/pad.py deploy/acp/robot/ritual_start_x2perception.sh $T/ && cp -a $S/models/acp/. models/acp/ && cp -a $S/models/student_waist.onnx models/ && cp -a $S/code/deploy/acp/acp_deploy/node.py deploy/acp/acp_deploy/ && cp -a $S/code/deploy/hiking/hiking_deploy/pad.py deploy/hiking/hiking_deploy/ && cp -a $S/code/deploy/acp/robot/ritual_start_x2perception.sh deploy/acp/robot/ && touch DRY_RUN && sha256sum models/acp/* models/student_waist.onnx'
     (touch DRY_RUN makes the first ritual a dry run: full chain, MC never stopped, node never commands. Step 3.1. The user removes it for live.)
  C. Roll back to what is there now (stack not running):
     $SSH <ROBOT_USER>@<ROBOT_IP> 'cd <X2P> && T=bak_before_c_a_20261203 && cp -a $T/acp/. models/acp/ && rm -f models/acp/obs_check.npz && cp -a $T/student_waist.onnx models/ && cp -a $T/node.py deploy/acp/acp_deploy/ && cp -a $T/pad.py deploy/hiking/hiking_deploy/ && cp -a $T/ritual_start_x2perception.sh deploy/acp/robot/ && sha256sum models/acp/* models/student_waist.onnx deploy/acp/acp_deploy/node.py'
     Expected: planner 5fd041e0, tracker daf98ac2, actor 3dc6e445, student 3d0d21c5, node.py 8653c980.
Unverified on the robot: that the bundle's models load in PC2's Python env and the GPU step time (nothing was run there).
Detail and the same commands: ~/acp_deploy_bundles/student_C_c_a_20261203/DEPLOY_CHECKLIST.md, last section. Resume: get the user's word for A, then B; re-scan for the address first.

## 2026-12-03 7:10 pm PT: bundle staged on PC2 (A done, B not done)
- <X2P>/staged_c_a_20261203/ holds the bundle's 15 files + SHA256SUMS; 15 of 15 sha256 OK on PC2; 42 existing files identical before / after.
- Nothing swapped, no DRY_RUN file, no process touched. Active set on PC2 is still s3all8_027000 + fine_y3_last (student_waist.onnx) + node.py 8653c980.
- Checklist section 4 (old roll-back to s3_v2 23,000 + fine_w3) marked superseded; the valid roll-back is C in the checklist's "PC2 look" section.
- HOW TO RESUME: wait for the user's word on B (in-place swap with backup bak_before_c_a_20261203 + DRY_RUN). Re-scan for the address first. After B: the
  user does the ritual (dry run), then read <X2P>/log/deploy.log for "student_waist.onnx: camera waist", step p50 / p99, "student 25 Hz".

## 2026-12-03 7:10 pm PT: bundle swapped in on PC2 (B done, user: "Swap it"), DRY_RUN marker set
- Live paths on PC2 now hold pair C 32,500 (planner 67fbb57e, tracker 17ff0d3e, actor c17a3171), student C_c_a (student_waist.onnx 4500da45),
  node.py 224d5471, pad.py b893f821, start script ab21898a; all equal to the bundle's SHA256SUMS.
- Backup of the previous set (s3all8_027000 + fine_y3_last + node.py 8653c980 + pad.py a5c94553 + start script 44c453ad): <X2P>/bak_before_c_a_20261203/, verified.
- Everything else on PC2 unchanged; nothing started or stopped. <X2P>/DRY_RUN exists, so the next ritual is a dry run.
- HOW TO RESUME: after the user's dry-run ritual, read (look only) <X2P>/log/deploy.log: first line "student_waist.onnx: camera waist ... student on CUDA",
  "step p50 / p99" under 5 / 15 ms, "student 25 Hz", no "unrecognized arguments". Then ask the user before removing DRY_RUN (one rm; starts nothing).
  Roll-back: C in the bundle's DEPLOY_CHECKLIST.md. Re-scan for the address before every access.

## 2026-12-03 evening, live test (coordinator)
- DRY_RUN removed by the coordinator at ~19:27 PT on the user's word ("remove the dry run marker. i will restart the robot and try for real"). The deploy agent's "DRY_RUN missing" alarm at 19:33 PT was this removal, not a fault.
- Dry-run pass (7 min, 461 windows): student on CUDA, step p50 max 2.7 ms, p99 > 15 ms in 6 windows (max 25.7), student 25 Hz, no errors; one DAMP -> SAFE at 19:29:43 PT (joint / IMU data 102 ms old), cause not established.
- Live since the 19:32 PT ritual (c_a set): first 37 one-second windows: ASSIST 5, STAND 13, WALK 19; step p50 11-12 ms in WALK, p99 > 15 ms in 33 of 37 windows, worst 50.4 ms; |a|max 20.0 (at the action clip) in WALK; 0 errors. For comparison X6 (2026-11-19): step p50 12-13 ms, p99 25-29 ms.
- Roll-back: C in the bundle's DEPLOY_CHECKLIST.md (backup bak_before_c_a_20261203 on PC2); needs the user's word.

## 2026-12-04 8:30 am PT: motor health log built and tested on the desktop (NOT installed; robot not contacted)
User: "in the recordings - add temperatures to them", "and currents as well".
- What the bus carries (aimdk_msgs, all local copies agree, incl. vendor SDK lx2501_3, SDK version 0.9.0.4): `/aima/hal/joint/{leg,waist,arm,head}/state`,
  `JointStateArray.joints[i]`: `coil_temp`, `motor_temp` (uint8, deg C), `motor_vol` (uint8, V); `JointStateArray.state` = `DomainErrorState.value`
  (0 none, 1 damping, 2 power down, 3 disabled, 4 CAN lost) per group. **No per-joint motor current in any message.** Currents exist only on the
  power board: `/aima/hal/pmu/state`, `PmuState`: `bus_48v_current`, `output_48v_current`, `battery_current` (A), voltages, `battery_temperature`,
  `pmu_bool_status` (bit 6 48 V over-current, bit 7 over-temperature), `bms_status_bits`. The PMU topic name comes from the vendor docs; whether PC2
  publishes it and at what rate is unverified until a run (if absent: power.csv is NaN, nothing fails).
- Changed (logging only, no command or state-machine change): `deploy/hiking/hiking_deploy/node.py` (health(): 10 Hz timer on the state-callback
  group, not in the 50 Hz step; on_state keeps a reference to the newest message; `--no-health-log` switches it off), `deploy/hiking/hiking_deploy/blackbox.py`
  (extra streams). New CSVs per run, the black box's clock, joint_effort.csv's joint order: `joint_temp_coil.csv`, `joint_temp_motor.csv`, `joint_volt.csv`,
  `joint_status.csv`, `power.csv`. No `joint_current.csv`: there is no such field, and none is invented. deploy.log, every 10 s:
  "health 10 s: coil max .. C (joint), motor max .. C (joint), |torque| max .. N m (joint); per-joint current: not on the bus; 48 V bus max .. A, battery max .. A".
  All three joint fields 0 (what the sim bridge sends) is written as NaN.
- New: `deploy/acp/robot/temp_report.py <run folder> [--limits limits.json]` (per joint coil / motor max, p95, coil rise per minute of walking, torque
  max / p95 / rms, bus current against summed torque; vendor limits and torque constants plug in through --limits, see its header).
  Tests: `deploy/acp/tests/health_dry_run.sh OUT` (+ `fake_bus.py`, `health_check.py`).
- Test (deploy/hiking/logs/health_dry_20261204/RESULT.txt; the real ACP node with the c_a bundle models against a fake 500 Hz bus, isolated container):
  24 PASS, 0 FAIL. Sim-style bus: CSVs written, all NaN, node alive. Bus with temperatures: values, 10.0 Hz, summary line names the hottest joint.
  Policy step time, health on / off (1,840 steps each, one run each): p50 1.01 / 0.90 ms, p99 2.71 / 2.41 ms, max 5.2 / 5.0 ms (budget 20 ms); the
  0.1-0.3 ms is inside what one run varies (the third run, health on with more data: 0.97 / 2.62). Not run: the full MuJoCo sim stack (the user's
  sim container was up; not disturbed) and test_a1_parity (it tests core.py, unchanged).
- Install on PC2 (PREPARED, NOT DONE; every step needs the user's OK; fits on top of the live c_a install, independent of its roll-back):
  1. Look only: `sha256sum deploy/hiking/hiking_deploy/node.py deploy/hiking/hiking_deploy/blackbox.py` in <X2P>. Expected node.py 8d2c467d... (the c_a
     checklist recorded it unchanged); blackbox.py expected b6a10fc9... (HEAD; never audited on PC2: if it differs, stop and diff first).
  2. Backup: `mkdir bak_health_20261204 && cp -a` the two files into it.
  3. Copy the two files (node stopped): node.py 4355e66c71c32419e9edc5d760a0c349e3294d0f8f66030d352d9de9c547d144, blackbox.py
     5d7e8b7b851f03cdd03cb1932acfbe70f61c59c17e5fbf8ec487a1563f7f18c2; check the sums on PC2. Optional: temp_report.py 73e5b4ea... (runs on the desktop too).
  4. No change to NODE_ARGS, the start script, the relay or the models. First start: DRY_RUN / gantry; expect the "health 10 s" line with real
     temperatures within 10 s and the five new CSVs in the run folder; step p50 / p99 in deploy.log as before.
  Roll-back: copy the two files back from bak_health_20261204 (or start with `--no-health-log`). The c_a roll-back (bak_before_c_a_20261203) restores
  acp_deploy/node.py, pad.py, the start script and models only, so it neither needs nor undoes this change.
- Open: vendor limits (coil / motor max temperature, continuous and peak torque, torque constant) from AgiBot: owner user. Until then nothing is
  judged; for orientation only, agibot-x2-monitor's defaults are warn / critical 55 / 70 C motor and 60 / 80 C coil. bus_record.py still records
  position / velocity / effort only.
- HOW TO RESUME: nothing running. Next: the user's OK for install steps 1-3, then one gantry run and `temp_report.py` on its run folder.
- 2026-12-04 ~12:45 pm PT (user: haptic feedback for e-stop while carrying the robot): pad.py rumble patterns: e-stop = one long strong buzz (as before); latched = light tick every 4 s; clear = two short strong buzzes; clear tried < 5 s after the e-stop = three light ticks (refused). Tested on the desktop with a simulated pad (all four patterns fire). NOT on PC2: install needs the user's per-step OK; the robot was not reachable from the desktop (not on the home Wi-Fi).
- 2026-12-04 ~1:05 pm PT, user: "no matter what position it is, it should try moving to the idle stand pose as i assist, but only activate when close to upright". Done in deploy/hiking/hiking_deploy/node.py (shared by acp_deploy): no tilt abort in ASSIST until the robot has been upright once; stiffness capped at 50 % while tilted past 60 deg; the policy still starts only upright (within ~18 deg) and settled; a tilt past 60 deg after being upright still goes limp. Test deploy/acp/tests/assist_tilt_test.sh (fake bus, pitch profile): lying 80 deg lifted to upright -> STAND 8.9 s after the start, no abort; upright then tipping -> DAMP at the tip. Not on PC2 yet (with pad.py haptics): needs the user's OK to copy and a node restart.
- 2026-12-04 ~1:08 pm PT (user: "Yes, copy them"): copied to PC2 ~/x2-perception/deploy/hiking/hiking_deploy/: node.py = robot's copy + the assist change only (sha 47b85007; NOT the health logging), pad.py = haptics (sha 36bba966). Backups node.py.bak_before_assist_20261204, pad.py.bak_before_haptic_20261204. Compiles on PC2. Takes effect after the node / pad process restarts (user does it). Robot Wi-Fi drops and the address keeps changing (.197 -> .198 -> .200 -> .201 tonight).

## 2026-12-05 ~4:43-4:55 pm PT: robot installs (user: "get the latest student and pair models to it", then "get the new one")
- Robot found by the Wi-Fi scan + host-key match (address not recorded). Nothing started or stopped on PC2; DRY_RUN not set.
- 16:43 bundle student_C_d_pair36000_20261205 installed (pair backup models/acp_bak_20261205_164302, student bak_20261205_164318).
- 16:55 replaced by student_C39_pair39000_20261205 (C39 + pair 39,000, trained on the captured garage / home stairs; built by
  ~/acp_deploy_bundles/build_student_bundle_pair.sh C39 39000; student ONNX parity 4.9e-05 PASS, node checks PASS, tracker identical).
  Pair backup models/acp_bak_20261205_165459 (= the C_d/36,000 set), student bak_20261205_165502. Checksums: student b99c100d,
  actor ee4abe16, planner 26316e99, tracker d6bf51f9, adapter_card b108b5c9, meta a8c78d4d, obs_check 70c416ed.
- pad.py on PC2 still 36bba966 (no quick e-stop / right-stick turn yet): waits for the user's word.
- 16:59 pad.py on PC2 replaced (sha 27b47d6f; backup deploy/hiking/hiking_deploy/pad.py.bak_20261205_165942): right-stick turn (PAD_TURN_STICK=left restores), quick e-stop = hold D-pad left + double-tap L2 (daemon publishes the D-pad as hat 0; checked on PC2's pc2_pad_daemon.py), clear = A+X + 3 pumps. Tests deploy/acp/tests/quick_estop_test.py 11/11. Not yet tried on the real pad.
- 17:0x pad.py on PC2 updated again (R1 held = right stick does not turn; sim camera orbit); backup from 16:59 still pad.py.bak_20261205_165942 (the original).
- 19:56 PT 2026-12-05 (user: "get me the new student that trained on open stairs ready for the robot"): bundle student_C_or_pair36000_20261205 (C_or + pair 36,000; student ONNX parity 3.0e-05 PASS, tracker identical) installed on PC2 before the stack started. Backups: models/acp_bak_20261205_195559 (= C39/39,000 pair), student_waist.onnx.bak_20261205_195601 (C39). Checksums: student 9f63989e, planner 5997bd71, tracker 23f54ccd, actor 64c2fe55. pad.py unchanged (8581d82e). C_or's route check (regressions) still running.
- 21:30 PT 2026-12-05 (user: "deploy those 4 Dec set, C_c_a + 32,500 models to it"): models only swapped back to the 4 Dec set before the stack started. Live: student 4500da45, planner 67fbb57e, tracker 17ff0d3e, actor c17a3171, adapter_card 0c870fa9, obs_check 00282e92 (= bundle student_C_c_a_20261203). Backups: models/acp_bak_20261205_213052 (= C_or/36,000 pair), student_waist.onnx.bak_20261205_213052 (C_or). node.py and pad.py unchanged (pad 8581d82e, with tonight's quick e-stop / right-stick turn). No DRY_RUN. Nothing started or stopped.
