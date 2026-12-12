# Demo-day troubleshooting (NIST challenge, 2026-12-09)

For the PC that talks to the robot at the demo. Everything the robot runs is already on it (model `nist_challenge`, the
fixes of 2026-12-08); this PC only needs to reach it, look, and fix the common problems. Start with the 2-minute check
(section 3); then find the symptom in section 4.

Rules that still hold: no process start / stop on the robot while someone stands next to it without saying so first; no
`sudo` in the normal workflow; never kill `x2p_deploy` while the robot stands on its own (it goes limp): use the e-stop first.

## 1. Set up the new PC (once, ~10 min)

```bash
git clone -b acp/slab19 https://github.com/meetsitaram/x2-perception.git
cd x2-perception
```

(The demo code is on branch `acp/slab19`, PR meetsitaram/x2-perception#10; `main` does not have it yet.)

SSH key and robot login (robot powered, PC on the same Wi-Fi):

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519          # Enter at every question
bash deploy/acp/robot/find_robot.sh                         # prints PC2's address
ssh -o HostKeyAlias=x2-pc2 run@<ADDRESS>                    # first time: check the fingerprint below, type yes, then the password
ssh-copy-id -o HostKeyAlias=x2-pc2 run@<ADDRESS>            # password once; after this no password
```

PC2's host key fingerprint must be `SHA256:SNyDIalux2A2SViHWMovaDb/E2N38AUF+1XEZbLgM9A` (ED25519). If ssh shows a different one, it
is not the robot: stop. `HostKeyAlias=x2-pc2` keeps the key under one name although the address changes on every boot.

Optional: `export ROBOT_USER=run ROBOT_HOSTKEY_ALIAS=x2-pc2` (used by `install_pair.sh` and `robot_status.sh`).

## 2. Facts to know

- The robot's address changes on every boot and every network: `bash deploy/acp/robot/find_robot.sh`.
- Start the stack: gamepad L1+R1+L2+R2 held ~3 s, then Y (SONIC's pad daemon runs `deploy/acp/robot/ritual_start_x2perception.sh`).
  Voice: "Starting." -> "Checks passed." -> "Robot controller handed over." -> "Started." -> "All joints in damping mode." ->
  "Standing up." -> **"Perceptive locomotion engaged."** (the model has taken over).
- Drive: hold L2 (deadman), left stick up = forward, R2 + right stick = turn. L1 / R1 while driving: slower / faster.
- E-stop: hold A+X and pump both triggers 3 times, or hold D-pad left and double-tap L2. Clear: release, wait 5 s, repeat
  the A+X gesture (two short buzzes), then the start gesture again.
- Recording: D-pad down = off, D-pad up = on (spoken). It stays as left across restarts.
- Logs on PC2: `~/x2-perception/log/` (`ritual_fired.log` start / stop, `depth.log` camera, `voice.log`, `pad.log` gamepad and node
  state, `cam_record.log` recorder, `blackbox/run_*/` the node's 100 Hz record, `video/run_*/walk_*/` the walk videos).
- Model files on the robot: `~/x2-perception/models/acp/` (pair) and `models/student_waist.onnx` (depth student). sha256 first
  12: actor.npz `6a76d1e3ef28`, planner_attn.onnx `1fd0ee79d356`, tracker.onnx `b9936ac25da4`, student_waist.onnx
  `1ea4da1cca54`. Backup copy: Hugging Face `tinkerbuggy/nist-challenge-acp-x2` (private; models + training checkpoints).

## 3. The 2-minute check

```bash
bash deploy/acp/robot/robot_status.sh            # finds the robot, prints one screen; read-only
```

Healthy: internet yes; 7 sessions (x2p_voice x2p_depth x2p_rec x2p_pad x2p_relay x2p_deploy x2p_face) once started; the depth
line says ~30 Hz; depth stalls 0 or a few; voice lines `tts ok`; the gamepad `Connected: yes`; the model checksums as above.

## 4. Symptoms and fixes

| Symptom | Likely cause | What to do |
|---|---|---|
| Robot not found | off, still booting (~1 min), or on another Wi-Fi | wait; `find_robot.sh <prefix>` for another network (its first three numbers); check the robot joined the venue Wi-Fi |
| Voice silent for most notes; `voice.log` shows `tts FAILED: offline_cache_miss` | no internet: the robot's voice is generated online | put the robot on a network with internet (phone hotspot). Only a few cached phrases play offline. The robot works the same without voice |
| One note missing, `priority_rejected` | a higher-priority note was playing (e.g. "Emergency stop." over "Safe hold.") | nothing to fix |
| Gamepad flashing, robot not driving; `bluetoothctl info` `Connected: no` | pad off / asleep, or connected to another device | press the Xbox button, wait up to 1 min; switch Bluetooth off on other devices it knows |
| Gamepad shows connected and buzzes, but buttons do nothing (stick values exactly 0.0 in `pad.log`) | pair button was pressed: the pad forgot the pairing, the robot did not (half link) | on PC2: `bluetoothctl remove 78:86:2E:8C:BC:D2`, then hold the pad's pair button until it flashes fast; the autopair service pairs it in 15-30 s; check with D-pad up ("Recording on."). Detail: `docs/findings/GAMEPAD_PAIRING_RESET_20261208.md` |
| "Depth camera stalled." then "Depth camera connected." | USB error on the D435's link (hard stepping) | nothing: it recovers in ~0.5 s by itself. Many in a row: reseat the USB-C plug, check the strain relief / clip. Detail: `docs/findings/D435_FREEZES_20261208.md` |
| "Depth camera not found." repeatedly, or `depth.log` "did not come back" | cable out / camera not seen | plug the cable in fully; the publisher picks it up on its own within 0.3 s of the plug going in |
| "Start refused. Checks failed. Look at the depth camera." | a topic not fresh at start (often the depth) | `robot_status.sh`: depth line; fix the camera; do the start gesture again |
| Robot stops on its own while you drive, voice "Depth camera stalled." | depth older than 0.2 s: the node stops the walk (it keeps balancing) | let it recover (~0.5 s), drive on |
| Robot steps short / too high, misjudges step edges, after a knock to the camera or a fall | the waist camera moved on its mount (the old mount drifted 6.5 deg) | record ~20 s standing still, run `models/acp_depth/kit_S/s6/calib/calib_waist.py`, start with `X2P_CAM_PITCH` / `X2P_CAM_ROLL` set to what it prints. Detail: `docs/findings/WAIST_CAMERA_MISALIGNMENT_20261208.md` |
| "Sorry, I cannot stand up. Please shut down immediately...", red light, legs and waist limp, arms free | PC1's health monitor: a leg motor fault (error `0x00560102`, code 42); seen after a fall on 2026-12-09 (right ankle) | hold the robot, e-stop, power off; do not keep restarting our model. Power on, load the stock controller and let it stand and walk a few steps (this is what fixed it), reboot again, then start our model. Detail: `docs/findings/ANKLE_MOTOR_FAULT_20261209.md` |
| "Safe hold." / robot limp after a tilt | the node's tilt guard or an e-stop | hold the robot; clear the e-stop (A+X gesture), start gesture |
| "No answer from the control node." | `x2p_deploy` stopped | `robot_status.sh`; the start gesture starts it again; `ritual_fired.log` says why it stopped |
| Robot must go back to the vendor's normal control | | robot held or on the gantry, then on PC2: `bash ~/x2-perception/deploy/acp/robot/x2perception_stop.sh --start-mc` |
| Model files wrong / lost | | from this PC with the bundle (or the Hugging Face copy): `bash deploy/acp/robot/install_pair.sh <PAIR_DIR> <ADDRESS>`; it keeps a backup and checks sha256 |

## 5. Copying logs off the robot after a run

```bash
IP=$(bash deploy/acp/robot/find_robot.sh | head -1)
mkdir -p ~/robot_logs && rsync -a -e "ssh -o HostKeyAlias=x2-pc2" run@$IP:x2-perception/log/{blackbox,video,ritual_fired.log,depth.log,voice.log,pad.log,cam_record.log} ~/robot_logs/demo_$(date +%F)/
```

Video is large (a few hundred MB per session); `blackbox/` alone is enough to find what happened.

## 6. Known open items (2026-12-08 evening)

- Gantry chain: a steady sideways pull of ~15 N or more fails most sim runs; keep the strap / rope slack and the trolley above the robot (`docs/findings/GANTRY_CHAIN_PULL_20261209.md`).
- Waist camera offsets: the robot runs -2.0 / 0.0; the new mount (`cad/waist_camera_mount/`) measured 0.0 / -1.0 (`docs/findings/WAIST_CAMERA_MISALIGNMENT_20261208.md`).
- D435 USB errors under hard stepping: cable + strain relief (and the printed clip `cad/usbc_plug_retainer/`).
- The robot stalls going up a steep driveway ramp (not investigated).
- Offline voice fallback: dropped; use a network with internet.

More history: `docs/TROUBLESHOOTING_ROBOT.md`, `docs/FINDINGS.md`, `agentic/state/STATUS.md` (last lines).
