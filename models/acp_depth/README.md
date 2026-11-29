# ACP on a depth camera: the fine-map student

ACP (contact planner + tracker, `models/acp/`) needs two height scans of the floor around the robot: the planner's 17 x 11
and the tracker's 9 x 7 (0.1 m, heading frame, height minus root height). In training and in the eval they come from the
simulator. On the real X2 the only usable terrain sensor is an added RealSense D435 on the chest bracket
(`docs/hardware/chest_camera_mount/`). This folder trains a **student that builds those scans from the chest depth camera and
the robot's proprioception**, under the unchanged ACP. Plan, history and every result: `docs/TODO_depth_to_heightmap.md`;
findings: `docs/FINDINGS.md` D-depth1, B-app1, B-acp1.

## Result (our apparatus, seeds 2000-2049)

| | clean sim depth | D435-like noise in the loop |
| --- | --- | --- |
| ACP with perfect scans | 46/50 | |
| grid student d1 (10 cm scans) | 46/50 | 35/50 |
| **fine-map student fine_v3** | 41/50 | **46/50** |

4x4 (8.9 cm): fine_v3 estimates 9.2 cm in the tracker scan, 7.7 cm in the planner scan (d1: 4.1 / 5.6).

Training process, terrain, eval criteria and the bar a new camera mount must meet: **[RECIPE.md](RECIPE.md)**.

## How it works

`fine_student.py`: the depth pixels are projected through the camera pose (on the robot: IMU attitude + leg kinematics; no
terrain information) into a 52 x 44 bird's-eye grid of 2.5 cm cells around the robot (max / mean height, point count, seen);
the grids of 4, 8 and 12 camera frames before (0.5 s at 25 Hz) are its short memory (the 4x4 under the feet); a small U-Net
turns them, with proprioception, into a fine height map; ACP's 187 + 63 points are read off it. TorchScript, CPU.

Why fine: a 4x4 (8.9 cm wide) on ACP's 10 cm sample points flickers in the labels, so a student that predicts the 10 cm
scans directly hedges at half height. Projection makes the beam's place and height a matter of geometry (projected depth vs
the true map: 0.5 mm median).

## Files

| File | What |
| --- | --- |
| `../../eval/adapters/acp_depth.py` | The eval adapter: ACP unchanged; its two scans recorded (teacher data) or replaced by the student (`ACPD_MODE=record / student / dagger / student_plan / student_track / noback / track_err`); chest camera ray-cast with the robot's own body; D435-like noise in the loop (`ACPD_DEPTH_NOISE=1`); foot anchoring (`ACPD_ANCHOR=1`); keeps the arrival heading on heading-less holds; overlay data for renders (`ACPD_EXTRA`) |
| `collect.py` | Teacher / DAgger data: ACP walks terrain-park `extended_v4k` training tiles (the apparatus and eval courses stay held out), parallel workers |
| `fine_student.py`, `train_fine.py` | The fine-map student and its trainer (local GPU) |
| `student.py`, `train.py` | The first, grid student (10 cm scans; kept for comparison; `train.d435` is the noise model) |
| `region_error.py` | Grid-student error by region (behind / under the feet / ahead, flat / terrain) |
| `render_showcase.sh`, `render_vis.py`, `align_apparatus.py` | The standard renders: ACP's overlay from the maps it was given, the chest depth inset, our apparatus with its real textures, five clips |
| `park_sims.py`, `render_park.py` | The multi-robot terrain-park film (`docs/media/acp_depth_park.mp4`): one eval episode per robot on terrain-park tiles (`park_sims.py`), all replayed in one textured park (`deploy/hiking/sim/make_scene.py --scene showcase`, the apparatus from the current CAD); `--cut slot:s,...` picks the shots (the best take per slot) |
| `run_v1.sh`, `run_dagger.sh`, `run_fine.sh`, `run_fine3.sh` | The unattended chains that produced the results above |

Runs, data and checkpoints go to `models/acp_depth/runs/` (git-ignored; ~8 GB). The ACP export is
`tinkerbuggy/x2-acp-contact-planner-tracker` on Hugging Face.

## Reproduce (this PC: RTX 5090, 32 cores)

```bash
python3 models/acp_depth/collect.py --out models/acp_depth/runs/data_v3 --per-type 35 \
  --extra single_beams:35,beam_fields:35,log_corridors:25 --seeds 2 --workers 14
ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=<previous student.pt> python3 models/acp_depth/collect.py --out ...
systemd-run --user --scope -p MemoryMax=28G python3 models/acp_depth/train_fine.py --data <dirs> --out models/acp_depth/runs/fine_vN --epochs 150
models/acp_depth/render_showcase.sh models/acp_depth/runs/fine_vN/student.pt models/acp_depth/runs/vis_fineN "label"
```

## Open

- The real D435 (captures from PC2), Orin CPU timing, a share of clean frames in training, the robot-side node.
- Which apparatus geometry is real (eval vs CAD, `docs/FINDINGS.md` B-app1).

## Camera delay and hidden mount error (2026-11-29)

User, 2026-11-29: camera randomisation as SSR has it and a depth delay as in Humanoid Parkour Learning (60-120 ms); no wide
tilt spread. Chain: `run_delay_dr.sh <waist|chest>`; scoring: `score_delay_dr.sh`, `score_delay_dr_table.py`, `shadow_error.py`.

| Switch | Where | What |
|---|---|---|
| `ACPD_CAM_PITCH` / `ACPD_CAM_ROLL` / `ACPD_CAM_SPREAD` | adapter | the KNOWN mount offset and its per-episode spread: it is in `cam_T`, as the robot's `--cam-pitch / --cam-roll`. New students: the measured mount (waist -2.0 / 0.0, chest +8.25 / -3.5) with spread 2,1 instead of 8,4 |
| `ACPD_CAM_DR=pos_cm,rpy_deg,fov_deg` | adapter | the HIDDEN mount error per episode (not in `cam_T`): the rendered camera is moved, turned and its field of view changed. Used: `1,1.5,1` (SSR: 1,1,1) |
| `ACPD_CAM_DELAY_MS=80` or `60-120` | adapter | camera latency in 20 ms steps, per episode; the student runs when the frame arrives, with the proprioception and `cam_T` of that moment. Recorded episodes pair old frames with current labels (`delay_ms` in the file) |
| `--delay-frames 1,2,3 --delay-p 0.2,0.4,0.4` | `train_fine.py` | the same for data recorded without delay: depth k stored frames (40 ms) older than labels, proprioception and `cam_T` |
| `--cam-dr 1,1.5,1` | `train_fine.py` | the hidden mount error for data recorded without it (the told pose is moved instead of the camera; the image is resampled for the field of view) |
| `--cam-window=PITCH,ROLL,DP,DR` | `train_fine.py` | keeps only episodes whose known mount offset is near the measured mount |

Why 40 / 80 / 120 ms and not 60-120 in the trainer: the stored sets hold labels only at the 25 Hz camera steps, so a delay
there is a whole number of 40 ms frames. The newly collected sets carry 60 / 80 / 100 / 120 ms exactly (the in-loop delay
works in 20 ms control steps). `ACPD_DELAY_STEPS` is something else: it delays the maps given to ACP, whoever made them.
The pose convention under delay is the robot's (`deploy/acp/acp_deploy/core.py`): `cam_T` is computed when the frame is used,
not when it was taken, so a delayed student drops into the deploy code unchanged.
