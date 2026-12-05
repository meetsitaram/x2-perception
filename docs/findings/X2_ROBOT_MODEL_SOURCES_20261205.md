# X2 robot model: what training uses vs gwbc-x2 vs AgiBot X2_URDF v1.3.0 (2026-12-05)

Asked by the user (2026-12-05 ~1:10 am PT) while making the repo standalone: "check if we use the same for our training ... make
sure if there are any diffs, we make sure to have them in our repo". Checked read-only on acp2's shared filesystem and locally.

## Answer

- **Model files: training = gwbc-x2, text-identical.** The ACP run `M_main_1gpu` loads `tracks/acp/code/gear_sonic/data/assets/
  robot_description` (its `code/gear_sonic/data` is a link there). MJCF `x2_ultra.xml` and the three URDFs differ from gwbc-x2's
  only in line ends (CRLF on the shared FS, LF in gwbc-x2). The shared `data/robots/x2` and `data/robots/x2_ultra` copies are the
  same bytes as the training copy. The training copy (CRLF bytes) is now in `third_party/sonic/x2_description_variants/`.
- **Meshes: training = gwbc-x2 = AgiBot zip** (all 45 byte-identical; `third_party/agibot/x2_description/MESHES.sha256`).
- **Plant (actuators): training uses `mc_20261024`, which gwbc-x2 does not have.** gwbc-x2 ships only `vendor_20260823` (its default),
  `legacy_pre20260823` and `x2_ultra.yaml`; their values equal the training repo's files of the same name (comments differ). All six
  plant yamls the run has, plus `plant_config.py` and `config/sim_realism.yaml`, were already in this repo
  (`models/acp/runs_code/M_main_1gpu/code`), byte-identical to the run's.
- **The user's model vs AgiBot's:** torque limits waist pitch / roll 24 N m (AgiBot URDF 48), wrist pitch / roll 6 (AgiBot 4.8),
  wrist pitch / roll velocity 20.9 rad/s (AgiBot 4.19), waist pitch range +-0.349 and roll +-0.524 in the MJCF (real-robot capture;
  AgiBot +-0.314 / +-0.488). AgiBot's own MJCF puts armature 0.03 on every joint; the training uses per-motor armature from the plant.
- Applied in code at load time (in this repo: `models/acp/runs_code/M_main_1gpu/code/gear_sonic/supermimic/assets.py`): the MJCF
  motors are replaced by PD servos at the plant kp / kd with force range = plant effort, plant armature, 5 ms step, the two
  pelvis / hip-roll exclude pairs (`X2_EXCLUDE_PAIRS=hip`), the foot-vs-foot shell box (`FOOT_SHELL_HALF` 0.110 / 0.065 /
  0.0525 m, i.e. 22 x 13 cm, the ankle_roll mesh extent x -0.072..0.148, y +-0.065), and with `ACP_FOOT_RING=1` the foot ring (10
  spheres r 15 mm on that outline: 3 toe, 3 heel, 4 side) in place of the terrain foot box; sole: the MJCF's 12 spheres per foot.
  The "24.4 x 16 cm" foot box the brief mentions is not in the run's model code (sizes in `config/sim_realism.yaml` / `.py` are
  checked equal to these by `config/test_sim_realism.py`). IMU sites `imu_0/1/2` are in the MJCF; the depth camera
  pose is set by the eval / student code (`models/acp_depth`), not by the model files.

## Files

| Item | Training (sha256) | gwbc-x2 @ 29066c7 | AgiBot X2_URDF v1.3.0 zip | Defined in (this repo) |
|---|---|---|---|---|
| `mjcf/x2_ultra.xml` | `4f6a4f5b..` CRLF | same text, LF (`31d954e3..`) | its `x2_ultra.xml` is a different, simpler model (231 diff lines) | `third_party/sonic/x2_description_variants/mjcf/` |
| `urdf/x2_ultra/x2_ultra.urdf` | `f494ef05..` | same text, LF | effort / velocity differ (table below); `./meshes/` vs `meshes/` paths | `third_party/sonic/x2_description_variants/urdf/x2_ultra/` |
| `x2_ultra_sphere_feet.urdf` | `7e1d3b77..` | same text, LF | not in AgiBot's package | same |
| `x2_ultra_sphere_feet_cams_calibrated.urdf` | `a083266b..` | same text, LF | not in AgiBot's package | same |
| `x2_ultra_hipexclude.xml` (shared `data/robots/x2/mjcf`) | `55dcb669..` | not in gwbc-x2 | - | `third_party/x2_training_robot/` |
| 45 meshes | = AgiBot | = AgiBot (+ README, .gitignore) | `e3e14a96..` zip | fetched by `setup/fetch_x2_description.sh` |
| plant `x2_ultra_mc_20261024.yaml` | `ce95c08b..` | absent | - | `models/acp/runs_code/M_main_1gpu/code/gear_sonic/config/robot_plant/` |
| plant `vendor_20260823`, `x2_ultra`, `legacy` | same values as gwbc-x2 | present | - | same folder |
| plant `deploy_current`, `vendor_20260823_waist36` | in run | absent | - | same folder |

## Per-joint values

Training = what `build_x2("mc_20261024")` gives (kp, kd, effort, armature, joint range) and the URDF velocity `acp/env.py` reads.
gwbc = gwbc-x2's default plant `vendor_20260823` (kp / kd from the armature convention). Bold = the sources disagree.

| joint | kp train / gwbc | kd train / gwbc | effort train / gwbc plant / SONIC URDF / AgiBot URDF | armature train / gwbc / AgiBot MJCF | range train (=SONIC) / AgiBot URDF | vel train (SONIC URDF) / AgiBot | frictionloss train / AgiBot MJCF |
|---|---|---|---|---|---|---|---|
| left_hip_pitch_joint | 100 / 115 | 4 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -2.704..+2.556 / -2.704..+2.556 | 11.9 / 11.9 | 0.3 / 0.3 |
| left_hip_roll_joint | 100 / 115 | 3 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -0.235..+2.906 / -0.235..+2.906 | 11.9 / 11.9 | 0.3 / 0.3 |
| left_hip_yaw_joint | 100 / 115 | 3 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -1.684..+3.430 / -1.684..+3.430 | 11.9 / 11.9 | 0.3 / 0.3 |
| left_knee_joint | 150 / 115 | 5 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | +0.000..+2.407 / +0.000..+2.407 | 11.9 / 11.9 | 0.3 / 0.3 |
| left_ankle_pitch_joint | 40 / 34.9 | 3 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -0.803..+0.453 / -0.803..+0.453 | 13.1 / 13.1 | 0.3 / 0.3 |
| left_ankle_roll_joint | 30 / 12.4 | 2 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -0.262..+0.262 / -0.262..+0.262 | 15.1 / 15.1 | 0.3 / 0.3 |
| right_hip_pitch_joint | 100 / 115 | 4 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -2.704..+2.556 / -2.704..+2.556 | 11.9 / 11.9 | 0.3 / 0.3 |
| right_hip_roll_joint | 100 / 115 | 3 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -2.906..+0.235 / -2.906..+0.235 | 11.9 / 11.9 | 0.3 / 0.3 |
| right_hip_yaw_joint | 100 / 115 | 3 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -3.430..+1.684 / -3.430..+1.684 | 11.9 / 11.9 | 0.3 / 0.3 |
| right_knee_joint | 150 / 115 | 5 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | +0.000..+2.407 / +0.000..+2.407 | 11.9 / 11.9 | 0.3 / 0.3 |
| right_ankle_pitch_joint | 40 / 34.9 | 3 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -0.803..+0.453 / -0.803..+0.453 | 13.1 / 13.1 | 0.3 / 0.3 |
| right_ankle_roll_joint | 30 / 12.4 | 2 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -0.263..+0.263 / -0.263..+0.263 | 15.1 / 15.1 | 0.3 / 0.3 |
| waist_yaw_joint | 40 / 115 | 8 / 7.31 | 120 / 120 / 120 / 120 | 0.0291 / 0.0291 / 0.03 | -3.430..+2.382 / -3.430..+2.382 | 11.9 / 11.9 | 0.3 / 0.3 |
| waist_pitch_joint | 40 / 12.4 | 5 / 0.787 | **24 / 24 / 24 / 48** | 0.00313 / 0.00313 / 0.03 | **-0.349..+0.349 / -0.314..+0.314** | 13.1 / 13.1 | 0.3 / 0.3 |
| waist_roll_joint | 40 / 12.4 | 5 / 0.787 | **24 / 24 / 24 / 48** | 0.00313 / 0.00313 / 0.03 | **-0.524..+0.524 / -0.488..+0.488** | 13.1 / 13.1 | 0.3 / 0.3 |
| left_shoulder_pitch_joint | 30 / 34.9 | 1 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -3.080..+2.040 / -3.080..+2.040 | 13.1 / 13.1 | 0.3 / 0.3 |
| left_shoulder_roll_joint | 20 / 34.9 | 1 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -0.061..+2.993 / -0.061..+2.993 | 13.1 / 13.1 | 0.3 / 0.3 |
| left_shoulder_yaw_joint | 20 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.556..+2.556 / -2.556..+2.556 | 15.1 / 15.1 | 0.3 / 0.3 |
| left_elbow_joint | 50 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.356..+0.000 / -2.356..+0.000 | 15.1 / 15.1 | 0.3 / 0.3 |
| left_wrist_yaw_joint | 50 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.556..+2.556 / -2.556..+2.556 | 15.1 / 15.1 | 0.3 / 0.3 |
| left_wrist_pitch_joint | 20 / 16.8 | 1 / 1.07 | **6 / 6 / 6 / 4.8** | 0.00425 / 0.00425 / 0.03 | -0.558..+0.558 / -0.558..+0.558 | **20.9 / 4.19** | 0.3 / 0.3 |
| left_wrist_roll_joint | 20 / 16.8 | 1 / 1.07 | **6 / 6 / 6 / 4.8** | 0.00425 / 0.00425 / 0.03 | -1.571..+0.724 / -1.571..+0.724 | **20.9 / 4.19** | 0.3 / 0.3 |
| right_shoulder_pitch_joint | 30 / 34.9 | 1 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -3.080..+2.040 / -3.080..+2.040 | 13.1 / 13.1 | 0.3 / 0.3 |
| right_shoulder_roll_joint | 20 / 34.9 | 1 / 2.22 | 36 / 36 / 36 / 36 | 0.00884 / 0.00884 / 0.03 | -2.993..+0.061 / -2.993..+0.061 | 13.1 / 13.1 | 0.3 / 0.3 |
| right_shoulder_yaw_joint | 20 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.556..+2.556 / -2.556..+2.556 | 15.1 / 15.1 | 0.3 / 0.3 |
| right_elbow_joint | 50 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.356..+0.000 / -2.356..+0.000 | 15.1 / 15.1 | 0.3 / 0.3 |
| right_wrist_yaw_joint | 50 / 12.4 | 1 / 0.787 | 24 / 24 / 24 / 24 | 0.00313 / 0.00313 / 0.03 | -2.556..+2.556 / -2.556..+2.556 | 15.1 / 15.1 | 0.3 / 0.3 |
| right_wrist_pitch_joint | 20 / 16.8 | 1 / 1.07 | **6 / 6 / 6 / 4.8** | 0.00425 / 0.00425 / 0.03 | -0.558..+0.558 / -0.558..+0.558 | **20.9 / 4.19** | 0.3 / 0.3 |
| right_wrist_roll_joint | 20 / 16.8 | 1 / 1.07 | **6 / 6 / 6 / 4.8** | 0.00425 / 0.00425 / 0.03 | -0.724..+1.571 / -0.724..+1.571 | **20.9 / 4.19** | 0.3 / 0.3 |
| head_yaw_joint | 3.4 / 16.8 | 0.114 / 1.07 | 2.6 / 2.6 / 2.6 / 2.6 | 0.00425 / 0.00425 / 0.03 | -0.366..+0.366 / -0.366..+0.366 | 6.02 / 6.02 | 0.3 / 0.3 |
| head_pitch_joint | 10 / 16.8 | 0.8 / 1.07 | 0.6 / 0.6 / 0.6 / 0.6 | 0.00425 / 0.00425 / 0.03 | -0.384..+0.384 / -0.384..+0.384 | 6.28 / 6.28 | 0.3 / 0.3 |

kp / kd: every joint differs between training (`mc_20261024`, the vendor MC gains measured 2026-10-24) and gwbc-x2's default
(`vendor_20260823`, kp = armature x (2 pi 10 Hz)^2, damping ratio 2). Effort and armature: training plant = gwbc-x2 plant on all 31
joints. Velocity limits only bound the training's joint-velocity checks; MuJoCo itself does not enforce them.

## Done

- `third_party/sonic/x2_description_variants/` = training bytes; `third_party/x2_training_robot/` = hipexclude MJCF + README with the
  run's file list and hashes; meshes fetched from the AgiBot zip, verified per file.
- Smoke test 2026-12-05: one apparatus trial (ours_v3, seed 2000, pair T_anchor_032500) with gwbc-x2's venv + robot description and
  with `~/x2p_venv` + `third_party/x2_robot_description`: trials.csv, events.csv, realism.txt and the trajectory npz are
  byte-identical (success, 32 / 32 waypoints, 93.6 s).

## Open

- Hiking sim (`deploy/hiking/sim/run_sim.sh`) still runs gwbc-x2's MuJoCo bridge in the `gr00t-x2sim` docker image.
- PC2 still runs SONIC's venv, pad daemon and face script until the user switches (`deploy/acp/robot/STANDALONE_SWITCH.md`).
