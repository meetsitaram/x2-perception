# The X2 model the ACP training run uses, and where each file is in this repo

Run: ACP `M_main_1gpu` on node acp2 (`/mnt/filesystem-g4/tracks/acp/runs/M_main_1gpu`, flags `ACP_PLANT=mc_20261024`,
`X2_EXCLUDE_PAIRS=hip`, `ACP_FOOT_RING=1`). Checked 2026-12-05 on the shared filesystem (read-only). Full comparison with
gwbc-x2 and AgiBot: `docs/findings/X2_ROBOT_MODEL_SOURCES_20261205.md`.

| What the run loads | sha256 (training copy) | In this repo |
|---|---|---|
| `gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml` (run code's `data` is a link to `tracks/acp/code/gear_sonic/data`) | `4f6a4f5b08dc1d03...` | `third_party/sonic/x2_description_variants/mjcf/x2_ultra.xml` (byte-identical) |
| `.../urdf/x2_ultra/x2_ultra.urdf` (joint velocity limits, `acp/env.py`) | `f494ef051618b8b6...` | `third_party/sonic/x2_description_variants/urdf/x2_ultra/x2_ultra.urdf` |
| `.../urdf/x2_ultra/x2_ultra_sphere_feet.urdf` | `7e1d3b7725fe7dd9...` | same folder |
| `.../urdf/x2_ultra/x2_ultra_sphere_feet_cams_calibrated.urdf` | `a083266b214527a1...` | same folder |
| `.../urdf/x2_ultra/meshes/*.STL` (45) | = AgiBot zip (`third_party/agibot/x2_description/MESHES.sha256`) | fetched: `setup/fetch_x2_description.sh` |
| plant `gear_sonic/config/robot_plant/x2_ultra_mc_20261024.yaml` (kp, kd, effort, armature, default pose) | `ce95c08b5a8a60e1...` | `models/acp/runs_code/M_main_1gpu/code/gear_sonic/config/robot_plant/` (all six plant yamls, byte-identical) |
| plant loader `gear_sonic/envs/manager_env/robots/plant_config.py` | `55a6ea93c27d779e...` | `models/acp/runs_code/M_main_1gpu/code/...` (same) |
| `config/sim_realism.yaml` (contact, DR, realism gate) | `3786f22ce65ee9ca...` | `models/acp/runs_code/M_main_1gpu/code/config/` (same) |
| load-time changes: PD servos at plant kp / kd with force range = effort, armature, 5 ms step, hip-roll exclude pairs, foot shell box, foot ring, toe spheres | (code) | `models/acp/runs_code/M_main_1gpu/code/gear_sonic/supermimic/assets.py` (`74313fe3dd63c55f...`) |

`x2_ultra_hipexclude.xml` (here, sha256 `55dcb6699489fafd...`): the shared-FS model `data/robots/x2/mjcf/` = `x2_ultra.xml` plus
the two pelvis / hip-roll `<exclude>` lines, used by evals that load it by name (the training adds the same excludes in code).
The training copies of the MJCF / URDFs have CRLF line ends; gwbc-x2's have LF; the text is identical (`.gitattributes` keeps
the CRLF bytes here so the hashes match the run).
