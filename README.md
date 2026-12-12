# x2-perception

Perceptive locomotion for the **AgiBot X2** humanoid, trained in simulation for the IEEE humanoid-challenge
loco-manipulation apparatus. Several approaches, each ported to the X2 and trained on one GPU, all scored by the same
held-out MuJoCo eval on an apparatus that never appears in training. Simulation-trained; real-robot deployment is in progress.

## On the real robot

[![AgiBot X2 walking up and down concrete-block steps](docs/media/x2_concrete_block_steps.gif)](docs/media/x2_concrete_block_steps.mov)

A clean walk by the latest deployed model (ACP planner and tracker from run C at 32,500, with the waist depth-camera student C_c_a; 4 December 2026): the AgiBot X2 steps up onto concrete-block steps, walks along the top and back down, on a safety harness ([full video, raw and uncut](docs/media/x2_concrete_block_steps.mov)).

## Approaches and results

Success = the full apparatus route (22 waypoints: door, two 4x4s, ramps, wall, stairs, five buttons) without a fall
([eval definition](docs/EVAL.md)).

| Approach | Terrain input | Our apparatus | NIST apparatus |
|---|---|---|---|
| **ACP** (attention-based contact planner, He et al. 2026) | simulator height scans | **198/200 (99%)** | 155/200 (77.5%) |
| **ACP on depth** (ACP + fine-map depth student) | chest depth camera only | **46/50 (92%)**, = ACP on the same seeds | - |
| **Hiking in the Wild** (X2 port) | chest depth camera | not yet evaluated | - |
| **SSR** | chest depth camera + GRU | not yet evaluated | - |

## Renders

**ACP on depth: 62 X2s on the terrain park, then the full apparatus route** ([full film](docs/media/acp_depth_park.mp4))

[![ACP on depth only: terrain park and the apparatus](docs/media/acp_depth_park.gif)](docs/media/acp_depth_park.mp4)

| ACP: full apparatus route | ACP: homes (big block, small blocks) |
|---|---|
| ![ACP: full apparatus route](docs/media/acp_full_route.gif) | ![ACP: homes](docs/media/acp_homes_blocks.gif) |
| **Hiking: apparatus stairs** | **Hiking: L-shaped staircase** |
| ![Hiking: apparatus stairs](docs/media/hiking_apparatus_stairs.gif) | ![Hiking: L-shaped staircase](docs/media/hiking_map_stairs_L.gif) |
| **SSR: apparatus stairs** | **SSR: U-shaped staircase** |
| ![SSR: apparatus stairs](docs/media/ssr_apparatus_stairs.gif) | ![SSR: U-shaped staircase](docs/media/ssr_map_stairs_C.gif) |

## More

- **Models and weights:** [ACP](https://huggingface.co/tinkerbuggy/x2-acp-contact-planner-tracker) ·
  [Hiking](https://huggingface.co/tinkerbuggy/x2-hiking-in-the-wild) · [SSR](https://huggingface.co/tinkerbuggy/x2-ssr)
  on Hugging Face; code, recipes and ledgers in [`models/`](models/) ([ACP](models/acp/), [ACP on depth](models/acp_depth/),
  [Hiking](models/hiking/), [SSR](models/ssr/))
- **Run the eval, fine-tune, repo layout:** [docs/USAGE.md](docs/USAGE.md)
- **Training setup and compute** (about 265 GPU-hours): [docs/TRAINING.md](docs/TRAINING.md)
- **Eval definition:** [docs/EVAL.md](docs/EVAL.md) · **What went wrong and how it was fixed:** [docs/FINDINGS.md](docs/FINDINGS.md)
- **Depth student plan and results:** [docs/TODO_depth_to_heightmap.md](docs/TODO_depth_to_heightmap.md)
- **Real-robot deployment:** [Hiking](deploy/hiking/PLAN.md) · [ACP](deploy/acp/PLAN.md)
- **Printed parts for the robot** (camera mounts, cable clip; STL / 3MF): [cad/](cad/)
- **Review page** (status, training curves, audits): [docs/site/index.html](docs/site/index.html)
- **How this was built** (a team of Claude agents): [agentic/README.md](agentic/README.md)

## Dependencies and third-party code

The repo runs without the SONIC checkouts (GR00T-WholeBodyControl-X2). Vendored or fetched:

| What | Where | Licence | Origin |
|---|---|---|---|
| X2 meshes (45 STL) | fetched into `third_party/agibot/x2_description/` (not in git) | MIT (AgiBot `package.xml`) | AgiBot X2_URDF v1.3.0 zip, sha256 checked |
| X2 MJCF + URDFs (sphere feet, calibrated cameras; vendor torque limits) | `third_party/sonic/x2_description_variants/` | Apache 2.0 | the user's X2 port [meetsitaram/GR00T-WholeBodyControl-X2](https://github.com/meetsitaram/GR00T-WholeBodyControl-X2) @ 29066c7, byte-identical to what the ACP training loads |
| Model files the training run uses | `third_party/x2_training_robot/` (README: files, hashes) | - | shared training filesystem |
| PC2 pad daemon, gamepad autopair, face-screen script | `third_party/sonic/pc2/` | Apache 2.0 | same port (`third_party/sonic/NOTICE`: files, commits, no modifications) |
| AgiBot SDK `aimdk_msgs` | not copied (no licence stated) | - | installed on the robot / from AgiBot |

Setup (desktop): `bash setup/desktop_env.sh` (Python 3.10 env in `~/x2p_venv`, pinned in `setup/requirements-desktop.txt`), then
`bash setup/fetch_x2_description.sh [--zip PATH]` (builds `third_party/x2_robot_description/`, the folder `PA_ROBOT_DIR` points
at). Scripts find both through `config/x2p_paths.sh` / `config/x2p_paths.py` and fall back to the gwbc-x2 paths when a copy is
missing. Robot (PC2): `setup/pc2_env.sh` and [deploy/acp/robot/STANDALONE_SWITCH.md](deploy/acp/robot/STANDALONE_SWITCH.md).
Still on SONIC: the hiking sim's MuJoCo bridge (`deploy/hiking/sim/run_sim.sh`, gwbc-x2's `x2_mujoco_ros_bridge.py` in the
`gr00t-x2sim` docker image).

**Licences and credits.** ACP: Apache 2.0. Hiking and SSR use the *Hiking in the Wild* (InstinctLab) release, CC BY-NC 4.0,
so those two are non-commercial. Motion data: BONES-SEED by Bones Studio and the author's Pico captures
([terrain-park](https://github.com/meetsitaram/terrain-park)); details in [docs/DATA.md](docs/DATA.md). Methods: Adaptive
Contact Planning (arXiv 2610.31608), Hiking in the Wild (arXiv 2601.07718), SSR (arXiv 2605.30770).
