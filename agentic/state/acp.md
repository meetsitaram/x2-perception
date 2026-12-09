# ACP track state

Updated 2026-11-12 00:30 UTC (track agent). **Stage 2 is training** on node acp: run `s2_v1`, tmux `acp`, 36,000 envs, measured gains (plant `mc_20261024`), from stage-1 checkpoint 2,250; see section 13 first (it supersedes the run commands in section 4). Stage 1 (`s1_v1`) ended at 2,250, paper eval 91.2 %.

## 0. Answer to the question that decides the track

**The paper is RL (PPO), and its RL policy is itself a tracker trained on reference motions.** ACP does not put its contact
planner on a separate pretrained motion tracker; it trains its own "contact-conditioned tracker" with PPO, and in stages 1-2
(and on part of the environments in stage 3) that training uses retargeted reference motions through the reward, the resets,
the critic and the contact labels. The policy's inputs never contain the reference. Quotes (arXiv 2610.31608v1, HTML):

- Abstract: "using motion data strictly as a training prior. An explicit, self-supervised, attention-based contact planner
  predicts future body-environment contacts, while a contact-conditioned tracker translates these plans into coordinated
  whole-body motion."
- Materials and Methods, "Three-Stage Training Pipeline": "The first stage trains the tracker alone on a curated
  reference-motion dataset covering climbing, stair traversal, walking on rough ground, and stepping-stone gaits, with the
  simulation terrain spatially aligned to each reference clip. The tracker receives ground-truth contact positions read
  directly from the clips in place of planner output".
- "Reward Functions": "Stage 1 supervises the tracker with ground-truth contact and reference-proprioception targets from the
  motion-capture corpus" (Table 3: track_base_pos 3.0, track_base_vel 1.0, track_joint_pos 2.5, track_joint_vel 0.5 in all
  three stages, reference environments only).
- "Contact-Informed Whole-Body Tracker": "contact commands provide sufficient guidance for executing the demonstrated
  whole-body skills without additional reference kinematics as tracker inputs."
- "Motivation": "reference motions act solely as training guidance and are entirely eliminated at deployment".
- "Training": "We train all policies in Isaac Lab. The contact tracker is trained using a customized Proximal Policy
  Optimization (PPO) algorithm, while the contact planner is trained with supervised learning on rollout data collected from
  the tracker."

So "no SuperMimic" is fully compatible with the paper: SuperMimic is the user's model-based trainer (world model + gradients
through imagined rollouts, MuJoCo Warp). The paper-faithful setup replaces that trainer with PPO and keeps what the paper
also has: X2 reference clips on clip-aligned terrain with nine-body contact labels, used as reward/reset/critic guidance.
It cannot be done "without any reference motion": the paper's stages 1 and 2 need them.

## 1. The paper's pipeline, stage by stage

Robot in the paper: Unitree G1, 23 controlled joints. Simulator: Isaac Lab. Policy 50 Hz, joint PD 200 Hz, action = 23
joint-position offsets x 0.25 + default pose.

**Data (before stage 1).** Human motion retargeted with a contact-aware IK tool (joint limits, foot non-penetration, minimum
distance to obstacles, temporal smoothing); contacts of nine bodies (two feet, knees, hands, elbows, pelvis) recorded per
frame "from the simulated contact geometry", with world contact points. Sources (Table S1): box climbing (OmniRetarget),
stairs / ladder / sit down (Mixamo), walk / get up (LAFAN), vault (Kimodo), sparse terrains (rollouts of an AME policy).
123 reference configurations. Clip count and hours are not stated.

**Stage 1: tracker alone, RL (PPO), oracle contacts.**
- Actor (468): 5-step proprioceptive history (375: base angular velocity, projected gravity, joint positions, joint
  velocities, previous actions), 9 x 7 height scan at 0.1 m (0.8 x 0.6 m), 9 contact targets (27, body-yaw frame, zero when
  invalid), goal command (3: bounded horizontal direction d/max(|d|, r) + relative heading; r = 0.3 m; target = the reference
  0.5-1.5 s ahead). No reference kinematics in the actor.
- Critic V_m (353, privileged): noise-free current proprioception, 17 x 11 scan, base linear velocity, 52-d reference
  kinematics, 27-d reference contact-body positions, 9 reference contact flags.
- Network: MLP 512-256-128 ELU for actor and critics.
- Rewards (Table 3; per step dt * sum): track_base_pos 3.0, track_base_vel 1.0, track_joint_pos 2.5, track_joint_vel 0.5,
  track_contact_label 5.0, track_contact_pos_base 2.0, track_contact_pos_global 1.0; action_rate -0.1, action_rate_2nd -0.05,
  joint_torque -1e-5, torque_limits -1e-3, dof_pos_limits -10, dof_vel_limits -1, contact_acc -0.01. Kernels: sigma_p 0.5,
  sigma_r 1, sigma_v 1, sigma_w 3, sigma_q 2, sigma_qd 10, sigma_c 1.
- Resets: Curriculum State Initialization: start phase 0.9, -0.05 after an episode reaches phase 0.99, +0.05 otherwise,
  clipped to [0, 0.99].
- PPO (Table S6): 12,000 envs per worker (3 GPUs, about 1 day), 24 steps, 5 epochs, 8 minibatches, clip 0.2, value coef 1.0,
  grad norm 1.0, gamma 0.99, lambda 0.95, lr 1e-4 KL-adaptive (target KL 0.02), entropy 0.006.
- Terrain: reference-anchored (aligned to each clip).

**Stage 2: planner (supervised) + tracker co-trained (PPO), same terrains.**
- Planner input: 5-step proprioceptive history, goal (3), 17 x 11 scan of 3-D points (1.6 x 1.0 m). Output per body: a
  distribution over the 187 scan points (attention, d = 96, 32 heads, FiLM body queries, conv encoder 1-16-48 5x5; 786,993
  parameters; top-k decode, k = 1) and an occupancy probability (used if > 0.5, else target zeroed). Horizon 1.5 s.
- Planner targets: hindsight labels from the tracker's own successful rollouts (not from the dataset): next contact onset per
  body (vertical force > 1 N, segments >= 10 steps), within 1.5 s and within the footprint [-0.8, 0.8] x [-0.5, 0.5] m.
  Success for reference environments: started in the first 10 % of the clip and reached 90 %. Loss: masked cross-entropy to a
  Gaussian (0.1 m) over scan points + BCE on occupancy. Adam 1e-4, 10 updates per PPO iteration, 4,096 samples, after 1,000
  replay entries.
- Tracker: contacts in the input switch from reference to planner with probability eta_obs per env and step; later
  eta_rew moves the reward: reference-contact weights x (1 - eta_rew), track_planned_contact 1.5 x eta_rew (linear ramps,
  Eq. 3; start iterations and length not given). Mimic terms unchanged. Initial phase U(0, 0.98). 4,800 envs, target KL
  0.01, entropy 0.005. About 1 day 21 h on 2 GPUs.

**Stage 3: RL fine-tuning on procedural goal terrains + planner refined from successes.**
- Adds goal-reaching terrains with no reference (stairs, walled stairs, platforms, rough ground and slopes, gaps, beams,
  pallets, stones, boxes, get-up, ladders, vaults; 32 configurations, 10 difficulty levels); reference environments stay,
  "through proportional sampling from the original dataset" (ratio not given).
- Goal environments: goal command from the terrain goal (r = 0.5 m); rewards move2goal 40, standatgoal 20,
  track_planned_contact 1.5, flat_orientation -10, stumbling -10, slippage -10, ang_vel_xy -0.1, plus the regularisers;
  no mimic terms. Speed cap 0.8 m/s on stairs, 2.0 elsewhere. Episode 15 s.
- Second critic V_fs (298: proprioception, base velocity, scan, goal, goal distance, dz, normalised time, planned contacts),
  fixed lr 1e-3, 500-iteration warm-up (goal samples excluded from the actor loss); advantages normalised separately per
  environment type.
- Curriculum: promote on success with EMA (0.8 s + 0.2 I) > 0.5; demote when the closest approach is > 1.0 m.
- Planner keeps training from successful rollouts (goal success: within 0.5 m horizontally and 0.1 m vertically), buffer
  partitioned per tile, quality = low positive mechanical work per metre.
- 8,400 envs on 4 GPUs, about 2 days 6 h; target KL 0.01, entropy 0.002.

**Domain randomisation (Table S2, all stages):** friction U(0.3, 1.2), restitution U(0, 0.5), torso mass U(-2, 4) kg, leg
mass x U(0.85, 1.15), torso CoM +-0.025 / 0.05 m, joint zero bias +-0.01 rad (ankle +-0.03), armature and PD gains x
U(0.9, 1.1), delay U(0, 20) ms; observation noise (joint vel +-1.5 rad/s, joint pos +-0.01, ang vel +-0.05, gravity
+-0.0125, contact targets +-0.1 m, goal +-0.2); tracker scan U(-0.1, 0.1) m, planner scan N(0, 0.03) m; odometry delay
50-100 ms and drift. Reset joint noise +-0.2 rad, base +0-0.05 m, goal yaw +-0.4 rad.

**Reported results:** contacts-only tracker >= 98.5 % on reference categories; eight composite courses 92.5 % average (MGMT
58.8 %); evaluated with noise, physics randomisation and delay disabled. Not given in the paper: termination thresholds,
iteration counts, eta schedule numbers, reference / goal mix in stage 3, no code release found (not searched beyond the paper).

## 2. Inventory of `gwbc-v6` (read only; nothing there was changed)

SuperMimic there = `gear_sonic/supermimic/train.py`: collect in MuJoCo Warp -> fit a world model -> policy and critic by
backpropagation through imagined rollouts. The issue log's own root-cause list blames that trainer for several stage-3
failures ("Goal reaching cannot be optimised by SuperMimic's analytic gradients", world-model divergence with walls, goal
rewards scaled to 0.125, planner frozen in stage 3).

**Reusable (method-neutral or matches the paper):**
- X2 model: `gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml`, URDFs, `envs/manager_env/robots/plant_config.py`
  and `x2_ultra.py` (PD gains, armature, effort), `supermimic/assets.py` (`build_x2`: 5 ms, PD servos, 4 substeps),
  `kinematics.py`.
- Simulator layer: `supermimic/sim.py` (batched MuJoCo Warp, DR, pushes), `terrain.py` (box props, height raster, walls,
  9 x 7 scan), `motion.py` (clip library at 50 Hz), `contacts.py` (nine-body labels, 1.5 s horizon), `goal.py` (Table 3 goal
  terms; its sigmoid relaxations and reward scale are SuperMimic adaptations, to be removed), `planner_contacts.py` (eta
  schedules, decode), `self_clear.py`. These sit in the supermimic package but are not the SuperMimic method.
- Data tools: `scripts/acp/data/ref_labels.py` (contact labels straight from references: the paper's oracle contacts),
  `gen_stairfit*.py` (Bones-SEED stair clips fitted to generated flights, never the apparatus' sizes), `synth_stairs.py`;
  `loco-manip-apparatus/sim/pipeline` (`stairfit`, `contacts`, `hmap`, `walls`, `props`, `terrain_park`). (`stage2/make_walls.py`, named in the issue log, is not in the repo: corridor walls to be rewritten.)
- Data (desktop, `loco-manip-apparatus/build/train`, 730 MB): kinematic clip sets with props (`x2_loco_*`, `x2_chains_far`,
  `pico_2026-10-29_2x2_*`, `tp_stairs_*`, `tp_ramp_*`, `tp_t4x4u_y20`, `gst_v1`, `gs2_v1`, `gs2dn_v1`) and sampling weights.
- Stage 2: `stage2/planner_data.py` (hindsight labelling, the paper's rule), `stage2/planner.py` (the paper's MLP baseline,
  feet only: the attention planner for nine bodies has to be written).
- Stage 3: `stage3/terrain_gen.py`, `stair_world.py` (procedural tiles, 10 levels), `park_roam.py`.
- Eval and renders (for my own quick checks; the eval monitor scores): `eval/contact_metrics.py`, `foothold_match.py`,
  `scorecard.py`, `rollout_contacts.py`, `render_full*.py`, `render_crowd.py`, `variants/*`, `stage3/route_nist.py`,
  `route_full.py`.
- Lessons carried over (ISSUES_LOG): tall geometry as wall boxes, not heightfield columns (catapult); walls must be in the
  scan and in training; fall test over the lowest ground under root and feet; no reference-relative termination in goal
  runs; goal length encodes speed; >= 6 repeats (GPU physics not deterministic); MuJoCo Warp degrades on large heightfields
  and every distinct box size is a slot in every world; sigma_c = 1 m gives no landing pressure (kept as in the paper for
  the first run, listed as a known weakness); no GPU job beside training; curriculum state in the checkpoint; turning in
  place and side-stepping were never trained.

**Depends on SuperMimic, not reused:** `supermimic/train.py`, `networks.py` (world model, policy with xi context),
`replay.py`, `mdp.py` reward relaxations, all `launch/*.sh`, every checkpoint in `logs_sm/`; `data/acp_labels.py`,
`pico_rollout*.py`, `screen_*.sh` and the `acp_*_contacts.pkl` / `acp_*.pkl` sets (labels and physics screening made from
SuperMimic checkpoints' rollouts); `eval/pico_rollout_planner.py` (loads SuperMimic policies; the rollout logic will be
rewritten around the new policy); `planner_v*.pt`.

**To build:** PPO trainer with asymmetric actor and two critics as Table S6; the paper's reward set without relaxations;
CSI resets; attention planner (Table S3); hindsight replay with online planner updates in stages 2-3; reference contact
labels for all clip sets with `ref_labels.py`.

## 3. Decisions taken without the user (reason)

- Reference motions are used as the paper uses them (reward, reset, critic, oracle contacts); only the SuperMimic trainer and
  its checkpoints and rollout-derived labels are dropped. Reason: section 0.
- Simulator for the first run: MuJoCo Warp through the existing X2 sim layer, with a new PPO trainer; the paper uses Isaac
  Lab. Reason: the X2 model, props, scan and data already run there, and the common eval only counts a number that holds in
  MuJoCo. Gate: the smoke run must reach a useful PPO throughput at >= 4,096 envs on the node; otherwise port to Isaac Lab.
  MEASURED 2026-11-11: 59,306 env-steps/s at 4,096 envs and 109,234 at 12,000 (physics + observations, random actions);
  about 102,000 with the PPO updates in the real run (2.8 s per iteration). Gate passed, no Isaac Lab port.
- Paper values everywhere they are given; where the paper is silent (terminations, eta schedule, stage-3 mix) the values are
  written here when chosen.
- Known differences from the paper so far: X2 instead of G1 (31 hinges; controlled-joint set to be fixed at setup);
  MuJoCo Warp instead of Isaac Lab (no restitution); data = Bones-SEED X2 retargets and Pico captures on stairs, ramps,
  4x4 stepovers and blocks, not the paper's ladders, vaults or get-ups; one GPU instead of 2-4.

- Install-time licence and confirmation prompts on the node (NVIDIA, conda, apt, pip, simulator EULAs) are accepted without
  asking (user via coordinator, 2026-11-11). Covers installs on this node only: no purchases or subscriptions.

## 4. What runs now (stage 1, PPO, oracle contacts)

- Node: `ssh -i ~/.ssh/nebius_corpus -o IdentitiesOnly=yes -o BatchMode=yes <user>@<acp-node>`; tmux session `acp`.
- Run folder: `/mnt/filesystem-g4/tracks/acp/runs/s1_v1` (`train.out`, `log.jsonl`, `supervisor.log`, `ckpt_<it>.pt` every 250
  iterations, `latest.pt`). Newest checkpoint: see `newest_checkpoint` in `/mnt/filesystem-g4/status/acp.json` (heartbeat,
  rewritten every 10 iterations, about 30 s).
- Started 2026-11-11 20:02 UTC with 12,000 envs; stopped at checkpoint 750 (20:40) for the GPU-use benchmark below and
  restarted 20:51 from `latest.pt` (iteration 750) with **36,000 envs, njmax 450, 12,000 iterations in total** (about 6.6 s per
  iteration, about 21 h left). Resume from a checkpoint is thereby verified (learning rate, normalisers and optimizer
  restored; the per-environment reset phases were refilled with their mean, 0.28, because the env count changed).
- Start / resume (the supervisor resumes from `latest.pt` by itself, restarts on exit or on 15 min without a log line, waits
  if another process holds the GPU, gives up after 20 restarts):
  `tmux new -d -s acp "bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s1_v1 36000 12000"`
  (njmax 450 is the supervisor default; `NJMAX=...` overrides it)
- Stop for good: `touch /mnt/filesystem-g4/tracks/acp/runs/s1_v1/STOP`.
- Watch: `tail -f /mnt/filesystem-g4/tracks/acp/runs/s1_v1/train.out | grep "^it "`.
- Environment: venv `~/acp_env` on the node's local disk (python 3.12, torch 2.11.0+cu128, mujoco 3.17.0, mujoco-warp 3.17.0,
  warp-lang 1.18.0: the desktop's versions); lock file `tracks/acp/env/requirements.lock.txt`. Rebuild:
  `python3 -m venv ~/acp_env && ~/acp_env/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 && ~/acp_env/bin/pip install mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.18.0 numpy joblib pyyaml scipy`.

### Where every file is, and how to restore (backup rule, 2026-11-11)

Node names only here; addresses and the login are in the git-ignored `agentic/config/nodes.local.json`.

| What | Where (all under `/mnt/filesystem-g4/tracks/acp/` unless said) | Written by | Restore |
|---|---|---|---|
| Checkpoints | `runs/<run>/ckpt_<it>.pt`, `latest.pt` | trainer, every 250 iterations, straight to the shared filesystem | supervisor resumes from `latest.pt` |
| Training logs | `runs/<run>/train.out`, `log.jsonl`, `supervisor.log` | trainer / supervisor, shared filesystem | read in place |
| Code and configs | `code/` (master copy); a snapshot per run in `runs/<run>/code_snapshot/` | me (rsync from the desktop scratchpad); snapshot by the backup loop | copy the snapshot back to `code/` |
| Clip sets, props, ramp rasters | `data/clips/` | copied once from the desktop (`loco-manip-apparatus/build/train`) | re-copy from the desktop, list in "Copies made" |
| Reference-derived contact labels | `code/cfg/labels_stage1_sets.json.pt` (cache) | `acp/data.py` at first start | delete it: it is regenerated from the clips in about a minute |
| X2 model files | `/mnt/filesystem-g4/data/robots/x2/` and `code/gear_sonic/...` | copied once from gwbc-v6 | re-copy, see its README |
| Benchmark and diagnostic outputs | `backup/tmp_outputs/` (from the node's `/tmp/*.out`) | backup loop | read in place |
| Anything a job writes on the node's local disk | `backup/local/` (mirror of `~/acp_local` on the node; empty so far) | backup loop | rsync back |
| Python environment | NOT copied (node local `~/acp_env`); pinned list `env/requirements.lock.txt`, refreshed by the backup loop | | rebuild with the commands in "What runs now" |
| Heartbeat | `/mnt/filesystem-g4/status/acp.json` | trainer | |
| Manifest of the last backup pass | `backup/MANIFEST.txt` | backup loop | |

Backup loop: `code/backup.sh`, tmux session `acp-backup` on node acp, one pass every 20 minutes; the supervisor starts it if
it is not running (`tmux new -d -s acp-backup "bash /mnt/filesystem-g4/tracks/acp/code/backup.sh"` by hand). Each pass mirrors
the local-disk items above, snapshots the code next to every run, prunes checkpoints to the newest two plus every multiple
of 1,000 plus `latest.pt`, and rewrites the manifest. Checked 2026-11-11 21:24 UTC: first pass ran, `ckpt_000250` and
`ckpt_000500` pruned, `ckpt_000750` and `ckpt_001000` kept. Only on the node's local disk now: the Python environment and
the throw-away benchmark run folders in `/tmp` (their outputs are mirrored). Not a second copy: runs, logs, code and clips
exist once, on the shared filesystem (plus the desktop sources for clips and model files); the shared filesystem itself is
the backup the rule asks for.

### GPU use (user: "make sure the GPUs are well used"), measured 2026-11-11 20:41-20:50 UTC

Full training loop (physics + observations + PPO update), fresh policy, 20 iterations each, njmax 300:

| Envs | Env-steps/s | vs 12,000 | GPU memory | GPU utilisation |
|---|---|---|---|---|
| 12,000 (the run until iteration 750) | 93,000-103,000 | | 19.7 GB | 84-88 % |
| 24,000 | 123,337 | +25 % | 32.0 GB | 81 % |
| 36,000 | 131,286 | +34 % | 45.6 GB | 92 % |
| 48,000 | 134,899 | +38 % | 58.9 GB | 88 % |
| 36,000, njmax 450 | 127,976 | +30 % | 46.9 GB | |

In the real run after the restart (trained policy, njmax 450): 116,000-117,000 env-steps/s, GPU 100 %, 46.9 GB: about +20 %
over the 12,000-env run, less than the fresh-policy benchmark. The card's compute, not its memory, is the limit: the physics
already saturates it, so the 49 GB still free cannot be turned into speed, and 48,000 adds only 3 % over 36,000. The 24 CPU
cores stay idle because simulation and learning are both on the GPU (nothing in this pipeline is CPU work).

Chosen: 36,000 envs = the paper's total (12,000 x 3 workers). Kept fixed: 24 steps per iteration, 5 epochs, 8 minibatches,
initial learning rate 1e-4 with the KL-adaptive schedule (target 0.02), clip 0.2, entropy 0.006. Rollout batch 288,000 ->
864,000 transitions (= the paper's 3 x 288,000); minibatch 36,000 -> 108,000 (the paper: 36,000 per worker, gradients
presumably averaged over 3 workers = the same 108,000 effective). Iteration budget cut from 30,000 to 12,000 so the total
sample budget stays in the same range (about 10 billion transitions).

njmax raised 300 -> 450: MuJoCo Warp printed "nefc overflow - please increase njmax beyond 300" 102 times in the 12,000-env
run (constraint rows dropped in some worlds); none in the first iterations at 450.

### Stage 1 so far (iteration 1,010, 21:24 UTC)

| Iteration | Reward per step (max 0.30) | Start phase (mean) | Finished | Base pos error | Joint error |
|---|---|---|---|---|---|
| 200 | 0.100 | 0.73 | 0.52 | 0.11 m | 0.179 rad |
| 700 | 0.077 | 0.33 | 0.57 | 0.145 m | 0.178 rad |
| 1,010 | 0.098 | 0.03 | 0.76 | 0.138 m | 0.171 rad |

The reset curriculum reached the clip starts (phase 0.03; 10 % of envs at 0.0, 90 % below 0.1) at about iteration 1,000, so
episodes are now whole 10 s segments; since then reward and finish rate rise and the errors fall slowly. Orientation error
0.20 rad, contact-point error 0.087 m, contact agreement 93.7 %. Finish rate per set at iteration 1,010: Pico 2x2 0.96,
ramps 0.87, flat 0.85, blocks 0.83, tp stairs 0.79, 4x4 0.77, chains 0.69, fitted stair climbs 0.67, **stair descents 0.10**.
Weak: stair descents (38 clips, 3.1 min, 5 % share); joint tracking is loose (reward term 0.64 of 1). To judge at iteration
2,000: if descents stay under 0.3, raise their share and look at the failures; if joint error stays near 0.17 rad, tighten
the termination (paper-silent) rather than the paper's reward kernels.

### Code (`/mnt/filesystem-g4/tracks/acp/code`; the node is the master copy, the desktop copy is only in a session scratchpad)

- Rebuilt for this round: `acp/data.py` (clip sets, 10 s segments, reference-derived nine-body contact labels),
  `acp/env.py` (MuJoCo Warp env: paper observations, Table 3 stage-1 rewards, CSI resets, Table S2 randomisation, contact
  forces from the solver), `acp/train.py` (PPO, Table S6), `supervise.sh`, `tools/diag.py`, `cfg/stage1_sets.json`.
- Reused unmodified from gwbc-v6 (commit df16c157): `gear_sonic/supermimic/{assets,kinematics,motion,terrain,robot_cfg}.py`
  (X2 model build, FK, clip library, props / raster / height lookup), `plant_config.py`, `config/robot_plant/*.yaml`,
  `x2_ultra.xml`, `urdf/x2_ultra/`. No SuperMimic trainer, network, checkpoint, rollout or label file is on the node.

### Copies made (2026-11-11, from the desktop, rate-capped)

- `/mnt/filesystem-g4/data/robots/x2/` (112 MB, with README): `mjcf/x2_ultra.xml`, `urdf/x2_ultra/` (URDFs + meshes),
  `robot_plant/*.yaml` + `plant_config.py`, from gwbc-v6 df16c157. No USD.
- `/mnt/filesystem-g4/tracks/acp/data/clips/` (93 MB) from `loco-manip-apparatus/build/train`: the sets below plus
  `x2_loco_flat_test`, `x2_loco_blocks_test`, `pico_2026-10-29_2x2_test` (held out, not trained on), `tp_ramp_hmap*.npz`.

### Clip sets in training (all kinematic; labels re-derived from the references by `acp/data.py`)

| Set | Clips (10 s segments) | Minutes | Sampling share | What |
|---|---|---|---|---|
| x2_loco_flat_train | 419 | 49.8 | 0.20 | Bones-SEED locomotion retargets, flat |
| x2_loco_blocks_train | 419 | 49.8 | 0.20 | same clips with block props |
| x2_chains_far | 210 | 28.1 | 0.15 | generated chains over boxes and stairs |
| tp_stairs_x10_sh2 | 88 | 8.2 | 0.10 | terrain-park stair captures, shifted variants |
| gst_v1 | 113 | 9.4 | 0.10 | Bones-SEED stair climbs fitted to generated flights (not the apparatus' sizes) |
| gs2dn_v1 | 38 | 3.1 | 0.05 | stair descents on generated flights |
| tp_ramp_sh2 | 330 | 43.9 | 0.10 | terrain-park ramp captures (moved +30 m in x onto the ramp raster) |
| tp_t4x4u_y20 | 56 | 3.6 | 0.07 | 4x4 stepover captures |
| pico_2026-10-29_2x2_train | 10 | 0.8 | 0.03 | Pico captures over a 2x2 |

Total 1,683 segments, 196.7 min. Feet in contact 72 % of frames; knees 0.3 % (label noise on locomotion); hands, elbows,
pelvis never: this data has no whole-body contacts.

**Left out:** the apparatus and NIST route sets (`x2_route.pkl`, `x2_route_pass.pkl`, `x2_route_tcrs.pkl`,
`x2_nist_route_pass.pkl`: whole-layout routes, held out by the eval rule); every `acp_*.pkl` and `*_contacts.pkl` (screened
or labelled from SuperMimic rollouts); `gs2_v1` (kinematic, but 239 distinct box sizes = 239 prop slots in every world: to
be re-quantised before use); the older `tp_*` variants superseded by `_sh2`; `x2_chains.pkl` (same clips as `_far`).
Apparatus parts present as re-arranged pieces: a 4x4 stepover, stair flights (other sizes), a ramp cell. Not verified: that
the terrain-park ramp raster is not a 1:1 copy of the apparatus' crossing-ramp cell (a single cell would be allowed anyway),
and how the `tp_*` and `x2_chains` kinematic fits were originally produced (they were taken as kinematic from their names
and the README; no SuperMimic file is read for them here).

### Checks done (`tools/diag.py`, 512 envs, references replayed open-loop through the PD targets)

Total vertical contact force on the nine bodies 389 N (robot about 39 kg): the contact-force read-out is right. Measured vs
labelled contact agree on 95.4 % of body-frames. Observations finite, actor 588, critic 393.

### Differences from the paper in this run (reason)

1. X2 Ultra, 31 actuated joints (the paper: G1, 23); action scale per joint from the X2 plant file, not 0.25.
2. MuJoCo Warp instead of Isaac Lab (coordinator decision); no restitution randomisation (MuJoCo has none).
3. 36,000 envs on one GPU from iteration 750 (the paper: 12,000 per worker on 3 GPUs); 12,000 before that.
4. Data: locomotion, stairs, ramps, stepovers; no ladders, vaults, sitting or get-ups, so non-foot contacts are untrained.
5. Paper-silent choices: early termination at 0.5 m base position error or 1.0 rad orientation error against the reference;
   joint soft limits = MJCF range; action std init 1.0; running observation normalisation; clipped value loss; CSI phase kept
   per environment; goal lookahead drawn per episode; clips cut into 10 s segments so an episode can reach phase 0.99.
6. Tracker scan noise: the paper's text (per-step Gaussian + per-episode offset) and Table S2 (U(-0.1, 0.1) m) are read as
   per-episode offset U(-0.1, 0.1) m + per-step N(0, 0.03) m.
7. Not implemented: odometry delay and drift (covered only by the +-0.1 m contact-target noise).
8. Contact "measured" = solver normal force > 1 N at the end of the control step (not over a sensor history window).
9. MuJoCo Warp prints "height field collision overflow (>= 50)" on the ramp raster (4 cm cells, coarsened from 2 cm) when a
   large body lies on it; contacts beyond 50 are dropped. Not fixed.
10. Data filters from the stage-2 switch (2026-11-12, iteration 2,250 on): the paper trains on its whole reference set; we
    leave out (a) chain clips that contain a single step higher than 0.30 m (`exclude_step_over: 0.30` in
    `cfg/stage2*_sets.json`; 50 of 96 source clips, 87 of 210 segments remain): 39-41 cm step-ups that the X2 failed in every
    try and that neither apparatus needs; (b) the 38 stair descents `gs2dn_v1` (feet walk down while pelvis faces up the
    stairs: a stair-fit fault) and one Pico clip with a flipped leg (`exclude_leg_flip`); (c) from iteration 2,500 the ramp,
    terrain-park stair and 4x4 clips whose stance soles sit more than 1.5 cm inside the terrain are lifted by their median
    stance gap (`ground_stance`; 99 of 474 clips, at most 4.3 cm). Reason for each: reference faults, not paper choices.
11. Stage-2 schedule numbers (eta_obs from 200 iterations after the stage-2 start over 1,500; eta_rew from 1,700 over
    1,500) are ours: the paper gives Eq. 3 without numbers. The replay buffer is in memory and starts empty after every
    restart (refills to about 430,000 samples in about 50 iterations).
12. Arm clearance data fix (stage 2d, staged for the next needed restart; coordinator 2026-11-12): the references put an
    arm inside its thigh or the torso on 28-94 % of frames (any penetration) and the simulator collides the robot with
    itself. We add outward shoulder roll per frame (then elbow extension and outward shoulder yaw where the roll alone,
    capped at 0.6 rad, is not enough) for at least 1 cm clearance (0 for the shoulder links against the torso), smoothed
    and rate-limited. The paper uses its references as retargeted. Reason: arm poses the robot reaches only by hitting
    itself.
13. Planned for stage 3 (user's eval rule): goal radius 0.2 m for arrival and goal scaling in the goal environments (the
    paper: 0.5 m success) and routes with sharp heading turns right after a waypoint. Reference environments keep the
    paper's 0.3 m (Table S4).
14. Stage 3 v1 (section 15): six goal families built from the existing prop-slot library (the paper: 32 procedural
    configurations incl. gaps, stones, ladders, vaults); goal share 0.5 (paper: not given); planner buffer not
    partitioned per tile and no work-per-metre quality score yet; 36,000 envs on one GPU (paper: 8,400 on 4).

### Code release check

None found (2026-11-11): the arXiv page says only "under review", no code or project link; one web search found no
repository. Not exhaustive.

## 5. Next

1. Watch stage 1: CSI phase should fall from 0.9 toward 0, finish fraction per set, tracking errors. First checkpoint at
   iteration 250.
2. Meanwhile write stage 2: attention planner (Table S3), hindsight replay from successful rollouts, eta schedules.
3. Then stage 3 goal terrains with walls, in-place turns and the re-arranged apparatus parts.

Blockers: none.
## 6. The paper's own evaluation, and ours of it on the X2

What the paper evaluates (Results 0.3 "Simulation-based Evaluations", Figure 7, supplementary "Evaluation Details"):

- **Terrain groups:** (1) reference-anchored: "The same 123 reference configurations used for training"; (2) goal-reaching: the
  32 stage-3 configurations at difficulty levels sampled from the training range; (3) unseen: compositions (two goal-reaching
  terrains in sequence), distractors (extra obstacles around the support area), roughness (bumps of 5-15 cm); plus eight
  curated composite courses (Figure S1). Groups 1 and 2 each have four categories: dense foot-only, sparse foot-only, dense
  whole-body, sparse whole-body.
- **Success:** "success requires reaching within 0.5 m of the active goal horizontally; for sitting, standing, and get-up
  transitions, the criterion is instead a vertical error below 0.1 m." Composite courses also require the target height and
  staying in the lane and out of the pit. Invalid policy outputs count as failures.
- **Trials:** 3,000 episodes per method and category over three seeds; 1,000 per radar axis and per composite course.
- **Second metric:** contact placement error = "the Euclidean distance between commanded and realized contact positions at
  contact onset, averaged over valid contact events".
- **Intervals:** Wilson 95 % for success, episode-clustered 95 % for contact error.
- **Conditions:** "Sensor noise, physics randomization, and action delay are disabled".
- **Comparisons:** stage-1 tracker with contacts only vs contacts + reference kinematics (Fig. 7A); attention vs MLP planner
  (7B, 7D); stage 2 vs stage 3 (7C); MGMT baseline (7E); a qualitative table against PHP and LLP (Table 1).
- **Numbers the paper states in text** (the rest are bars in Figure 7): stage-1 contacts-only tracker "at least 98.5% success
  in every category" on reference-anchored terrains; stage 3 vs stage 2 on sparse whole-body goal terrains +54.8 points;
  composite courses 92.5 % average vs 58.8 % for MGMT. Data length in Table 1: 13.2 min (ours: 196.7 min).

Our build for the X2: `code/tools/paper_eval.py CKPT OUT.json [episodes per set per seed]`, results in
`/mnt/filesystem-g4/tracks/acp/eval/paper_eval/`. Reference-anchored group, stage 1: every clip set, 334 episodes per set
per seed x 3 seeds (9,018 episodes, about 1,000 per set), each from the start of a 10 s segment with the oracle contacts,
deterministic actions, noise / randomisation / delay off. Success = not ended early AND within 0.5 m (horizontal) of the goal
= the reference root at the end of the segment. Reports per set and pooled as the paper's "dense foot-only" category: success
with Wilson 95 % interval, share ended early, contact placement error at onset with a 95 % interval over episode means. It
needs the GPU, so it runs only while training is paused at a checkpoint (a few minutes) or between stages: one GPU job at a
time. It is a track report, not the team's apparatus score.

Cannot be reproduced now, and why: the sparse foot-only, dense whole-body and sparse whole-body categories (no X2 reference
data for stepping stones, beams, box climbs, get-ups, ladders, vaults; several are whole-body skills the X2 data never had);
the goal-reaching and unseen groups and the composite courses (they need stage 3 and its terrain suite; planned with our
terrain families, so the numbers will be for our suite, not the paper's 32 configurations); the MGMT baseline and the
MLP-planner and kinematics-conditioned ablations (extra training runs; not planned unless asked); real-robot results.
Stricter than the paper in one point: an episode that ends early under my failure conditions fails even if it was within
0.5 m of the goal (the paper does not say how early terminations are counted).

Results (filled in as checkpoints are evaluated; paper figure beside ours):

| Checkpoint | Category | Our success (95 % interval), episodes | Paper | Our contact placement error | Paper |
|---|---|---|---|---|---|
| `s1_v1` 1,250 (stage 1, in training) | dense foot-only, reference-anchored | 86.6 % (85.9-87.3), 9,018 episodes; per set in section 9 | >= 98.5 % (stage 1, every category) | not valid yet (see section 9) | bars only (Fig. 7C) |

## 7. Log legend (`runs/<run>/metrics.jsonl`, one JSON row per PPO iteration, on the shared filesystem)

`log.jsonl` (every 10 iterations, older and shorter) and `train.out` (console) are kept as before. `metrics.jsonl` starts at
the iteration of the logging restart; earlier iterations exist only in `log.jsonl` (raw term values, no termination causes).
Every value is a mean over all environments and the 24 steps of the iteration unless said.

| Name | What it measures | Paper (Table 3 unless said) | Weight |
|---|---|---|---|
| `raw/track_base_pos` | exp(-chi_mov |r - r*|^2 / 0.5^2 - theta_e^2 / 1^2), base position and orientation vs reference | track_base_pos | 3.0 |
| `raw/track_base_vel` | exp(-|v - v*|^2 / 1^2 - |w - w*|^2 / 3^2) | track_base_vel | 1.0 |
| `raw/track_joint_pos` | exp(-|q - q*|^2 / 2^2), 31 joints | track_joint_pos | 2.5 |
| `raw/track_joint_vel` | exp(-|qd - qd*|^2 / 10^2) | track_joint_vel | 0.5 |
| `raw/track_contact_label` | mean over 9 bodies of c_meas (2 c_ref - 1) | track_contact_label | 5.0 |
| `raw/track_contact_pos_base` | exp(-sum_b |p_exec,B - p_ref,B|^2 / 1^2) | track_contact_pos_base | 2.0 |
| `raw/track_contact_pos_global` | exp(-chi_mov sum_b |p_exec,W - p_ref,W|^2 / 1^2) | track_contact_pos_global | 1.0 |
| `raw/action_rate` | |a_t - a_t-1|^2 | action_rate | -0.1 |
| `raw/action_rate_2nd` | |a_t - 2 a_t-1 + a_t-2|^2 | action_rate_2nd | -0.05 |
| `raw/joint_torque` | sum_j tau_applied^2 | joint_torque | -1e-5 |
| `raw/torque_limits` | sum_j |tau_computed - tau_applied| | torque_limits | -1e-3 |
| `raw/dof_pos_limits` | sum_j joint-range violation (rad), capped at 30 | dof_pos_limits | -10 |
| `raw/dof_vel_limits` | sum_j min(1, [|qd| - 0.9 qd_max]+) | dof_vel_limits | -1 |
| `raw/contact_acc` | sum_b |acceleration of the contact point|, capped at 1e4 | contact_acc (style) | -0.01 |
| `weighted/<term>` | dt x weight x raw = that term's share of the per-step reward (dt = 0.02 s) | "per-step reward is dt sum w_i r_i" | |
| `reward_per_step`, `reward_max_per_step` | sum of the weighted terms; the value if every positive term were 1 (0.30) | | |
| `err/base_pos_m`, `err/base_rot_rad` | |r - r*|, theta_e | Table 2 symbols r_b, theta_e | |
| `err/joint_pos_rad_mean_abs` | mean |q - q*| per joint | | |
| `err/contact_pos_base_m` | mean per-body |p_exec,B - p_ref,B| | | |
| `err/contact_placement_at_onset_m`, `contact_onsets` | distance between the commanded target and the contact point when a measured contact starts; how many such events | Results 0.3 "Contact placement error" (Fig. 7C, 7D) | |
| `contact/label_agreement` | share of body-steps where measured contact equals the reference label | | |
| `contact/feet_ref_frac`, `contact/feet_measured_frac` | share of foot-steps in contact, reference vs measured (double-support check) | | |
| `speed/base_xy_mps`, `speed/ref_xy_mps` | actual vs reference horizontal base speed (standing-still check from the shared lessons) | | |
| `episodes`, `end/finished_phase099` | episodes ended this iteration; share that reached phase 0.99 of the clip without failing | Table S4 "Completion threshold 0.99" | |
| `end/timeout_before_phase099` | share cut at the clip end below phase 0.99 (should be 0) | | |
| `end/term_base_pos_gt_0.5m`, `end/term_base_rot_gt_1rad`, `end/term_diverged` | share ended early by each cause: base > 0.5 m from the reference, orientation > 1 rad off, physics diverged | "configured failure conditions" (not given in the paper; ours) | |
| `csi/phase_mean`, `_p10`, `_p50`, `_p90` | Curriculum State Initialization start phase over environments (0.9 at the start, 0 = clip start) | Table S4 "Stage-1 initialization curriculum" | |
| `finish/<set>`, `episodes/<set>` | finish share and episode count per clip set | | |
| `ppo/lr`, `ppo/kl`, `ppo/value_loss`, `ppo/policy_loss`, `ppo/action_std`, `ppo/value_mean`, `ppo/return_mean` | optimiser state | Table S6 (KL-adaptive rate, target KL 0.02) | |
| `iter_s`, `env_steps`, `env_steps_per_s`, `gpu_util_pct`, `gpu_mem_gb`, `envs` | throughput and GPU use (GPU read every 10 iterations) | | |

Paper terms not logged yet: the stage-2 and stage-3 terms (`track_planned_contact`, `move2goal`, `standatgoal`,
`flat_orientation`, `stumbling`, `slippage`, `ang_vel_xy`, eta_obs, eta_rew, the planner's affordance and occupancy losses,
the stage-3 terrain levels and replay-buffer sizes): they do not exist in stage 1 and get the same treatment when those
stages are written. Per-body contact placement error and per-category success are in the paper-eval output, not in the
per-iteration log. Success with noise and randomisation off is only in the paper eval (training metrics include them).

## 8. Plan for the user's extended training map (`/mnt/filesystem-g4/data/terrains/extended_v1/`, exported by the Hiking track)

Not used yet (2026-11-11). How it fits the paper's method, stage by stage:

- **Stage 1 (now): not used.** Stage 1 needs a reference clip aligned to its terrain; the extended tiles have none, so stage 1
  stays on the clip-aligned props. Exception worth doing later: tiles for which we have matching captures (stairs, wedges,
  4x4s) could host those clips, which is what the terrain-park sets already do.
- **Stage 2: only indirectly.** The paper's stage 2 runs "on the same reference-motion terrains" and takes its hindsight
  labels from successful reference-following rollouts. Hindsight labels can come from the extended map only from rollouts
  that succeed there, i.e. goal-reaching rollouts, and those exist from stage 3 on. So: no extended tiles in stage 2.
- **Stage 3: this is where it goes.** The extended tiles and their checked routes become goal-reaching terrains beside the
  paper's families (stairs, walled stairs, platforms, slopes, gaps, beams, pallets, stones), with the paper's goal rewards,
  second critic, 10-level curriculum and the online planner updates: every successful rollout on an extended tile enters the
  planner's hindsight buffer (partitioned per tile, as the paper does), which is how the planner learns contacts next to
  walls, rails and in corridors. The route waypoints give goal sequences, including the dead ends (turn in place), backward
  and sideways moves: goals with a heading different from the travel direction, which the paper's goal command (direction +
  relative heading) already expresses and the earlier X2 work never trained.
- **Held-out rule:** tiles must be re-arranged parts, never the whole apparatus or NIST layout or their routes; I list the
  tiles I use here when I use them.

What I need from the export:
1. Per tile: a height raster (`x0`, `y0`, `res`, `grid` in metres, as the apparatus rasters) with **tall geometry removed**
   (walls, rails, posts, door frames), and those as a separate list of oriented boxes (`center`, `half`, `quat` wxyz): a
   MuJoCo height field pushes a body that touches a tall column upward (the "catapult" of the earlier work).
2. A second raster or flag for **what the robot should see**: tall geometry included, so the height scan shows walls while
   the physics uses the boxes.
3. Tiles small: MuJoCo Warp degraded on a 30 m height field and crashed at 60 m in the earlier work, and a foot-sized box
   over 2 cm cells overflows its 50-collision limit. Tiles of about 8-10 m, cell size 4 cm or coarser where the surface is
   smooth, or the tile's steps given as boxes (preferred for stairs and 4x4s: exact edges, no raster stair-casing). Few
   distinct box sizes (every distinct size is a slot in every world).
4. Tile metadata: family, difficulty level 0-9 (or the parameters to derive one), spawn pose(s) on flat ground, goal patches
   (position, heading, standing height above ground), and for routes the ordered waypoints with heading and a flag for
   in-place turn / backward / sideways segments; which side is open (so goals are not placed inside or against obstacles).
5. A README with units, frames (x forward, z up, metres), the source commit and which apparatus parts each tile copies.

## 9. Planner + tracker: how the earlier run did it, what is ported, the path to an apparatus score

Correction recorded (user, 2026-11-11): ACP is a planner (contact point estimator) plus a tracker (executor); the tracker is
scoreable on a route as soon as something gives it contact targets. The earlier pipeline had all three stages and scored
13 of 50 (26 %) on our apparatus on 2026-11-02.

### How the 2 November run produced contact targets on the apparatus

- **Planner:** the feet-only MLP of `gwbc-v6/scripts/acp/stage2/planner.py` (the paper's MLP baseline, Table S3, sized to our
  inputs). Input: 17 x 11 height scan in the heading frame (x -0.3..1.3 m, y +-0.5 m, minus root height), the 4-number goal
  command, and one step of "history" (both ankles, root height over ground, root velocity, gravity: 13 numbers; root velocity
  is privileged). Output per foot: weights over the 187 scan points, occupancy, time to contact, contact now.
- **Trained on:** hindsight labels (`stage2/planner_data.py`, the paper's rule) from rollouts of the SuperMimic stage-1
  tracker `acp1_v4_gst` checkpoint 1000 on the clip sets (`stage2/collect_v4.sh`).
- **Weights:** `gwbc-supermimic/logs_sm/acp_artifacts/planner/planner_v2_hist1.pt` (also `planner_v1*.pt`, `planner_v2.pt`).
  The tracker was `gwbc-supermimic/logs_sm/acp3_v2/ckpt_001000.pt` (stage 3, planner frozen). Not in `loco-manip-apparatus`
  (its `build/planner/heatmap.pt` and `regress.pt` are an older, separate footstep planner of 2026-10-27 that the route run
  did not use).
- **On the route:** `eval/pico_rollout_planner.py` (launched by `eval/crowd/route50.sh`): every control step it builds the
  planner input from the simulated robot, decodes the planner with three inference-only fixes (`PLAN_DECODE=mode`: choose the
  strongest scan point instead of the weighted mean; `STEP_MASK=0.03`: drop candidates on edges; `PLAN_LATCH=0.3`: hold the
  target near touchdown), and feeds the feet targets to the tracker. Goals: the 22 hand-placed waypoints of
  `loco-manip-apparatus/sim/x2_route.py` ROUTES['mobility'] with 1 s station holds; physics: walk raster + 344 wall boxes.
- **SuperMimic-derived, so not allowed in this round's training:** both networks' weights (the tracker was trained by the
  SuperMimic trainer; the planner on SuperMimic rollouts), the rollout files, the `acp_*_contacts.pkl` labels. **Method-neutral
  and reused:** the planner architecture and loss, the hindsight labelling rule, the decode fixes, the route and eval logic,
  the stage-3 terrain generators.

### Port status of the existing stage 2 and stage 3 code (this round's tree: `models/acp/code`)

| Piece (gwbc-v6) | Status | Where now |
|---|---|---|
| `stage2/planner_data.py` hindsight labels | ported (same rule; vectorised; nine bodies; from this round's rollouts) | `acp/planner.py label` |
| `stage2/planner.py` MLP planner + Gaussian-over-scan-points loss | ported to the paper's interface (nine bodies, tracker's own 5-step history, no privileged velocity, scan centred on the base, top-1 decode) | `acp/planner.py` `MlpPlanner` |
| attention planner (Table S3) | new (did not exist before); 802,353 parameters (paper: 786,993 for the G1's sizes) | `acp/planner.py` `AttnPlanner` |
| `stage2/collect_v4.sh` rollout collection | replaced: the paper-eval rollouts are saved (`*_rollouts.pt`) | `tools/paper_eval.py` |
| `eval/pico_rollout_planner.py` closed loop | reference-terrain closed loop ported (`tools/pair_eval.py`, CPU); the route part is the eval monitor's job with the hand-over below | |
| decode fixes (choose / edge mask / latch) | choose = the paper's top-1 decode, built in; edge mask and latch NOT ported (eval-side options; see below) | |
| `supermimic/planner_contacts.py` eta schedules, co-training of the tracker on planner contacts | to port into `acp/env.py` + `acp/train.py` (planner in the loop, eta_obs / eta_rew, `track_planned_contact`): after stage 1 | not started |
| `stage3/terrain_gen.py`, `stair_world.py`, `supermimic/goal.py`, curriculum in `sim.py` | reusable after removing the SuperMimic relaxations (sigmoid indicators, reward scale 0.125, detached goal rewards); second critic and online planner updates are new | not started |

### Shortest path to a scoreable pair, and what is honest to call it

1. **Now (22:20 UTC, MLP planner only; the attention planner is not ready): tracker `s1_v1` checkpoint 1,250 + planner v1** (MLP and attention), both trained only on this round's
   data: the planner on hindsight labels from 2,587 successful rollouts of that same checkpoint (413,298 samples). This is the
   paper's stage-2 planner at its start: **the tracker has not yet been trained on planner contacts**, on goals other than
   "the reference 0.5-1.5 s ahead", on walls or rails, or on turning in place; it has seen only training-terrain rollouts.
   Label for any number from it: "interim: stage-1 tracker + first planner, no co-training, no stage 3".
   The retrained feet-only MLP planner is a legitimate early pairing: the paper trains exactly this MLP as its baseline with
   the same supervision (Fig. 7B, 7D), and reports it below the attention planner mainly on sparse and distractor terrain.
2. **About 23:25 UTC: tracker checkpoint 2,000 + planner v2** relabelled from its rollouts (the 3-minute paper-eval pause
   collects them; label + train on the CPU takes about 10 minutes).
3. **After stage 1 ends: the paper's stage 2** (tracker co-trained on planner contacts, eta schedules) and **stage 3** (goal
   terrains incl. the extended map, walls, in-place turns, online planner updates). Estimate: code about half a day; training
   as the paper's ratios suggest about 1.5-2 days on this one card. This is the pair that should be compared with 13 of 50.

### Interim, eval-only contact sources on the route (must not feed training)

- The paper has no non-learned contact estimator: its planner is always the learned one. So the paper-conform interim is the
  pair above (1), not a hand-made source.
- A geometric foothold picker is feasible on the eval side (e.g. next foothold = the flat scan point nearest to a nominal
  step ahead along the goal direction, alternating feet, held until touchdown), about 2-3 hours of eval-adapter work. I do not
  recommend it over (1): the tracker would get targets with a timing and gait it never saw, and the result would measure the
  picker. If wanted, it must be labelled "interim, geometric contact source, eval only".
- The earlier SuperMimic-based planner (`planner_v2_hist1.pt`) as an eval-only comparison: technically feasible in about
  2 hours (it needs its own inputs incl. root velocity, and its outputs reduced to the 27 target coordinates), but it was
  trained on another tracker's gait, so a low score would not say much. Not used anywhere in training. The coordinator puts
  that choice to the user.
- Two of the earlier inference fixes (edge mask, target latch) raised the earlier route score from 0/6 to 2/6 and are pure
  decoding; the eval may apply them to this planner's outputs as labelled options. They are not in the ONNX.

### Hand-over to the eval monitor

- `tracks/acp/eval/handover_s1_v1_001000/` (plumbing proof, from `ckpt_001000`): `actor.npz` (588-512-256-128-31, via the
  eval's `export_actor.py`), `adapter_card.json` (every observation term in order incl. the nine contact targets' definition
  and frame, joints, gains, scan grid, goal command), `obs_check.npz` (50 steps, one robot, MuJoCo Warp on the CPU, with the
  clip's prop boxes), `meta.json`.
- `tracks/acp/eval/handover_pair_s1_001250_planner_v1/`: the same four files for checkpoint 1,250, `planner_mlp.onnx` and
  `planner_attn.onnx` (inputs `proprio_history` 495 = the tracker's history block, `goal_command` 3, `scan_17x11` 187 = terrain
  height minus root height on a 17 x 11 grid at 0.1 m, x -0.8..+0.8, y -0.5..+0.5 in the body-yaw frame, index ix * 11 + iy;
  outputs `contact_targets` 9 x 3 in the body-yaw frame relative to the root, zero where occupancy <= 0.5, and `occupancy` 9;
  the 27 numbers go straight into the tracker's contact-target slot), and per planner a folder with `obs_check_pair.npz`
  (50 planner-driven steps) and `pair_eval_cpu.json`.

### Results so far (track reports, not the apparatus score)

Paper evaluation, reference-anchored terrains, `s1_v1` checkpoint 1,250 (9,018 episodes, noise and randomisation off,
oracle contacts; file `tracks/acp/eval/paper_eval/s1_v1_001250.json`):

| Set | Success (Wilson 95 %) | Ended early |
|---|---|---|
| Pooled "dense foot-only" | **86.6 %** (85.9-87.3), paper: >= 98.5 % at the end of stage 1 | 13.4 % |
| Pico 2x2 | 98.3 % (97.3-98.9) | 1.7 % |
| flat locomotion | 93.3 % (91.6-94.7) | 6.7 % |
| ramps | 92.7 % (90.9-94.2) | 7.3 % |
| blocks | 90.6 % (88.7-92.3) | 9.4 % |
| 4x4 stepovers | 90.3 % (88.3-92.0) | 9.7 % |
| terrain-park stairs | 88.2 % (86.1-90.1) | 11.8 % |
| fitted stair climbs | 87.9 % (85.8-89.8) | 12.1 % |
| box and stair chains | 74.3 % (71.5-76.9) | 25.8 % |
| stair descents | 63.7 % (60.7-66.6) | 36.3 % |

The contact placement error in that file (0.37 m) and in `metrics.jsonl` (`err/contact_placement_at_onset_m`, 0.49 m) is
**not valid yet**: the reference's target for a foot switches to the following step at the reference's own touchdown, so a
robot that lands one frame late is compared with the next step's target (about a step length away). To fix at the next
pause: compare with the target that was commanded before the switch.

Planner v1 on held-out episodes (a tenth of the rollouts): MLP target error median 6.0 cm, 90th percentile 17.5 cm, feet
occupancy accuracy 90.0 % (760,932 parameters, 2.7 minutes on the CPU). Planner-driven closed loop on the reference terrains
(CPU, 108 episodes, 12 per set, same clips and starts; `handover_pair_s1_001250_planner_v1/mlp/pair_eval_cpu.json`): tracker 1,250
with oracle contacts 93.5 % (87.2-96.8), with the MLP planner's contacts **46.3 %** (37.2-55.7). Read with care: the tracker has
never trained on planner contacts, and this check still ends an episode when the robot is 0.5 m from the reference, which
punishes a planner-driven robot for being early or late (the earlier work's "descent collapse" lesson); a goal-based
failure rule is needed before stage 2 numbers mean much. The attention planner is still training on the CPU (2.8 min per
epoch; after 5 of 30 epochs its target error is 31 cm against the MLP's 6 cm at 30, so it is not handed over yet;
`runs/planner_v1/train.out`). The 1e-4 learning rate is the paper's; it may simply need many more updates than 30 epochs.

Pauses of stage 1 so far: 20:40-20:51 (GPU benchmark), 21:54:37-21:57:21 (logging switch + paper eval, 2 min 44 s).

## 10. Stage 2 port, switch criterion, weak sets (2026-11-11 evening)

Coordinator decisions applied: stage 2 co-training ported now; stage 1 is not run to 12,000 by default; no geometric picker
and no comparison with the old SuperMimic planner on my side; the eval is a ladder (single-tile skills, reviewed routes,
apparatuses) and scores the pair on step 1 first.

### Stage 2 co-training: ported (in `models/acp/code_next`, installed into `code/` at the checkpoint-2,000 pause)

`python -m acp.train --stage 2 --init <stage-1 checkpoint> --run runs/s2_v1 ...` (new run folder; stage-1 path unchanged):
- **Planner in the loop** (`acp/env.py`): every control step the planner (attention by default, `--planner-arch`) reads the
  tracker's own noisy history, the goal and the 17 x 11 scan with N(0, 0.03) m noise; each environment independently gets
  the planner's complete contact command with probability eta_obs and the reference's otherwise (paper: not interpolated).
- **Rewards** (Table 3, stage 2): `track_contact_label`, `track_contact_pos_base`, `track_contact_pos_global` x (1 - eta_rew);
  `track_planned_contact` = exp(-sum_b m_b |p_exec - p_hat_b|^2 / (sigma_c^2 max(1, sum m_b))) with weight 1.5 eta_rew; mimic
  and regularisation terms unchanged. Logged raw, weighted and with the current weight (`weight/<term>`).
- **Schedules** (Eq. 3, linear, the reward one later): the paper gives no numbers; mine: eta_obs starts 200 iterations
  after the stage-2 start, eta_rew at 700, both ramp over 1,000 iterations (`--u-obs --u-rew --n-ann`).
- **Hindsight replay, online** (`acp/planner.py` `Recorder`, `Replay`): the first 3,000 environments start in the first 10 %
  of their clip and are recorded (at most 500 steps, Table S5); an episode that reaches 90 % of the clip without failing is
  labelled once per PPO iteration (the paper's rule: onset after segments >= 10 steps, 1.5 s horizon, footprint
  +-0.8 x +-0.5 m) and pushed to a 1.5 M-sample ring buffer; ten planner updates of 4,096 samples per PPO iteration with
  Adam 1e-4, from 1,000 entries on (Table S5). Other environments start at U(0, 0.98) (Table S2, stage 2).
- **PPO**: target KL 0.01, entropy 0.005 (Table S6, stage 2); 36,000 envs kept (the paper: 4,800 on 2 GPUs).
- **Logged per iteration in addition:** `stage2/eta_obs`, `stage2/eta_rew`, `planner/loss_affordance`,
  `planner/loss_occupancy`, `planner/updates`, `planner/new_samples`, `planner/replay_size`, `planner/recorded_episodes`,
  `planner/recorded_successes`, `planner/fed_to_tracker_share`, `planner/target_vs_reference_m`.
- **Checked:** on the CPU (64 robots, from checkpoint 1,250): schedules, weights, planned-contact reward, planner feeding and
  logging run end to end; the recorder / replay / planner-update path: see "CPU smoke" below. NOT yet run on the GPU.
- **Still to do for stage 2:** a planner-driven paper eval with a goal-based failure rule; checkpoint export of the pair as
  one hand-over; the per-tile partition of the buffer (only needed with stage-3 goal terrains).
- Also changed with this code: the contact placement error now compares the realised contact with the nearer of the
  current commanded target and the one before its last change (the command switches to the following step around
  touchdown); a CPU fallback for the physics loop (small checks beside training).

### When stage 1 hands over to stage 2

Criterion (coordinator): paper eval pooled >= about 95 % with stair descents and chains above 85 %, or a plateau (< 1 point
per 1,000 iterations), whichever first once stage 2 is ready. What the paper says about stage-1 length: only wall-clock,
"Stage 1 requires approximately 1 day using 3 NVIDIA RTX 4090 GPUs" with 12,000 envs per worker (Table S6: "Stage-1
distributed totals are not reported"); no iteration count, no stopping rule. At our 115,000 steps/s one day is about 10
billion transitions = about 11,500 of our iterations, so the paper's stage 1 was probably about as long as my 12,000 budget;
that does not argue against a criterion, it only says not to expect 98.5 % early.

### Weak sets at checkpoint 1,250 (`eval/paper_eval/s1_v1_001250_weak_sets.txt`; from the saved paper-eval rollouts)

Failures are clip-specific, not random: the same clips fail on every try (evaluation is deterministic up to the clip draw).
- **Stair descents (38.9 % ended early; 27 of 38 clips fail at least once, 13 more than half the time).** Ends are spread
  over the whole clip; the robot is as often ahead as behind the reference; yaw error 0.37 rad (the largest of any stair
  set). The always-failing clips are the ones with 21-22 cm risers and the ones with a side wall (a 2.76 m box beside the
  flight): 12/12, 10/10, 8/8, 5/5. Treads there are 30 cm boxes, so the 24 cm foot fits; the short-tread explanation is not
  what the data shows for this set. The set is small (38 clips, 3.1 min, 5 % share), so each clip is seen often: coverage is
  not the cause either. Most likely: steep descents need the heel on the tread edge and a precise knee bend that the loose
  tracking (0.16 rad joint error) does not deliver, plus contact with the side wall, which the 9 x 7 scan shows only as a
  tall column.
- **Fitted stair climbs (12.3 %; 19 of 105 clips, all 19 always).** 78 % of the failures end in the middle of the clip with
  the root 0.42 m too low: the robot does not get up the flight. The always-failing clips are jogging climbs (0.46 m/s) on
  22 cm risers with 23-27 cm treads: here the 24 cm foot against a 23-27 cm tread is plausible (toe against the next riser).
- **Chains (23.4 %; 38 of 164 clips, 33 always).** 97 % end with the robot behind the reference, 63 % in the middle
  quintile: slow clips (0.14-0.28 m/s) stepping onto a 39-41 cm platform or a low stair; the robot stalls at the step-up
  and the reference walks away (0.5 m limit).
- Across all sets the robot ends *behind* the reference (59-97 % of failures), never ahead: it is slower than the
  reference, which fits a goal command that says only direction, not distance, beyond 0.3 m.
What I will do: nothing to the paper's rewards; at the switch decision, if these three stay low, (1) raise the share of the
failing clips by sampling clips in proportion to their failure rate (the paper has no such rule; recorded as ours),
(2) re-check the reference clips themselves on 22 cm risers (they may penetrate the riser or float), before anything else.

### CPU smoke of the recorder / replay / planner updates

(filled in below when the run finishes)

## 11. X2 gains: what the simulator applies, and the switch to plant `mc_20261024` (user decision, 2026-11-11)

Read back from the live MuJoCo Warp model (`tools/plant_report.py`, CPU; full table per joint in
`tracks/acp/eval/plant_report_s1_v1_001250.json`). Timestep 0.005 s, 4 substeps, control 0.02 s, implicitfast. The actuators
are PD position servos built by `assets.build_x2` (gain = kp, bias = -kp q - kd qd, force range = +-plant effort); the MJCF's
own `<motor>` actuators are deleted at build time, so their `ctrlrange` (118 for hips and knees, 2.2 wrists, 2.6 / 0.6
head) is **not** applied: the plant's effort is (120, 6, 3 / 1).

**Until iteration 2,000 (plant `vendor_20260823`, armature rule), live = plant file exactly:**

| Joints | kp | kd | armature | effort | action scale | measured (`mc_20261024`) kp / kd | measured / live |
|---|---|---|---|---|---|---|---|
| hip pitch / roll / yaw, waist yaw | 114.8 | 7.31 | 0.0291 | 120 | 0.261 | hips 100 / 4 (pitch), 3 (roll, yaw); waist yaw 40 / 8 | hips 0.87 / 0.41-0.55; waist yaw 0.35 / 1.09 |
| knee | 114.8 | 7.31 | 0.0291 | 120 | 0.261 | 150 / 5 | 1.31 / 0.68 |
| ankle pitch, shoulder pitch / roll | 34.9 | 2.22 | 0.0088 | 36 | 0.258 | ankle pitch 40 / 3; shoulders 30, 20 / 1 | 1.15 / 1.35; 0.86, 0.57 / 0.45 |
| ankle roll | 12.37 | 0.787 | 0.0031 | 24 | 0.485 | 30 / 2 | 2.43 / 2.54 |
| waist pitch / roll | 12.37 | 0.787 | 0.0031 | 24 | 0.485 | 40 / 5 | 3.23 / 6.35 |
| shoulder yaw; elbow, wrist yaw | 12.37 | 0.787 | 0.0031 | 24 | 0.485 | 20 / 1; 50 / 1 | 1.62 / 1.27; 4.04 / 1.27 |
| wrist pitch / roll | 16.78 | 1.068 | 0.0043 | 6 | 0.089 | 20 / 1 | 1.19 / 0.94 |
| head yaw / pitch | 16.78 | 1.068 | 0.0043 | 3 / 1 | 0.039 / 0.009 | 3.4 / 0.11; 10 / 0.8 | 0.20 / 0.11; 0.60 / 0.75 |

Default pose (rad): hip pitch -0.31, knee 0.67, ankle pitch -0.36, shoulder pitch 0.2, shoulder roll +-0.2, elbow -0.6, all
others 0. Armature, effort, default pose and action scale are the same in both plant files (checked: action scale
identical per joint).

**Randomisation coverage:** kp, kd and armature are each x U(0.9, 1.1) per environment (the paper's Table S2). That range
covers **none** of the measured gains: the nearest is hip kp (x0.87), the farthest waist pitch / roll (kp x3.2, kd x6.4),
ankle roll (x2.4 / x2.5) and elbow / wrist yaw kp (x4.0). A policy trained on the armature-rule gains was therefore never
shown the robot's actual stiffness on any joint.

**Are soft ankle roll and waist behind the weak sets?** Per-joint tracking error from the checkpoint-1,250 paper-eval
rollouts (mean |q - q_ref|, rad):

| Set | hip | knee | ankle pitch | ankle roll | waist yaw | waist pitch / roll | arms, head |
|---|---|---|---|---|---|---|---|
| flat | 0.156 | 0.210 | 0.141 | 0.096 | 0.109 | 0.096 | 0.163 |
| blocks | 0.161 | 0.218 | 0.144 | 0.096 | 0.113 | 0.096 | 0.166 |
| chains | 0.137 | 0.260 | 0.141 | 0.080 | 0.116 | 0.128 | 0.156 |
| terrain-park stairs | 0.148 | 0.251 | 0.164 | 0.069 | 0.090 | 0.179 | 0.112 |
| fitted stair climbs | 0.168 | 0.394 | 0.205 | 0.102 | 0.172 | 0.070 | 0.130 |
| **stair descents** | **1.153** | 0.559 | 0.321 | 0.172 | 0.100 | 0.120 | 0.152 |
| ramps | 0.128 | 0.284 | 0.198 | 0.090 | 0.088 | 0.134 | 0.114 |
| 4x4 stepovers | 0.151 | 0.343 | 0.129 | 0.092 | 0.118 | 0.170 | 0.116 |
| Pico 2x2 | 0.180 | 0.270 | 0.145 | 0.078 | 0.154 | 0.170 | 0.103 |

Ankle roll (0.07-0.10 rad) and waist pitch / roll (0.07-0.18) are not worse on the weak sets than on the strong ones, and
they are the best-tracked joints after the arms; the knee is the worst everywhere. So this data does not show soft ankle
roll or waist as the cause of the weak sets. (It does not test what stiffer gains would do; the comparison after the
switch will.)

**The stair-descent set's own references are broken.** Hip error 1.15 rad led to the clips: in all 38 `gs2dn_v1` clips a hip
yaw joint sits at its limit (left +3.43 rad, right -3.43 rad, i.e. the leg turned about 196 degrees) and the clips contain
frame-to-frame joint jumps of up to 1.1 rad at 50 Hz. No other set comes near (hip yaw within +-1.9 rad; the largest jumps
are 0.77 rad in the fitted stair climbs and 0.59 in locomotion, which also want a look). The descents' 63.7 % is therefore
mostly a data fault (a retargeting / stair-fit artefact), not the policy, the foot length or the gains. Recommended and
planned: keep the set through the checkpoint-2,250 comparison so the plant effect is seen on unchanged data, then take it
out of training (weight 0) and replace it with clean descents (the terrain-park stair set has descents; or re-fit these
clips with the hip yaw unwrapped). This set was in the earlier SuperMimic runs too ("0 / 38 varied descents clean" in the
old issue log is probably the same fault).

**The switch (armed, automatic):** at checkpoint 2,000 the run pauses (heartbeat says why), the paper eval runs on that
checkpoint under the old plant (the "before" number, beside 1,250), and training resumes from that checkpoint with
`ACP_PLANT=mc_20261024` (stiffness and damping from the measured file; armature, effort, default pose, action scale
unchanged; randomisation x U(0.9, 1.1) now around the new values). Right after, the gains are read back from the live model
into `eval/plant_report_002000_live_mc_20261024.json`. At checkpoint 2,250 (first after the switch) a second pause runs the
paper eval under the new plant and saves rollouts; on the CPU a new planner is trained from them and the eval hand-over is
regenerated with the new gains in the card (`eval/handover_pair_s1_002250_mc_20261024_planner/`). Planner v1 and the first
hand-over (vendor gains) are stale from then on.

## 12. Checkpoint 2,000: paper eval, gains switched (2026-11-11 23:37-23:40 UTC)

Pause 23:37:30-23:40:08 (2 min 38 s; heartbeat stated the reason). In it: the staged code was installed (stage-2-capable
trainer, fixed contact placement metric, plant selection; smoke test passed), the paper eval ran on checkpoint 2,000 under
the gains it was trained with (`vendor_20260823`), and training resumed from `ckpt_002000.pt` with `ACP_PLANT=mc_20261024`.
Resume command now: `tmux new -d -s acp "ACP_PLANT=mc_20261024 bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s1_v1 36000 12000"`
(without `ACP_PLANT` the old gains come back: do not omit it).

**Live read-back after the restart** (`eval/plant_report_002000_live_mc_20261024.{txt,json}`, from the MuJoCo Warp model):

| Joints | kp | kd | armature | effort | action scale |
|---|---|---|---|---|---|
| hip pitch | 100 | 4 | 0.0291 | 120 | 0.261 |
| hip roll, hip yaw | 100 | 3 | 0.0291 | 120 | 0.261 |
| knee | 150 | 5 | 0.0291 | 120 | 0.261 |
| ankle pitch | 40 | 3 | 0.0088 | 36 | 0.258 |
| ankle roll | 30 | 2 | 0.0031 | 24 | 0.485 |
| waist yaw | 40 | 8 | 0.0291 | 120 | 0.261 |
| waist pitch, roll | 40 | 5 | 0.0031 | 24 | 0.485 |
| shoulder pitch / roll / yaw | 30 / 20 / 20 | 1 | 0.0088 / 0.0088 / 0.0031 | 36 / 36 / 24 | 0.258 / 0.258 / 0.485 |
| elbow, wrist yaw | 50 | 1 | 0.0031 | 24 | 0.485 |
| wrist pitch, roll | 20 | 1 | 0.0043 | 6 | 0.089 |
| head yaw / pitch | 3.4 / 10 | 0.11 / 0.8 | 0.0043 | 3 / 1 | 0.039 / 0.009 |

Every joint reads exactly the `mc_20261024` file (ratio 1.00 for kp and kd on all 31); armature, effort, default pose and
action scale unchanged. Randomisation: kp, kd, armature x U(0.9, 1.1) around these values.

**Paper eval, reference-anchored terrains, oracle contacts, 9,018 episodes each (old gains for both):**

| Set | 1,250 | 2,000 | Change |
|---|---|---|---|
| **Pooled** (paper: >= 98.5 % at the end of stage 1) | 86.6 % | **91.0 %** (90.4-91.6) | +4.4 |
| Pico 2x2 | 98.3 | 100.0 | +1.7 |
| ramps | 92.7 | 96.8 | +4.1 |
| 4x4 stepovers | 90.3 | 93.7 | +3.4 |
| flat locomotion | 93.3 | 92.9 | -0.4 |
| blocks | 90.6 | 92.0 | +1.4 |
| stair descents | 63.7 | 91.2 | +27.5 |
| fitted stair climbs | 87.9 | 88.7 | +0.8 |
| terrain-park stairs | 88.2 | 87.4 | -0.8 |
| box and stair chains | 74.3 | 75.9 | +1.6 |

Contact placement error at onset with the fixed metric: 0.166 m pooled (0.11 Pico 2x2 to 0.25 terrain-park stairs); the
paper shows this only as bars. The stair descents recovered although their references are faulty (hip yaw at the joint
limit): the policy learned to follow them; the set is still to be replaced. Chains are now the weak set (75.9 %, 24 % ended
early) and barely moved in 750 iterations; flat, fitted climbs and terrain-park stairs are flat within their intervals.
Against the switch criterion: pooled 91.0 % (< 95 %), chains 75.9 % (< 85 %), gain 4.4 points over 750 iterations (not a
plateau yet), so stage 1 continues; the decision is retaken at the next evals under the new gains.

Training metrics at iteration 2,000 (old gains): reward 0.123 of 0.30, base position error 0.123 m, joint error 0.156 rad,
contact agreement 94.9 %, finish 0.87. Seven iterations after the gains switch (2,007): reward 0.087, joint error 0.171 rad,
base error 0.150 m: the expected drop; how fast it recovers is the first thing the 2,250 eval shows.

**Planner v2** (hindsight labels from the checkpoint-2,000 rollouts, old gains; CPU job `runs/planner_v2_s1_002000_vendor`,
hand-over `eval/handover_pair_s1_002000_vendor_planner_v2/` with plant, kp and kd in the card): running at the time of
writing. It is the last pair on the old gains; the first pair on the new gains comes from the 2,250 pause (armed:
`eval/handover_pair_s1_002250_mc_20261024_planner/`).

Hand-over cards: `handover_s1_v1_001000` and `handover_pair_s1_001250_planner_v1` now carry `"plant": "vendor_20260823"`
(the eval monitor's check of the pair passed: planner identical, tracker input within 6e-08, action within 3e-06). The export
writes the plant name always.

Checkpoints on disk at 23:41: 1,000, 1,500, 1,750, 2,000 (the backup loop prunes to the newest two plus every 1,000); 1,250 survives only as
`eval/handover_pair_s1_001250_planner_v1/tracker_ckpt_001250.pt`.

Planner v2 result (23:51 UTC): MLP planner from the checkpoint-2,000 rollouts, held-out target error median 5.8 cm (90th
percentile 16.8 cm), feet occupancy accuracy 89.9 %. Planner-driven closed loop on the reference terrains (CPU, 108
episodes, same clips and starts, old gains): tracker 2,000 with oracle contacts 92.6 % (86.1-96.2), with planner contacts
**44.4 %** (35.4-53.9); v1 at 1,250 was 46.3 %: no change, as expected without co-training. Per set with planner contacts
(12 episodes each): Pico 2x2 0.92, terrain-park stairs 0.67, stair descents 0.67, fitted climbs 0.50, 4x4 0.42, ramps 0.33,
blocks 0.25, chains 0.17, flat locomotion 0.08. Flat locomotion is the worst: those clips turn, stop and strafe, and a
planner-driven robot that leaves the reference's timing is ended 0.5 m from the reference (the failure rule of this check),
so the flat number says more about the rule than about walking. Hand-over:
`eval/handover_pair_s1_002000_vendor_planner_v2/` (card with plant `vendor_20260823`, kp, kd and the planner definition).

Chains at 2,000 (`eval/paper_eval/s1_v1_002000_plant_default_weak_sets.txt`): 21.9 % ended early, 31 of 164 clips fail more
than half the time, the same clips as at 1,250: slow (0.18-0.28 m/s) steps onto a 39-41 cm platform; 97 % end with the robot
behind the reference in the middle of the clip. A 40 cm step-up is at the limit of what the X2 can do without hands; these
clips may be kinematically possible only in the retarget. To check next (CPU): replay those references against their boxes
for penetration, and decide whether to drop them.

Recovery after the gains switch: reward 0.087 at iteration 2,007, 0.111 at 2,080 (0.123 before the switch); joint error
0.171 -> 0.161 rad (0.156 before).

## 13. Checkpoint 2,250 and the switch to stage 2 (2026-11-12 00:13-00:22 UTC)

**What runs now: stage 2**, run `/mnt/filesystem-g4/tracks/acp/runs/s2_v1`, tmux `acp`, since 00:21:32 UTC, from stage-1
checkpoint 2,250 (`runs/s2_v1/init_from_s1_v1_002250.pt`), 36,000 envs, budget to iteration 6,500, plant `mc_20261024`,
data `cfg/stage2_sets.json`, attention planner trained online from scratch, eta_obs from 200 iterations in over 1,500,
eta_rew from 1,700 over 1,500 (coordinator's gentle ramp). Start / resume (the supervisor resumes from `latest.pt` once the
first stage-2 checkpoint exists, before that from the init file):
`tmux new -d -s acp "ACP_PLANT=mc_20261024 DATA=cfg/stage2_sets.json EXTRA='--stage 2 --init /mnt/filesystem-g4/tracks/acp/runs/s2_v1/init_from_s1_v1_002250.pt --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 1500' bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s2_v1 36000 6500"`
Stop: `touch runs/s2_v1/STOP`. Stage 1 (`runs/s1_v1`) ended at iteration 2,260; its last checkpoint is 2,250.

First stage-2 numbers (iteration 2,270, eta still 0): 71,400 env-steps/s (12.1 s per iteration; stage 1 was 108,000: the
planner runs for every robot every step), GPU 99 %, **81.9 GB** of 96; reward 0.123, joint error 0.148 rad, finish 0.91;
replay 428,692 samples from 2,714 successful recorded episodes of 3,050; planner loss 4.76 affordance / 0.455 occupancy
(start of training). To do at the next needed restart: run the planner in chunks to bring GPU memory back under 80 GB
(the live-evaluation guard rail) and see whether the planner step can be made cheaper.

**The 2,250 pause** (00:13:46-00:18:24, 4 min 38 s; heartbeat stated the reason): code update + smoke test, paper eval under
the new gains with rollouts, stage-2 code at full scale for 8 iterations (passed: 36,000 envs, 67,000-70,000 steps/s,
schedules, recorder, replay, planner updates). **The switch** (00:21:31, a stop of about one second plus start-up) followed
the rule "first checkpoint where the paper eval under the new gains is back to 2,000's level": 91.2 % >= 91.0 %.

**Paper eval, reference terrains, oracle contacts, 9,018 episodes each:**

| Set | 1,250 (old gains) | 2,000 (old gains) | 2,250 (measured gains, 250 iterations after the switch) |
|---|---|---|---|
| **Pooled** (paper >= 98.5 %) | 86.6 | 91.0 | **91.2** (90.6-91.8) |
| Pico 2x2 | 98.3 | 100.0 | 100.0 |
| ramps | 92.7 | 96.8 | 95.6 |
| stair descents (faulty clips) | 63.7 | 91.2 | 93.2 |
| flat locomotion | 93.3 | 92.9 | 92.7 |
| 4x4 stepovers | 90.3 | 93.7 | 92.5 |
| blocks | 90.6 | 92.0 | 91.6 |
| fitted stair climbs | 87.9 | 88.7 | 89.6 |
| terrain-park stairs | 88.2 | 87.4 | 88.9 |
| chains | 74.3 | 75.9 | 76.9 |

Contact placement error 0.163 m (0.166 at 2,000). The measured gains cost nothing after 250 iterations and gained nothing
visible yet: every set is within its interval of 2,000. Files: `eval/paper_eval/s1_v1_002250_plant_mc_20261024.json`,
`_weak_sets.txt`, `_rollouts.pt`.

**Data changes at the switch (`cfg/stage2_sets.json`; filters in `acp/data.py`):**
- `gs2dn_v1` (38 stair descents) left out. My attempt to repair it failed: re-solving the legs for the same foot poses
  (`tools/repair_legs.py`) ends on the flipped branch again (hip yaw 3.34 rad, foot error up to 35 cm), which means the
  FOOT poses themselves point backward relative to the pelvis: the clips have the pelvis and upper body facing up the
  stairs while the feet walk down. That is a fault of the stair fit (root heading), not an angle wrap, and needs the fit
  re-run on the desktop (`loco-manip-apparatus/sim/pipeline/stairfit.py`, `gwbc-v6/scripts/acp/data/gen_stairfit2.py`) with
  the root turned; I cannot fix it from the joint angles alone. Until then there is no dedicated descent set; its 5 % share
  went to the terrain-park stairs. The policy had learned to follow these clips (93 % at 2,250), i.e. it was being rewarded
  for walking down stairs with the legs turned around.
- one Pico 2x2 clip with the same flipped leg left out (9 of 10 remain).
- chains: clips containing a single step higher than 0.30 m left out (50 of 96 source clips; 87 of 210 segments remain).
  Checked first: the always-failing chain clips are not penetrating their boxes (sole 3 cm at most, shins none) and have no
  limit dwell; they are simply 39-41 cm step-ups, which neither apparatus needs.
- fitted stair climbs (`gst_v1`): re-solving changed nothing (foot error 0.1 cm, jumps still 0.40-0.51 rad per 50 Hz frame),
  so those jumps are in the motion itself (fast jogging swings, 20-25 rad/s at the joint, above the 11.9 rad/s speed limit),
  not branch flips. Kept; flagged as a data-quality item (the clips ask for leg speeds the robot does not have).
- Total now 1,521 segments, 176.7 min.

**Clip-quality table** (`tools/clip_quality.py`, part of the data build; `eval/clip_quality/stage1_sets.json`; flags: leg
joint at a limit > 10 % of frames; jump > 0.35 rad per 50 Hz frame; |hip yaw| > 2 rad; sole > 3 cm inside prop or floor on
> 5 % of frames; shin > 2 cm inside a box on > 2 % of frames):

| Set | Clips | Any flag | Limit dwell | Jump | Leg flip | Sole penetration | Shin | Max jump (rad) | Max abs hip yaw | Worst sole penetration |
|---|---|---|---|---|---|---|---|---|---|---|
| flat locomotion | 419 | 192 | 145 | 80 | 0 | 30 | 0 | 0.82 | 1.85 | 11 cm |
| blocks | 419 | 192 | 145 | 80 | 0 | 30 | 0 | 0.82 | 1.85 | 11 cm |
| chains | 210 | 175 | 46 | 170 | 0 | 47 | 0 | 0.48 | 1.22 | 8 cm |
| terrain-park stairs | 88 | 88 | 88 | 0 | 0 | 53 | 0 | 0.16 | 0.89 | 17 cm |
| fitted stair climbs | 113 | 113 | 113 | 98 | 0 | 0 | 0 | 0.77 | 1.76 | 2 cm |
| stair descents | 38 | 38 | 38 | 38 | 38 | 0 | 0 | 1.10 | 3.43 | 3 cm |
| ramps | 330 | 205 | 55 | 0 | 0 | 205 | 0 | 0.35 | 0.99 | 16 cm |
| 4x4 stepovers | 56 | 29 | 23 | 0 | 0 | 8 | 0 | 0.23 | 1.16 | 10 cm |
| Pico 2x2 | 10 | 3 | 2 | 0 | 1 | 2 | 0 | 0.14 | 3.43 | 4 cm |

Reading it: "limit dwell" is mostly the knee at 0 (straight leg) and the ankles at their short limits, so it over-flags;
the real findings are the 39 flipped clips, the jumps in 80 locomotion, 170 chain (stitch points) and 98 stair-climb clips,
and soles inside the ground on the ramps (205 of 330 clips, up to 16 cm: the shifted capture variants do not sit on the
ramp raster) and the terrain-park stairs (53 of 88, up to 17 cm). The ramp and stair penetrations are not fixed yet.

**Removed files (my mistake in procedure, nothing lost):** at 00:12 I deleted
`data/clips/gs2dn_v2_resolved.pkl` and `data/clips/pico_2026-10-29_2x2_train_v2_resolved.pkl`: the outputs of the failed
repair above, written ten minutes earlier by `tools/repair_legs.py`, deleted so nobody would train on them. The originals
were never touched. Rule since then: nothing on the shared filesystem is deleted; unwanted files go to
`tracks/acp/_trash/<date>/` with a line in `NOTES.txt` (the checkpoint pruning and the code roll-back copy now move there
too: `_trash/2026-11-12/pruned_checkpoints/`, `code_prev_*`). `/tmp` on the node is cleaned freely.

**No more evaluation pauses.** The supervisor never had a periodic pause; the three pauses so far were one-off scripts
(1,250, 2,000, 2,250) and none is armed now. What replaces them: (1) rollouts for planner labels: the stage-2 trainer
records and labels them in-process (3,000 recorder robots; `planner/*` fields in `metrics.jsonl`); (2) success-style
metrics every iteration from live episodes: `end/finished_phase099`, per-set `finish/<set>`, termination causes,
`planner/recorded_successes`; (3) the paper eval: at restarts that are needed anyway, at most about every 1,000 iterations,
or live beside training if the test below holds; (4) the planner-driven check: on the node's CPU (108 episodes), now with
a fall-based failure rule beside the old one.

**Live evaluation beside training (to test at the first stage-2 checkpoint, 2,500):** `tools/eval_live.sh` (separate
process, starts only after the checkpoint file is complete, lock against a second eval, robot count capped so the total
stays under 80 GB, `nice` + four CPU cores, 15-minute limit, aborts if free GPU memory drops under 10 GB, measures training
speed before and during from `metrics.jsonl`). Open problem: stage 2 itself uses 81.9 GB, so the 80 GB cap refuses to start
until the planner runs in chunks.

**Planner-driven check at 2,250 (measured gains; CPU, 108 episodes, same clips and starts; MLP planner from the 2,250
rollouts: target error 5.8 cm class, 432,342 samples from 2,729 successful rollouts;
`eval/handover_pair_s1_002250_mc_20261024_planner/`, card with plant `mc_20261024`):**

| Contacts | Old rule (ended 0.5 m from the reference) | Fall rule (ended only by a fall: root under 0.35 m over the ground, or tilt over 60 degrees) |
|---|---|---|
| oracle | 92.6 % (86.1-96.2), 7.4 % ended early | 96.3 % (90.9-98.6), 0.9 % fell |
| planner | 50.9 % (41.6-60.2), 49.1 % ended early | **58.3 %** (48.9-67.2), **1.9 % fell** |

Success in both = not ended early and within 0.5 m of the segment's end point when the clip time is up. With the fall rule
the planner-driven robot almost never falls (2 of 108); the 40 % that fail are standing or walking somewhere else when the
time is up: they do not keep up with, or do not follow, the route the reference takes (flat locomotion 2 of 12, chains 4
of 12, ramps 6 of 12; stairs and descents 9-10 of 12). So the gap to close in stage 2 is following the goal under planner
contacts, not balance. Earlier pairs under the old rule: 46.3 % (1,250), 44.4 % (2,000).

## 14. Restart at checkpoint 2,500, soles in the ground, stair descents v2, live eval (2026-11-12 00:50- UTC; new ACP agent)

The previous ACP agent stopped when its usage ran out; this agent resumed at 00:50 UTC from this file, without restarting the healthy run.

**What runs now:** stage 2, run `runs/s2_v1`, tmux `acp`, resumed at 01:13:37 UTC from `ckpt_002500.pt`, data
`cfg/stage2b_sets.json`, budget to 6,500. Resume command (also in `code/ops/README.md`):
`tmux new -d -s acp "ACP_PLANT=mc_20261024 DATA=cfg/stage2b_sets.json EXTRA='--stage 2 --init /mnt/filesystem-g4/tracks/acp/runs/s2_v1/init_from_s1_v1_002250.pt --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 1500' bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s2_v1 36000 6500"`

**The 2,500 restart** (`code/ops/restart_s2b.sh`: the previous agent's `restart_s2.sh`, with the STOP flag moved to `_trash/<date>/stop_flags/` instead of deleted): STOP seen 01:13:04, the throw-away resume check passed (4,096 robots, iterations 2,500 to 2,503; planner, planner Adam state and stage-2 start 2,250 restored), real run back at 01:13:37. Training was down for under 2 minutes.
- **Planner in chunks of 4,096 robots** (`acp/planner.py` `DECODE_CHUNK`): GPU memory **51.6 GB** (82-84 before);
  **70,300-71,000 env-steps/s**, 12.2-12.4 s per iteration (70,700 before). CPU check: chunked and unchunked outputs are
  identical (max difference 0.0), so nothing learned changes.
- The replay buffer is in memory and starts empty after a restart: it was at 127k samples by 2,512. Memory with a full
  buffer (1.5 M) is to be re-checked.
- **Planner rate:** the paper (by section 1 above) switches contacts per env and per step and gives no slower planner
  rate, so the planner runs every 50 Hz control step. Not changed; a lower rate needs the coordinator. (The paper text
  itself was not re-read; this rests on my pipeline notes.)

**Soles inside the ground: cause and fix** (`tools/ground_check.py`, `tools/pen_cause.py`, `tools/pen_shift.py`; outputs
in `eval/clip_quality/`). Measure = deepest of the four sole corners against the clip's own terrain.
- Per clip, the median stance gap is small everywhere: terrain-park stairs -0.3 cm, ramps -0.7 cm (11 % of ramp clips
  under -3 cm), 4x4 -0.2 cm. Base and shifted capture variants are alike (ramps base -0.7, shifted -0.7 cm). So the large
  figures (16-17 cm) are tails, not whole clips sunk in.
- Where the deep frames are: stairs, chains and 4x4 have 73-76 % of them with the foot **straddling an edge** (more than
  3 cm of terrain-height difference under the foot: the toe or heel corner inside the next riser or box). Ramps have 64 %
  on flat-under-foot stance before the lift: a per-clip vertical offset plus the sole not following the slope.
- Prop offset? Shifting the terrain horizontally under each clip (grid +-16 cm; the score counts deep frames plus stance
  frames floating more than 3 cm) gives **no common best shift**. The most common best shift is (0, 0) for stairs and 4x4;
  the rest scatter to the grid edges in every direction. So it is **not a prop offset**. It is the fit of the retargeted X2
  foot: the 22 cm sole placed where the human foot was overhangs riser edges, and on ramps the foot stays flatter than the
  slope. Ramps also carry a per-clip vertical offset.
- **Fix in the data build** (`acp/data.py` `_ground`, flag `ground_stance` in `cfg/stage2b_sets.json`; in training since
  2,500): a clip whose median stance gap is below -1.5 cm is lifted by it. 99 of 474 clips lifted, at most 4.3 cm.

| Set (clip_quality rule: corner > 3 cm inside on > 5 % of frames) | Flagged before (stage2) | After (stage2b) | Worst before / after | Deep foot-frames before / after |
|---|---|---|---|---|
| ramps (330) | 205 | 177 | 16.4 / 14.2 cm | 36,439 / 14,619 |
| terrain-park stairs (88) | 53 | 53 | 17.1 / 17.1 cm | 3,862 / 3,820 |
| 4x4 stepovers (56) | 8 | 8 | 10.4 / 10.4 cm | 220 / 220 |
| chains (87 after the step filter) | 46 | 46 | 8.3 cm | 1,565 |
| flat / blocks (419) | 30 | 30 | 11.2 cm | 2,205 (half in swing: retarget through the floor) |

  What remains is edge straddling and slope, which a vertical lift cannot fix. The fix would be a foot-placement re-fit,
  and I have not done it: low value for training, see the next point.
- **How the rewards treat a reference contact below the surface:** nothing clamps or projects it. `track_contact_pos_base`
  and `_global` compare the robot's nine contact points (one sole point per foot, 3.8 cm ahead of the ankle at sole height,
  not the corners) with the reference's points, through exp(-sum |d|^2 / sigma_c^2) with sigma_c = 1 m (the paper's
  value). A reference point 5 cm below the floor costs exp(-0.0025): 0.25 % of the term. The robot cannot follow it into
  the ground; it loses a little reward, and the mimic terms (root height, joints) carry the same offset. The contact
  targets in the tracker's input come from the same reference points (`data.next`) and are fed as they are. The planner's
  labels come from the robot's own rollouts, so they are always on the surface.

**Stair descents v2** (desktop CPU; `code/data_build/gen_stairfit_dn.py`). Cause of v1: `gen_stairfit2.py` fits a descent time-reversed as a climb, and
`stairfit.tread_targets` turns every tread foot "straight up the stairs" while the body faces down, so the hip turned about 180
degrees. v2 replaces `tread_targets` for descents: the foot faces down the stairs, heel 5 cm short of the next riser (a
2 cm gap let the heel cut the riser around touchdown: swing clearance -13 to -17 cm in the first trial). Acceptance as
before plus |hip yaw| <= 1.5 rad and swing clearance >= -3 cm. Result: **57 of 108 fits accepted** (v1: 38). |hip yaw|
median 0.45 rad, max 0.74 (v1: 3.43); largest joint jump 0.78 rad per frame (v1 1.10; the fitted climbs gst_v1 0.77);
swing clearance median -1.2 cm, worst -3.0. The node's `clip_quality.py` on `cfg/stage2c_sets.json` agrees: no leg flip,
no sole-penetration flag. 55 of 57 have a jump over 0.35 rad, the same class as the climbs already in training. Prop slots
are the same as v1 (26). Files: `data/clips/gs2dn_v2{.pkl,_props.json,_report.json}` (sha256 in `code/MOTIONS.md`).
**Staged, not in training yet:** `cfg/stage2c_sets.json` (= 2b + gs2dn_v2 at 0.05, terrain-park stairs back to 0.10;
label cache already built). Swap in at the next needed restart (`DATA=cfg/stage2c_sets.json`).

**Motion recipe:** `code/MOTIONS.md` (coordinator / user rule): every clip and label file with size, sha256, clips and
minutes, source, builder and command, filters and licence. The upstream desktop builders are copied as text under
`code/data_build/upstream/` (with their repo commits), and ours under `code/data_build/`. No motion data in `code/`.

**Live evaluation test** (armed: `code/ops/live_test.sh 2750`, tmux `acp-evaltest`): right after `ckpt_002750`, two
paper-eval sizes one after the other (100 and 334 episodes per set per seed, 3 seeds, oracle contacts), each through
`tools/eval_live.sh` (flock, 80 GB start check, nice 10, cores 0-3, `EVAL_TIMEOUT` 1,500 s, self-abort under 10 GB free).
Training speed before / during come from `eval_live.sh`, after from `live_test.sh`. Results go to
`eval/paper_eval/live_test_2750.log` and `live_s2_v1_002750_per*.live.json`, then here.

**Memory with the replay buffer full** (1.5 M samples from iteration about 2,591): 51.6 GB as logged by the trainer
(52.8 GB in nvidia-smi), 69,700-70,500 env-steps/s. Verified.

**Live evaluation test, checkpoint 2,750** (02:05-02:14 UTC; `eval/paper_eval/live_test_2750.log`, `live_s2_v1_002750_per{100,334}.{json,live.json,gpu.txt,out}`):

| Eval size | Robots | Eval time | Training env-steps/s before / during / after | Loss during | Peak total GPU memory |
|---|---|---|---|---|---|
| 100 per set per seed | 900 | 146 s | 69,930 / 44,345 / 69,596 | **36.6 %** | 53.9 GB |
| 334 per set per seed (full paper eval, 8,016 episodes) | 3,006 | 190 s | 69,596 / 39,278 / 69,695 | **43.6 %** | 56.6 GB |

Both evals finished (rc 0), with no abort, no OOM and no new trainer warnings. Training was back to full speed by the next iteration.
**Verdict: not accepted** under the coordinator's rule (at most about 20 % loss while running). The GPU is time-sliced between
the two processes, so `nice` (CPU only) cannot protect the trainer, and a 3x smaller eval only lowers the loss from 44 to
37 %. Cost per full eval is about 85 s of training (about 7 iterations), less than an eval inside a stop (3-5 min). The
choice is the coordinator's / user's. Until then, evaluation stays in needed restarts. The `acp-evaltest` tmux session has
ended; nothing is armed.

**Paper eval at 2,750 (stage 2, oracle contacts, data stage2b, 8,016 episodes, run live):** pooled **92.7 %** (mean of the
eight equal-size sets): Pico 2x2 100.0, ramps 98.1, flat 93.5, chains 93.4 (the 40 cm step-ups are now filtered out; 76.9
at 2,250 with them), 4x4 93.2, blocks 93.3, fitted climbs 90.1, terrain-park stairs 89.7. Not directly comparable with
2,250's 91.2 % (nine sets including the faulty descents, chains unfiltered). **Defect found:** every paper eval so far ran
MuJoCo Warp with `njmax` 300 (training uses 450) and printed nefc overflows (35-290 lines). Fixed in
`tools/paper_eval.py` (default 450, `ACP_NJMAX`) for future evals; the numbers above and before carry the defect.

**Ladder step 1 at 2,250 (eval monitor, coordinator's message):** stairs up level 1 (10 cm risers, 30 cm run) 23/50, all
27 falls at the first riser, while 14 and 18.6 cm passed 50/50. Riser heights in the training props
(`data/clips/*_props.json`): fitted climbs gst_v1 16-22 cm (none lower), terrain-park stairs two levels of 14 and 16 cm,
descents v2 14-22 cm, 4x4 8 cm, block steps mostly 4 cm and 10 cm, chains 10-11 cm stairs (46 clips) and the 40 cm step-ups
that are filtered out. So **no fitted stair flight has a riser under 14 cm**; 10 cm appears only as chain stairs and single
blocks. Action: low-riser flights (risers 10-15 cm, treads 25-32 cm, climbs and descents) are being fitted on the desktop
(`code/data_build/gen_stairfit_low.py`, same rules and screens as the descents v2) for the stage-2c data. Not done: the
planner's foothold on a 10 cm riser in a closed loop (my CPU check runs on reference terrains; the eval monitor's synthetic
stairs are not in my tools yet).

**Coordinator's decision on live evaluation (02:30 UTC):** accepted. Limits: at most one full paper eval per 1,000
iterations (the planner-driven check with it if it fits), started right after a checkpoint, guard rails unchanged, no
per-250 evals; the training-speed cost of each eval is logged here. Armed: `code/ops/live_every.sh 4000 5000 6000` (tmux
`acp-evallive`), with one line per eval in `eval/paper_eval/live_costs.log`. Costs so far: 2,750, 900 robots: 146 s at
-36.6 %; 2,750, full: 190 s at -43.6 % (table above).

**All paper evals before 2026-11-12 02:20 UTC (checkpoints 1,250, 2,000, 2,250, and the two live ones at 2,750) carry the
nefc overflow** (MuJoCo Warp `njmax` 300 in the eval, 450 in training; 35-290 warning lines per eval). From then on the
eval uses 450 (`ACP_NJMAX`).

**Low-riser flights `gs2lo_v1`** (desktop CPU, `code/data_build/gen_stairfit_low.py`, `DN_GAP=0.05 python gen_stairfit_low.py <out>/gs2lo_v1 3`):
risers 10-15 cm, treads 25-32 cm (tread capped so the one wall size covers the flight), 3 random flights per capture,
climbs with the stock foot targets and descents with the down-facing ones. Accepted: **39 climbs** of 63 fits and **43
descents** of 81 (14 and 17 of them with risers of 12 cm or less); |hip yaw| at most 0.64 / 0.73 rad, joint jump at most
0.71 / 0.60 rad, swing clearance worst -1.7 / -2.7 cm. clip_quality: no leg flip, no sole-penetration flag. Box sizes are
the same seven as the other fitted flights, so no new prop slots. sha256 30db5030...b6e1c1.

**Planner footholds on low risers, before the swap** (`tools/riser_check.py`; CPU closed loop, tracker 2,250 + MLP planner
2,250, the eval monitor's pair; fall rule; gs2lo climbs vs gst_v1 climbs; output
`eval/handover_pair_s1_002250_mc_20261024_planner/riser_check_002250.json`):

| Risers | Episodes | Success, oracle contacts | Success, planner contacts | Planner foot targets within 3 cm of a riser edge (oracle: about 0) |
|---|---|---|---|---|
| 10-12 cm | 20 | 65 % (7 fell) | **35 %** (4 fell) | **14.6 %** |
| 12-15 cm | 28 | 96 % | 68 % | 12.0 % |
| 16-22 cm (trained) | 48 | 79 % | 85 % | 4.5 % |

Reading: on 10-12 cm risers both halves are weak. The tracker falls 7 of 20 times even with the reference's own contacts
(it has never trained on them), and the planner puts three times as many foot targets on a riser edge as on the trained
heights. Target heights sit on the surface (median 0 cm above). This agrees with the eval monitor's 23/50 at 10 cm and
50/50 at 14 and 18.6 cm. Fix: train on them (stage 2c below). In stage 2 the planner learns online from the tracker's own
rollouts on these terrains. Small sample (20-48 episodes per bin).

**Stage 2c = 2b + gs2dn_v2 (0.05) + gs2lo_v1 (0.05); terrain-park stairs 0.15 -> 0.08, gst_v1 0.10 -> 0.07**
(`cfg/stage2c_sets.json`; label cache built; clip_quality in `eval/clip_quality/stage2c_sets.txt`). It goes in through a restart
that is needed for the data change, at checkpoint 3,000 (armed: `restart_s2b.sh 3000` with `DATA=cfg/stage2c_sets.json`;
code unchanged). The resume command in `code/ops/README.md` now says stage2c.

**Restart at checkpoint 3,000 (data change to stage 2c), done:** STOP at about 03:00:0x UTC, resume check passed
(iteration 3,000 to 3,003, stage-2c data on the GPU), real run back at 03:00:45; training was down for under 2 minutes. Data: 1,660 segments,
187.6 min, **prop slots 94** (69 before: the walled flights of gs2dn_v2 / gs2lo_v1). Speed **65,000-65,700 env-steps/s**
(70,000 before, -7 % from the extra prop slots), GPU memory 52.1 GB. First live finish rates: descents v2 0.85-0.89, low
risers 0.91-0.96. **What runs now:** stage 2, `runs/s2_v1`, data `cfg/stage2c_sets.json`, from 3,000. Resume command as
above with `DATA=cfg/stage2c_sets.json`. Next: live paper eval at 4,000 (armed, `acp-evallive`), then 5,000 and 6,000; budget
to 6,500. eta_obs reaches 1 at iteration 3,950; the eta_rew ramp runs from 3,950 to 5,450 (the s2_start of 2,250 + 1,700 + 1,500).

**Self-penetration checks (Hiking port audit, 2026-11-12 03:20 UTC; `code/tools/self_pen.py`, output
`eval/clip_quality/self_pen_stage2c.{txt,json}`; training model's collision geoms, every 5th frame of the stage-2c clips):**
- Self-collision is **on** in our simulator: 130 of 132 arm-thigh/torso geom pairs and all 465 leg pairs generate contacts.
- Arm inside thigh in the references (share of frames over 1 cm / over 2 cm, worst): terrain-park stairs **91 % / 83 %,
  8.0 cm**; chains 42 % / 28 %, 9.6 cm; 4x4 39 % / 26 %; Pico 2x2 33 % / 24 %; ramps 25 % / 16 %; flat and blocks
  23 % / 11 %, 9.8 cm; fitted stairs 16-18 % / 6-9 %. Arm inside torso: flat, blocks and chains 7-9 % over 1 cm (max 10 cm);
  none elsewhere.
- What the tracker is paid for: `track_joint_pos` covers all 31 joints (arms included) and the contact-point terms include
  the wrists, so the reference asks for arm poses the robot reaches only by pressing the arm into its thigh. The reward at
  stake is small (an arm 0.2 rad off on two joints costs about 1 % of `track_joint_pos`; sigma_c = 1 m makes the wrist-point
  terms nearly flat). The contact forces in the rewards are robot-terrain only, so self-contact is never penalised. The
  real cost is physical: the arm PD pushes against the leg in swing, and hands knock the thighs on hardware.
  Proposed data fix, not done: in the data build, add shoulder roll per frame until arm-thigh clearance is at least 1 cm.
  It would go in at the next needed restart.
- Legs in the MJCF: no overlap. Leg geoms are at least 5 cm apart at the default pose and at hip yaw +-0.2 and -0.4; at
  +0.4 (toes out) the closest pair is the two feet at +0.4 cm. The URDF-hull overlaps found for Hiking do not occur in our
  model.

**Arm clearance fix, built and verified, staged as stage 2d** (`code/tools/arm_clear.py` -> `code/cfg/armfix_stage2d_sets.pt`;
`acp/data.py` `_armfix` in `code_next`, applied when the cfg has `"armfix"`; `cfg/stage2d_sets.json` = stage2c + armfix;
label cache `labels_stage2d_sets.json.pt` built with the fix; table `eval/clip_quality/arm_clear_stage2d.txt`). Per frame and
arm: the smallest outward shoulder roll (bisection, at most 0.6 rad) giving at least 1 cm between that arm's geoms and the
thigh / torso / pelvis geoms the simulator collides (0 cm for the shoulder pitch / roll links against the torso: they sit
0-7 mm from it at every pose). Where 0.6 rad is not enough (hand in front of the belly, shoulder yaw +-1.3-1.5): elbow
extension, then outward shoulder yaw. Smoothed (max filter + Hann over +-10 frames, never below the need) and
rate-limited; joint velocities follow by central differences. Two earlier builds are in `_trash` (the first asked 1 cm of
the shoulder links; the second left 3.7 % of flat frames).

| Set | Frames | Arm short of clearance by > 1 cm, before -> after | Worst shortfall before -> after (cm) | Mean / max roll added (rad) | Frames with elbow / yaw used | Max added joint step (rad per frame) |
|---|---|---|---|---|---|---|
| flat locomotion | 149,379 | 43.8 % -> 0.1 % | 11.1 -> 6.8 | 0.10 / 0.60 | 7,124 / 1,316 | 0.065 |
| blocks | 149,379 | 43.8 % -> 0.1 % | 11.1 -> 6.8 | 0.10 / 0.60 | 7,124 / 1,316 | 0.065 |
| chains | 33,953 | 63.5 % -> 0 | 11.1 -> 0 | 0.13 / 0.60 | 528 / 0 | 0.050 |
| terrain-park stairs | 24,530 | 93.5 % -> 0 | 9.0 -> 0 | 0.14 / 0.20 | 0 | 0.009 |
| fitted climbs | 28,231 | 36.0 % -> 0 | 9.4 -> 0 | 0.07 / 0.41 | 0 | 0.031 |
| descents v2 | 13,033 | 27.5 % -> 0 | 8.9 -> 0 | 0.07 / 0.28 | 0 | 0.018 |
| low risers | 19,643 | 34.3 % -> 0 | 10.1 -> 0 | 0.06 / 0.35 | 0 | 0.014 |
| ramps | 131,615 | 35.2 % -> 0 | 8.7 -> 0 | 0.04 / 0.28 | 0 | 0.025 |
| 4x4 | 10,868 | 57.1 % -> 0 | 7.8 -> 0 | 0.07 / 0.17 | 0 | 0.012 |
| Pico 2x2 | 2,259 | 48.6 % -> 0 | 7.4 -> 0 | 0.06 / 0.17 | 0 | 0.014 |

("Short by > 1 cm" = any penetration for the arm-thigh pairs.) The largest added joint step is 0.065 rad per 50 Hz frame
(3.3 rad/s), far under the joint speed limits. Independent check through the staged loader (`self_pen.py` on stage2d): arm
in thigh by more than 1 cm on 0 % of frames in every set (before: 16-91 %); worst remaining 5.5 cm in the 0.1 % of flat /
blocks frames; arm in torso at most 2.4 cm (was 10 cm). 472,336 of 562,890 frames changed, largest offset 0.80 rad.
**Swap-in:** at the next restart that is needed for another reason (not a restart of its own): `restart_s2b.sh <it>` with
`DATA=cfg/stage2d_sets.json`. The staged code (`code_next/acp/data.py`) is checked by the throw-away resume run before the real run
resumes. The 1,000-iteration live paper eval will show whether tracking changed.

**Goal convention and exact arrival (eval monitor at 2,250 on our apparatus: 0/200, 71 of 108 stalls standing 0.20-0.40 m
from a waypoint):**
- What training uses (and the adapter card states, field `goal_command`, r_training 0.3): the goal is the reference root
  0.5-1.5 s ahead (per-episode lookahead, `LOOKAHEAD` 25-75 frames), (dx, dy) = d / max(|d|, 0.3) in the body-yaw frame,
  dpsi = goal heading minus robot heading. The 0.3 m is the paper's Table S4 value for reference following. In stage 2 the
  goal therefore almost never comes to rest inside 0.3 m except at clip ends. A waypoint fed as a fixed target makes
  the policy treat anything inside 0.3 m as arrived. The card matches training; the monitor's re-run with a lookahead past
  non-station waypoints is the right adapter for this policy.
- Stage 2 has no goal environments (the paper's stage 2 is reference-only), so 0.2 m arrival and turns after a waypoint
  cannot be trained there without leaving the paper. Plan: **stage 3** (the paper's goal environments) with
  goal radius 0.2 m (arrival disc and goal scaling; the paper uses 0.5 m success, a listed departure for the user's rule),
  routes with sharp heading turns (+-70-90 degrees) right after a waypoint, station waypoints with the stand-at-goal
  reward, on the extended-map tiles (section 8). Stage 3 starts at the stage-2 end (budget 6,500, about 12 h at the current
  speed) or earlier on the switch criterion. Its code is the next CPU work item, written and CPU-tested before then. Until
  stage 3, any pair handed over keeps r = 0.3 and the reference-lookahead convention in its card.

## 15. Stage 3: code written and CPU-tested, switch armed (2026-11-12 03:40-04:00 UTC)

**Approved by the coordinator:** stage 2d at the next needed restart; the stage-3 plan (departure 13). Stage-3 code is
staged in `/mnt/filesystem-g4/tracks/acp/code_s3` (plain-text mirror in `code/staged/s3/`; `code/staged/README.md`).

**Goal terrains: why boxes from the existing slot library.** The user's extended map (`data/terrains/extended_v1`) has 60-346
distinct box sizes per tile type and meshes for wedges. In our simulator every distinct prop-box size is a slot in every
world, and a large height field degrades MuJoCo Warp. So v1 builds goal tiles **only from box sizes, and at most as many
of each, that the stage-2 reference props already use**: tread slabs (7 each of three widths), landing slabs, two
4.6 m walls, one 4x4 log, one 2x2 log, the small blocks. Heights vary by sinking a box into the floor. Result: **prop
slots stay at 94** (checked by `acp/goals.py` `check_slots` and by the data build), so no extra GPU cost. Six families,
each re-arranging extended-map ideas: stairs up, stairs down, logs (4x4, plus 2x2 from level 4), corridor (two walls, a
4x4 inside from level 3), blocks, flat turns (turn in place, backward, sideways). 10 levels x 12 seeds = 720 tiles
(`data/goals/goal_tiles_v1.json`, `python -m acp.goals ... 12`). Levels: stair risers 8 -> 22 cm (never within 6 mm of
both apparatus riser and tread), log height 3 -> 8.9 cm, corridor gap 1.3 -> 0.8 m, block count. Every route ends with a
station (1 s stand). The heading turn right after a waypoint grows to +-70-90 degrees. No block or obstacle within
0.35 m of a waypoint or the spawn. Tiles sit at x = -40 m, away from the shared ramp raster. Bringing in the real
extended-map tiles (raster tiles plus their tall boxes) is v2. It needs a GPU test of a larger height field and a
size-quantised wall library; not done.

**Goal environments (`acp/env.py`, gated by `goal_env`, so stage 2 is unchanged):**
- Share: `--goal-share` 0.5, spread over the env ids, so the recorder's first 3,000 envs hold both kinds (paper: ratio not
  given). Families round-robin; each env has its own level.
- Command: towards the current waypoint, (dx, dy) = d / max(|d|, 0.2) in the body-yaw frame; dpsi = waypoint heading
  minus robot heading. A pass-through waypoint is done on entering the 0.2 m disc; a station after 1 s inside; the last
  waypoint is the goal, and success is latched once it has been held 1 s. Planner contacts only.
- Rewards (Table 3, stage 3; G in env.py): move2goal 40, standatgoal 20 (at stations and the goal), track_planned_contact
  1.5, flat_orientation -10, stumbling -10 (foot |F_xy| > 5 F_z), slippage -10, ang_vel_xy -0.1, and the regularisers.
  No mimic terms.
- Ends only by a fall (root under 0.35 m over the lowest ground under root and feet, or tilt over 60 degrees) or 15 s.
- Curriculum (Table S4): EMA s = 0.8 s + 0.2 I; promote on a success with EMA > 0.5; demote when the closest approach
  to the goal was over 1 m.
- Planner: goal successes enter the same hindsight buffer (recorder success = goal reached and held). Not done yet: the
  paper's per-tile partition of the buffer and its quality score (low mechanical work per metre).

**Trainer (`acp/train.py`, `--stage 3`):**
- Second critic V_fs (input 322: noise-free proprioception, base velocity, 17 x 11 scan, goal, goal distance, height
  error, normalised time, planned contacts), fixed lr 1e-3, its own normaliser.
- Advantages normalised separately per environment type.
- 500-iteration warm-up with goal samples left out of the actor loss.
- Target KL 0.01, entropy 0.002 (Table S6).
- The eta schedules continue from the stage-2 start.
- Checkpoint adds V_fs, its optimiser, the per-env curriculum levels and EMA, s3_start.
- Metrics: `goal/success`, `goal/fall`, `goal/level_mean`, `goal/level/<family>`, `goal/waypoint_index_mean`,
  `raw|weighted|weight/goal/<term>`, `ppo/value_loss_goal`.

**CPU tests:**
1. Training smoke: 64 envs from `ckpt_003000`, 4 iterations, stage 3 end to end (data with 720 tiles, slots 94, V_fs,
   per-type advantages, warm-up switch, checkpoint with stage 3 fields).
2. Closed loop of the stage-2 pair at 3,000 (tracker + online planner, planner contacts) on the goal tiles,
   `tools/goal_check.py`, 4 episodes per family and level, levels 0 / 4 / 9 (`eval/goal_check_s2_003000.json`).
   Results, success out of 12: logs 12/12; stairs up 6/12; flat turns 3/12; stairs down 1/12; corridor 0/12; blocks 0/12.
   **No falls in 72 episodes.** Where it fails, the robot does not move off: corridor (walls never seen in training), blocks,
   stairs down (descents were out of training until 3,000), flat turns with backward and sideways moves. That is the
   expected starting point (the planner has never seen these scans). The tiles, goal command and waypoint logic work
   (logs and stairs up succeed to 4-15 cm).

**Switch (armed, tmux `acp-s3switch`, `code/ops/to_stage3.sh`, log `runs/s2_v1/stage3_switch.log`):**
- Criterion (ours; the paper gives only wall-clock): not before eta_rew = 1 (iteration 5,450); from checkpoint 5,500,
  switch at the first checkpoint where the stage-2 finish rate (mean of the last 250 iterations) gained under 1 point over
  the 250 before; at the latest 6,500.
- The switch waits for a live eval to finish (shared lock), stops stage 2, installs `code_s3` into `code` (previous code
  to `_trash`), checks stage 3 in a throw-away GPU run (4,096 envs, 3 iterations), then starts stage 3 as `runs/s3_v1`
  from that checkpoint, 36,000 envs, budget to iteration 14,000 (`S3_ITERS`; paper: about 2 days 6 h on 4 GPUs).
- On a failed check the previous code is restored and stage 2 resumes.
- `FORCE_IT=<it>` switches at a chosen checkpoint.
- The stage-3 data cfg includes the arm fix, so stage 2d arrives with stage 3 at the latest.

Not verified: stage 3 on the GPU (speed, memory, warp behaviour with goal envs). The switch's own check covers it.

## 16. Resume check by a new ACP agent (2026-11-12 04:55 UTC; nothing restarted)

- Run `s2_v1` healthy: iteration 3,517 at 04:55, 64-65k env-steps/s, GPU 85% / 53 GB, newest `ckpt_003500.pt` 04:51
  (written straight to the shared filesystem). Backup loop `acp-backup` alive, last pass 04:42:32 UTC (`backup/MANIFEST.txt`).
- `acp-evallive` (`live_every.sh 4000 5000 6000`) alive and waiting for `ckpt_004000`; `live_costs.log` does not exist yet,
  its first line is written at 4,000 (the 2,750 cost is in `live_s2_v1_002750_per334.live.json`: 190 s, 43.6% slowdown).
- `acp-s3switch` (`to_stage3.sh`) alive, `bash -n` clean, armed 03:58:41. Plateau function dry-run on the live metrics works
  (keys `it`, `end/finished_phase099` present). Finish rate is already flat: 94.29 -> 94.39% at 3,250, 94.56 -> 94.57% at
  3,517 (gain under 1 point), so the criterion will almost certainly fire at the first allowed checkpoint, 5,500 (about
  11:45 UTC at 12.4 s/iteration). If it switches at 5,500, the 6,000 entry of `acp-evallive` never fires (harmless; the
  watcher then just waits).
- Earliest apparatus-scorable stage-3 checkpoint: after the 500-iteration warm-up, i.e. about s3 6,000-6,250 if the
  switch is at 5,500 (about 14:00-15:00 UTC). Proposed to the coordinator, not done: switch earlier (FORCE_IT=4000, right
  after the 4,000 live eval), since stage 2 has not gained since 3,000; against it: eta_rew reaches 1 only at 5,450.

### 16a. Early switch at 4,000 approved by the coordinator on conditions (2026-11-12 ~05:10 UTC)

**The 2,750 figure, reconciled.** Section 14 says "pooled 92.7 %"; the file `eval/paper_eval/live_s2_v1_002750_per334.json`
says 93.92 % pooled and 93.92 % sets-weighted-equally (8,016 episodes, Wilson 93.4-94.4). The mean of the eight per-set
values listed in section 14 itself is 93.9 %, so **92.7 was an arithmetic slip in this file; 93.9 % is the value**.
From now on **"the paper eval" = `category_dense_foot_only.success_pooled` of the `*_per334.json` file** (334 per set
per seed, 3 seeds, eight stage-2 sets). Caveat for like-for-like: 2,750 ran with `njmax` 300 (nefc overflows, section 14);
4,000 runs with 450. A small rise at 4,000 may be the fix, not learning.

**Conditions and what the code says:**
1. Plateau: finish rate (`end/finished_phase099`, 250-iteration means) since 3,000 under +1 point, and the 4,000 paper eval
   at most 94.9 % (93.9 + 1). Checked after the 4,000 eval.
2. Reward ramp: stage 3 does **not** cut it. `acp/train.py` (code_s3) computes eta from `it - s2_start`, and `s2_start` is
   loaded from the checkpoint (`ckpt_003500.pt` holds `s2_start` 2250, checked). At 4,000: u = 1,750, eta_obs 1.0,
   eta_rew = (1750 - 1700) / 1500 = 0.033, then the same ramp to 1 at 5,450 inside stage 3. Nothing to change.
3. Roll-back: checkpoints are written straight to the shared filesystem (`runs/s2_v1/ckpt_004000.pt`), and the switch keeps
   `code_prev/`. Stage-2 resume from 4,000: restore code (`cp -r code_prev/acp code_prev/tools code/`), then
   `tmux new -d -s acp "ACP_PLANT=mc_20261024 DATA=cfg/stage2c_sets.json EXTRA='--stage 2 --init /mnt/filesystem-g4/tracks/acp/runs/s2_v1/init_from_s1_v1_002250.pt --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 1500' bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s2_v1 36000 6500"`
   (the supervisor resumes from `latest.pt` = 4,000; check that `latest.pt` is the 4,000 one first).
   **Divergence in the first 250 stage-3 iterations, fixed before the start:** over iterations 4,150-4,250, any of:
   reference-env finish rate under 90 % (stage 2: 94.5 %; reference-only = (finished x episodes - goal/success x
   goal/episodes) / (episodes - goal/episodes), since `end/finished_phase099` mixes both env kinds in stage 3);
   reference termination over 10 %; goal/fall over 25 %; any `diverged` / NaN; value loss over 5x its stage-2 mean;
   env-steps/s under 50 % of stage 2 (64k). Then roll back to stage 2 at 4,000 and report.
4. GPU idle: the switch stops stage 2, runs the 3-iteration check (300 s limit) and starts stage 3; under 10 minutes.
   One training job at a time (the check runs only after the stage-2 job has left the GPU).

### 16b. latest.pt at least every 30 minutes (coordinator, 2026-11-12)
Numbered checkpoints every 250 iterations = about 55 min, over the 30-minute rule. `code_s3/acp/train.py` (and the mirror
`code/staged/s3/acp/train.py`) now has `--latest-minutes` (default 20): `latest.pt` is also written when 20 minutes
have passed since the last save, with a `[save] latest.pt at iteration N (time-based ...)` log line; numbered
`ckpt_*.pt` stay every 250 (retention: `backup.sh` keeps the newest two plus every 1,000 and moves the rest to `_trash`).
Pre-patch copy: `_trash/2026-11-12/pre_latest_minutes/code_s3_train.py`. The running stage-2 trainer cannot change this
without a restart. The trainer needs CUDA (`gear_sonic/.../kinematics.py` at import), so there is no CPU test; the
switch's 3-iteration GPU check runs with `--latest-minutes 0.0001` and requires the time-based save line.

### 16c. Stage 3 is not the only plan (user rule "keep iterating and find ways", 2026-11-12)

**Checks (times assume the switch at about 06:45 UTC and about 13 s per stage-3 iteration; corrected at the switch):**
- **s3 +1,000 (`runs/s3_v1/ckpt_005000.pt`, about 10:30 UTC):** to the eval monitor for ladder step 1 and our apparatus;
  ours: `tools/goal_check.py` on CPU (8 per family and level, levels 0/4/9, 0.20 m disc, 1 s stand).
  "Working" = all of: training `goal/success` >= 50 % with `goal/level_mean` >= 3; goal_check level 0 >= 80 % in every
  family, flat turns (in place, backward, sideways) >= 80 %, corridor >= 50 %, falls <= 5 %; reference-env finish >= 92 %
  (stage 2: 94.5 %). Apparatus: any trial reaching more waypoints than the 3,500 stage-2 pair (0/200, stalls short).
- **s3 +2,000 (`ckpt_006000.pt`, about 14:15 UTC):** apparatus above the baseline 15/200 (aim >= 40/200); ladder 10 cm
  stairs >= 45/50, flat turns 50/50; goal_check level 4 >= 70 % per family.
- Missing the +1,000 marks starts the fallback below at once (not at the 14,000 budget end).

**Fallback experiments (if stage 3 does not beat 15/200), with the change each makes:**
- (a) **Planner gap** (coordinator's figure: planner contacts reach the end 58 % vs 93 % with oracle contacts; I have not
  found the 58 % in this file, to re-measure): measure planner-vs-oracle on the same pair on CPU (`tools/pair_eval.py`),
  then fine-tune the attention planner offline on hindsight labels from successful goal and reference rollouts
  (`python -m acp.planner label/train`, as in `ops/example_planner_job_run.sh`), loaded into the next restart. Needs
  rollouts from a recent checkpoint (the live eval files at 2,750 have none; record them on CPU with `pair_eval`).
- (b) **Data for what the ladder fails:** 10 cm stair clips (training props hold 14-22 cm only, section 14), heading turns
  of +-70-90 degrees at waypoints, log corridor. Stage-3 v1 tiles already cover 8-22 cm risers, sharp turns and a
  corridor; if they are not learned, add stage-2 reference clips of 8-12 cm stairs and turn-in-place clips (data build on
  CPU, enters at a needed restart).
- (c) **Stage 3 v2:** extended-map tiles (`data/terrains/extended_v1`) plus re-arranged single apparatus parts, allowed by
  the held-out rule; parts to copy: the 4x4 log (step-over height and width), the slanted 4x4, the wedges, the stair
  flight (riser and tread), the doorway width, the corridor walls. Needs a size-quantised box library and one GPU test of
  a larger height field at a needed restart.
- (d) **Goal command:** stage 3 already trains arrival in a 0.20 m disc and a 1 s stand (stations and goal). If the
  apparatus still stalls, train with the eval's exact route semantics: waypoint switching on 0.20 m entry, stand only at
  stations, the eval's goal lookahead, 180 s routes made from tile chains.

**CPU work started now (no GPU):** goal_check of the stage-2 pair at 3,500 on all six families at levels 0/2/4/6/9,
8 episodes each (tmux `acp-cpu`, `CUDA_VISIBLE_DEVICES=`, nice 19, cores 8-23, 3 h limit; out
`eval/goal_check_s2_003500.json`). It is the stage-2 baseline that the s3 +1,000 numbers are compared with. Next on CPU after
it: (a) planner-vs-oracle measurement with `pair_eval`, then (b) the data build. (c) and (d) need a restart.
- (e) **Tracker under-trained** (coordinator, 2026-11-12): stage 1 stopped at 2,250 (about 1.5 billion samples; the
  paper's stage 1 is about 10 billion / 11,500 of our iterations and ends at >= 98.5 % per category). Paper eval with
  reference contacts, per set, 2,250 -> 2,750: flat 92.7 -> 93.5, blocks 91.6 -> 93.3, 4x4 92.5 -> 93.2, ramps 95.6 -> 98.1,
  terrain-park stairs 88.9 -> 89.7, fitted climbs 89.6 -> 90.1, Pico 2x2 100 -> 100, chains 77.0 -> 93.4 (filtered, not
  comparable); mean of the seven comparable sets 93.0 -> 94.0 (+2.0 points per 1,000). Flat walking at 93.5 % says the
  tracker itself is short of the paper, not only the obstacle sets. **Test:** per-clip failure concentration on CPU (if a few
  clips hold most failures: clip defects, repair or drop; if spread: training) plus the slope at 4,000 / 5,000. **Change:**
  longer reference-only training (stay in stage 2, or stage 3 with a larger reference share than 0.5) until every set is
  >= 98.5 % or the slope is flat.
- **Switch at 4,000 is on hold** (coordinator, 2026-11-12): report the 4,000 eval with the per-set table and a
  recommendation first; the armed 5,500 / 6,500 switch stays untouched until the coordinator decides.

### 16d. Pair export per checkpoint, automatic (eval monitor's request, 2026-11-12 05:40 UTC)
- `code/ops/export_pair.sh RUN IT` (CPU, CUDA hidden): `eval/pair_<run>_<it>/` with `tracker_ckpt_<it>.pt`, `actor.npz`
  (eval's `export_actor.py`, goal r 0.3 for s2, 0.2 for s3), `planner_attn.pt` / `planner_attn.onnx` (the checkpoint's own
  online planner, `ckpt['planner']`), `adapter_card.json` (stage-specific label), `obs_check.npz` (`tools/handover.py`,
  MuJoCo Warp on the CPU = the training simulator), `DONE`. 3,500 done in 33 s; ONNX vs torch max difference 1.2e-7.
- `code/ops/export_every.sh` in tmux `acp-export`: every numbered checkpoint of `runs/s2_v1` and `runs/s3_v1` from 3,500
  on, 60 s after it is written, cores 8-23, nice 19; log `eval/export_every.log`.

### 16e. Goal-tile baseline of the stage-2 pair at 3,500 (CPU, 8 per family and level, 240 episodes, 0.20 m disc)
Success / 8 at levels 0/2/4/6/9: stairs up 8/8/8/7/6, stairs down 6/5/5/6/1, logs 8/8/8/8/8, corridor 0/0/2/0/0,
blocks 4/1/0/0/0, flat turns 1/2/4/4/1. Total 119/240; falls 6/240 (stairs up levels 6 and 9). At 3,000: logs 12/12,
stairs up 6/12, flat turns 3/12, stairs down 1/12, corridor and blocks 0/12. Corridor, blocks and flat turns (backward,
sideways, turn in place) are what stage 3 must teach. `eval/goal_check_s2_003500.json`.

### 16f. Stage 3 disarmed; base first (user via coordinator, 2026-11-12: "we might get the base more stable first probably")
- 05:27 UTC: tmux `acp-s3switch` killed (it was waiting for `ckpt_005500`; it had changed nothing). Line in
  `runs/s2_v1/stage3_switch.log`. `code/ops/to_stage3.sh`, `code_s3/` and the stage-3 cfg are kept ready. Stage 3 starts only
  on the coordinator's go, after the **base gate**: tracker paper eval with reference contacts >= 98 % on flat and blocks,
  >= 95 % on every other trained set, and the planner-driven closed loop within 5 points of the oracle one. Stage 2 trains on.
- **Per-clip failure analysis** (`code/tools/fail_clips.py`, CPU, on the only saved rollouts: 2,250, stage-1 sets, 334
  per set, out `eval/paper_eval/s1_v1_002250_fail_clips.txt`). Terminations are ours (paper silent): 0.5 m root position
  or 1.0 rad orientation error against the reference; success also needs the end within 0.5 m of the segment end.
  - flat: 25 fail of 334, all early ends, 18 of them lagging > 0.3 m behind the reference, none low (no falls).
    Clips with "jump" in the name fail 14 of 14, "crouch" 7 of 13; together about 21 of the 25 failures. Failure rate by
    reference speed: < 0.6 m/s 11 / 300, 0.6-0.9 m/s 13 / 32; by peak yaw rate: < 1 rad/s 1 / 149, > 2 rad/s 11 / 35.
    Without jump and crouch clips flat would be about 4 / 308 failures (98.7 %).
  - blocks: 29 / 334; jump 13 / 13, crouch 5 / 11; without them about 11 / 310 (96.5 %); the rest are fast (> 0.6 m/s) or
    sharp-turn (> 2 rad/s) clips.
  - fitted climbs gst_v1: all 36 failures are jog-up clips (36 of 53 jog episodes fail), all with the root low (falls);
    without jog clips 0 / 281.
  - terrain-park stairs: 43 / 334, 8 of 10 failing clips hold the gap, 20 low (falls); 5 clips fail every time.
  - chains (since filtered): slow (< 0.3 m/s) clips lag and terminate, 63 / 163; 21 clips fail every time.
  - 4x4: 3 of 6 failing clips hold the gap (slow clips, lag).
  - Reading: the cap near 93-94 % is mostly specific clip kinds (jumps, crouches, jog-ups, a few stair and 4x4 clips),
    not walking in general; fast and sharp-turn walking is the part that is training, not data.
- `tools/paper_eval.py` now also writes `<out>_episodes_seed<k>.pt` (clip, success, failed, set per episode, every seed;
  small, inside a try) so the 4,000 live eval gives the same analysis for the current tracker and data 2c (copy before the
  change: `_trash/2026-11-12/pre_episode_record/`).
- **Data set 2e (proposal):** 2d arm fix plus: drop jump and crouch clips from flat and blocks; drop jog-up clips from gst_v1;
  drop the clips that fail every time in the 4,000 per-episode record (stairs, 4x4, chains) after a look at each (bad
  retarget, prop mismatch, sole or arm penetration via `tools/clip_quality.py` / `ground_check.py`). Expected: flat about
  98.5-99 %, blocks about 96-97 %, gst about 99 %, terrain-park stairs about 97 % on the remaining clips. Gate numbers are
  reported on the 2e sets and, beside them, on the old sets (so a rise is not a change of data sets alone), with the
  excluded clips listed.
- **When:** no restart is due now (stage 3 is off). Proposal: one short stop (under 2 minutes, as at 2,500 and 3,000) right
  after the 4,000 live eval and its per-clip check, if the check confirms the same clip kinds.
- Planner gap at 3,500: `tools/pair_eval.py` on CPU, 40 per set, oracle vs planner contacts (tmux `acp-cpu`, out
  `eval/pair_s2_v1_003500/pair_eval_40*`); running.

### 16g. Decision: data set 2e = 2d arm fix + style filter, restart armed right after the 4,000 live eval (ACP agent, 2026-11-12 05:40 UTC)
**Fact (coordinator's count):** `x2_loco_flat_train.pkl` (351 clips) is SuperMimic's general-tracking "flat" file (flat
ground, no style filter): bump 87 clips, walk 80, injured 79, idle 32, crouch 22, jump 20, turn 15, back 12, other 4.
`x2_loco_blocks_train` is the same clips over blocks. SSR and Hiking filter it by name.
**Check, 2,250 rollouts (paper eval, reference contacts), fail / episodes by style (first matching word):**
flat: bump 1/106, injured 2/66, walk 0/66, idle 1/42, turn 0/20, jump 14/14, crouch 7/13, back 0/5, other 0/2 ->
kept styles 1/135 (99.3 %) against 25/334 (92.5 %) on the old set. blocks: bump 6/112, injured 2/66, walk 2/63, idle 1/46,
turn 0/14, jump 13/13, crouch 5/11, back 0/4, other 0/5 -> kept 3/132 (97.7 %) against 29/334 (91.3 %).
**Decision and reasons:** the apparatus needs plain walking, turns, slow walking, stops and starts, stands and stepping back.
- Drop jump and crouch: they hold most of the failures and the apparatus has neither.
- Drop injured and bump: they track fine (3/172 and 7/218), so they cost no success. But they are about 47 % of the flat
  data, and the stage-2 planner learns its contact plans from hindsight labels of successful rollouts. Limping and
  stumble-into-obstacle footholds on open ground are what the planner should not propose; the apparatus pair falls on
  open ground (street 31/50, amphitheatre 0/50).
- gst_v1: drop the jog-up clips (all 36 failures there, all falls).
Kept on flat and blocks: 143 of 351 clips each (62,704 frames, about 21 min); gst_v1 86 of 113. Set weights unchanged, so
plain walking is sampled more.
**Built on CPU:** `code/cfg/stage2e_sets.json` (as 2d plus `exclude_name`), `cfg/armfix_stage2e_sets.pt` (`tools/arm_clear.py`:
every set 0.0 % of frames short of 1 cm clearance after), `cfg/labels_stage2e_sets.json.pt`. 1,157 clips, 384,715 frames.
Loader: `exclude_name` / `exclude_clips` in `code_next/acp/data.py` and `code_s3/acp/data.py` (pre-change copies in
`_trash/2026-11-12/pre_2e_filter/`). `tools/paper_eval.py` takes `ACP_EVAL_DATA=<cfg>`, so the old-set numbers can be
measured beside the 2e ones.
**Restart:** tmux `acp-restart2e`, `code/ops/restart_s2e.sh 4000` (= restart_s2b plus a wait for the 4,000 live-eval line and
the eval lock). It stops stage 2, installs `code_next/acp`, runs the 3-iteration resume check on 2e, and resumes `s2_v1` from
4,000 with `DATA=cfg/stage2e_sets.json`, budget 10,000 (base first; stage 3 only after the base gate). If the check fails,
the previous code is restored and 2c resumes. GPU stop expected under 2 minutes. Log `runs/s2_v1/restart.log`.
Resume command after it: `tmux new -d -s acp "ACP_PLANT=mc_20261024 DATA=cfg/stage2e_sets.json EXTRA='--stage 2 --init /mnt/filesystem-g4/tracks/acp/runs/s2_v1/init_from_s1_v1_002250.pt --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 1500' bash /mnt/filesystem-g4/tracks/acp/code/supervise.sh /mnt/filesystem-g4/tracks/acp/runs/s2_v1 36000 10000"`.
**Not in 2e yet:** clips that fail every time on terrain-park stairs, 4x4 and chains. They wait for the 4,000 per-episode
record (`_episodes_seed*.pt`) and a look with clip_quality / ground_check, then go in through `exclude_clips` at the next
restart.
**Expected:** reference-contact eval on 2e about 99 % flat, 97-98 % blocks, about 99 % gst. Old-set numbers are run beside
them with `ACP_EVAL_DATA=cfg/stage2c_sets.json` at the 5,000 eval.

### 16h. Hip-roll hull finding: decision (c), one restart, armed (ACP agent, 2026-11-12 06:30 UTC)
**Finding** (`agentic/state/ssr_port_audit.md`; coordinator's shared-model decision): the pelvis / hip-roll convex hulls overlap by up
to 10.9 mm; the real meshes keep about 5 mm. The eval measured 753-799 N per side on that pair for the 3,500 pair while
walking, and on the corrected model the 3,500 pair falls 3 of 3.
**Reproduced in our builder:** `gear_sonic/supermimic/assets.py` now has `X2_EXCLUDE_PAIRS=hip` (same name as the eval's
switch): it adds `exclude pelvis / left_hip_roll_link` and `pelvis / right_hip_roll_link`. Default off, so running tools
are unchanged; pre-change copy in `_trash/2026-11-12/pre_hip_exclude/`. Hull penetration without it: -3.9 mm at 0.12 rad
inward and -10.9 mm at 0.235 rad (matches the audit). With it: no hip-roll contact at any of these angles.
**Our references ask for the blocked range** (2e data, CPU): inward hip roll over 0.05 rad (where the hull contact starts)
on 41.7 % (left) and 41.0 % (right) of all frames; over 0.12 rad on 17.0 % / 15.9 %; the most inward is 0.258 / 0.255 rad,
past the 0.235 limit. So the tracker could never follow the reference hip roll on 40 % of frames. That fits its lag on
turns and fast clips, where the step width changes.
**Finish-rate slip 94.5 -> 94.0 -> 93.2 % (3,401-3,650 / 3,651-3,900 / 3,901-3,932):** only flat (94.8 -> 93.6 -> 91.9) and
blocks (94.2 -> 92.9 -> 91.0) drop; every other set is flat within 0.5. eta_obs = (it - 2,250 - 200) / 1,500 reaches 1 at
3,950, so over these iterations planner contacts replace the last 20 % of the reference contacts in the tracker's input.
They do it worst on open flat ground, the same place where the apparatus pair falls. Not a data defect: the planner gap
on flat ground.
**Decision: option (c).** One restart, no 2e-only stop first (the armed 2e restart was killed at 06:24:56, unused):
- Run `s1_v2` = the paper's stage 1 (oracle contacts, CSI starts, stage-1 KL / entropy) on the corrected body, data 2e
  (style filter + 2d arm fix), initialised from s2_v1 `ckpt_004000` (tracker weights, Adam state, iteration count go on
  from 4,000). `latest.pt` every 20 min (`--latest-minutes`, now in `code_next/acp/train.py`); every checkpoint records
  `x2_exclude_pairs`, and `tools/paper_eval.py` sets the body from it.
- Why stage 1 and not stage 2: the base gate is on reference contacts, the user wants the base stable first, and stage 2's
  planner contacts are what slipped on flat ground. The s2_v1 planner at 4,000 is kept for the next stage 2
  (`--planner-init`).
- Why not (b) at once: a fine-tune keeps everything else the tracker learned (stairs, logs, ramps: 50/50 on step-1 tests).
  It is tried first under a fixed tripwire, and (b) starts by itself if it fails.
- No contact-softness ramp: MuJoCo Warp has no cheap per-iteration pair softness. The ramp is the stage-1 CSI curriculum
  (starts near clip start, phase rises on success) plus early termination.
**Tripwire** (`code/ops/tripwire_s1v2.sh`, tmux `acp-trip`, started by the restart; log `runs/s1_v2/tripwire.log`).
Stage-1 finish rate (`end/finished_phase099`, CSI starts, mean of the last 50 iterations) was 86.9 % at the end of
s1_v1. Marks: >= 60 % at 4,300 and >= 78 % at 4,600, else option (b) starts automatically as `runs/s1_v3` (fresh stage 1,
corrected body, 2e, no init). Recovery target: >= 87 % by 5,000.
**Restart** (`code/ops/restart_s1v2.sh`, tmux `acp-restart`, log `runs/s1_v2/restart.log`). It waits for s2_v1
`ckpt_004000` and the 4,000 live-eval line plus the eval lock, ends the s2_v1 live-eval watcher, copies the init, stops
s2_v1 and installs `code_next/acp`. Then a 3-iteration check: 4,096 envs, corrected body, 2e, the time-based save line
required. Then it starts `s1_v2` (budget 12,000). On a failed check: previous code back, s2_v1 resumes on 2c. GPU stop
expected under 10 minutes.
**Live paper eval for s1_v2:** `code/ops/live_every_run.sh` in tmux `acp-evallive2` at 5,000 / 7,000 / 9,000 on the 2e sets
and at 6,000 / 8,000 / 10,000 on the old 2c sets (`ACP_EVAL_DATA`). One eval per 1,000 as the rule allows, so the old- and
new-set numbers alternate.
**Up-weighting:** dropping 208 of 351 flat clips at the same set weight samples each kept clip (walk, turn, back, idle,
stop/start: the sharp-turn, fast and slow clips) 2.45 times as often.
**Not done / not verified:** whether the wrist / thigh contacts are physical (the audit's mesh-distance check on those pairs;
next on CPU). No apparatus scoring of s1_v2 (stage-1 pairs have no planner; the apparatus is scored again once stage 2
resumes on the corrected body). The door-corner stall (sideways goal at a standstill): it needs turn-in-place and
sideways data or the stage-3 flat-turn tiles; 2e keeps and up-weights the turn and back clips.

### 16i. 4,000 eval, restart outcome, s1_v2 running (2026-11-12 07:10 UTC)
**4,000 live paper eval** (s2_v1, standard body, reference contacts, njmax 450, 334 per set x 3 seeds, 10 sets, 10,020
episodes): pooled 93.0 %. Cost: 240 s, training 41 % slower while it ran, 64.1k env-steps/s after.
Per set, 2,250 / 2,750 / 4,000 (%): flat 92.7 / 93.5 / 90.9; blocks 91.6 / 93.3 / 92.5; 4x4 92.5 / 93.2 / 84.3; ramps
95.6 / 98.1 / 96.1; terrain-park stairs 88.9 / 89.7 / 93.0; gst_v1 89.6 / 90.1 / 84.5; Pico 2x2 100 / 100 / 100; chains
77.0 / 93.4 / 90.1 (filtered from 2,750); gs2dn_v2 - / - / 99.4; gs2lo_v1 - / - / 99.4. Mean of the seven sets in all three:
93.0 / 94.0 / 91.6, so -1.6 per 1,000 since 2,750. Stage 2 has made the tracker worse on reference contacts. Training
moved its input to planner contacts (eta_obs reached 1 at 3,950).
**Per clip at 4,000** (`_episodes_seed*.pt`, out `eval/paper_eval/live_s2_v1_004000_fail_clips.txt`):
- flat: jump 35/36 fail, bump 21/312, walk 13/201, crouch 9/36, turn 8/54, idle 3/118, injured 1/215, back 0/22. Styles kept
  in 2e: 93.8 % of 403 (2,250: 99.3 % of 135). Plain walking itself got worse in stage 2.
- blocks: kept styles 97.5 % of 402.
- gst_v1: jog 109/156; the rest 94.6 %.
- Clips failing every time (seen >= 3 times): 4x4 3 clips hold 44 of 157 failures (88.2 % without them); chains 4 hold 48 of
  99 (94.7 %); terrain-park stairs 1 holds 20 of 70 (94.9 %); ramps 4 hold 12 of 39. These are the `exclude_clips`
  candidates for 2f, after a look at each.
**Restart:** the scripted check "failed" only because the `[save]` log line was missing from `code_next` (the line had been
added to `code_s3` only). The check run itself reached 4,003 on the corrected body. My script then restarted s2_v1, but its
STOP flag was still in place (it moved the flag after the restart, unlike restart_s2b), so s2_v1 did not resume and the GPU
stood idle from 06:50:22 to about 06:52. I added the line, installed `code_next`, and started `s1_v2` by hand at 06:52 UTC.
Lesson: move the stop flag before starting the next job.
**s1_v2 recovery** (stage-1 finish rate, CSI starts): 4,001 0 %, 4,011 12 %, 4,021 36 %, 4,031 58 %, 4,041 76 %, 4,051 83 %,
4,061 89 %, 4,067 89.5 % (s1_v1 ended at 86.9 %). Root position error 0.198 -> 0.110 m. 118.6k env-steps/s (stage 1 has no
planner). The tripwire (`acp-trip`) will pass 4,300 and 4,600 if this holds.
**Shared model:** our builder's MJCF is the shared `x2_ultra.xml` (sha256 4f6a4f5b...). `X2_EXCLUDE_PAIRS=hip` adds the same
two excludes as `x2_ultra_hipexclude.xml`. Adapter cards now carry `trained_model` (`ops/export_pair.sh`; existing s2_v1
cards say the standard model).
**Planner gap at 3,500** (CPU closed loop `tools/pair_eval.py`, 40 per set, 10 sets, the same clips and starts; standard body;
caveats: njmax 300 overflow and height-field collision overflow warnings; small n):
- All sets: oracle contacts 95.0 % (400), planner contacts 74.3 %.
- Flat: oracle 97.5 %, planner 42.5 %. Blocks: oracle 90.0 %, planner 27.5 %.
- With a falls-only rule: flat 100 / 60, blocks 92.5 / 52.5.
- So on open ground the online planner's contacts cost about 55 points. This is fallback (a) with numbers. The base gate's
  "planner within 5 points of oracle" is far off, and it is the main lever for street and amphitheatre after the base.
  Next stage 2 on the corrected body: retrain the planner from the s1_v2 tracker's successful rollouts (hindsight labels,
  `acp.planner label/train`, CPU) before the co-training ramp, and measure flat and blocks separately.

### 16j. Decisions 07:30 UTC (ACP agent, 2026-11-12)
- **s1_v2 is kept; option (b) is not needed.** Finish rate 95.4 % at 4,251. Per set: flat 97.4, blocks 97.3, gst 98.2,
  Pico 98.9, gs2lo 97.1, stairs 95.9, ramps 95.8, gs2dn 95.0, 4x4 91.7, chains 88.5. 110k env-steps/s, 7.4 s per
  iteration. `acp-trip` stays as a guard.
- **Live paper eval brought forward:** `acp-evallive2` now at 4,500 / 5,500 / 6,500 / ...; still one per 1,000. Sets
  alternate: 4,500 on 2e, 5,500 on the old 2c sets, and so on. 4,500 is expected about 07:55 UTC, 5,500 about 10:00 UTC.
- **Return to stage 2 (mark):** the first live eval on the 2e sets with flat >= 98 %, blocks >= 98 % and every other set
  >= 95 % (reference contacts, corrected body). The old-set numbers are reported beside it and do not gate: they keep the
  excluded jump, crouch and jog clips by design. The restart then goes to stage 2 on the corrected body:
  - kept planner (`--planner-init` from s2_v1 4,000) and a new eta ramp (s2_start = the restart iteration);
  - data 2e plus `exclude_clips` (2f) for the always-failing 4x4, chains, stairs and ramp clips once each is checked.
  If 4,500 passes: restart about 08:00, first stage-2 pair on the corrected body at +250 (about 09:00 UTC). If not: the
  next 2e eval is at 6,500 (about 12:05 UTC).
- **Corrected-body pair available now,** without waiting for stage 2: `eval/pair_s1_v2_004250/`. It is the s1_v2 tracker
  (trained_model `x2_ultra_hipexclude.xml`) plus the kept s2_v1 4,000 planner, labelled interim (the tracker was not
  co-trained with this planner). `obs_check` was recorded on the corrected body: `export_pair.sh` now sets
  `X2_EXCLUDE_PAIRS` from the checkpoint. `acp-export` exports every s1_v2 checkpoint the same way (every 250
  iterations, about 31 min).
- **Arms against the real meshes** (2e with the 2d arm fix, 600 random reference frames, arm visual-mesh vertices to the
  same-side thigh and knee visual meshes, vertex spacing 0.3 mm; `eval/arm_real_mesh_2e.txt`): left: min 0.1 mm,
  < 5 mm on 7.5 % of frames, < 10 mm on 20.8 %; right: < 5 mm on 9.0 %, < 10 mm on 24.5 %. **2d does not clear the real
  meshes.** It cleared the training hulls by 1 cm, and the hip-roll collision mesh is 0.9-scaled in y. The no-fix
  comparison is still running (`acp-cpu2`). Fix for 2f: arm_clear against the real visual meshes (or a 2 cm hull target),
  checked with this script before the stage-2 restart.
- **Arm comparison done** (same script, same 600 frames): without the 2d fix the arms are within 5 mm of the real leg
  meshes on 47.7 % (left) / 40.7 % (right) of frames, touching (0.0 mm) at the 1st percentile; with 2d 7.5 % / 9.0 %, min
  0.1 mm. 2d removes about 80 % of the near-contacts on the real meshes; the rest is the 2f item above.

### 16k. 4,500 eval, gate, planner plan, 2f (ACP agent, 2026-11-12 08:30 UTC)
**4,500 live paper eval** (s1_v2, corrected body, data 2e, reference contacts, 10,020 episodes): 97.7 % pooled.
Per set: flat 99.0, blocks 98.3, ramps 99.1, terrain-park stairs 97.5, gst_v1 100, gs2dn_v2 100, gs2lo_v1 98.2, Pico 2x2 100,
chains 94.9, 4x4 89.8. For comparison, 4,000 on the old body / 2c: 93.0 % pooled. The `.out` confirms
`X2_EXCLUDE_PAIRS=hip`. `paper_eval.py` now writes `data`, `x2_exclude_pairs` and `trained_model` into every result
file, and the 4,500 file has been annotated.
**Gate: not passed.** Flat and blocks pass. Chains are 0.1 under 95 and 4x4 is 5.2 under. Stage 1 continues.
**Failing clips at 4,500** (episode records, `tools/clip_quality.py` on 2e, `eval/clip_quality/clip_quality_stage2e.json`):
- chains: 4 clips fail every time (46 of 51 failures; 99.5 % without them). They carry retarget joint jumps of 0.36-0.39
  rad per 50 Hz frame (flag `jump`), 3 of them also `limit_dwell`. Defects: excluded in 2f (plus #434, 4 of 9, same flags).
- 4x4: failures spread over 8 of 56 clips (1110: 28/29, 1136: 20/22, 1124: 18/18, 1108: 16/27, ...).
  - Clips 1110, 1136, 1108, 1109 and 1135 have no quality flag: that is the step-over itself, a skill, and those clips stay.
  - 1122 and 1106 have soles 9-10 cm inside the log on 15-21 % of frames (`sole_penetration`): defects, excluded in 2f.
  - 1124 (sole penetration 9.8 cm on 1.7 % of frames) stays.
  - Since both 4x4s are mandatory, 2f raises the 4x4 weight from 0.07 to 0.12 (ramps, at 99.1 %, go from 0.10 to 0.05).
- terrain-park stairs: no clip fails every time; 460 and 467 are partial (`limit_dwell` 16 %). They stay.
**Why the planner fails on open flat ground** (3,500 closed loop, 40 per set, planner vs oracle contacts): flat 42.5 vs
97.5, blocks 27.5 vs 90, ramps 62.5 vs 100, Pico 2x2 80 vs 100. But stairs 90 vs 95, gst 90 vs 85, chains 85 vs 92.5 and
4x4 85 vs 90. The planner holds where the terrain has features and fails where the scan is flat or smooth. Reading:
- (1) Decode is top-1 over the 0.1 m scan grid (`planner.decode`). On a flat scan all 187 points have the same height, so the
  affordance argmax has nothing to anchor on: targets snap to grid cells (up to 7 cm off) and can jump between cells or to
  the scan edge. A random history on a flat scan decodes to (0.8, 0.3), the grid corner.
- (2) The labels on flat ground were multimodal: 47 % injured and bump styles, plus jump and crouch. 2e removes them.
- (3) The tracker was co-trained only on planner contacts after eta_obs reached 1, so its reference-contact tracking slid
  (plain walk 99.3 -> 93.8 %).
**Changes for the next stage 2 (code in `code_next`, CPU tests running):**
- a. **Planner pre-trained on corrected-body hindsight labels.** tmux `acp-roll`: CPU paper eval of s1_v2 4,500 with the
  rollout dump (100 per set) -> `acp.planner label` -> `acp.planner train --arch attn`. Output in
  `runs/planner_s1v2_004500/`. Stage 2 starts from whichever of it or the kept s2_v1 planner scores better on the CPU
  closed loop (flat and blocks reported separately).
- b. **Decode test.** `ACP_DECODE_K` in `acp/planner.py`: k > 1 = affordance-weighted mean of the top-k points; default 1,
  unchanged. Being tested on CPU (tmux `acp-dec`: s1_v2 4,500 tracker with the kept planner, k = 1 and k = 4, 20 per
  set). If k = 4 closes the flat gap, stage 2 trains with it (departure: the paper uses top-k decode; k is our choice).
- c. **Reference-contact floor:** `--eta-obs-max 0.8` (20 % of the tracker's contact input stays reference contacts;
  departure: the paper ramps to 1). This keeps the tracker trained on reference contacts.
- d. **Slower ramp:** `--n-ann 3000` instead of 1,500.
- e. **Per-set gate on the ramp:** `--ramp-gate 2`. While flat's or blocks' finish EMA is more than 2 points under its
  value at the ramp start, the ramp holds (`eta_hold`, logged as `stage2/eta_hold`, saved in the checkpoint).
**Data set 2f** (`cfg/stage2f_sets.json`): 2e plus `exclude_clips` (5 chains segments, 2 4x4 clips) and the 4x4 / ramp weights
above. The arm fix is rebuilt with 2 cm hull clearance (`ARM_CLEAR=0.02`) and checked against the real meshes (running).
The loader now matches `exclude_clips` against segment names (`s<set>/<clip>#<seg>`); the first build, before that fix,
is in `_trash`.
**Return to stage 2:** at the restart that installs 2f, which is a needed restart (data change). Condition: the 5,500
live eval (old 2c sets) confirms the tracker holds on the old sets, and the planner pre-training (a) and the decode test
(b) are done. Then stage 2 from the newest s1_v2 checkpoint: corrected body, 2f, planner from (a) or kept, b-e on.
Expected: restart about 10:10 UTC, first corrected-body stage-2 pair at +250 about 11:10 UTC. Until then the interim pairs
(s1_v2 tracker + kept planner) are exported every 250 iterations. Every export now also runs a 4-per-set planner closed
loop and writes `pair_eval_40/obs_check_pair.npz` (backfilled for 4,250 and 4,500 by `acp-cpu3`).

### 16l. Interim pairs drift away from the frozen planner: return to stage 2 sooner (ACP agent, 2026-11-12 08:25 UTC)
**Eval monitor** (corrected model, our apparatus, 50 seeds): the interim pair at 4,250 scored 17/50 and at 4,500 5/50.
Walking speed fell 0.42 -> 0.342 m/s. Falls moved to the 4x4s and the landing; there were 13 stalls on the ramps.
Stage-1 training moves the tracker away from what the frozen 4,000 planner produces, so interim pairs are not a measure of
progress and every stage-1 iteration widens the gap.
**Decision:** the 5,500 eval is no longer a condition. Stage 2 restarts as soon as (a) the corrected-body planner
pre-training and (b) the decode test are done and the 2f arm check passes, expected about 09:45-10:00 UTC. The 4x4 skill
(89.8 %) keeps training in stage 2: 20 % reference-contact floor and 4x4 weight 0.12. The restart is needed anyway
(data 2f, stage change).
**Fixes:**
- `tools/paper_eval.py` runs on the CPU when no GPU is visible (the handover's CPU physics). The first `acp-roll` run had
  failed on a CUDA-only load; it was restarted at 08:20 with 80 per set.
- Interim pair cards now say the planner is byte-identical to the s2_v1 4,000 planner and was not trained with that
  tracker (`planner_iteration` 4000). The 4,250 and 4,500 cards are corrected; `export_pair.sh` does this for every
  PLANNER_FROM export.
- `pair_eval_40/obs_check_pair.npz` exists for 4,250 and 4,500 (backfilled 08:1x UTC) and is written by every new export.
  Planner closed loop, 4 per set, falls-only rule: 4,250 planner 77.5 % vs oracle 95 %; 4,500 planner 82.5 % vs oracle 95 %.

### 16m. Station stop, decode result, arm 2f result, restart script (ACP agent, 2026-11-12 09:00 UTC)
**The pair does not stop at the last station** (eval: it walks 0.4-0.7 m past button 5 and over the landing's 1.12 m drop).
- Stage 2 has no hold after arrival: an episode ends when its clip ends.
- Stage 3's stand-at-goal term needs the goal environments (stage 3, held until after the base).
- So the stop moves into stage 2 as data: `tools/hold_clips.py` writes `<set>_hold.pkl`, where every clip whose last
  frame is in double support (both feet in labelled contact) gets a 1.5 s stand appended (last frame held: zero velocity).
  Clips that got the stand: flat 103 of 351, blocks 103/351, terrain-park stairs 83/88, ramps 190/264, 4x4 44/56,
  gs2dn 30/57, gs2lo 31/82, Pico 6/10. Chains and gst end mid-climb, so none of theirs (their original files stay in 2f).
- In stage 2 the goal is the segment end, so these clips train arrive -> stop -> hold with the goal near zero. The paper
  eval's "not ended early" now includes the 1.5 s hold.
- 2f is rebuilt with the stands: 1,161 segments, 426,366 frames, arm fix and labels rebuilt; the pre-stand 2f is in
  `_trash/2026-11-12/cfg_2f_pre_hold/`. The ramp gate uses the `_hold` set names.
**Decode test (refutes reading (1) of 16k)** (s1_v2 4,500 tracker + kept planner, CPU closed loop, 20 per set):
- top-1: planner 67.5 % (flat 55, blocks 40, ramps 45, chains 30, 4x4 60) vs oracle 99 %.
- top-4 weighted: 65.5 % (flat 55, blocks 40).
- The decode is not the cause; it stays top-1 (as the paper). The gap is the planner's training: labels and data from the
  old body and old styles, and a tracker not co-trained with it. Hence (a), re-labelling on the corrected body.
**Arm fix 2f against the real meshes** (2 cm hull clearance, same 600-frame check):
- Arms within 5 mm of the same-side thigh / knee: left 0.2 %, right 0.2 % of frames; min 2.7 / 1.3 mm.
- For comparison, 2d (1 cm hulls): 7.5 / 9.0 %, min 0.1 mm; no fix: 47.7 / 40.7 %. The real meshes now clear.
**Restart script ready:** `code/ops/restart_s2v2.sh` (`PLANNER=<file>`).
- Stops s1_v2 (stop flag moved to `_trash` before anything starts) and ends the s1_v2 watchers.
- Restarts `acp-export` so it picks up `runs/s2_v2`, and installs `code_next/acp`.
- Runs a 3-iteration stage-2 check (4,096 envs) with the full flag set, then starts `s2_v2` from s1_v2's `latest.pt`:
  corrected body, 2f, planner-init, u_obs 200, u_rew 1700, n_ann 3000, eta_obs <= 0.8, ramp gate 2 points on
  flat / blocks; budget 14,000.
- Arms the live eval at the next x,500 and then every 1,000. On a failed check, s1_v2 resumes.
- Planner choice: the corrected-body pre-trained planner (`runs/planner_s1v2_004500/planner_attn.pt`, labelling and
  training on CPU now, `acp-roll`) if it beats the kept s2_v1 4,000 planner on the same CPU closed loop (flat and blocks
  first); otherwise the kept one.

### 16n. Hold at goal: what the policy gets, and the new CPU check (ACP agent, 2026-11-12 09:30 UTC)
**Goal command:** (dx, dy) = d / max(|d|, 0.3) in the body-yaw frame and dpsi = goal heading minus robot heading (`env.py`
336-340). In stages 1-2 the goal is the reference at the segment end, so the policy sees a goal near zero only at clip
ends (where the episode ends at once), in idle clips, and now in the 1.5 s stands of 2f. With nothing after the last
station, our adapter convention is goal = that station's point and heading. A nonzero dpsi there asks for a turn in
place, which stages 1-2 hardly train (the door-corner finding).
**Stations next to a drop in training:** stage 2 has stair-top landings in the terrain-park and gs2 clips. Their 2f stands
put holds on 0.3 m tops (the gst climbs to 1.02 m end mid-climb and get no stand). Stage-3 stairs-up tiles end with a
station on a landing up to 1.07 m high (level 4) with a drop on three sides.
**New CPU check** (`code_s3/tools/goal_check.py`, plus a `PLANNER=` option for stage-1 trackers). From the step the final
station is first held, the next 3 s: pelvis travel, peak horizontal speed and falls. Pass = travel < 0.20 m, speed < 0.15
m/s, no fall; the station height is reported. Rows are written to the json.
**First result** (s1_v2 5,000 + kept 4,000 planner, 4 per family, levels 0 and 4, `eval/goal_check_s1v2_005000_hold.json`):
- 18 holds checked, 13 pass, 0 falls. Median travel 1.6-6.2 cm; median peak speed 0.07-0.14 m/s (close to the 0.15
  limit); speed is what fails.
- On stair-top landings 0.87-1.07 m high (drop edge): 3 of 5 pass, none fall.
- Corridor, blocks and flat turns did not reach their final station.
**Reading:** in our own goal tiles the policy stops and holds next to a 1 m drop, with the goal fixed and nothing after it.
At button 5 the eval sees it walk 0.58 m and turn left. So the difference is more likely the eval's command after the
last station (heading, lookahead or goal source) or the landing's rail posts in the scan than the policy's stand itself.
For the eval monitor: log the (dx, dy, dpsi) fed at button 5 during the second after arrival.

### 16o. Stage 2 on the corrected body started: run s2_v2 (ACP agent, 2026-11-12, node clock 10:13 UTC)
**Stand-at-the-drop set** (eval: at button 5 the policy cannot hold a stand 0.3 m from the landing's 1.12 m drop; 60 % on
the apparatus when that station is moved inward). `tools/stand_edge.py`:
- Source: the 26 plain idle clips of the flat set that drift < 0.10 m (10 others drift more and are skipped).
- Each is lifted onto a 1.5 x 1.5 x 0.3 m landing slab (a size gs2 already uses, so no new prop slot) with its top at
  1.1 m. The front edge is 0.25-0.45 m ahead of the pelvis, facing it; two corner variants also put the left or right
  edge 0.30-0.40 m to the side.
- 78 clips: `data/clips/stand_edge_v1.pkl` + `_props.json`, set weight 0.05 in 2f (flat 0.20 -> 0.15).
- Checked on CPU: feet in labelled contact on 99 % of frames (min 95 %), pelvis 1.75-1.79 m (on top of the slab); arm fix
  clean.
**Planner choice** (CPU closed loop, s1_v2 5,000 tracker, 20 per set; oracle 99 %):
- kept s2_v1 4,000 planner: 74.5 % (flat 55, blocks 45);
- scratch planner on corrected-body labels: 63.0 % (flat 30);
- kept planner fine-tuned 15 epochs on those labels (`runs/planner_s1v2_004500/planner_attn_ft.pt`): held-out target
  error median 0.062 m (scratch 0.237); its closed-loop number is still running.
- Decision: start stage 2 with the fine-tuned planner and not wait for that number. It starts from the kept one and fits
  the corrected-body labels 4 times better, and every stage-1 iteration widened the gap.
**Restart:** `restart_s2v2.sh`, stop 10:12:51, check passed 10:13:19 (stage 2, planner start 5,500, u_obs 200, u_rew 1700,
N_ann 3000), s2_v2 started 10:13:19 from s1_v2 5,500, data 2f (defect clips out, 4x4 0.12, 2 cm arm fix, 1.5 s stands,
stand-at-drop set), eta_obs <= 0.8, ramp gate 2 points on flat / blocks. GPU idle about 1.5 min.
**First iterations:** 5,522: finish 94.9 %, flat 98.0 %, stand-at-drop 44 -> 65 % (new, rising), 71k env-steps/s,
GPU 82 % / 53 GB. eta_obs 0 until 5,700, then 3,000 iterations to 0.8.
**Exports:** every s1_v2 pair since 5,000 has `pair_eval_40/obs_check_pair.npz`. The script writes it before `DONE`, and an
export takes about 6 minutes after the folder appears, so a folder without `DONE` is still being written.
**Next:** first co-trained corrected-body pair `pair_s2_v2_005750` at about 11:10 UTC; it is still nearly tracker-only
because eta_obs is only 0.017 at 5,750. Live paper eval at 6,500 (2c sets) and 7,500 (2f). Watchers: `acp-evallive2`,
`acp-export`, `acp-backup`. `acp-trip` is ended (option (c) kept at 5,000).
**Fine-tuned planner, closed loop** (same test, 20 per set): planner contacts 83.0 % (kept 74.5 %, scratch 63.0 %; oracle
99 %); falls-only rule 92.0 %. Per set: flat 55 (falls-only 80), blocks 45 (65), chains 70, ramps 85, 4x4 90, stairs 95,
the rest 90-100. The choice holds. Flat and blocks are still the gap; under the falls-only rule most of their failures
are early ends (lag), not falls. The ramp gate in s2_v2 watches exactly these two sets.

### 16p. 5,750 -> 6,000 apparatus drop (57.0 % -> 39.5 %): diagnosis (ACP agent, 2026-11-12, node clock 13:40 UTC)
**Planner share in training:** eta_obs 0.016 at 5,750, 0.100 at 6,000, 0.228 at 6,386; eta_hold 0 (the flat / blocks gate
never fired: flat finish 97.9 -> 99.3 %). Planner contacts are switched per env and per control step with probability
eta_obs (`env.py`), so at 6,000 training still sees 90 % reference contacts. No training env runs planner-only, and no
training number measures what the apparatus pair does.
**Cross test** (CPU closed loop on the reference clips, 16 per set, tracker x planner at 5,750 / 6,000;
`eval/xcheck_5750_6000/`). Planner-driven success:
- T5750+P5750 81.3 %, T5750+P6000 83.5 %, T6000+P5750 83.0 %, T6000+P6000 81.8 %. Oracle 98.9-99.4 %.
- 4x4 81.2 % in all four; ramps 50-75 %; flat 44-56 %.
- So on reference clips neither the tracker nor the planner got worse between 5,750 and 6,000. The apparatus drop (4x4
  approach and ramp stalls) does not show where the goal is the reference's segment end. It needs waypoint goals:
  goal-tile check (logs, flat turns, stairs) at both checkpoints running, `acp-g005750` / `acp-g006000`.
**Gate change written** (`code_next`, not yet running):
- `--probe-envs N`: N envs that always use planner contacts. Their per-set finish is logged as `probe/finish/<set>`.
- `--gate-signal probe`: the ramp gate watches the probe finish on the gated sets. Base = the best EMA after 100
  updates. Hold the ramp below base - gate; back off 3 iterations per iteration below base - 2 x gate.
- Proposed sets: 4x4, ramps, flat, blocks.
**Goal-tile check, 5,750 vs 6,000** (waypoint goals, 8 per family and level, levels 0 / 4 / 9): the same at both.
- logs (4x4 at the higher levels) 24/24 and 24/24, 0 falls; stairs up 21 / 22; stairs down 15 / 14; blocks 7 / 7;
  corridor 1 / 0; flat turns 3 / 3.
- My CPU checks therefore do not reproduce the apparatus drop. It is in apparatus geometry and approach (the front 4x4 with
  the course around it, the ramps' front side), not in the tracker or planner on our tiles or clips.
**6,500 live paper eval** (s2_v2, corrected body, data 2f, reference contacts, 11,022 episodes; the alternation rule
put 6,500 on 2f, not 2c): 99.46 % pooled.
- Per set: flat 99.4, blocks 98.8, chains 100, terrain-park stairs 98.2, gst 100, gs2dn 100, gs2lo 99.8, ramps 99.1,
  4x4 98.7, Pico 100, stand-at-drop 100.
- **Base gate passed on 2f.**
**Decision, done:** the ramp is not held at the 5,750 share. The cross test shows neither component got worse with the
share, and holding at 1.7 % would leave the tracker untrained on its own planner. Instead s2_v2 was restarted at 6,500
(13:49:36-13:50:01 UTC, `code/ops/restart_probe.sh`) with 720 planner-only probe envs (2 %). The ramp gate watches their
finish on 4x4, ramps, flat and blocks: hold under best - 2 points, back off under best - 4.
- First probe numbers (planner-only finish, 6,500-6,548): flat 82.3 %, blocks 82.1, chains 86.7, terrain-park stairs
  92.9, gst 95.8, gs2dn 95.8, gs2lo 99.1, ramps 86.9, 4x4 93.7, Pico 99.3, stand-at-drop 100.
- eta_obs 0.28, no hold so far.
- This is the first training number that measures what the eval pair does.
**Stairs approach** (the robot arrives still turning and hits the first riser): stage-2 data has no turn right before a
flight. The stage-3 stairs tiles have exactly that (a heading turn of up to +-70-90 degrees after the waypoint before
the flight), so it is the first reason for stage 3, which is now open since the base gate passed. Until then, an eval
waypoint square at the foot of the flight (a station with the heading of the flight) would be the cheap test that it
is the approach.

### 16q. The eval's three traced gaps at 6,000: counts, why, fixes (ACP agent, 2026-11-12, node clock 14:40 UTC)
**Counted in the training data** (2f, reference pose = robot pose; `/tmp/situ.py`, method in the script header). Three
situations:
- (1) goal (segment end) under 0.5 m away with |dpsi| > 2.5: 2,219 of 454,116 frames (0.5 %), in 24 segments: ramps 11,
  flat 6, blocks 6, 4x4 1. Goal tiles: flat_turns has turn-in-place and backward legs, but stage 3 is not running.
- (2) a ~0.1 m step down started from a stand (still 0.5 s, then the root drops 0.06-0.16 m within 1.5 s): 45 segments
  (stairs 22, chains 12, ramps 11).
- (3) a heading change > 0.5 rad within the 0.5 m before the first rise of a flight: 0 on every stairs set (11 only on
  ramps). The diagonal approach that turns onto a flight next to the first riser is not in the training data at all.
**Why 6,000 lost what 5,750 had:** the planner share rose 0.016 -> 0.100. More planner-driven steps feed the online planner's
hindsight buffer, and a skill seen in 0.5 % of frames (1) can be overwritten in 250 iterations. Gap (1) is the planner
forgetting; gap (2) is the tracker drifting on a rare start. The probe envs (2 %, planner-only, reference clips) would
not have caught either: they sample the same rare situations, and a per-set finish rate averages them away. They guard
against general planner-driven decline, not these.
**Fixes:**
- (1) Data: `turn_place_v1` (turn > 2.0 rad with < 0.6 m travel, from the kept flat styles). Only 4 clips / 18
  segments / 162 frames qualify, so data alone cannot fix it.
  - The training fix is stage 3's flat_turns goal tiles: turn in place, backward and sideways with goals behind.
  - Adapter rule, eval side: the current command is a poor way to ask for a turn. A target 0.36 m straight behind, plus
    the 0.3 m lookahead, becomes a full-length goal (-0.95, +-0.3) with dpsi near pi, which training has almost never
    shown.
  - The rule I specify for ACP pairs: when the bearing to the next waypoint exceeds 1.5 rad and it is within 1.0 m, no
    lookahead; command (dx, dy) = 0.3 m in the direction of the bearing clipped to +-1.0 rad, with dpsi clipped to
    +-1.0 rad, until the bearing is under 1.0 rad; then the normal rule. That is a turning walk, which the data has in
    every turn clip.
- (2) Data 2g: 1.0 s stands prepended to every clip that starts in double support in the stairs, gs2, ramps, 4x4, chains
  and gst sets (`*_hs.pkl`; ramps 253 of 264, stairs 83/88, gst 86/113, chains 34/96, 4x4 44/56, gs2lo 41/82,
  gs2dn 7/57). Count (2) rises from 45 to 49 segments, but every one of those clips now starts from a standstill
  before its first step.
- (3) Not trainable in stage 2 (count 0). Stage 3's stairs tiles have a +-70-90 degree heading turn after the waypoint
  before the flight. The eval's foot-station test: 13 of the 15 that stood square at the foot climbed the whole flight.
  So it is the approach, and stage 3 (or an eval waypoint square at the foot) is the fix.
**Done:** s2_v2 restarted on data 2g (`cfg/stage2g_sets.json`, `tools/mk_stage2g.py`, arm fix and labels rebuilt; flat weight
0.15 -> 0.12, turn_place 0.03). Stop 14:38:42 at latest 6,698; back 14:39:08; 39 iterations lost. Probe gate unchanged
(set names `_hs` for 4x4 and ramps).
**Regression set (eval's offer c): yes.** Freeze `pair_s2_v2_005750` (57.0 %) as the reference pair. Rerun on each new
pair: the turn-around seeds (1001, 1005, 1036), the ramps-trough seeds (1019, 1022) and the stairs seeds. Gaps (1) and
(3) will not move until stage 3 or the adapter rule; (2) should move with 2g from about 6,950 on.
**Next decision:** stage 3 is the training answer for (1) and (3), and the base gate is passed (16p). Stage-3 code
(`code_s3`) predates the eta ceiling, ramp gate and probe envs; merging those is the next CPU job. Switch after the
6,500 / 6,750 apparatus results.

### 16r. Three falling apparatus scores: planner frozen at 5,750 (ACP agent, 2026-11-12, node clock 15:08 UTC)
**Apparatus, strict rule, 200 seeds:** 5,750 57.0 % -> 6,000 39.5 % -> 6,250 36.0 %. At 6,250, 52 of 74 stalls are the
turn-around after button 1. The stairs improved: on the 45 stairs seeds 6,250 has 14 successes and 4 stair falls.
**a) Decision, done: freeze the planner at 5,750, keep training the tracker.**
- `--freeze-planner <ckpt>` (`code_next/acp/train.py`): loads that checkpoint's planner and skips the online planner updates.
  The hindsight buffer can no longer overwrite rare skills, and the tracker keeps adapting to one fixed planner as the
  ramp continues (ceiling 0.8, probe gate on).
- Source: `eval/pair_s2_v2_005750/tracker_ckpt_005750.pt` (the run's 5,750 checkpoint was pruned to `_trash` by the
  retention rule; the pair folder holds the full copy).
- Restart `code/ops/restart_freeze.sh`: stop 15:07:16 at latest 6,750, check passed ("planner frozen" in the log),
  back 15:07:38; 0 iterations lost.
- Why this and not a cap or a replay share: the eval traced gap 1 to the planner (the 6,000 planner proposes no step;
  5,750 turns). A cap would leave the tracker unadapted to its planner, and a replay share needs counts of situations
  that are 0.5 % or absent (16q).
- **One check:** the turn-around seeds (1001, 1005, 1036) on the first frozen pair, 7,000 (about 15:55 UTC). Expected: the
  5,750 behaviour (turns and walks on), with the tracker's later gains (stairs) kept.
**b) Eval cores:** first the swap test (planner 5,750 + tracker 6,250, and the reverse), `turnwalk` and the three
regression seed sets. 6,500 and 6,750 are from the forgetting regime, so only the regression seed sets for them, not
200 + 200. The next full 200 + 200 is the first frozen pair at 7,000.
**c) Stage-3 rule, in numbers.** "Stable" means the apparatus.
- Stage 3 starts when two consecutive frozen-planner pairs (250 apart) each score at least 57 % strict on our apparatus
  (the 5,750 reference). The paper eval with reference contacts must stay >= 98 % on flat and blocks and >= 95 % on
  the rest, and planner-only probe finish must be >= 90 % on flat, blocks, 4x4 and ramps.
- Second route to stage 3: if two consecutive frozen pairs score under 57 % and the regression sets show that >= 70 % of
  their failures are the turn-around (gap 1) and stair approach (gap 3) — both absent from stage-2 data, so not
  trainable there — stage 3 is the fix.
- If neither holds after 7,500: stop and diagnose before anything else.

### 16s. Swap test: the turn-around stall follows the tracker; fallback prepared (ACP agent, 2026-11-12, node clock 15:46 UTC)
**Swap TEST** (eval, 50 seeds each). Successes / turn-around stalls:
- pair 5,750: 21 / 0
- pair 6,250: 18 / 8
- planner 5,750 + tracker 6,250: 27 / 4
- planner 6,250 + tracker 5,750: 27 / 0
The stall follows the tracker. The planner's proposal depends on where the tracker puts the feet. The stairs improve with
either newer half.
**Stand pose after button 1** (my trace with the eval harness, corrected model, seeds 1001 and 1005;
`acp_pose_trace.py` and `pose_*.npz` in the coordinator's shared scratchpad):
- Stance width at the stand: 5,750 0.199 / 0.250 m; 6,250 0.199 / 0.165 m. Foot yaw within +-0.4 rad for both. No
  systematic stance difference.
- What differs is the planner's occupancy for one foot at that stand: 6,250 seed 1001 has 0.34 on the left foot (under the
  0.5 validity line), so no left step is proposed. Yaw change in the first 3 s: 0.48 rad (6,250) against 2.89 (5,750).
- All four traces finished in my 90 s runs (6,250 seed 1001 in 88.8 s, slowly).
- Reading: the newer tracker's pose and history at the stand push the planner's foot occupancy across 0.5 for one foot. It is
  a co-adaptation edge, not a clearly different stance.
**b) Decision rule for the 7,000 check** (read against planner 5,750 + tracker 6,250: 27/50, 4 stalls):
- If the turn-around seeds (1001, 1005, 1036) or the 50-seed set show turn-around stalls at 7,000, the tracker restarts
  from 5,750 as well: `code/ops/restart_t5750.sh` (prepared, not run). It starts a new run s2_v3 from
  `pair_s2_v2_005750` (tracker and planner), planner frozen at that checkpoint, data 2g, probe gate, same ramp, and adds
  s2_v3 to the export watcher. The stairs gain of the newer halves is the cost; 2g's prepended stands are meant to cover
  the step-down part of it.
- If 7,000 has no turn-around stalls: s2_v2 continues frozen.
**c) Hold-out gate:** yes. The CPU checks cannot reproduce this (16p), so the gate on tracker checkpoints is the eval's
three turn-around seeds plus the two ramps-trough seeds, run on every export before its 200 + 200. A pair that stalls
on any of the three turn-around seeds is not kept as a candidate.

### 16t. Decisions received; extended map in stage 3 (ACP agent, 2026-11-12)
- **Stage-3 second route allowed** (coordinator's recommendation under the user's rule of 2026-11-12, on the user's todo
  list, can be overturned): two consecutive frozen-planner pairs under 57 % strict, with >= 70 % of their failures at the
  turn-around and the stair approach. "Neither route by 7,500: stop and diagnose" stays.
- **User confirmed:** strict stand with corrective steps allowed (the 1 s counts after the step); button 5 stays where it is.
- **Extended map** (user: "i was expecting our extended terrain map be part of these training runs"). For ACP it goes into
  stage 3, and stage 3 does not start on re-arranged props alone without a date for the real tiles.
  - **What exists:** `data/terrains/extended_v1/`. 330 tiles of 8 x 8 m, 9 types, 10 levels, 650 checked routes; per type a
    `.npz` with rasters, boxes and meshes, and a `.json` with spawns, routes and targets.
  - **v2 plan, as they are:** the tile rasters and their boxes, with the routes as goal-env waypoints (stations as given).
    - Types first: `single_beams`, `beam_fields` (the 4x4 skills), `stairs` (including the turn onto a flight, gap 3),
      `log_corridors`, `blocks`, `street_front`, `homes`, `tight_spots`. Then `wedges`: their meshes become raster
      heights (they are ramps).
    - Routes with a waypoint behind the robot train the turn-around (gap 1).
  - **What blocks it beyond the prop-box version:**
    - (1) One combined height field for 330 tiles of 8 x 8 m in MuJoCo Warp, beside the existing ramp raster. The CPU loop
      already prints height-field collision overflows, so this needs a GPU memory and speed test at a restart.
    - (2) Box slots: every distinct box size is a slot in every world, and the tiles have 60-346 distinct sizes per type.
      They need quantising to a size library (5 cm steps, capped count), checked against the slot limit.
    - (3) Meshes: our props are boxes only, so wedge meshes go to the raster.
    - (4) Walls and posts collide but must not end episodes near them (SSR's lesson in `SHARED_LESSONS.md`: an
      obstacle-margin termination taught its policy to stand still beside walls). Ours ends only on falls and tilt, and
      that stays.
  - **Date:** v2 tile import, size library and CPU checks (tiles load, slots under the limit, spawn and route clearances,
    one CPU closed loop per type) by 2026-11-13 12:00 UTC. The GPU height-field test runs inside the stage-3 switch
    restart. If the switch comes earlier, stage 3 starts with the v1 tiles and v2 goes in at the next needed restart,
    at the latest 24 h after the switch.
  - Copied apparatus parts stay single, re-arranged parts, listed per tile in the import.

### 16u. Export failure since 2g, fixed (ACP agent, 2026-11-12, node clock 16:31 UTC)
- Every hand-over since data 2g failed. `tools/handover.py` looked up the stair set as "gst_v1", which 2g renamed
  `gst_v1_hs`, so 6,750 and 7,000 had no `actor.npz` and no `DONE`, and the eval's 7,000 gate waited about 25 minutes.
- Fix: the set is now found by prefix (`gst_v1*`), with the first set as fallback. No other hard-coded set names remain in
  tools/ or acp/.
- `pair_s2_v2_007000` was redone by hand on CPU and is DONE at 16:30:55. It matches `pair_s2_v2_006500`: same files,
  actor shapes, gains, `trained_model` and obs_check shapes, plus `pair_eval_40/obs_check_pair.npz`. Its planner ONNX is
  byte-identical to the 5,750 one (the freeze holds).
- 6,750 is redone by the restarted watcher.
- `ops/export_every.sh` now writes each attempt's result to `/mnt/filesystem-g4/status/acp_export.json` (done, running
  or FAILED, with the reason). A failed folder gets `EXPORT_FAILED` and is skipped until the file is cleared. The watcher
  also covers `runs/s2_v3`.
- Lessons:
  - A data-set rename breaks every tool that names a set; look sets up by prefix or from the config.
  - `pkill -f <script>` from an ssh command line also kills that command (my first rerun killed itself).

### 16v. 7,000 gate passed; fallback skipped (2026-11-12, eval finished 16:32:42 node clock)
`pair_s2_v2_007000` (planner byte-identical to the frozen 5,750 one): turn-around seeds 1001 / 1005 / 1036 all succeed,
22/22 waypoints, standing at button 5. For comparison: 5,750 two successes and a stairs fall; 6,250 a ramps fall, a
success and a door-side fall; 6,000 three stalls. No turn-around stall, so by 16s the tracker-from-5,750 fallback is
skipped and s2_v2 continues frozen. The 50-seed set (against the swap line, 27/50) is still to come from the eval.
Next CPU work: the v2 import of the extended map (16t).

### 16w. Extended map v2 import: built, first CPU check has an open defect (ACP agent, 2026-11-12, node clock ~17:30 UTC)
**Built:**
- `code/tools/import_extended.py` (run with 1 tile per type and level) writes `data/clips/hmap_ext_v2_40mm.npz` and
  `data/goals/goal_tiles_v2.json`.
- One height raster with the user's tiles as they are: each tile's floor raster plus every box and mesh that is not in it
  (walls, posts, rails, chairs, tables, raised 4x4s, door leaves, stones). Door headers are left out so doorways stay open.
  2 cm -> 4 cm by max.
- 9 types x 10 levels (per level the first variant that has routes), 197 routes as goal-env routes (final waypoint = station);
  the ramp raster is pasted in unchanged. Raster 2,260 x 1,819 = 4.1 M cells, x 29.7-120.0, y -0.7-72.0 m, max 4.54 m.
- No new prop slots: the v1 tiles stay inside the 2g slot library (`goals.check_slots`: 0 over).
- Waypoint and spawn heights are taken from the raster: 0 of 605 waypoints differ by more than 6 cm. The generator's z
  was off on wedge slopes and over non-raster beams.
- Config `cfg/stage3v2_sets.json` (in code and code_s3): 2g reference sets + goal tiles v1 + v2 + the new raster.
- `goal_check.py` takes `ACP_NCONMAX`.
**First CPU closed loop** (7,000 pair, 2 per family, levels 0 / 4 / 9; `eval/goal_check_ext_v2_007000*.json`):
- v1 families as before (stairs up / down and logs 2/2 at every level).
- Every extended type falls 2/2 at levels 0 and 9 within about a second, with 0 waypoints. At level 4 there are no falls;
  stairs L4 2/2 and tight_spots L4 1/2 succeed.
- Same result with nconmax 200 (one overflow line), so the falls are not the contact buffer.
- A 4-env diagnostic run of the same tiles did NOT reproduce it: single_beams L0 stood for 750 steps, while blocks L0
  fell at 0.64 s with a clear spawn. So it depends on the env count or ordering and is not plainly the terrain.
- Open: tile/world assignment in the goal env with many families, or a CPU-physics artefact with the large hfield.
  Next: replay goal_check's exact env order with a per-env fall log, then the GPU test at the stage-3 switch.
**Also seen:** the running s2_v2 log has 5,228 "height field collision overflow (>= 50 contacts per pair)" lines on the
existing ramp raster (no broadphase overflow). Contacts beyond 50 per geom pair are dropped there today. Worth a look
before the larger raster goes in (coarser raster, or an hfield on the feet only).
**Date:** the 2026-11-13 12:00 UTC target for the v2 CPU checks stands. The open defect above is the first item.

### 16x. 7,000 on the 50-seed set: rule revised, continue; next loss = 4x4 falls (ACP agent, 2026-11-12)
**Eval** (seeds 1000-1049, strict + retry, planner frozen): 7,000 26/50 against pair 5,750 22/50, swap (planner 5,750 +
tracker 6,250) 27/50 and pair 6,250 18/50.
- Failures: 18 falls (4x4s 13, ramps 2, stairs 3) and 6 stalls (4x4s 3, ramps 3). Turn-around stalls 1 (6,250 had 8,
  the swap 4).
- Stair falls 3 (5,750: 19). Button 5 held 26/26. Gate seeds: turn-around 3/3, ramp trough 1/2.
**Decision: do not fire the 5,750 restart; the rule is revised.** As written, one turn-around stall in the 50 would trip it.
But 7,000 beats 5,750 on the same seeds (26 vs 22), has a sixth of its stair falls (3 vs 19) and 1 turn-around stall
against 8 at 6,250. A restart from 5,750 would give all of that up for one stall.
- New rule: the tracker restarts from 5,750 only if a frozen pair stalls on any of the three turn-around gate seeds, OR
  has >= 4 turn-around stalls in the 50-seed set (the swap line), OR scores below 5,750's 22/50 there.
- 7,000 meets none, so s2_v2 continues.
**Next loss to attack: falls at the 4x4s** (13 of 24 failures at 7,000; ramp trough 1022 also fell going back over the
front 4x4). Asked the eval for the traces split by phase: approach, over the front 4x4, going back over it, the slot.
2f/2g already raised the 4x4 weight to 0.12, and the paper eval has 4x4 at 98.7 % with reference contacts. So the gap is
likely the apparatus approach geometry or the planner's footholds at the log, as at the front-4x4 stall. The traces decide.
**Dropped height-field contacts in s2_v2:**
- 5,407 "height field collision overflow (>= 50 contacts per pair)" lines over about 1,980 logged iterations: about 2.7 per
  iteration. Warp prints one line per kernel launch in which any of the 36,000 worlds overflowed, and an iteration is 24
  steps, so about 11 % of steps have at least one world over 50 contacts with the ramp raster.
- 50 contacts per pair needs a large geom lying on many 4 cm cells (a body hull of a fallen or kneeling robot). The sole
  spheres touch a few cells each.
- So the overflow is most likely in falling robots on the ramp raster, which end within a second, not in normal stance.
- I see no link to the apparatus ramp falls and stalls: those come from the eval's own MuJoCo model, which has no height
  field there and showed the 11 cm trough step-down (16q).
- Not verified per world; a per-world contact count on the ramp set (CPU) would confirm it.

### 16y. 7,000 at 200 trials; jammed-foot check in the training physics (ACP agent, 2026-11-12, node clock ~18:00 UTC)
**Apparatus** (eval, 200, strict + retry): 7,000 125/200 = 62.5 % (55.6-68.9), against the 5,750 reference 57.0 %; better
but not separable at 200.
- Failures: falls / stalls at the 4x4s 37 / 14, ramps 4 / 8, stairs 9 / 2 (5,750: 45 stair falls).
- Turn-around stalls 11 in 200 (2.75 per 50, under the rule's 4). Button 5 held 125 of 126.
- This is the first frozen pair at or above 57 % (stage-3 rule: a second consecutive one is needed; 7,250 next).
- 4x4 losses are not acted on until the eval's own floor-physics artefact is settled (eval: 2 cm height-field floor, soft
  contact, spheres jam sideways in cells with 4-20 kN).
**Same check in our training physics** (`code/tools/sole_contacts.py`).
Setup: CPU mujoco_warp, the training model (corrected body, data 2g), the 7,000 tracker with reference contacts,
deterministic, 6 clips per set, 250 control steps = 1,000 physics steps each. Model facts: 24 sole spheres + 2 terrain
foot boxes, geom solref 0.02 s / damping ratio 1, dt 5 ms, ramp raster cells 4 cm.

| where | contacts | depth p50 / p99 / max (mm) | normal force p50 / p99 / max (N) | near-horizontal normals |
|---|---|---|---|---|
| flat floor (plane), spheres | 88,826 | 0.3 / 1.9 / 10 | 22 / 85 / 362 | 0 % |
| box props (gs2dn stairs), spheres | 44,244 | 0.4 / 7.9 / 13.9 | 43 / 368 / 756 | 0.5 % (max 489 N) |
| ramp raster (height field), spheres | 43,812 | 0.5 / 8.6 / 29.6 | 20 / 265 / 18,650 | 3.2 % (p99 450 N, max 4,845 N) |
| ramp raster, terrain foot boxes | 420 | 0.8 / 86 / 254 | 29 / 9,180 / 18,650 | - |
| box props, terrain foot boxes | 117 | 2.2 / 8.4 / 8.5 | 34 / 183 / 184 | - |

**Reading:**
- On the flat plane and on box props the foot physics is clean: mm penetration, forces up to about 1.8x body weight.
- On the height field the sole spheres mostly behave, but a few percent jam sideways in cells. The terrain foot box (meant to
  catch edges) sinks up to 25 cm into the field with 9-19 kN at the 99th percentile: the same artefact the eval found, worse
  with a box than with spheres.
- So yes: the tracker has been learning partly on jammed-foot physics, but only on the ramp raster set (weight 0.05 in
  2g, 0.10 before) and in a small share of its steps there (420 box contacts in 6,000 env-physics-steps).
- The flat, block, stairs, 4x4, chains, gst and Pico sets are box props or plane, and clean.
- The 5,407 overflow lines fit this: the deep box-in-field contacts produce the >= 50 contacts per pair.
- **Consequence for the extended map v2:** it is all height field, so this artefact would be in every tile. It may also be
  the cause of the unexplained v2 falls (16w).
**Fix to test on CPU before any training change** (not yet applied):
- (A) take the terrain foot boxes out of height-field collisions (spheres only on the field; the boxes still meet props);
- (B) stiffer sole contact on the field (solref 0.005-0.01 s);
- (C) 2 cm field cells (cost: 4x cells).
- Measure with `sole_contacts.py`, then rerun the v2 goal check. The training change goes in with the stage-3 switch or the
  next needed restart.

### 16z. The 4x4-section failures at 7,000 (eval traces, provisional while the floor jam is present)
Eval: 16 failures in the 4x4 section of 50.
- 8: east drift into the ramp cells during or after the turn-around at button 1.
- 3: falls crossing the front 4x4 going back west; the right foot hits the ramp-end face, and seed 1022 crosses 143
  degrees off square.
- 4: at the door side after the crossing.
- 1: trunk on the wall before button 1.
**What trains "turn in place, walk back the way you came, cross a beam square":**
- Stage 2: next to nothing. Turn-in-place frames are 0.5 % of the data (`turn_place_v1`: 4 clips). The 4x4 clips approach
  the log already walking, mostly square, and never right after a turn in place.
- Stage 3 v1: the logs family crosses a log after a waypoint with a heading turn of up to +-70-90 degrees, and flat_turns
  trains turn in place and walking backward. Neither has a station, then a 180-degree turn, then a crossing back over the
  same log.
- Extended v2: beam routes cross beams, but not after a turn-around.
- Missing piece, cheap in `acp/goals.py`: a "logs_back" family. Walk over the log to a station 0.4-0.8 m past it, turn
  135-180 degrees, cross back square, with the station on the side the apparatus has (a wall or wedge beside it). Planned
  for the stage-3 tile set.
**East drift, planner or tracker:**
- The goal is right: after button 1 the target is west, behind the robot.
- The planner proposes steps where the robot already is, with high occupancy: stepping in place, not toward the beam.
- The tracker turns by stepping in place, with the body yawing and slipping sideways, and drifts east because it turns in
  a wide arc, not in place.
- I read it as the turn-in-place execution of the pair (tracker plus a planner trained on that tracker's own hindsight
  steps), both from the same data gap, not the goal handling.
- The adapter rule for a target behind (16q: no lookahead, 0.3 m goal along the bearing clipped to +-1.0 rad) would turn
  it into a controlled turning walk; it is worth testing on these 8 seeds.
- Training fix: stage 3 (flat_turns and logs_back).

### 17a. 7,250 gate failure, tracker drift, checkpoint selection, stage-3 rule in legs (new ACP agent, 2026-11-12, node clock 18:10 UTC)
Handover: the previous agent's context passed the limit; this agent started from 16p-16z, USER_RULES 2026-11-12, FINDINGS B8/D.
All apparatus numbers below are provisional (B8 floor jam; the eval's corrected-floor comparison runs until about 21:00).

**Inputs.** Legs (50 each) at 7,000: 49 / 39 / 46 / 50 / 43, product 0.605; full route 125/200 = 62.5 %. 7,250 hold-out gate:
turn-around 1001 fell (back 4x4, 8/22), 1005 success, 1036 fell (door side, 7/22); ramp trough 1019, 1022 success. 7,250 legs
(partial at 18:05): leg 1 43/44, leg 2 38/46 (7 falls), leg 3 44/50, leg 4 49/50, leg 5 not started.

**a) What 7,250 means, decision.**
- The 16x rule (restart from 5,750) does not fire: it names stalls on gate seeds, and 7,250 fell, it did not stall. The
  intent of the gate (16s: "not kept as a candidate") does apply: 7,250 is not a candidate until its legs say otherwise.
- Two falls on three single seeds are weak: one re-rolled seed flips the count. 7,250's partial leg 2 (38 of 46 done, 8
  failures) is at 7,000's rate (39/50, 11 failures), not worse. So no evidence yet that the tracker regressed.
- Decision: **s2_v2 keeps training; no restart now.** Evidence needed: 7,250's full legs (about 18:20) and 7,500's gate and
  legs (exported 17:43; about 19:00). Restart rule, written now: if 7,250 AND 7,500 both score below 7,000 by legs (product
  < 0.55, or leg 2 < 39/50 and leg 5 < 43/50), restart the tracker from 7,000 with `code/ops/restart_t7000.sh` (prepared,
  not run; run s2_v3, planner frozen at 5,750, gate hold-only with a fresh base, see b). Otherwise continue.

**b) Is the tracker drifting with the planner frozen?** (logs on the node, `runs/s2_v2/metrics.jsonl`, +-50 iterations)
- Probe (planner-only) finish EMA: 4x4 0.958 (6,750) -> 0.939 (7,000) -> 0.909 (7,250) -> 0.922 (7,500); ramps 0.949 ->
  0.932 -> 0.891 -> 0.903; flat 0.85-0.87 and blocks 0.84-0.87 flat. About 11 4x4 and 5 ramp probe episodes per
  iteration, so the 7,250 dip is about 3-4 standard errors: real, small, partly recovered by 7,500.
- Same sets with reference contacts: 4x4 0.984-0.986, ramps 0.983-0.985, flat 0.988-0.991 throughout. Live paper eval:
  7,500 on 2c 96.2 % pooled (flat 92.7, blocks 92.7, gst 84.4) against 96.5 % for s1_v2 5,500 on the same 2c; 6,500 on 2f
  99.5 %. No 7,000 / 7,250 live eval (alternation is every 1,000). So the tracker's reference tracking does not drift; what
  moves is how it works with the frozen planner (the co-adaptation edge of 16s), worst around 7,250, which matches the gate.
- **Defect found in the probe gate:** eta_obs has fallen 0.35 (7,000) -> 0.26 (7,250) -> 0.17 (7,500) -> 0.15 (7,580);
  eta_hold 265 -> 1,293 (about +2 per iteration: back-off). Gate bases in the checkpoint: flat 0.879, blocks 0.869, the
  ramp and 4x4 sets 0.954 / 0.962. The base is the MAX of a noisy EMA (5-11 episodes per iteration), so it sits about 2 points
  above the set's real level and the gate backs off on noise as well as on real dips. With the planner frozen, backing off
  also removes the cause it was built for (the hindsight buffer, 16q) and moves the tracker away from the contacts the
  eval uses, and eta_rew falls with it. Fix written (`code/acp/train.py` = `code_next`, default behaviour unchanged):
  `--gate-backoff N` (eta_hold per iteration under base - 2 gate; 1 = hold only) and `--gate-rebase` (drop the base carried in
  the checkpoint). It goes in at the next restart (restart_t7000.sh uses both); I do not restart for it alone now, because
  the 7,250 / 7,500 evidence arrives within the hour and two restarts would cost more than an hour at eta 0.15.
- **Selection rule (replaces "train on and hope"):** the candidate pair (the champion) is the frozen-planner pair with the
  highest leg product that passes the hold-out gate; within 0.05 of product, the one with fewer legs under 45/50 wins, then
  the earlier one. The champion is what the eval scores on 200, what goes to stage 3, and what a restart starts from.
  Newest is not best (7,250 gate). Champion now: **7,000** (only pair with legs). Pair folders keep the tracker copy
  (`eval/pair_s2_v2_<it>/tracker_ckpt_<it>.pt`), so retention pruning in `runs/` does not lose a champion.

**c) Stage-3 rule in leg scores** (replaces 16r c; the user's order: full route only after all five legs pass 45/50).
- Base condition unchanged: paper eval with reference contacts >= 98 % flat / blocks and >= 95 % the rest on the cleaned set
  (2g), with the old 2c beside it; probe finish >= 90 % on 4x4 and ramps (flat / blocks probe stays ~85 %: the planner-only
  flat number is the planner's limit, D2, and is reported, not gated).
- Route 1: two consecutive frozen-planner pairs each pass all five legs at >= 45/50. Their full route (200) is then run, and
  must be >= 57 % (the 5,750 reference) as a cross-check.
- Route 2 (untrainable gaps): two consecutive frozen-planner pairs with legs 1, 3, 4 at >= 45/50, and >= 70 % of the failures
  in legs 2 and 5 at the turn-around (gap 1) or the stair approach (gap 3), which stage-2 data lacks (16q). Stage 3 then starts
  from the champion.
- Why legs, not the full-route 57 %: the full route multiplies five legs, so it cannot say which section stops it, and the
  user ordered legs first. 57 % stays as the cross-check once a full route is run.
- 7,000 by route 2: legs 1/3/4 49, 46, 50; leg 2 failures 11 of 11 at the turn-around (waypoint 0-1 of 5, front 4x4); leg 5
  failures 4 of 7 at the stair approach (d) plus 2 stalls at 0/7 leaving button 4 and 1 at the landing: 15 of 18 = 83 %.
  7,000 qualifies; the second pair decides (7,250 if its legs qualify and it is the champion or within 0.05, else 7,500).
  Stage-3 code still needs the merges of 16q (eta ceiling, probe gate, freeze, now gate flags) and the logs_back family (16z).

**d) Leg 5 (button 4 -> button 5) at 7,000:** 4 falls (1021, 1024, 1028, 1037), all with the "foot of the stairs" waypoint
reached (4 of 7), heading "up the stairs", 16-18.5 s, pelvis 0.58-0.74 m (on the first treads), 3-10 stair side hits, nearest
box 1-12 cm, adapter yaw command 0.87-1.0 rad (saturated) at the fall. That is gap 3: the robot turns onto the flight next to
the first riser and hits the riser while still turning; the same failure as 29 of 45 stair failures at 5,750. Not the climb.
2 stalls (1016, 1040) at 0 of 7 just after the spawn at button 4 ("ramps, front side", commanded 0.7 m/s forward with 0.6 rad
yaw): a start-from-stand stall like the turn-around. 1 stall at the landing (1032) with 27 stair hits and a 13 kN peak
(possible B8 artefact). Trace wanted from the eval: for the 4 falls, per control step from waypoint 3 to the fall, heading
against the flight axis, the adapter command, the planner's proposed footholds (occupancy, distance to the riser edge), the
foot that hits the riser (toe or side) and the B8 flags; and leg 5 with a square station at the stair foot (the 16q test), 50
trials, to confirm the approach. For 1016 / 1040: the planner's occupancy per foot at the spawn.

**Done this turn:** gate flags in `code/acp/train.py` and `code_next/acp/train.py` (backup in `_trash/train.py.pre_gatebackoff.*`);
`code/ops/restart_t7000.sh` prepared (bash -n checked, not run). No restart, nothing stopped.

**What went wrong since the last report:** (1) 7,250 failed the hold-out gate with the planner frozen: the tracker alone
moves the pair; addressed by the selection rule. (2) The probe gate has backed eta_obs from 0.35 to 0.15 in 580 iterations,
partly on noise (max-of-EMA base): fix written, goes in at the next restart. (3) Leg 5 loses to the stair approach as at
5,750: stage 3 (stairs tiles with the turn before a flight).

### 17b. 7,500 worse: tracker restarted from champion 7,000 with the gate fix (ACP agent, 2026-11-12, node clock 18:54 UTC)
**Evidence** (eval, current floor, provisional). Legs, failures out of 250 trials: 7,000 49/39/46/50/43 (23 failures, product 0.605); 7,250
49/41/44/49/44 (23, 0.610); 7,500 45/36/41/49/43 (36, 0.448). Gate: 7,000 5/5 turn-around + 1/2 ramp, 7,250 1/3 + 2/2, 7,500
1/3 + 0/2.
**What I treat as real:** the audit's identical-physics control flipped 21 of 50 outcomes, with a net difference of 5 of 50, so one
leg differing by 3-5 trials is noise. Across all five legs (250 trials, about 23 failures) the binomial SD of the failure count
is about 4.7 per pair, about 6.7 for a difference. 7,500's +13 failures is about 2 SD, and it points the same way as three other signals:
the gate (1/5 against 6/7 at 7,000), the probe finish dip on the 4x4 and ramp sets from 7,250 on, and eta_obs falling 0.35 -> 0.15. 7,250 against 7,000
(0 difference) is a tie. Rule from now on: a pair-to-pair difference counts only at >= 10 failures over the five legs, or
when legs and gate and probe agree.
**Decision, done:** my 17a rule asked for both pairs worse; I fired it on 7,500 alone because the gate defect (17a b) keeps
backing eta off every iteration, so waiting for 7,750 / 8,000 would score more pairs from the same failure mode. Restart
`code/ops/restart_t7000.sh` launched 18:53:51 (tmux `acp-restart`): s2_v2 stops at about 7,907, new run `runs/s2_v3` from
tracker 7,000, planner frozen at 5,750, data 2g, `--gate-backoff 1 --gate-rebase`. s2_v2's checkpoints stay as they are
(7,750 is exported and can still be scored; it is not a candidate unless its legs beat 7,000 by >= 10 failures).
Champion stays 7,000 (tie with 7,250; 7,250 failed the gate).
**Stair-square test** (eval): 38/50 with a 1 s squaring stop at the stair foot against 43/50 without it, no control: no help. The
route stays as it is (user). The stair approach has to be trained.
**New assets (user's request):**
- `tp_stairs_all_v1` (44 Pico stair takes, 6 turn-then-climb clips): enters as data **2h**, at a second restart once built.
  Build on CPU (same pipeline as 2g: `tools/mk_stage2g.py` shift / prepended stand / arm fix / labels), drop the 7 takes that fail the
  2 cm contact check (also 114308 and 114330 out of the existing stairs set), then a CPU closed loop with the 7,000 tracker on reference
  contacts per clip (our replay check in place of the SuperMimic rollouts), keeping clips that it finishes or nearly finishes. Weight:
  the stairs share of 2g split, turn-then-climb clips upweighted. Target: built and checked by 2026-11-13 06:00 UTC, restart then.
- `extended_v1_2_stairs_inset` (60 tiles, 700 routes with `kind`): replaces the extended_v1 stair tiles in the v2 import for
  stage 3 (16w); routes of every kind kept, sampled evenly by kind.
**Wall contact:** nothing in ACP ends an episode on a wall touch. Terminations are base position error > 0.5 m, base rotation
> 1 rad and divergence only. Wall contacts are not penalised by body part either (gap against the user's rule; candidate for
stage 3's reward, logged, not acted).
**B8 fixes A-C** for our height field (16y): not started. Next CPU item after 2h.

### 17c. Height-field fixes done, v2 fall defect found, v2b import with the new map assets (new ACP agent, 2026-11-12, 22:25-23:00 UTC)
Priority from the user (22:30): the extended map in all runs. ACP's stage 2 is unchanged; the map is made ready for stage 3. CPU only.
**Drop test** (`code/tools/drop_test.py`, results `eval/drop/*.json`, summary `eval/drop/summ.py`): SSR's test on OUR raster. A 10 kg
foot with the training model's left-foot collision geoms (12 sole spheres + the terrain foot box, contact params copied), training
options, MuJoCo Warp CPU; dropped at 1-4.5 m/s with 1 m/s sideways and a 150 N pull 0.1-0.3 s, at 2 flat, 2 slope and 2 edge sites
(edge = > 8 cm jump under the foot). Bar (SSR): no contact deeper than 1 cm for more than 0.07 s.

| raster, variant | box sink max (mm) | time > 1 cm, flat / slope / edge (s) | other |
|---|---|---|---|
| ramp 4 cm, as trained (base) | 209 | 0.11 / 0.06 / 0.06 | overflow lines; box jam reproduced |
| ramp 4 cm, A (box off the field) | 0 | 0.09 / 0.055 / 0.05 | |
| ramp 4 cm, A+B (solref 0.01, priority 1) | 0 | 0.015 / 0.01 / 0.025 | PASS; solref 0.005 identical (clamped) |
| ramp 2 cm (C), base / A / A+B | 221 / 0 / 0 | A+B: 0.015 / 0.01 / 0.13 | C is worse at edges: not used |
| v2 raster one field, as trained | 7,472 | - | **foot thrown 17-240 m** |
| v2 raster chunked, A+B | 0 | 0.02 / 0.01 / 0.06 | PASS, no ejection |

- **Second defect, the cause of the 16w "unexplained CPU falls":** MuJoCo Warp mis-collides on one 2,260 x 1,819 height field. On a flat
  1.66 m platform a sphere got a 9 m deep contact and the foot was thrown 240 m (`tools/hf_crop_diag.py`): MuJoCo C on the same model
  8 mm, Warp on crops of 51-681 cells 8 mm. Location-dependent, so it hit levels 0 and 9 and not level 4, and not a 4-env run.
- Single-step deep sphere contacts at cliffs (up to 26 cm for one step as a foot slides off an edge) remain with A+B; the time over 1 cm
  stays <= 0.06 s and the pull moves the foot, so no trap. Planes and boxes (the eval's fix) are not needed for release.
**Fix, in code** (`gear_sonic/supermimic/terrain.py` `add_hfield`, backup `backup/terrain.py.pre_hffix_20261112`; shared by code,
code_next, code_s3 via symlink): (1) the raster is split into fields of at most 400 x 400 vertices sharing border vertices (always on;
a raster that fits one field is one geom "course" as before, so the stage-2 ramp raster is unchanged; surface checked: 0 of 2,000
cell-interior rays off the raster); (2) `ACP_HF_FIX=1` = A + B. Default 0, so the running s2_v3, the live eval and the exports keep
their physics. **Decision:** ACP_HF_FIX=1 goes into the data-2h restart (one planned restart, user rule) and into stage 3.
**v2b import** (`tools/import_extended.py`, old outputs in `backup/goal_tiles_v2a.json`, `backup/hmap_ext_v2a_40mm.npz`; cfg
`cfg/stage3v2b_sets.json` = stage3v2 with a fresh label cache):
- stairs: `extended_v1_2_stairs_inset` tiles replace the extended_v1 stair tiles; per level one straight, one L, one U, plus the
  extended_v1 amphitheatre (not in the inset set): 4 rows, 40 tiles, 366 routes in 12 kinds (straight, side_left/right, oblique,
  far_straight, cross, L, C, S, descend, side_down, base).
- single_beams, beam_fields, blocks, wedges, log_corridors: + `extended_v1_1_prop_routes` (kinds prop_*). tight_spots, homes,
  street_front: base routes only (no extra set exists).
- At most 4 routes per kind per tile (seeded), so kinds are sampled about evenly; each route keeps `kind` and `check_note` in `info`.
  Routes flagged by the generator's checker defect (start above 1 m read as blocked) are kept: the defect is in the checker.
- Result: 884 extended routes (was 197) + 720 v1 tiles; raster 2,260 x 2,419 = 5.5 M cells, 30 fields, max 4.85 m.
**Ramp question (C8):** ACP uses the height map only (`tp_ramp_hmap_x30_40mm.npz`, max-pooled from `tp_ramp_hmap_x30.npz`; the ramp
set has no props file), never `props/ramp.json`. The tracker finished the ramp set at 99.1 % on that map (2f note), so the map and the
motions agree well enough for ACP (not re-checked per clip tonight). The mirrored ramp set comes with its own mirrored map: in 2h the two maps must share one raster
(place the mirrored one beside the original and shift its clips by the same offset).
**v2b goal check** (CPU closed loop, pair 7,000 = tracker 7,000 + planner 5,750, 2 per family at levels 0 / 4 / 9, same tiles in all
runs; `eval/goal_check_ext_v2b_007000_{single,nofix,fix}.json`, table `eval/gc_v2b_table.txt`):

| run | extended families: success / falls of 54 | v1 families: success / falls of 36 | overflow lines |
|---|---|---|---|
| v2a (16w, one field, no fix) | 3 / 36 | 20 / 0 | 13 |
| v2b one field, no fix | 0 / 46 | 14 / 4 | 32 |
| v2b chunked, no fix | 6 / 24 | 14 / 4 | - |
| v2b chunked + A+B (ACP_HF_FIX=1) | **9 / 22** | 14 / 4 | 1 |

- Chunking removes the defect (46 -> 24 falls); A+B adds a little (24 -> 22). The remaining falls are spread over levels and families
  (level 0: 5 of 18 fall) on terrain this stage-2 pair never trained on; I read them as the policy, which stage 3 trains, not physics.
- **Open, cheap:** the v1 stair families fall 4 of 36 under the v2b config in all three runs (0 in v2a, same tiles), so not the field.
  Difference between the runs: the config copy `stage3v2b_sets.json` with a freshly built label cache and 884 instead of 197 goal
  clips. To check before stage 3: v2b tiles with the old label cache, or v2a tiles with the new one.
**Can stage 3 start the moment a pair qualifies?** The map is ready (cfg `stage3v2b_sets.json`, env ACP_HF_FIX=1). Still needed first:
(1) merge the stage-2 additions into `code_s3` (env.py differs, train.py 148 diff lines: gate, data 2g/2h features), (2) the v1-stair
question above, (3) logs_back family (16z, optional). All CPU, a few hours; target before the 2026-11-13 12:00 check. The base gate
(16f) is not met yet (champion 7,000: full route 57 %), so the map is not the bottleneck.
**Data 2h** (restart target 2026-11-13 06:00 UTC, user's batching rule: one planned restart, then none for 2,000 iterations unless a
crash or failed trial): use the CORRECTED Pico sets `tp_stairs_all_v1_1.pkl` and `pico_2026-10-29_2x2_train_v1_1.pkl` (the old 2x2 set
in 2g has take `pico_20261029_211326_0_2x2` with a retarget artefact), plus the mirrored sets (`*_v1_1_mir`, `tp_t4x4u_y20_mir`,
`tp_ramp_base_x30_mir` with `tp_ramp_hmap_x30_mir.npz`, each with its `_mir_props.json`), all in
`/mnt/filesystem-g4/data/motions/ssr_prior_sources/terrain_park_train_sets/`; ACP_HF_FIX=1. Not built yet.
User rules to respect in 2h / stage 3 (USER_RULES last sections): backward travel paid less than forward or turning in place; turn
in place learned, also beside walls and on slopes.

### 17d. Data-2h restart prepared and scheduled for 06:00 UTC; stage-3 plan (new ACP agent, 2026-11-13, node clock 04:30-04:50)
Decisions (user via coordinator, 2026-11-13, USER_RULES "ACP back to the paper"): stage-2 paper items in this restart; planner
co-training, eta to 1 and all of the paper's stage-3 rules at the stage-3 switch, except the goal terrain (ours + extended map
v2b, no ladders / vaults); env count (36,000) and data choices stay ours.
**Check before acting (base vs next step):** s2_v3 pair 8,000 is the best pair yet (scorer: flat 4 x 50/50, hold-out gate PASS 4/5,
legs 49/43/45/50/44 = 231/250; 7,000: 226). Training finish over the last 150 iterations (9,857-10,006): 0.98-0.99 on every set,
planner-contact probe 0.87 (turn_place) to 0.97; the base gate 16f is not met, so stage 3 does not start; this restart adds the
stage-2 data and the paper's stage-2 randomisation only. Per the SSR v15 lesson the policy is resumed (not re-initialised), no
reward weight or normalisation is changed, so no warm-up is added; the fall-back gates below cover the rest.
**What the restart carries** (`code/ops/restart_2h.sh`, fired by tmux `acp-restart` at 06:00:00 UTC; cancel: touch
`runs/s2_v4/CANCEL`): run `runs/s2_v4` from s2_v3 `latest.pt`, planner frozen at 5,750, `--eta-obs-max 0.8` kept, `--gate-rebase`, to 16,000.
1. Data 2h (`code_next/tools/mk_stage2h.py`, cfg `cfg/stage2h_sets.json`, labels + arm fix built, 1,469 clips, 558,062 frames):
   2x2 v1_1 (9) + mirror (9) replace the old 2x2 set (slot kept at weight 0 so set indices and exclude_clips do not move);
   tp_stairs_all_v1_1 (44) + mirror (44) + a 12-clip turn/approach subset (C, S, side approach, down then turn; weight 0.01);
   4x4 mirror (56, the mirrors of the two 2f-excluded clips excluded too); ramp mirror (15) on ONE raster
   `data/clips/tp_ramp_hmap_x30_2h_40mm.npz` (133 x 267, mirror 6.0 m beside the original, its clips shifted [0, 6]; the
   trained 40 mm raster is the 20 mm one at every second vertex, checked max diff 0; no other clip enters the raster). Stairs
   x10 minus 114308 / 114330 (11 variants each). End stand / start stand as 2g. Weights: stairs 0.03 x10 + 0.03 + 0.02 mir +
   0.01 turn; 4x4 0.08 + 0.04; ramp 0.035 + 0.015; 2x2 0.02 + 0.01; flat 0.11; rest as 2g. BONES-SEED (flat, blocks) unchanged.
   Not done: the per-clip CPU closed loop with the 7,000 tracker (17b); the meta checks (2 cm contacts) select the clips, and the
   per-set training finish of the new sets is logged by the watcher.
2. `ACP_HF_FIX=1` (chunked fields <= 400 vertices; the 2h raster is one field of 267 x 133) and the simcheck patch
   (`/mnt/filesystem-g4/tools/simcheck/patches/acp.diff`: faults are truncations with zero reward, sim_fault_share in the heartbeat).
   **Preflight** `reports/acp_s2h_fix1.json` against the running build `acp_s2g_fix0.json`: drop failures 2/36 (was 7/36), max
   terrain depth in rollouts 45.5 mm (was 231.4), failing roll sets 1 (was 2): no worse (interim rule met). The one roll failure is a
   hip / wrist self-contact (72.9 mm) in the stairs turn subset; training runs with X2_EXCLUDE_PAIRS=hip, which removes that pair.
   Interaction found: with ACP_HF_FIX the field has priority 1, so MuJoCo uses the FIELD's friction (0.3 in training) on the ramp
   instead of max(robot, ground): the friction item below fixes that too.
3. `ACP_PAPER_DR=1` (Table S2, `acp/env.py`, default off = previous behaviour): contact-target noise U(+-0.1 m) on planner
   targets fed to the tracker (valid slots only; command and reward stay noise-free); tracker scan per-step U(+-0.1) instead of
   N(0, 0.03) (per-episode offset kept); friction: robot U(0.3, 1.2), ground 1.0, applied as the paper's effective value under
   PhysX average combine, (r + 1) / 2 in [0.65, 1.1], on robot AND ground geoms (MuJoCo max-combine and the field priority both
   give that value; was effectively 0.3-1.2); odometry drift per episode (XY in a 0.05 m disk, Z U(+-0.05)) on the base estimate
   used for the reference targets and the goal. Odometry delay (50-100 ms) not modelled (needs a pose history; left as DN).
   Stumbling / slippage (Table 3) are goal-only terms in the paper (stage 3), not stage 2: they go into stage 3 (below).
**Fall-back** (`code/ops/watch_2h.sh`, tmux `acp-watch2h`, started by the restart): gate A at +150 iterations, B at +400, window 100
rows against s2_v3's last 150: crash (> 3 trainer starts or no metrics row 45 min), throughput >= 0.70 x 74,900 steps/s,
sim_fault_share <= 0.05 (warn 0.02), mean training finish on the 2g sets >= base - 0.05 (A) / - 0.03 (B), mean probe finish on the
4 gate sets >= base - 0.08 / - 0.05. Fail: s2_v4 stops, previous code back, s2_v3 resumes from its own latest with 2g and no flags.
Writes `runs/s2_v4/GATE_A_PASS`, `GATE_B_PASS` or `FALLBACK`. A failed 3-iteration check run inside the restart also resumes s2_v3
unchanged. Eval gate (scorer, off the node): the first two s2_v4 pairs; both failing the hold-out gate, or legs >= 10 below 8,000's
231/250, means fall back to s2_v3 by hand (ACP's decision, logged). The live paper eval (`acp-evallive2`) finished its list at 10,000
and is not running: it halves the throughput while it runs, so do not start it before gate B, or the throughput gate fails.
**Stage 3, how it will follow the paper (to build before the base gate is met; switch script `code_s3/to_stage3.sh`):**
- Rewritten 2026-11-13 (old one: s2_v1, v1 config, n-ann 1,500, no hip exclusion, no HF fix); refuses unless `code_s3/MERGED`
  exists; manual fire with CK=<checkpoint>; run s3_v2, cfg stage3v2b, env ACP_HF_FIX=1 ACP_PAPER_DR=1 X2_EXCLUDE_PAIRS=hip.
- `code_s3/acp/train.py` now carries eta_hold from the checkpoint (`tools/s3_etahold.py`, backup `backup/code_s3_train.py.pre_etahold_20261113`),
  so eta_obs goes on from 0.59 and eta_rew from 0.09 by 1/3,000 per iteration to 1 (no jump), no 0.8 cap; planner unfrozen.
- Still to build in code_s3 (paper, Methods / Tables S4-S6): goal success and replay admission at 0.5 m horizontal AND 0.1 m
  vertical (our 0.2 m station rule stays for standatgoal / eval), goal segment truncated 0.2 m before the goal, replay partitioned
  per tile with work-per-metre eviction and balanced sampling types -> tiles -> steps, goal reset yaw U(+-0.4), all stage-3 envs
  at phase 0, V_fs value clipping off in its warm-up, stumbling sum over feet 1[F_xy > 1.1 F_z + 1] and slippage sum over feet
  1[contact > 0.026 s] 1[v_f > 0.5 m/s]; plus the merge of the stage-2 additions (probe gate, eta_hold, data features, simcheck
  patch, ACP_PAPER_DR). Then touch code_s3/MERGED.

### 17e. One code folder: code_s3 / code_next / code_prev folded into code/ (ACP agent, 2026-11-13 05:30-06:35 UTC)
User rule "One copy of the code per track". s2_v4 started 06:00:46 from s2_v3 10,356 (restart check passed). **Gate A PASS
06:30:47** (it 10,414-10,513): train finish 0.957 (base 0.987, tolerance 0.05), probe gate 0.902 (base 0.918), fps 75,796
(base 76,046), sim_fault_share 0.0273 (WARN > 0.02, limit 0.05). What went wrong / open: train finish -3.0 points and sim
faults above the warn level after the 2h data / DR switch; gate B (+400, it 10,756, about 07:50) and the scorer pairs decide.
- Found: code_s3 was forked from the 2026-11-11 code (git 70f6817) and lacked every later stage-2 feature (probe gate,
  freeze, PLANNER_INIT, simcheck, HF fix, paper DR); its env.py had CRLF line ends. code_next = what s2_v4 runs (installed by
  restart_2h.sh). Also found: `code/staged/` (stale 2026-11-12 mirrors of code_next and code_s3) and `code_prev` (fall-back copy).
- Merge (3-way, base 70f6817, ours code_next, theirs code_s3; 6 conflicts resolved by hand; scratch `resolve.py`): stage-3 goal
  envs, V_fs, per-type advantages, warm-up, goal tiles in data.py, curriculum, all behind `--stage 3` / goal envs (gm all False
  in stage 2). Kept code_next semantics: simcheck faults are truncations in goal envs too, probe envs, ramp gate (now stage >= 2),
  PAPER_DR target noise also on goal-env planner targets, planner.py unchanged (PLANNER_INIT kept). Stage-2 numerics guarded:
  the warm-up-weighted policy loss and the V_fs loss term apply only in stage 3. eta_hold carry was already in code_next.
- Equivalence (CPU, 1,024 envs, s2_v4 flags and env vars, init = s2_v3 latest, seed 0, 3 iterations; /tmp/acp_fold):
  A (code_next) twice and B (merged): all 174 metric keys per row identical except wall time `iter_s`; checkpoint 10,253:
  23 model tensors and optimiser state bit-identical A1 = A2 = B. B adds only stage-3 checkpoint keys (None in stage 2).
- Applied 06:31:18 by `/tmp/acp_fold/fold_wait.sh` after GATE_A_PASS: code/acp/{env,train,data}.py, tools/goal_check.py,
  ops/to_stage3.sh (rewritten: runs from code/, nothing copied, refuses unless `code/STAGE3_READY`), ops/watch_2h.sh (fall-back
  no longer copies code_prev: s2_v3 resumes with code/ as is and no 2h flags = pre-2h code except simcheck, which TRACK_RULES
  requires; restartable, skips gates with a PASS file; acp-watch2h restarted from 10,356, waiting for gate B).
  tools/mk_stage2h.py repointed to code/. The running trainer is unaffected (modules loaded at 06:00).
- Moved to `_trash/2026-11-13/`: code_s3_folded_063118, code_next_folded_063118, code_prev_folded_063118 (code_prev_060022 =
  restart_2h's own roll-back copy), code_staged_mirror_20261112, ops_fired/ (13 fired one-shot restart / switch scripts that
  copied between folders, incl. restart_2h.sh, old to_stage3.sh, restart_s2*.sh, switch*.sh, to_stage2.sh). grep of code/ and
  runs/ (.sh .py .json .txt, per-run code_snapshot excluded) for code_s3 / code_next / code_prev: 0 files.
- From now on the stage-3 rules (17d list) are built directly in code/, behind --stage 3; touch code/STAGE3_READY when done.

### 17f. Gate B fall-back of 07:17 was the gate's fault, not a regression; s2_v4 re-armed once (ACP agent, 2026-11-13 07:30 UTC)
- What went wrong: gate B compared s2_v4 (data 2h + paper DR) on the 11 old 2g sets with s2_v3's base measured WITHOUT the DR.
  The gate already used old sets only (pico_2x2 v1 is weight 0 in 2h, reads 0.0, excluded). Old-set mean 0.9565 vs 0.9870 - 0.03.
- Evidence the drop is the DR/data shock: s2_v3 weights under 2h+DR, first rows of s2_v4: it 10357-10366 old 0.9157 / probe-gate
  0.7894; 10357-10406 0.9486 / 0.8571; then s2_v4 recovered to 0.9576 by 10407 and stayed 0.956-0.957 to 10759 (probe-gate 0.904).
  No downward trend on any old set in 50-iteration windows. Largest step drops (base -> 10660-10759): gst_v1 0.978->0.882,
  gs2dn 0.983->0.927, stairs_x10 0.982->0.937, gs2lo 0.986->0.948 (stairs: scan noise U(+-0.1) and odometry drift bite there);
  flat 0.991->0.978, blocks 0.991->0.978. New sets: pico v1_1 0.980 / mir 0.977, ramp mir 0.971, 4x4 mir 0.963, stairs v1_1 0.956 /
  mir 0.947 / turn 0.937 (probe: turn 0.36, pico mir 0.60, ramp mir 0.66: the weak spots).
- Fix: watch_2h.sh takes BASE / PERSET / REARM (backup _trash/2026-11-13/watch_2h.sh.pre_rearm). Gate C at 11,150: base = s2_v4's own
  10660-10759 window (runs/s2_v4/base_2h.json, same data + DR): old-set mean >= base - 0.015, probe-gate >= base - 0.03, no old set
  > 0.04 below its own base value, fps, sim faults; fail = s2_v3 resumes as before. Dry test: PASS on itself, FAIL on the old base.
- Re-armed 07:32 by code/ops/rearm_2h.sh: s2_v3 stopped at 10,428; s2_v4 resumed from its latest.pt at 10,750 (content unchanged).
- Open: the stairs sets under DR (gst 0.88) and stairs-turn probe 0.36 are the base gaps to watch; pair_s2_v4_010750 on the scorer
  (s2_v3 8,000: legs 49/43/45/50/44; 9,500 and 10,000 failed the hold-out gate on turn-around).

### 17g. s2_v4 pairs failed the scorer's fetch: pair_eval crashed on a zero-weight set (ACP agent, 2026-11-13 08:35 UTC)
- What went wrong: every s2_v4 pair (010500, 010750, 011000) failed the desktop hand-over check: mlp/obs_check_pair.npz missing.
  export_pair.sh's planner closed loop (code/tools/pair_eval.py) crashed: torch.multinomial "probability entry < 0" because data 2h keeps
  the replaced pico_2026-10-29_2x2_train_hold set with clip weight 0 (w / w.sum() = NaN). export_pair.sh only echoes the failure and still
  writes DONE, so acp_export.json said "done". Files and metadata otherwise match s2_v3's passing pairs.
- Fix: pair_eval.py samples a zero-weight set's clips uniformly (backup _trash/2026-11-13/pair_eval.py.pre_zerow); code/ops/fix_pairs_s2_v4.sh
  (tmux acp-fixpairs, CPU, niced) re-runs the loop for 011000, 010750, 010500 and writes eval/fix_pairs_s2_v4.log; the scorer retries.
- Open: export_pair.sh should not write DONE when pair_eval fails (to fix next turn, it touches the hand-over contract).
- 08:55: all three s2_v4 pairs repaired (eval/fix_pairs_s2_v4.log: 011000 08:38, 010750 08:46, 010500 08:55 ok). Gate C PASSED 08:50.
- NEW defect (open): with today's code/ the CPU pair_eval collapses after its first mode. s2_v4 011000: oracle 0.91, planner 0.20,
  both fall-rule modes 0.18 (episodes don't end early, they just never finish). Control: s2_v3 010000 re-run with the current code gives
  oracle 0.98 / planner 0.27 / fall-rule 0.29, against 0.875 planner and 1.0 fall-rule in its own export from the older code. So it is
  the code, not the s2_v4 weights; ACP_HF_FIX=1 changes nothing. Suspect state carried between modes in eval_mode (simcheck truncation
  or the 2h env changes). Training probe (planner contacts 0.90) is unaffected. To fix next: diff code/acp/env.py against
  _trash/2026-11-13/code_prev_060022. Until then the pair_eval numbers in s2_v4 exports are not valid; obs_check_pair is still a plumbing check.
- Interim gate C at 08:31 (it 10954-11053): old-set 0.9557 (base 0.9565), probe-gate 0.9025 (0.9033): PASS, but flat for 700 iterations
  under DR: a plateau to diagnose if it persists (stairs sets gst 0.88, stairs v1_1 0.950).

### 17h. pair_eval collapse explained: the simcheck fault detector was not cleared on manual resets (ACP agent, 2026-11-13 09:25 UTC)
- Cause: env.step parks and ends a world when FaultDetector (simcheck, added 06:00) sees a body jump. The trainer clears the detector
  after its own resets (env.py step: reset(ids); fault_det.reset(ids)); tools that call env.reset() directly (pair_eval, paper_eval,
  handover, riser/sole checks) did not. In the second pair_eval mode every robot "jumped" from where mode 1 ended: diag showed a
  32 m root move at step 0, episodes ended at step 0, and the env tensors were otherwise identical to mode 1.
  Proof: s2_v3 010000, two identical oracle modes: 0.958 / 0.333 before, 0.958 / 0.958 with the detector reset. The original
  04:47 export (no simcheck yet) had 1.0 / 0.875 / 1.0 / 1.0. Planner-first order gives 0.875 (= original).
- TRAINING IS NOT AFFECTED: its reset path already clears the detector. The "code_prev vs code" comparison of 08:59 was void:
  pair_eval hard-codes sys.path to code/, so both runs used code/.
- Second defect found: fix_pairs_s2_v4.sh (17g) ran without X2_EXCLUDE_PAIRS=hip (export_pair.sh reads it from the checkpoint), so
  its oracle numbers were off too (s2_v3 010000: oracle 0.979 without hip vs 1.0 with it).
- Fixes: env.reset() now clears the detector itself (training behaviour unchanged; it takes effect at the next trainer start; backup
  _trash/2026-11-13/env.py.pre_faultreset). pair_eval also clears it after its reset loop (backup pair_eval.py.pre_faultreset).
  export_pair.sh exits 3 without DONE when pair_eval fails, so export_every writes EXPORT_FAILED and status FAILED (backup
  export_pair.sh.pre_failnodone). The s2_v4 pairs' pair_eval_40 files moved to _trash/2026-11-13/pair_eval40_nohip; tmux acp-fixpairs
  re-records them with hip exclusion and the fixed code (eval/fix_pairs_s2_v4.log).

### 17i. s2_v4 pairs still failed the hand-over check: pair_eval recorded the unclamped action (ACP helper, 2026-11-13 10:32 UTC)
- What went wrong: pair_s2_v4_011500 (exported 10:09) FAIL mlp/obs_check_pair.npz, history/actor_input/action 1.3. Not DR or simcheck:
  from step 28 the policy's raw action for joint 30 exceeds the +-20 clamp (up to -21.25). env.step clamps (env.py:474), so the
  history's a_prev is -20, but tools/pair_eval.py (and tools/handover.py) recorded the raw a. The checker replays a_prev from the
  recorded action and clips its own, hence the gap. s2_v3 pairs never exceeded 20, so they passed.
- Proof: clamping the recorded actions of the fetched 011500 copy to +-20 gives ALL PASS (history 1.8e-7, action 5.6e-6).
- Fix (export side only, training untouched): both tools record a.clamp(-20, 20) (backups _trash/2026-11-13/*.pre_cliprec).
  code/ops/fix_pairs_clip.sh (tmux acp-fixclip, CPU, niced, X2_EXCLUDE_PAIRS=hip) re-records 011500, 011250, 011000, 010750, 010500;
  log eval/fix_pairs_clip.log; old files in _trash/2026-11-13/pair_eval40_unclamped. Then remove the s2_v4 entries from
  `done` in eval/autoscore/state.json (repo) so the scorer retries.
- 11:20 all five re-recorded; acp_handover_check.py on fetched copies: ALL PASS for 010500-011500 (history <= 1.8e-7, action <= 6.4e-6).
  s2_v4 entries removed from `done` 11:22; the scorer retries them. Later exports use the fixed pair_eval automatically.

### 17j. s2_v5 prepared and ARMED: stage 2 by Eq. 3, deterministic (ACP agent, 2026-11-13 13:28 UTC; not started)
- Why (user decision 2026-11-13): the frozen planner (16r) and the capped / held eta ramp (0.8 ceiling, ramp gate, eta_hold, probe
  back-off) were judgement-based deviations. Training must follow Eq. 3 on a fixed schedule.
- Recipe (flags in code/ops/arm_s2v5.sh): resume from s2_v4 latest.pt at GO; data 2h, ACP_HF_FIX, ACP_PAPER_DR, hip pairs excluded;
  planner unfrozen, co-trained online (10 Adam updates x 4,096 per iteration after 1,000 replay entries, Table S5), fresh planner Adam
  state (--popt-reset: the stored state belonged to the 6,750 planner); probe envs 720 log only; --ramp-gate 0, no ceiling.
- Schedule (--eta-anchor-it / --eta-obs0 / --eta-rew0): eta_x(it) = min(1, eta_x0 + (it - IT0) / 3000) for both, N_ann = 3,000 as the
  run. IT0 and the start values are read from the checkpoint by code (s2_v4's own formula at IT0, hold frozen). At s2_v4 12,500:
  0.781 / 0.281, eta_obs = 1 at about IT0 + 657, eta_rew = 1 at about IT0 + 2,157. Written to runs/s2_v5/schedule.json at GO.
- Rare-skill forgetting (16q/16r cause) handled the paper's way: replay sampling balanced data sets -> clips -> frames (stage-3 rule
  types -> tiles -> steps applied to stage 2's reference sets). The recorder now stores each episode's clip; Replay.weights() gives a
  sample 1 / (sets present x clips of its set present x samples of its clip); one torch.multinomial draw of 10 x 4,096 per iteration.
  Logged per iteration: planner/replay_share/<set>, planner/update_share/<set>.
- CPU evidence (tools/replay_balance_check.py, runs/s2_v5/replay_balance_check.json; buffer filled with the 2h clip weights, 1.5 M):
  rarest set (pico 2x2 mir) content 0.9 % -> update share 0.9 % uniform, 5.6 % balanced; turn_place 3.4 % -> 5.4 %; blocks 20.9 % ->
  5.8 %. After flooding 80 % of the ring with blocks only: blocks 85 % of content, uniform gives every other set 0.1-3 %, balanced keeps
  every set at 5.3-5.9 % (18 sets).
- Fall-back (code/ops/watch_s2v5.sh, fixed constants): crash > 3 trainer starts or no metrics row 45 min (continuous); gates at IT0 +200,
  +700, +1,400, +2,200, +3,000 on a 100-row window: throughput >= 0.70 x s2_v4 base, heartbeat sim_fault_share <= 0.05, every training
  set's finish >= its s2_v4 base - 0.05 (window noise sd <= 0.005 in s2_v4), planner updates = 10 per iteration. Fail = s2_v5 stops and
  s2_v4 resumes from its own latest with its rearm_2h.sh flags. Scorer legs are reported, not a gate.
- Pre-flight (runs/s2_v5/preflight/preflight.txt): simcheck acp_s2v5.json identical to the running build's acp_s2h_fix1.json; 3-iteration
  CPU smoke from s2_v4 12,500 PASS (updates 10/10/10, eta_obs 0.7810 -> 0.7813 -> 0.7817, init planner = the 5,750 planner exactly,
  planner changed after 3 iterations, update shares 5.4-5.7 % per set); export dry-run DONE; acp_handover_check ALL PASS (action 6.6e-6).
- Code changed (backward compatible, defaults = old behaviour; backups _trash/2026-11-13/code_pre_s2v5): acp/train.py, acp/planner.py,
  acp/env.py (recorder gets the clip id), ops/export_pair.sh (PAIR_OUT override), ops/export_every.sh (+ s2_v5). New: ops/arm_s2v5.sh,
  ops/watch_s2v5.sh, ops/preflight_s2v5.sh, tools/replay_balance_check.py. ACP_SMOKE_PREFILL is a smoke-only hook, never set in training.
- What went wrong on the way: the first balanced-check run crashed (Replay.indices used self.hist; fixed to self.clip) and its first flood
  phase overwrote the whole ring (chunk too large; fixed). Neither touched training.

### 17k. s2_v5 STARTED on the user's fixed schedule; automatic stage-3 switch; stage 3 built to the paper (ACP agent, 2026-11-13 13:30-)
**User rules applied** (USER_RULES "ACP fixed stage lengths", 2026-11-13; "do not stop the training runs", 2026-11-13).
- **Started 13:39:27 UTC from s2_v4 latest.pt = iteration 12,604** (s2_v4 had reached about 12,620; its last ~16 iterations after the
  last latest.pt save were lost at the stop). schedule.json: eta_obs0 0.781, eta_rew0 0.281, N_ann 6,000 (1/6,000 per iteration),
  **eta_obs = 1 at 13,918, eta_rew = 1 at 16,918, stage 3 starts at 19,218 (= 16,918 + 2,300), run end 34,218 (stage 3 = 15,000)**.
  At about 12 s per iteration: stage-2 end about 2026-11-14 11:40 UTC.
- Pre-flight of the change (runs/s2_v5/preflight_sched/preflight.txt): 3-iteration CPU smoke from s2_v4 12,604 with N_ann 6,000: eta
  per row = anchor + k/6,000 within 2e-4 (0.781 / 0.7812 / 0.7813), planner updates 10/10/10; scripts syntax OK. Everything else of
  17j's pre-flight (simcheck, export, hand-over) is unchanged code and was not re-run.
- **Per-set finish gate demoted to information** (watch_s2v5.sh). Evidence (s2_v4 last 1,000 rows, 100-row windows): window sd <= 0.004
  per set, worst window drop 0.011, so noise alone cannot fire it; but the schedule itself moves training finish toward the
  planner-contact probe finish as eta_obs -> 1, and probe is > 0.05 below training finish on 6 sets (stairs turn -0.13, blocks -0.09,
  flat -0.08, stairs_all -0.08, turn_place -0.06, chains -0.05): the gate would stop a healthy run doing what Eq. 3 demands.
  Fault gates kept at +200/700/1,400/2,200/3,000: throughput >= 0.70 x base, sim_fault_share <= 0.05, planner updates = 10; continuous
  crash loop (> 3 trainer starts in 2 h; was > 3 in total) and no metrics row 45 min, until the stage-2 end checkpoint.
- **Nothing pauses training for evaluation**: exports are CPU (export_every.sh, nice 19, cores 8-23; s3_v2 added to its list); no live
  GPU eval runs; the only automatic stops are the fault fall-backs and the stage-2 -> 3 switch itself (the trainer ends at 19,218 and
  stage 3 starts at once, a few minutes of start-up).
- **Automatic switch** (ops/auto_stage3.sh, tmux acp-s3auto): s2_v5 is supervised to exactly 19,218. From 18,918 a CPU smoke of stage 3
  from s2_v5/latest.pt with ops/stage3_flags.env (needs code/STAGE3_READY) -> S3_CPU_CHECK_OK; at 19,218 stage 3 starts in runs/s3_v2
  from ckpt_019218 to +15,000. Without the OK the run HOLDS (stage 2 continues in +500 chunks with s2_v5's flags, the check retried
  when READY or the flags change). Stage-3 crash loop / stale -> S3_FAULT, s2_v5 continues stage 2. eta: both 1 at 19,218; stage 3 runs
  --eta-anchor-it <switch it> --eta-obs0 1 --eta-rew0 1 (no jump). Sandbox test (ops/test_auto_stage3.sh, stub tmux / GPU / python,
  runs/s3_build/test_auto_stage3.txt): S1 ready -> switch, S2 not ready -> hold then switch, S3 crash loop -> hold: ALL PASS.
- **Stage 3 to the paper** (`--s3-paper 1`; default 0 = previous behaviour, so s2_v5 is unaffected): env.py success latch within
  0.5 m horizontal / 0.1 m vertical of the final waypoint (earlier waypoints passed), also the replay admission and curriculum success;
  recorder segment cut at the first step within 0.2 m; goal reset yaw U(+-0.4); initial phase 0 for all envs; demotion distance measured
  only while |dz| < 0.1 m, > 1.0 m demotes; EMA 0.8/0.2, promote above 0.5 (unchanged); stumbling = sum over feet 1[F_xy > 1.1 F_z + 1];
  slippage = sum over feet 1[contact > 0.026 s] 1[|v_foot,xy| > 0.5 m/s]; move2goal 40 / standatgoal 20 / planned contact 1.5 (unchanged
  weights). planner.py TileReplay: partition per tile (goal tile or reference clip), quality = positive mechanical work / max(0.5 m,
  initial horizontal goal distance), a better episode replaces its tile's worst, a worse one at a full tile is dropped, an under-share
  tile evicts the largest tile's worst; sampling types (reference sets + goal families) -> tiles -> steps. train.py: V_fs value
  clipping off during the 500-iteration warm-up; V_fs lr 1e-3 (unchanged). Data cfg stage3v2h_sets.json (tools/mk_stage3v2h.py):
  the 2h reference sets unchanged + goal tiles v2b (6 ACP families + 9 extended-map families, 1,604 tiles, no ladders / vaults) on
  one raster hmap_ext_v2h_40mm.npz (extended v2 + the 2h ramp raster with its mirror; checks: same origin, mirror area empty, no goal
  tile in it).
- CPU tests (runs/s3_build/s3_rules_test.out/.json): A1-A7 TileReplay bookkeeping, eviction, drop, sampling shares (types 0.333 each,
  tiles 1/9, 1/6, 1/3 within 0.01) PASS; B1 phase 0 all envs; B2 goal yaw max 0.399, sd 0.248 (U(+-0.4): 0.231), reference envs 0;
  B3 success at 0.10 / 0.40 m yes, 0.70 m no, 0.10 m but 0.35 m high no; B4 cut at the teleport step; B5 demotion distance ignores the
  wrong-height step; B6 stumbling / slippage within [0, 2]; B7 recorder -> TileReplay keeps exactly the cut length, quality = work /
  max(0.5, d0). ALL PASS. Build test (ops/s3_build_test.sh, runs/s3_build/): **stage-2 regression PASS** (3-iteration stage-2 smoke,
  live code vs new code, seed 0: 212 metrics x 3 rows, 0 differences, so s2_v5 on a restart behaves identically); **stage-3 smoke PASS**
  from s2_v5's init (eta 1.0 / 1.0, warm-up on, 10 planner updates on TileReplay, 40 episodes added, 16 goal episodes, raw stumbling
  0.005, slippage 0.10, V_fs loss 25.5 finite). Installed 13:54 UTC into code/acp (backup _trash/2026-11-13/code_pre_s3paper);
  **code/STAGE3_READY written**; the old manual ops/to_stage3.sh moved to _trash (superseded by auto_stage3.sh).
- What is not the paper (kept, with reason): waypoint pass radius and standatgoal / move2goal radius 0.2 m and 1 s stations (user eval
  rule); goal share 0.5 and 36,000 envs (paper silent / ours); replay capacity 1.5 M and per-tile share = capacity / tiles present
  (paper silent); slippage foot speed horizontal (paper "v_f" unspecified); goal-env terminations falls only (paper "configured
  failure conditions", silent).
- Coordinator's Pico finding (training plots, 10,356 on): **a plotting artefact, not a regression.** Episode-weighted training finish
  on the corrected Pico sets is 0.98 (2x2 v1_1) / 0.979 (mirror) at 12,500-12,700, the same as the old 2x2 set's 0.995 before; the
  0.65 / 0.45 curves are row means that count rows with zero episodes as 0 (the old 2x2 slot is kept at weight 0 and logs finish 0
  with 0 episodes; rare sets get 0-2 probe episodes per iteration). Episode-weighted probe: 2x2 v1_1 0.98, mirror 0.965. The diverged
  share 0 -> 0.028 is the new simcheck fault detector introduced with s2_v4 (faults now counted as truncations), under the 0.05 limit;
  GPU use 81 % before 10,356 and 76-83 % after (unchanged). Real but small changes since 10,356: stairs x10 0.98 -> 0.935, ramp 0.986
  -> 0.97 (2h data + paper DR). Balanced replay acts on the planner (probe), not on tracker finish. Nothing changes before or after GO;
  the plot should weight by episodes and skip zero-episode rows (eval/metrics is the coordinator's).

### 17l. Stage 3 finish_frac fall: composition + spawn faults, not tracker degradation (ACP helper, 2026-11-14 14:30-15:30 UTC)
- Asked: heartbeat finish_frac 0.957 (s2 end) -> 0.63 at 19,890. Done on CPU only, run untouched.
- finish_frac counts every episode; stage 3 has goal share 0.5 (goal episodes ~48% of ends). Split (runs/s3_v2_diag/diag_1430.txt):
  reference clips (episode-weighted) 0.957 (s2_v5 18,919-19,218) -> 0.925 (19,219-19,318) -> 0.933 / 0.935 / 0.937 / 0.939 / 0.938 / 0.938
  (to 19,899): a step at the switch (paper phase-0 starts = whole clips, half the reference envs), then flat or rising on every set.
  Per set s2 end -> now: flat 0.965 -> 0.922, blocks 0.964 -> 0.917, chains 0.967 -> 0.954, stairs turn 0.945 -> 0.910, stairs x10
  0.934 -> 0.918, ramp sh2 0.966 -> 0.929, ramp mir 0.971 -> 0.956, stairs_all 0.957 -> 0.941, 4x4 0.968 -> 0.962, gst 0.882 -> 0.895,
  gs2dn 0.928 -> 0.948, turn_place 0.988 -> 0.984, stand_edge 0.984 -> 0.975, Pico 0.979/0.980 -> 0.972/0.972. Tracker errors steady
  (track_joint_pos 0.774 -> 0.777, track_base_pos 0.930 -> 0.933 over stage 3).
- Goal envs: goal/success 0.26 / 0.47 / 0.41 / 0.35 / 0.27 / 0.24 / 0.25 per window while level_mean 0 / 0.96 / 3.4 / 5.7 / 7.2 / 7.8 / 8.1
  (max 9); fall 0.03-0.05. 63% of goal episodes end in a simulator fault (end/term_diverged 0.147 -> 0.317 of all ends; heartbeat
  sim_fault_share 31.8%, WARN). Clean-episode success ~0.43 at level 0 -> ~0.67 at level 8 (the curriculum EMA excludes faulted
  episodes, so promotion is real).
- Fault cause (fault_diag.py wraps AcpEnv.reset / FaultDetector.update, train unchanged; 128 envs CPU from latest.pt 19,913, 20 iterations,
  goal levels random 0-9; fault_diag_lv1.json): goal 281 faults vs reference 18 in equal steps; 219/281 within 10 steps of reset;
  ext_homes 79, ext_log_corridors 82, ext_tight_spots 67, ext_street_front 17, rest <= 10 (our six families 6); depth > 5 cm 240
  (77 >= 1 m, max 2.24 m), qvel 102, speed jump 70, NaN 0 = spawns inside geometry. Reference faults: 18, all 5-10 cm (stage-2 level).
- Other checks: eta 1.0 / 1.0 from the first row (continuous); V_fs warm-up 19,219-19,718, value_loss_goal 6.4 -> 10.5 (peak) -> 8.0
  after; TileReplay empty at the switch, full (1.5 M) within 100 rows, planner updates 10 from then; NaN in metrics 0; action std
  0.268 -> 0.208; fps 73 k -> 58 k (goal envs + V_fs). watch_s3 gates crash/stale only, so the fault share cannot stop the run.
- Decision: no action on the run (not crash-level; spawn faults cost ~0.2% of steps; user rule no stops). Queued: CPU spawn check of all
  1,604 goal tiles -> bad-tile list -> data cfg without them, used only at the next restart. Read finish on reference envs and goal
  success on clean episodes, not heartbeat finish_frac. pair_s3_v2_019500 not in results.csv at 15:30 UTC.

### 17m. Spawn fix prepared and ARMED on GO (ACP agent, 2026-11-14 15:00-16:10 UTC; coordinator's request; run untouched)
- Spawn check (tools/spawncheck/spawn_dyn.py, CPU): every tile x 4 training resets (yaw U(+-0.4), joint noise, +0-5 cm), 10 steps, simcheck
  detector. v2 (runs/s3_v2_diag/dyn_all.json): 80 of 1,604 tiles fault - ext_homes 17/33, ext_beam_fields 15/89, ext_tight_spots 9/20,
  ext_stairs 8/366, ext_single_beams 7/90, ext_blocks 6/80, ext_wedges 6/138, ext_street_front 6/40, ext_log_corridors 5/28, stairs_down
  1/120, our other five families 0; 181 fault events / 6,416 resets, 111 in tiles with deep (> 0.3 m) contacts. Causes depth 174, qvel 86,
  speed jump 10. Cause: spawns against tall raster walls (homes 2 m, tight spots 1 m); the static check (raster in a 0.3 m disc above the
  spawn floor) flags 57 of the 80, the rest are walls within arm reach under the reset yaw.
- Fix (tools/spawncheck/spawn_fix.py, spawn_search.sh, mk_tiles_v2c.py, mk_tiles_v2c_pass2.py): candidates on the same tile along the
  spawn -> first waypoint line (+-1 m, >= 0.5 m short of the waypoint) and sideways (+-0.45 m), flat floor (range <= 2 cm in 0.3 m),
  clearance to cells > floor + 0.1 m >= 0.6 / 0.45 / 0.35 m; still-faulting tiles searched dynamically over ranks 1-12 (8 resets each);
  tiles with no clean spawn take the spawn and route of the cleanest sibling of the same family and level (tile count, order, clip ids,
  curriculum levels unchanged). Result data/goals/goal_tiles_v2c.json: 62 spawns moved (median shift 0.9 m, max 1.45 m), 20 tiles
  substituted (ext_stairs 8, ext_homes 7, ext_log_corridors 2, ext_street_front 2, ext_tight_spots 1), 2 unchanged (clean on re-check);
  no tile dropped. Zero-action re-check: 181 -> 20 events.
- cfg/stage3v2i_sets.json = stage3v2h + goal_tiles v2c (only goal_tiles / note differ); label cache cfg/labels_stage3v2i_sets.json.pt
  built on CPU (differs from v2h only in 39 goal-tile frames), so the start does not recompute labels.
- Pre-flight (runs/s3_v2_diag/preflight.log): CPU resume of s3_v2 latest (it 20,082) with v2i, 128 envs, 20 iterations: rc 0, NaN-free,
  planner updates 10. Its fault counts are confounded (CPU PPO on 128 envs drifts the policy: reference faults 18 -> 80, all shallow),
  so the decisive measure is the frozen-policy A/B (ab_policy.sh: init_pf.pt actor sampled + planner eta 1, all tiles x 4 resets x 30
  steps): v2h 203 fault events (114 deep) -> v2c 49 (8 deep); extended families 201 / 3,536 resets (5.7%) -> 47 (1.3%, the order of the
  reference envs' 2.7% per episode in stage 2); homes 48 -> 4, tight spots 33 -> 0, beam fields 26 -> 2, single beams 24 -> 7, stairs
  21 -> 9, wedges 20 -> 10, street 14 -> 5, blocks 9 -> 3, log corridors 6 -> 7 (unchanged, small); our six families 2 -> 2 of 2,880.
  PREFLIGHT_SPAWNFIX_OK written.
- ARMED: tmux acp-spawnfix runs code/ops/arm_spawnfix.sh (sandbox test PASS, runs/s3_v2_diag/arm_sandbox). On runs/s3_v2/GO_spawnfix
  (needs PREFLIGHT_SPAWNFIX_OK, no S3_FAULT, flags still v2h): waits for the next latest.pt save, STOP, restarts supervise.sh in the
  same run with only DATA=cfg/stage3v2i_sets.json (old flags kept as launch_flags_v2h.txt; STOP moved to _trash). Resume keeps
  iteration, s3_start (no new warm-up), curriculum levels, optimisers; the planner TileReplay is not checkpointed and refills (~100 its,
  as after any resume). Cost: a few minutes of start-up. GO not created (user's decision; it is a stop of the run).

### 17n. Route decline 99 -> 82 after 23,000: checkpoint oscillation, not training drift (CPU analysis, 2026-11-15)
- Route (200 trials, same seeds s1000-s1199): 21,000 80.5%, 21,500 79.5%, 22,500 87%, 23,000 99%, 23,500 95%, 24,500 84.5%, 25,000 81.5%;
  pooled 86.7%. Between-checkpoint spread is real (chi2 ~59, 6 dof), but non-monotone: 23,000-23,500 is a peak above an ~80-87% level.
- Failures are falls (pelvis tilt > 60 deg) at changing places: 4x4s at 21,000/21,500/24,500 (25-34 of 39), stairs at 25,000 (21 of 37).
  Failing seeds overlap between checkpoints at chance level (e.g. 39 x 41 -> 7 shared; 8 of 130 seeds fail in >= 3): no hard-seed set.
- Training metrics (runs/s3_v2/metrics.jsonl, 500-it bins 20,000-25,250) are smooth with no break: goal success 0.55 -> 0.63, fall
  0.032 -> 0.024, reference finish 0.823 -> 0.845, term_diverged 0.135 -> 0.116, action std 0.226 -> 0.219, KL 0.013 flat, lr ~6e-5,
  value loss goal 3.9 -> 3.0, planner occupancy loss 0.039 -> 0.028, affordance 3.13 -> 3.09, goal levels saturated (~8.99 of 9 for
  blocks/stairs_up since 21,000; ext_stairs 8.1 -> 8.34), replay full at 1.5e6 with stable shares. Spawnfix switch was at ~20,300.
- Reading: per-checkpoint PPO jitter on an out-of-training route; 99% is the best of 7 draws (winner's curse likely). Keep 23,000 as the
  deliverable; confirm it on 200 fresh seeds; fixed selection rule in the report.

## HOW TO RESUME (current at 2026-11-14 16:10 UTC node clock)
- Running: s3_v2 stage 3 (tmux acp, 19,218 -> 34,218, at ~20,300); acp-s3auto (crash/stale only); acp-export; acp-backup;
  acp-spawnfix = armed data switch, waiting for runs/s3_v2/GO_spawnfix (17m). Its log lines: [spawnfix] in runs/s2_v5/restart.log.
- Read progress as: reference-clip finish (episode-weighted, 0.938 at 19,899) and goal success on clean episodes (~0.67), via
  code/tools/spawncheck/s3diag.py (CPU, seconds); heartbeat finish_frac and sim_fault_share are dominated by spawn faults until the switch.
- After a GO: check the [spawnfix] lines, then sim_fault_share (expect well below 31.8%) and end/term_diverged over the next 100 rows.
- Scorer: pair_s3_v2_019500 and later in eval/autoscore/results.csv.

## HOW TO RESUME (previous, 2026-11-14 15:30 UTC node clock)
- Running: s3_v2 stage 3 (tmux acp) from 19,218 to 34,218; acp-s3auto watches crash/stale only; acp-export (s3_v2 pairs); acp-backup.
- Read progress as: reference-clip finish (episode-weighted, 0.938 at 19,899) and goal success on clean episodes (~0.67), via
  runs/s3_v2_diag/s3diag.py (python3 s3diag.py, CPU, seconds). heartbeat finish_frac and sim_fault_share are dominated by spawn faults (17l).
- Next: spawn check of all goal tiles on CPU (not started); scorer results for pair_s3_v2_019500 and later in eval/autoscore/results.csv.

## HOW TO RESUME (previous, 2026-11-13 14:00 UTC node clock)
- Running (tmux): acp = s2_v5 trainer to 19,218 (runs/s2_v5); acp-watch5 = fault watcher (gates +200 at 12,804 about 14:20 UTC, +700,
  +1,400, +2,200, +3,000; then crash/stale until 19,218); acp-s3auto = automatic stage-3 switch (log lines [s3auto] in
  runs/s2_v5/restart.log); acp-export = CPU pair export (s2_v5, s3_v2); acp-backup.
- Schedule: runs/s2_v5/schedule.json (eta_obs 1 at 13,918, eta_rew 1 at 16,918, stage 3 at 19,218, end 34,218).
- **Gate +200 PASS** (it 12,713-12,812): fps 71,697 (base 74,797, 0.96x), sim_fault_share 0.0275, planner updates 10.00, eta_obs
  0.8155 / eta_rew 0.3155, fed share 0.82; mean set finish 0.960 (base 0.959), no set > 0.05 below base (stairs turn 0.955 vs 0.942,
  gst 0.878 vs 0.882).
- Next checks: gate_700.txt (it 13,304, about 15:55 UTC) and later gates in runs/s2_v5; the scorer on s2_v5 pairs; about 18,918 (~2026-11-14 10:40 UTC) the
  [s3auto] CPU check line; at 19,218 "STAGE 3 STARTED" (or HOLD = read s3_cpu_check/smoke.out).
- No hand step needed for the switch. Stage 3 code: code/acp (--s3-paper), flags code/ops/stage3_flags.env, cfg stage3v2h.

## HOW TO RESUME (previous, 2026-11-13 13:28 UTC node clock)
- s2_v4 still training (tmux acp). s2_v5 ARMED in tmux acp-arm5: waits for runs/s2_v5/GO (touch after the user's yes); PREFLIGHT_OK present.
  At GO it stops s2_v4, starts s2_v5 (tmux acp), watcher acp-watch5, restarts acp-export. Log: runs/s2_v5/restart.log.
- After GO: read restart.log, schedule.json, gate_<n>.txt at +200 (about 40 min after start), and planner/update_share in metrics.
- Earlier blocks below still apply for s2_v4.

## HOW TO RESUME (previous, 2026-11-13 11:22 UTC node clock)
- 11:22: s2_v4 pairs 010500-011500 re-recorded with the clamped action (17i) and released to the scorer. Next: read scorer results
  for them (hold-out gate, legs). Earlier block below still applies.

## HOW TO RESUME (previous, 2026-11-13 09:25 UTC node clock)
- 09:25: pair_eval defect fixed (17h); acp-fixpairs re-recording the three s2_v4 pairs (log eval/fix_pairs_s2_v4.log, about 30 min).
- 08:58: s2_v4 training past gate C (PASS 08:50, it 11,150); the watcher has ended. s2_v4 pairs repaired for the scorer (17g). Next: fix the pair_eval
  mode-carry-over defect (17g) and export_pair.sh writing DONE after a failed pair_eval; read the scorer results for the s2_v4 pairs.
- s2_v4 re-armed 07:32 from its own 10,750 (17f); tmux `acp`. Watcher `acp-watch2h` (REARM=1, gate C at 11,150, about 08:35):
  writes runs/s2_v4/GATE_C_PASS or FALLBACK (s2_v3 resumes). Next check after 08:40: restart.log, gate_C.txt, scorer results for
  pair_s2_v4_010750 and the next s2_v4 pairs (hold-out gate, legs vs 8,000's 231/250).
- One code folder: code/ only. Stage-3 switch: CK=<ckpt> code/ops/to_stage3.sh, refuses until code/STAGE3_READY.

## HOW TO RESUME (previous, 2026-11-13 06:35 UTC node clock)
- s2_v4 training (tmux `acp`), started 06:00:46 from s2_v3 10,356; gate A PASS 06:30 (17e). `acp-watch2h` (code/ops/watch_2h.sh)
  writes GATE_B_PASS or FALLBACK at it 10,756 (about 07:50). Next check after 08:00: runs/s2_v4/restart.log, gate_B.txt, the new
  sets' finish, sim_fault_share (0.027 at gate A, warn level), scorer pairs. No planned restart for 2,000 iterations (user rule).
- One code folder: code/ only (17e). Stage-3 switch: CK=<ckpt> code/ops/to_stage3.sh, refuses until code/STAGE3_READY.
- Everything below this line (23:00 block) is the state before 17d; the run is s2_v4 after 06:00.

## HOW TO RESUME (previous, 2026-11-12 23:00 UTC node clock)
- Node: `agentic/config/nodes.local.json` key `acp`, user `NODE_USER`, `ssh -i ~/.ssh/nebius_corpus -o IdentitiesOnly=yes -o BatchMode=yes`.
  tmux: `acp` (run **s2_v3**, started 18:54:48 from tracker 7,000, planner frozen at 5,750, data 2g, probe gate `--gate-backoff 1
  --gate-rebase`, to 14,000; iteration 8,208 at 22:51), `acp-evallive2` (live paper eval of s2_v3), `acp-export` (pairs every 250 ->
  `eval/pair_s2_v3_<it>`, status `/mnt/filesystem-g4/status/acp_export.json`), `acp-backup`, `acp-gcv2b` (finished goal checks; can be
  closed). One GPU job per node; exports and checks on CPU. No git commits or pushes.
- Champion pair: 7,000 (full route 114/200 = 57 % on the final floor). Automatic scorer (`eval/autoscore/results.csv`): 7,250 gate PASS
  4/5, legs 49/41/43/50/44 (0.608); 7,750 gate FAIL 2/5 (turn-around 1/3). Selection, noise and stage-3 rules: 17a b), 17b, 17a c).
- Height field (17c): B8 fixed in `gear_sonic/supermimic/terrain.py` (chunked fields always; `ACP_HF_FIX=1` = foot box off the field
  + solref 0.01). Drop test passes (time > 1 cm <= 0.06 s). Running s2_v3 keeps the old physics (flag off).
- Extended map v2b (17c): `tools/import_extended.py` -> `data/goals/goal_tiles_v2.json` (884 extended routes, stairs inset, prop
  routes, kind-balanced), `data/clips/hmap_ext_v2_40mm.npz`; cfg `cfg/stage3v2b_sets.json`. Goal check with fix: 9 / 22 falls of 54.
- Next, in order: (1) build data 2h (17b + 17c list: corrected Pico v1_1 sets, mirrored sets, mirrored ramp map sharing one raster,
  ACP_HF_FIX=1) and restart s2_v3 with it at 2026-11-13 06:00 UTC; then no planned restart for 2,000 iterations. (2) v1-stair falls
  under the v2b config (17c, cheap). (3) Merge stage-2 additions into `code_s3`; logs_back family (16z). (4) v2 check due 2026-11-13
  12:00 UTC: the 17c goal check is it; repeat with the stage-3 code after (3). (5) Stage 3 only after the base gate (16f), old and
  new data sets side by side.
- Asked of the eval: the leg-5 traces of 17a d).

## 2026-11-29 Buffer-zone fine-tune s3_v6z (user's decision; agentic/docs/USER_RULES.md "next training work")
**Design (code: models/acp/code/acp/zones.py, env.py, train.py; launcher ops/run_s3v6z.sh; switches ACP_ZONE* in models/acp/SWITCHES.md).**
Privileged only: terrain truth (prop boxes + course raster, raster interpolated bilinearly as the physics hfield) in the goal-env
reward and in metrics; no actor / planner / critic input changed (checkpoints load as before). Per foot, rays along the direction of
travel (to the waypoint; heading at a station) from sole points of the collision box (toe corners, toe centre, heel), 1 cm steps.
Face = first rise of 4-45 cm. Field = exp(-(d_f/SX_eff)^2 - (dz/SZ)^2), dz = height over the face top (0 below it); swing foot only
(user: "this penalty only should be for the swing - but shouldn't penalize stepping on the 4x4"); a foot whose toe is already over the
top counts only points more than 1 cm below the top. SX_eff = min(SX, spare/2), spare = room left each side of a centred foot on its
tread, so a stair tread keeps a foothold that pays <= exp(-4). Stages SX:SZ cm 0 / 1:0.5 / 2:1 / 3:1.5 / 4:2 / 6:3 / 8:4, weight -4
from stage 1 (modest; widths grow). Controller: >= 400 iterations per stage, readings over 150 iterations; advance if goal success
>= base - 0.02, stairs-family success >= base - 0.03, stairs level >= base - 0.3, still share <= base + 0.01 (and 1.5 x these vs the
stage-0 baseline); else hold; two failed readings step back; two step-backs from a stage cap it below. State in <run>/zone_state.json.
Map delay (acp/latency.py, ACP_MAP_DELAY, 60-120 ms both maps) implemented, OFF.
**Earlier attempt** (2026-11-27, ACP_SIDEHIT): -10 per step per foot pushed sideways / knee contact, i.e. up to -40/s, as large as
move2goal; on from the start at full weight; it was dropped after 57 iterations for the clean-hindsight planner filter. This design
pays a smooth field (<= -8/s worst case, ~-1 per low crossing at the widest stage), swing only, grows from 1 cm, guarded.
**Smoke (runs/s3_v6z_smoke, from s3_v6f 34,500, stopped at 34,621):** stable; stage 0 -> 1 by the controller at 34,580; see the
LEDGER row 21. Baseline (34,520-34,580, all goal families; 2 cm ray resolution in that run, now 1 cm): crossings 151k / 61 it,
toe sole over the face top at the face line mean 4.4 cm, p10 -4.5 cm (scuffing / hfield ramp), heel 14 cm; take-off toe-to-face
median 8.8 cm, p10 1.5 cm; touchdown toe-to-face p10 1.5 cm, p50 13.5 cm, 29 % within 5 cm; crossings landing on the obstacle 59 %;
still share 0.6 %; goal success 0.69. Per family: tools/zone_summary.py <run> --from --to (on the node).
**Desktop eval:** models/acp/zone_eval.py on the route walks (hooked into models/acp/pull_eval_s3v5.sh before the walks are deleted);
4x4 ladder acp_log_L2 with true maps: toe over the top 3.3 cm mean, 0.5 cm p10 (12 crossings).

## HOW TO RESUME (current at 2026-11-29 08:30 UTC node clock = the 2026-11-30 evening of the plan)
- **8-GPU node (acp8, login ubuntu, jobs as uid 1001 via setpriv; HOME=/opt/acp_home with the venv acp_env).** 4x4 population, all TEST
  runs: services acp-<run> (trainers), acp-export-<run>, acp-zwatch-<run>, acp-watch (watchdog + selection), acp-evalsched (scoring),
  acp-score-* (score jobs). Runs in ops_g8/runs.txt (G0 s3_v6z4 fixed; G1-G7 s3_z4_*). Launcher ops_g8/run_g8.sh; frozen code per run
  (runs/<run>/code_frozen, code_hash.txt). Shared code folder tracks/acp/code is FROZEN (coordinator 2026-11-30): new code -> new runs only.
- Status: runs/pbt_status.txt (every 2 min); actions runs/pbt_log.md; stage reports runs/<run>/stage_reports.txt; scorecards
  eval_g8/scorecards.md (baselines s3_v6f 34,500 and release s3_v2 23,000 first). Eval kit: tracks/acp/evalkit (repo subset, assets,
  students/fine_y1.pt = student_path.txt, pairs/release_s3v2_23000); memcap patched via MEMCAP_GB (torch cu128 needs > 6 GB address space).
- Old single-GPU ACP node: nothing of ours runs (user may pause it).
- Morning deliverable (coordinator): best 4x4 pair in the robot format (actor.npz, tracker.onnx via models/acp_depth/export_tracker_onnx.py,
  planner_attn.onnx, adapter_card.json; deploy/acp/acp_deploy/core.py), checksums, scorecard vs 34,500 and release, copied to
  ~/acp_robot_candidates/<run>_<it>/ by scp. 4x4-specialised: say so.
- MEMCAP note (2026-11-30): eval/memcap.py caps every eval process at 6 GB of address space; with torch cu128 loaded (the waist student
  in the loop) MuJoCo's compile then deadlocks (futex wait, no error). The 8-GPU node's eval-kit copy reads MEMCAP_GB (score_g8.sh sets
  64); the repo's eval/memcap.py is unchanged, so the desktop keeps 6 GB (its torch build fits). route_eval.py (kit copy of
  probe_routes_perfect.py) raises its worker cap from 8 to 64 GB for the same reason.
- Selection rule (coordinator 2026-11-30): G0 fixed; first selection only when all of G1-G7 are in stage >= 2 (one full penalty stage),
  then at every boundary; rank by 4x4 clean share, within 2 points the fewer strikes per crossing wins. "4x4 works" (accepted): with
  fine_y1 in the loop on the 4x4 route families clean >= 85 %, strikes per crossing <= half of 34,500's, lift-off p10 >= 5 cm,
  acp_log_L2 >= 10 / 12 clean, apparatus not worse than 34,500; then report first, stairs only on the user's word (or after 07:00 their
  time if GPUs would idle).
- 2026-11-30 ~12:45 node time, morning deliverable in ~/acp_robot_candidates/ (README.txt): recommended = keep release s3_v2 23,000 +
  fine_w3 (cleanest 4x4 crossings with apparatus 47/50); runner-up s3_v6z4 35,000 + fine_w3 (apparatus 50/50, less clean on 4x4,
  0/12 clean on the angled log course). No variant beats the release on clean 4x4 crossings yet; s3_z4_r23 (from the release's
  training checkpoint) is in the population since 10:59. Cards: eval_g8/scorecards.md on the shared filesystem.
- 2026-11-30 ~15:00 node time: data v5s (4x4 tiles solid; tools/import_extended_v5.py RESTAMP_V2 + STRICT_SOLID fail-loud;
  tools/audit_solid.py). Switch gates acp-switch-<run> move s3_v6z4 (first, builds the label cache on GPU), s3_z4_r23, ds8, dw8, d85 to
  v5s at their next checkpoint; controls dp1 (twin dw8), ds1 (twin ds8) stay on v5. acp-twin-lm starts s3_v6z4_lm (late maps the only
  difference) on GPU5 after s3_v6z4's switch; acp-twinscore scores both twins at every 250-iteration export (card + small delay sweep,
  eval_g8/twins/). Selection paused (ops_g8/SELECT_OFF); acp-evalsched stopped. Tables: eval_g8/regraded_events.md, late_maps.md;
  solid vs height field numbers in docs/FINDINGS.md 2026-11-30.

## HOW TO RESUME (current at 2026-11-29 23:00 desktop clock = the 2026-11-30 plan night)
- Desktop run s4x4 (straight 4x4s only, single 5090): `systemctl --user status acp-s4x4 acp-s4x4-score acp-tb`; run folder ~/acp_local_runs/s4x4
  (train.out, metrics.jsonl, supervisor.log, tb/, pairs/, scores/, deploy_scores.jsonl); stop: `bash models/acp/code/ops/desk_run.sh stop`.
- TensorBoard http://127.0.0.1:6006 (ops/tb_serve.sh; node sync with NODE= NODE_RUN= set in the shell, never in files).
- Progress: models/acp/straight4x4_progress.md + straight4x4_progress_metrics.png / _training.png (re-drawn by score_summary.py per export);
  baseline release in models/acp/straight4x4_baseline/ (4 good / 4 mixed / 22 bad of 30).
- What went wrong today: 2-rank data-parallel deadlock at iteration 2 (planner recorder per-family sums ran on one rank only; fixed in
  train.py with D.any_true + zero fill; the node agent found the same); grader rules as given graded the user's GOOD example MIXED
  (calibrated: trail lift-off >= 4 cm, clearance > 0 without touch; GRADE_LITERAL=1 for the literal rule); the scorer unit used the
  system python3 without numpy (pinned SYS_PY); first desk_run start failed on a relative $0 (fixed).
- Open: verify the first scored export (23,250), check both progress PNGs; stairs deploy-sim course for the node run; toe cap
  (X2_TOE_BOX) not started; node agent's fix (3) (goal levels carried over by family when the env count changes) not folded in.

## 2026-11-30 8-GPU data-parallel test (test_dist8) and the all-routes run s3_all8 (node acp8, node clock)
- Tests (tracks/acp/test_dist8; code = the multi-GPU code of worktree agent-a043b39f, init runs/s3_z4_r23/latest.pt it 23,824, stage-3
  flags of ops_g8/run_g8.sh, data stage3v5s): T1 1 GPU 12,000 envs: 6.0 s/it (600 it/h), 48k steps/s, util 64 %, 28 GB. T2 torchrun
  8 ranks 96,000 envs: 6.0 s/it (600 it/h), 410k steps/s (8.5x), util 72-80 %, 23.7 GB per GPU; per-rank debug (ACP_DIST_DEBUG=1) kl,
  value loss, actor / planner weight sums, normaliser sums identical on all 8 ranks for 20 iterations; replay ~24k per rank; checkpoints
  written once by rank 0 with gathered per-env tensors (96,000). T3 resume 23,850 -> 23,851 and 23,870 -> 23,871 (the restart transient
  of term / reward is the same as a single-GPU resume). T4 SIGTERM to rank 3: torchrun stopped all ranks (exit -15) in 20 s, the
  supervisor restarted from latest.pt and finished at 23,890, no hang. T5 ops/export_pair.sh on the 8-rank ckpt_023850: all files,
  DONE, pair_eval planner_contacts 0.897 (136 episodes). PASS all five after three fixes:
  1) torchrun rejected the trainer's "--run" (ambiguous prefix of --run-path): test fix `--no-python -- bash`; the merged code passes
     the flags in ACP_TRAIN_ARGS instead.
  2) NCCL hang at iteration 3: planner.Recorder creates fam_ep lazily, so D.total in the metrics ran on some ranks only. Merged code:
     D.any_true guard + zeros on ranks without counters.
  3) Starting with a different env count (36,000-env checkpoint into 12,000 per rank) reset every goal level to 0 (shape check
     g_level.shape[0] == N). Fix in acp/train.py: rebuild the checkpoint's goal mask with setup_goals' formula and carry levels per
     family by name (picks offset by the rank's id0). Retest: goal level mean 8.15 on goal envs (was 0.0). Applied to the merged code.
  Also: rank logs append (>>) across restarts (ops/dist_rank.sh); supervise.sh takes ACP_CODE / ACP_HB / ACP_BACKUP=0 (it hard-coded the
  shared code folder, which would have run the frozen shared code).
- Solid preflight (tools/audit_solid.py v5s on the exact data; table in runs/s3_all8/preflight_solid_v5s.md): every 4x4 / beam / log /
  block / stepping-stone family 0 tiles with height-field-only obstacles; height-field obstacles remain where v5s did not re-stamp:
  ext_slopes 809/811, ext_wedges 400/400, ext_wedge_field 240/240, ext_real_stairs 548/984, ext_gauntlet 512/716, ext_street_front
  221/233, ext_loose_debris 206/618, ext_stairs 82/657, ext_homes 30/89.
- s3_all8 launched 06:58 UTC: `RUN_NAME=s3_all8 CODE_FROM=$T/test_dist8/code_merged bash $T/ops_g8/run_all8.sh $T/runs/s3_v2/ckpt_023000.pt 12000`
  (unit acp-s3_all8 = code_frozen/supervise.sh with ACP_NGPU=8, 96,000 envs total, 23,000 -> 35,000; ACP_APPROACH=1, ACP_MAP_DELAY=1
  steps 5-7, ACP_STRIKE_PERT=1 stage 2, ACP_ZONE=1 default stages, zone_ctrl stage_it=250 win=100 stage0_it=150, family weights of
  run_g8; frozen code hash cb6308e41f7cdcaa = desktop merged code f71bec2162cb93f7 + fix 3 + debug print + supervisor/rank-log edits).
  acp-export-s3_all8 (pairs every 250 -> eval/pair_s3_all8_<it>), acp-zwatch-s3_all8. TensorBoard runs/s3_all8/tb (644, readable by ubuntu).
  First rows: 514-530 it/h (6.75-7.0 s/it), 341-347k steps/s, GPU 78-84 %, 25.1 GB per GPU; goal levels carried (15 -> 23 families,
  level mean 6.59 on goal envs); approach terms firing (11,008 crossings per iteration, stance_gap 0.76, face_before_lift 0.48,
  lambdas 0.75 / 0.60); ranks identical at 12 of 12 iterations. Open: gpu_util in metrics rows is -1 (rank-0 nvidia-smi call fails
  inside the trainer; util read from the heartbeat side instead).
- 2026-11-29 23:30 (desktop clock): s4x4 23,250 scored end to end: 3 good / 1 mixed / 26 bad of 30 (release 4 / 4 / 22). Pattern: lead foot
  0 face hits before lift, lead lift-off 11.9 cm, lead clearance 11.7 cm (release 0.33 / 10.4 / 2.5), but the TRAIL foot hits the face
  before its lift on 0.83 per beam with its last stance at -1.1 cm (pressed against the face), top touches 0.67 per beam; approach 0.81
  m/s (release 0.62). Training side: pace term only 0.1-0.2 % of the reward (raw 0.03-0.1 per step), lambda_stance at its 1.0 cap from
  iteration ~23,100; logs_sq tiles carry v_max 2.0 (copied from the logs generator; the progress reward is paid up to v_max, extended
  tiles use 0.8), the likely reason the approach got faster. Reward per crossing in training: clean 33-34 > bumped 20-25 (1 s window),
  no stalls. Run left untouched (coordinator); candidate change for the next restart: logs_sq v_max 0.8, plus a look at the trail foot
  (no trail-specific term: stance_near_face sums both feet but the crossing events fire on the lead).
- progress_plots.py crashed on a negative error bar from float rounding (clipped at 0); both PNGs now draw.
- 07:16 UTC check (iteration 23,152, one trainer start, no restarts): 514 it/h, 341k steps/s, GPU 73-93 %, 25.1 GB each; 152 of 152
  iterations identical on all 8 ranks; replay ~187k per rank; no NCCL / Traceback lines; goal level mean 6.5, goal success 0.78
  (23,152); approach crossings ~4,500 per iteration, stance_gap EMA 0.72, face_before_lift EMA 0.37, both lambdas at 1.0 (cap) since
  ~23,040; zone stage 1 reached at ~23,150. Test units acp-dtest / acp-dtest6 stopped.

## 2026-11-29 23:37 desktop clock: s4x4 restarted from 23,500 with speed cap / multipliers 2.0 / trail-foot fix / stall penalty (LEDGER row 28)
- User 2026-11-30 (via coordinator): cap 0.5 m/s on every route ("0.81 m/s - can we cap max speed to 0.5 m/s"; no minimum speed: "the
  model can learn to go slow"); multipliers may rise above 1.0; trail foot charged / rewarded like the lead; stalls and in-place
  stepping "not acceptable.. reward hacking like that happened in the past"; baseline line visible on the dark plots.
- Changes (models/acp/code, uncommitted, on top of the node agent's fixes): acp/data.py ACP_VMAX_CAP (default 0.5, 0 = off) clamps every
  route's v_max (move2goal pays only at speed <= v_max; logs tiles had 2.0, extended 0.8) - the node can use it without new data;
  tools/mk_logs_sq.py v_max 0.5 + tools/preflight_logsq.py checks it (tiles regenerated, only v_max changed, old file
  ~/acp_local_data/goals/goal_tiles_logs_sq_vmax2_20261129.json); acp/approach_terms.py: pace V0/V1 0.50/0.70, multiplier bounds
  [0.5, 2.0], toe_face_distance (heel fallback), stall_inplace + terms stall / in_place (-50 / s); acp/zones.py: dft_a / df_lift_a
  (trail foot: a toe pressed past the face line read inf on its own rays because the box top is under it, so stance_near_face,
  face_contact and the stance-gap rate never saw it; now min(toe rays, heel ray - 0.22 m) while the heel is on its floor), 2 s ring
  buffers for progress / touchdowns, routes already finished (g_succ) not eligible, rates weighted by the near-goal scale;
  acp/train.py logs approach/stall_rate, approach/inplace_rate; progress_plots.py + plot_approach.py INK colour (white on dark),
  stall / in-place on the freeze-guard panel; ops/desk_run.sh REFREEZE=1 + ACP_VMAX_CAP; new ops/desk_restart_smoke.sh (wait for a
  checkpoint, stop, 20-it smoke in ~/acp_local_runs/s4x4_smoke, gate, TB marker scalar restart/<tag>, REFREEZE start).
- Tests: approach_terms_test 37 / 37 (new: trail -1 cm charged 1.0, no liftoff, counted in the gap rate; foot on the top not charged;
  lead + trail batch 1.25; stall / in-place / slow walk / near-goal scale; lambda passes 1.0 and caps at 2.0); dist_test, s3_rules_test,
  arms_test PASS. Anti-freeze table (lambda 2, 0.45 m/s): clean +154 > bumped +87 (worst -14) > stalled / in-place -78 then -50 / s
  (LEDGER row 28).
- What went wrong: the restart script's cmp of latest.pt vs ckpt_023500 failed (separate saves, same iteration 23,500; now checks 'it');
  the first smoke crashed at once (app_counts grew 3 -> 6 but the crossing update added 3: fixed with [:3]); the second smoke failed at
  it 10 writing the default heartbeat /mnt/filesystem-g4 (added --heartbeat); the third smoke passed and the run restarted at 23:33,
  but its rows showed in-place rates of 0.1-0.18 late in the smoke from envs standing next to a finished route's last station -> fix
  (g_succ excluded, scale-weighted rates) and a second restart at 23:36:53, again from 23,500. metrics.jsonl therefore holds two short
  aborted segments 23,501-23,516 (old code) and 23,501-~23,515 (first new code) before the live rows; TB has two markers
  (restart/20261130_vmax0.5_lam2_trailfoot_stall and ..._b).
- First rows (23,505-23,540): pace raw 0.32 -> 0.04 per step; stall_rate 0, inplace_rate 0-0.002 (one 0.10 at an iteration with 1 crossing);
  stance_gap rate 0.68-0.70 (0.35-0.45 before: the trail foot is now counted), face_before_lift 0.41-0.47; lambdas 1.64 / 1.44 and
  rising (to the 2.0 cap); goal success 0.99 at 23,539. Open: the multiplier EMA takes iterations with 1-4 crossings (right after a
  restart all goal envs are in step) at full weight - harmless here (rate far above target) but worth a min-crossings guard.

## HOW TO RESUME (current at 2026-11-30 07:17 UTC node clock)
- Running on acp8: acp-s3_all8 (8-rank trainer, runs/s3_all8, 23,000 -> 35,000, ~23 h at 514 it/h), acp-export-s3_all8 (pairs at
  multiples of 250 -> tracks/acp/eval/pair_s3_all8_<it>, log eval/export_s3_all8.log), acp-zwatch-s3_all8 (stage_reports.txt).
  Stop: touch runs/s3_all8/STOP. Launcher ops_g8/run_all8.sh. TensorBoard runs/s3_all8/tb (desktop pulls with ops/tb_serve.sh, NODE_RUN=that dir).
- Check: supervisor.log restarts, metrics.jsonl rows advancing, [dbg] lines identical across train.out / rank*.out (/tmp/an.py pattern),
  approach lambdas pinned at 1.0, zone stage reports, first export at 23,250.
- Code: desktop worktree funny-edison models/acp/code has fix 3 + ACP_DIST_DEBUG line + supervise.sh ACP_CODE/ACP_HB/ACP_BACKUP +
  dist_rank.sh append (uncommitted).
- Desktop s4x4 (2026-11-29 23:40 desktop clock): restarted 23:36:53 from 23,500 (code hash combined 214b47cae103a2ad, code_frozen; older
  copies code_frozen_20261129_2333 / _2336), 23,500 -> 29,000, units acp-s4x4 / acp-s4x4-score / acp-tb unchanged; restart log
  ~/acp_local_runs/s4x4/restart.log. Next checks: lambdas at 2.0, stance_gap / face rates falling, stall / inplace near 0, pace on the
  first deploy-sim score at 23,750 (target <= 0.5 m/s), progress PNGs with the white baseline. The node all-routes run can take the
  same code with ACP_VMAX_CAP=0.5 (default) - restart is the coordinator's call.


## 2026-11-30 07:45 UTC: s3_all8 restarted with the desktop code 214b47cae103a2ad (coordinator)
- Why: desktop-tested changes (data.py v_max cap ACP_VMAX_CAP 0.5 m/s, approach multiplier bounds [0.5, 2.0], zones.py trail-foot
  fix, stall and in-place-stepping penalties 50 per s with finished routes exempt) plus fixes 1-5 of the 8-GPU test.
- Stopped 07:41 at iteration 23,370; restarted from latest.pt = 23,250 (the 20-minute latest had not been rewritten yet; 120
  iterations lost). Old frozen copy kept as runs/s3_all8/code_frozen_v1_cb6308e4 (+ code_hash_v1_cb6308e4.txt). New frozen copy
  runs/s3_all8/code_frozen, combined hash e67026adb29849db (node-side, includes ops/tools; the desktop's 214b47ca hash covers its own
  file set). TensorBoard: same tb folder, scalar run/restart_marker = 1 at step 23,250.
- sha256 of code_frozen/acp/*.py (node) vs desktop worktree models/acp/code/acp/*.py: IDENTICAL, 17 of 17 files (first 12 hex):
  e3b0c44298fc __init__.py
  8b1e50e6cf01 approach_terms.py
  6a0dcf21be42 approach_terms_test.py
  4ae2e59effae arms.py
  a72a2b91b861 arms_test.py
  b90acff2a907 data.py
  e4cb462a6beb dist.py
  9eb02f6d4dbf dist_test.py
  b842ab904e60 env.py
  16321b1f1c7d goals.py
  404c831a4f0e latency.py
  2cf68fed24f2 planner.py
  952ef16fdff7 prof.py
  1d65e132c964 s3_rules_test.py
  7fd0535f51d2 tblog.py
  ad1f45304585 train.py
  913aa84646d6 zones.py
- 08:01 UTC check after the restart (23,251 -> 23,407, one trainer start): 514 it/h, 333k steps/s, GPU 73-94 %, 25.1 GB; 407 of 407
  iterations identical on all ranks. At 23,407: stall_rate 0.0011, inplace_rate 0.023, stance_gap 0.69 (EMA 0.72), face_before_lift
  0.25 (EMA 0.28), both lambdas at the new cap 2.0 (stance_gap since ~23,330), pace share -0.0004 of reward; goal success 0.79, goal
  level mean 7.17, zone stage 2. Open: the stance-gap and face-before-lift rates stay above target with lambdas pinned at the cap.

## 2026-11-30 00:05 desktop clock: node exports scored on the desktop (4x4s + new stairs course), min-crossings guard
- Node scorer: unit acp-all8-score = models/acp/code/ops/node_score_loop.sh (NODE / NODE_EVAL / NODE_RUN in the unit env, never in
  files): every 5 min lists <node eval>/pair_s3_all8_<it> read-only, takes DONE or (actor.npz + planner_attn.onnx + adapter_card.json
  older than 10 min: the node's exporter writes no DONE), rsyncs it to ~/acp_local_runs/node_s3_all8/pairs, builds tracker.onnx,
  runs desk_score_export.sh -> models/acp/all8_progress.md, all8_progress_metrics.png / _training.png (node metrics.jsonl pulled),
  TensorBoard ~/acp_node_tb/deploy (node/deploy in acp-tb; acp-tb-sync restarted for the node training tb).
  One deploy sim at a time: desk_score_export.sh now holds a flock (~/acp_local_runs/.deploy_sim.lock) per walk (file replaced
  atomically, the s4x4 scorer uses it too). First: 23,250 (pre-restart code) 2 good / 2 mixed / 19 bad of 23 graded (walk 3 graded
  only 3 beams), trail face-before-lift 0.79, trail stance gap 3.6 cm, approach 0.64 m/s.
- Stairs course: scene stairs2 (deploy/hiking/sim/make_scene.py STAIRS2: A 5 x 10 cm risers / 30 cm treads at x 1.5, B 5 x 15 cm /
  28 cm at x 7.5, 1.2 m landings, down again, solid wall_* boxes, 6 m wide); models/acp/stairs/stairs_metrics.py (replay, per riser
  per foot stance gap, lift-off gap, clearance over the nose, riser / nose contacts, heel overhang; GOOD / MIXED / BAD; true-scale chart
  walk1/stairs.png), stairs_summary.py (all8_stairs.md, all8_progress_stairs.png, TB deploy_stairs/), ops/desk_score_stairs.sh (2 walks,
  same flock), unit acp-all8-stairs = ops/node_stairs_loop.sh (after each 4x4 score). Baseline release s3_v2 23,000 in
  models/acp/stairs/baseline_release: 3 good / 4 mixed / 13 bad of 20; node 23,250: 0 / 13 / 7. Pattern on both: the climb is
  step-over-two (each foot lifts from one tread below, lead stance gap ~29 cm), and the trail toe stands pressed against the next riser
  (stance gap -0.3 / +0.5 cm, riser contact share trail 0.7 / 1.0) - the same trail-foot defect as on the 4x4s.
- Fixes during the build: fall check counted the walk running off the floor end (x > 21 m) -> course-only; clearance taken while a
  pressed toe was inside the riser (-15 cm) -> toe 1+ cm past the face; stair profile drawing.
- Min-crossings guard (acp/train.py, ACP_APPROACH_MIN_CROSS default 50): iterations with fewer crossings log their rates but do not
  move the multiplier EMA. In the code for the next node restart; the running s4x4 keeps its frozen code.

- HOW TO RESUME addendum (2026-11-30 00:05): desktop units acp-all8-score, acp-all8-stairs, acp-tb-sync (plus acp-s4x4, -score, acp-tb);
  logs ~/acp_local_runs/node_s3_all8/score.log, stairs.log; outputs models/acp/all8_progress.md, all8_stairs.md, all8_progress_*.png.


## 2026-11-30 01:10 desktop clock: swing_brush approach term, s4x4 restart from 24,750 (LEDGER row 31)
- What went wrong: s4x4 24,000 / 24,250 fixed the near face (0 hits, both feet ~21 cm back) but the swinging foot brushes the beam's far
  top edge on almost every crossing (land_short 0.93-1.0 per beam). Replay trace (24,000 walk1 beam 2, trail): the foot lands with the
  mid-foot on the far edge, stops ~0.08 s (9 mm penetration), then slides on and down to the floor. Training counted any top contact as a
  free step-on, so nothing charged it.
- Fix: term swing_brush (acp/approach_terms.py swing_brush_candidate / swing_brush_step / swing_brush_sequence; zones.py block (9);
  train.py rate swing_brush = brushed swings / crossings, cluttered families out). Swing = lift-off from a foothold until a loaded
  (Fz >= 100 N) still (|v_xy| <= 0.1, vz > -0.3) foothold confirmed after 0.15 s in a row; brush step = swing & any force > 5 N &
  obstacle within 4 cm of a sole point (4 cm above the lift-off ground) & not loaded-still & not charged by face_contact (no double
  charge). Value min(F / 100 N, 1); first 0.1 s and loaded-still steps held back, freed only by a confirmed foothold ON THE TOP, charged
  when the foot moves on or lands elsewhere. W -200 / s, multiplier target 0.10, band 0.03, bounds 0.5-2.0 (starts 0.5 on resume).
  Scorer approach_score.py: same functions on the 2 ms replay; face_contact now near face only (training's definition).
  Tests: approach_terms_test 53 / 53.
- Recording scores (brushed beams lead/trail of 10; brush cost per beam at lambda 1): s4x4 24,000 10/9 9/10 10/10, 27-31;
  24,250 9/9 7/8 10/8, 30-33; g0.9 0/0, 0 (beams 2-7: 0 s); pert g0.9 2.6; ramp6 release step-ons (0.5-0.6 s top stances) free, residual
  near-edge swing strikes 3.5-4.9 per beam. Files: scratchpad sb/*.txt (per beam), LEDGER row 31 has the table.
- Anti-freeze at lambda 2: clean +154 > s4x4-type brushed +92 > bumped+brush +25 > bumped worst+brush -76 > stalled -78 (then -50 / s).
  Largest one-step charge 16 (30 % of the fall loss). The bottom of the order is close: if stalls rise after the restart, lower W first.
- Restart: unit acp-s4x4-restart-sb (~/acp_local_runs/s4x4/restart_swing_brush.sh): waits ckpt 24,750, smoke 20 it, TB marker
  restart/swing_brush, REFREEZE start; on a failed smoke it resumes the old frozen code. Next checks: rate_swing_brush falling from ~1.0,
  lambda_swing_brush climbing to 2.0, stall / inplace rates still ~0, deploy-sim land_short at 25,000+.
- 01:36 update: first attempt (01:13) failed in the smoke (zones app_counts[3:] slice, now [3:6]); the fallback resumed the old code at
  24,750 with no loss. Second attempt restarted from 25,000 at 01:35:54, code hash 0cfceaeb77810dff, TB marker restart/swing_brush.
  Smoke (25,000-25,020): rate_swing_brush 0.71-0.91 per crossing (matches the deploy-sim land_short), lambda 0.58 -> 0.60, share of
  reward -7.5 % (largest approach term), stall 0-0.0002, in-place 0.005, stance_gap 0.16-0.18, face_before_lift 0.03.
  WATCH: at lambda 2 the share would be ~-25 %. If stall / inplace rise above ~0.01 or goal success drops, lower ACP_APPROACH_W
  swing_brush to 100 first (anti-freeze bottom is -76 vs -78).
HOW TO RESUME addendum (2026-11-30 01:40 desktop): acp-s4x4 runs 25,000 -> 29,000 with swing_brush; scorer acp-s4x4-score scores
  25,250+; compare land_short and the new brush columns (approach_score.py) with 24,000 / 24,250.

## 2026-11-30 09:47 node clock: s3_all8 restart/pace (LEDGER row 32)
- What went wrong: s3_all8 improves in training but its deploy-sim approach on straight 4x4s sped up 0.40 -> 0.49 -> 0.59 m/s
  (23,250 -> 24,000; bad 8 -> 14 -> 19 of 30). move2goal pays a flat 40 / s for 0.1-0.5 m/s, and pace_near_obstacle (V0 0.50,
  weight 1 / s) was 0.04 % of the reward (raw 0.022): nothing pulled the approach below the cap.
- Fix (acp/approach_terms.py): V0 0.40, V1 0.60, weight 35 / s (= move2goal 40 / s x 0.884 paid share on s3_all8 24,229-24,248; at
  0.60 m/s the 1 m zone costs 58 = the 59 of progress earned there). No pull below 0.40; stall / in-place 50 / s unchanged.
  swing_brush switchable: ACP_SWING_BRUSH (default 0 = no term, no multiplier; rate_swing_brush still logged). The desktop s4x4 run
  froze its code with the term on: it must set ACP_SWING_BRUSH=1 at any refreeze. approach_score.py keeps the brush in its totals.
- Logging (zones.py app_fam, train.py approach_family_logs): approach/pace_speed_near_face, pace_mean, pace_over_v0_share,
  pace_over_050_share, crossings_lead/_trail, rate_stance_gap_lead/_trail, rate_face_before_lift_lead/_trail, overall (cluttered
  families out) and /<family>; TB through metrics. Lead / trail = AT.lead_trail (other foot crossed within 1 s -> trail).
- Reward-hacking table (models/acp/pace_order.py): per crossing, lambda 2: 0.40 m/s clean +174 > bumped +107 > worst +6 > stalled
  -78; 0.45: +134 / +67 / -34; 0.50: +103 / +36 / -65. Above the cap a crossing falls below a 2 s stall (move2goal already pays 0
  there), but per second 0.55 m/s (-21) still beats standing (-50) and slowing is the best move. Deploy recordings with the new
  weight: 24,000 pace 1.0-1.8 per beam (-37..-63 reward per beam), 23,500's 0.25 m/s walks ~0.
- Tests: approach_terms_test 66 / 66 (brush off and on), approach_logs_test 11 / 11 (new), s3_rules, dist PASS (desktop + node).
- Restart: trainer stopped 09:46:00 at 24,312 (restart_pace.sh; its run_all8.sh call failed without sudo, and its check read old
  metrics rows: false RESTART_PACE_DONE, removed); restart_pace2.sh started it 09:47:13 from latest.pt = 24,250 with
  ACP_SWING_BRUSH=0 (unit env checked), code hash 8431f1a9c16541d9, frozen acp/ = worktree acp/ (sha256, 18 files identical).
  TB marker restart/pace at 24,250. Old code: runs/s3_all8/code_frozen_v2_e67026adb29849db. run_all8.sh takes EXTRA_ENV now.
  restart_pace2.sh watches 30 min: >= 15 new metrics rows = RESTART_PACE_DONE, else falls back to the old code (RESTART_PACE_FAILED).
- First rows 24,251-24,255 (all envs just reset, so early-episode heavy): training speed near faces 0.27 m/s (ext_single_beams 0.25,
  ext_stairs 0.33), only 5 % of near-face steps above 0.40, 1 % above 0.50; pace share -0.6 % (was -0.04 %). So in TRAINING the
  policy is not fast near faces: the 0.59 m/s seen in the deploy sim is largely a training-to-deploy-sim gap; watch whether
  pace_speed_near_face on ext_single_beams climbs, and compare the deploy-sim approach_mps at 24,500 / 24,750.
  Lead / trail: stance-gap lead 0.53 / trail 0.58, face-before-lift lead 0.09 / trail 0.07; crossings lead 448 vs trail 246 per
  iteration: the 1 s window (LT_WIN) misses slow trail crossings and counts them as lead - raise to ~2 s at the next code change
  (metrics only, not worth a restart). stall 0.0001, in-place 0.0013, lambdas 2.0, swing_brush unweighted (rate 1.7 logged).
HOW TO RESUME addendum (2026-11-30 09:49 node clock): s3_all8 trains 24,250 -> 35,000 with code 8431f1a9c16541d9 (restart/pace);
  RESTART_PACE_DONE / _FAILED in the run dir (restart_pace2.sh, 30-min watch with fall-back to code_frozen_v2_e67026adb29849db).
  Next checks: deploy-sim approach_mps and bad count for pairs 24,500+ (desktop acp-all8-score, models/acp/all8_progress.md);
  approach/pace_speed_near_face/ext_single_beams; stall / in-place rates stay < 0.01; goal success holds ~0.79.

2026-11-30 11:20 UTC: node s3_all8 restarted 11:10 from 24,9xx with the logs_sq family (straight square-on 4x4s) + ACP_SWING_BRUSH=1 (user: "do it"). Live: logs_sq success 1.0, swing_brush rate 0.65 with lambda already at the 2.0 cap, logs_sq face-before-lift lead 0.32 / trail 0.23, pace near face 0.30 m/s. Node stairs 24,750: 0 good / 10 mixed / 10 bad of 20. Local s4x4 25,250 regression check: specialised (apparatus 24/50 vs 46), gantry straight-4x4 test only.

## 2026-11-30 10:45-12:05 node clock: s3_all8 + logs_sq family + swing_brush (user-approved), then a fall collapse (LEDGER rows 33-34)
- Family weights (ACP_GOAL_FAM_W + logs_sq:12, pattern 100): logs_sq 12 % of goal envs = 6 % of all envs (5,760 of 96,000); ext_single_beams,
  ext_beam_fields, ext_beam_pile, ext_log_corridors, logs 12 % each (4x4-type 72 %); ext_stairs, stairs_up, stairs_down, ext_real_stairs,
  ext_nosed_stairs 3 % each; 13 others 1 % each. Data: goal_tiles_v5s_lsq.json (v5s 7,833 + logs_sq 240, the desktop's v_max-0.5 file md5 0bd9049f),
  cfg data/cfg/stage3v5s_lsq_sets.json. Merge script: scratch merge_lsq.py logic (shared fields asserted equal, names unique).
- Preflight: `preflight_logsq.py goal_tiles_logs_sq.json` -> "tiles 240, levels [0..9], v_max [0.5], bad 0 []" (rc 0).
  `audit_solid.py v5s_lsq` (runs/s3_all8/preflight_solid_v5s_lsq.md): logs_sq 0 / 240 tiles with height-field-only obstacles, 1.0 solid shape per
  tile; every other family identical to preflight_solid_v5s.md (4x4 / beam / log / stairs_up/down families 0 raster-only; ext_slopes 809/811,
  ext_wedges 400/400, ext_wedge_field 240/240, ext_real_stairs 548/984, ext_gauntlet 512/716, ext_street_front 221/233, ext_loose_debris 206/618,
  ext_stairs 82/657, ext_homes 30/89 as before).
- What went wrong 1: first restart 11:07 died in data loading: all 8 ranks built the new label cache labels_stage3v5s_lsq_sets.json.pt at once and
  ranks 3 / 5 read it half-written (EOFError). Fallback ran. Cache verified (723,003 frames, v5s prefix bit-identical) and the retry worked.
  Code fix still open: data.py should build the cache on rank 0 only (temp file + rename) and the others wait.
- restart/logsq_brush 11:10:47 from latest.pt 24,922, code 4bbe45887063f336 (= worktree, 172 files sha256 identical). After 20 min: ranks identical,
  no NCCL errors, levels carried, logs_sq trains (success 0.98, level rising from 0), stall 0.003, in-place 0.012, lambda_swing_brush 2.0 after
  60 it, reward share -22..-35 %.
- What went wrong 2: falls rose. First on stairs and wedges (stairs_up 0.50 -> 0.75, ext_nosed_stairs 0.46 -> 0.67); reason found: a swing toe on
  a riser counts as a brush, and a flight of brushed risers (~600 at lambda 2) costs more than a fall (~53). Fix (row 34, zones.py SB_FAMS /
  ACP_SWING_BRUSH_FAMS, exact names, empty = all): brush charged only in the six 4x4 families. restart/sb_fams 11:41:39 from 25,171, code
  1330f4c9483f407d (= worktree, 172 files identical).
- What went wrong 3 (OPEN, serious): the fix did not stop it. Falls are rising in EVERY family, charged or not: goal/fall 0.16 (24,770-24,917,
  no brush) -> 0.25 (25,050) -> 0.38 (25,160) -> 0.50 (25,330); success 0.72 -> 0.43; ext_single_beams fall 0.06 -> 0.64, ext_beam_fields
  0.07 -> 0.56, ext_wedges 0.20 -> 0.79, stairs_up 0.50 -> 0.97. logs / logs_sq still ~0.9 success. stall 0.001, in-place 0.010, kl 0.010.
  The only change common to this window is swing_brush on (lambda at the 2.0 cap from 60 iterations in). Rollback written, NOT copied or run (the
  permission check refused it as outside the approval): models/acp/code/ops_g8/restart_brush_off.sh (copy to the node ops_g8/) = stop, keep latest as latest_brush_<it>.pt, latest.pt =
  ckpt_024750 (last pre-brush checkpoint), logs_sq kept, ACP_SWING_BRUSH=0, same frozen code. Recommendation: run it now.
- Desktop s4x4 check for the coordinator: its brush run trains only logs_sq routes, so a fall rise on other terrain could not show there.
HOW TO RESUME addendum (2026-11-30 12:05 node clock): s3_all8 trains from 25,171 with logs_sq + swing_brush in the 4x4 families (code 1330f4c9,
  RESTART_SBF_DONE). Falls are rising; next action, once approved: copy models/acp/code/ops_g8/restart_brush_off.sh to the node ops_g8/ and run it as ubuntu
  (marker RESTART_BOFF_DONE / _FAILED, log runs/s3_all8/restart_boff.log); then check goal/fall back to ~0.16 within 200 it. Old frozen code dirs:
  code_frozen_v3_8431f1a9 (pace), code_frozen_v4_4bbe4588 (logsq_brush), code_frozen_failed_lsq_1 (identical to v4). Watch scripts:
  scratchpad lsq_rates.py, trend.py, falls.py (copies in node /tmp).

## 2026-11-30 17:10 UTC (node clock): dataset harvested-motions, release pair walks as reference motions (harvest agent)
User's idea (USER_RULES 2026-11-30 late, harvest entries): fresh ACP stage-1 training later from reference motions harvested from the RELEASE pair's
clean sim walks (s3_v2 ckpt_023000 only; never s4x4 / s3_all8 / s3_v6*), plus Pico and existing sets. Coordinator: dataset name
`harvested-motions` -> /mnt/filesystem-g4/tracks/acp/data/harvested-motions/ (run subfolder release_20261130/); private / internal only
(release pair was trained on a third-party motion set whose licence forbids redistribution); node filesystem only, no repo copy.
- Format (acp/data.py load_sets): joblib pkl {name: root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) MJCF order, fps 50} + props json
  {name: [{kind, center, half, yaw}]}; contacts are derived by the loader from kinematics + terrain. Harvested clips stay in WORLD coordinates
  of the v5s map, so a cfg using them needs hmap = hmap_ext_v5s_40mm.npz and hmap_phys = hmap_ext_v5s_phys_40mm.npz; props = the route's
  tile boxes + tile walls within 2 m of the path. Load test passed (pilot: 29 clips load, foot contact 0.70 / 0.67, other bodies 0).
- Code: runs/harvest_20261130/code_snapshot = desktop models/acp/code (acp/) + the node's gear_sonic (the local copy lacks the MJCF assets),
  patched by tools/patch_env.py with three inert harvest hooks in acp/env.py (force_clip = fixed route per env; harvest_yaw = Table S2
  reset-yaw jitter in eval mode; goal_scale = goal length). Tools: tools/harvest_drive.py (GPU), harvest_metrics.py (CPU, terrain truth),
  harvest_select.py (thresholds -> clips, manifest, per-family per-rule rejection report). Launcher runs/harvest_20261130/run_drive.sh
  (release flags X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1, + ACP_GOAL_T_FAMS=all, ACP_TOE_ONLY=1 for the
  toe/heel force split; eval mode = no noise / DR, no ACP_ZONE = no strike, no map delay = perfect maps).
- Pilot (ext_single_beams, 50 routes x goal 0.9 / 1.0): 97/100 reached the goal, 1 fall; 50-env batches 790-970 s per 1000 walks.
  Strict filter (all user thresholds) keeps 7 segments = 39 s of 1,140 s (3.4 %), 0 whole walks. Biggest cuts (share of frames):
  plan miss > 5 cm 46 % (median miss 4.0 cm, p75 6.7), torso pitch dev > 6 deg 42 %, torso roll > 6 deg 34 %, waist > 8 deg 29 %,
  speed > 0.5 m/s 26 % (1 s mean; release walks 0.58 / 0.69 m/s median peak at goal 0.9 / 1.0), foothold not still 0.15 s 23 %
  (mostly 1-4 frame toe taps on the beam), 3 cm edge margin 19 %. Release upper body: torso roll peak 12 deg, pitch dev 14 deg, waist
  roll / pitch peak 9 / 13 deg (medians per walk). Without upper-body / speed / plan rules: 41 clips, 252 s (22 %).
  Pilot written with plan 8 cm, roll 10, pitch 12, waist 12, rate 85 (28 clips, 174 s) ONLY for the load test; thresholds are NOT
  loosened for the dataset until the user decides (coordinator brief: "tell me before loosening").
- Full drive started 17:06 UTC in tmux harvest_full: all 23 families x all 7,833 routes x goal 0.85 / 0.9 / 1.0, then the five 4x4
  families at 0.95 (out runs/harvest_20261130/full/, DONEa / DONEb markers, drivea.log / driveb.log). Deterministic (eval mode), so
  one walk per route and goal length.
- Open: Pico arm replacement (render 3 clips first), retrofit of 4x4 crossings at other angles, deploy-sim g0.9 crossings (conversion
  not yet checked), on-top cap in cluttered families (implemented in select), README with provenance in the dataset folder.

## 2026-11-30 09:07 desktop clock (17:07 UTC): next1 LOCAL run from release with the next-run plan (LEDGER row 35)
- What: docs/EXPERIMENTS_4X4_LIFT.md "Plan for the next run", user-approved for a local test. New terms in models/acp/code/acp/next_terms.py
  (each behind a switch, default off), wired in zones.py (toe-only face force, capped liftoff/clearance, descent terms in `_descent`),
  env.py (per-foot-part contact forces F_part_xy/z; turn_head, turn_prog, turn_alt progress gate, ACP_PSI_TOL), approach_terms.py
  (desc weights + 3 multipliers), train.py (descent/* logs). Unit tests: acp/next_terms_test.py (60 PASS), approach_terms_test PASS.
- Flags: models/acp/code/ops/next1_flags.env. Run script: ops/desk_next1.sh (preflight | start | stop), scorer ops/desk_score_next1.sh
  (beams 3 walks, stairs 2 walks with the new DESCENT section of models/acp/stairs/stairs_metrics.py, angled 4x4s 20 deg 2 walks + map-use
  check models/acp/next1/map_use.py from the node black box, flat walk models/acp/next1/flat_metrics.py: speed, turn rate, torso tilt;
  row by models/acp/next1/next1_summary.py -> <run>/next1_scores.jsonl/.md, TensorBoard deploy_next1/).
- Preflight (tools/preflight_next1.py, release in the loop, 12 x 23 families): family shares 4.3 % each; desc terms only in the four stairs
  families; release descents heel gap med 17.5 cm, support < 10 cm 29 %. Three preflight bugs fixed before launch (ledger row 35).
- Went wrong / fixed: (1) nosing term charged good landings tight to the riser (no lower bound on heel height) -> NOSE_LOW 5 cm;
  (2) landings judged at the first touch while the heel was still over the upper tread -> judged after 5 contact steps; (3) landing tread
  taken under the sole's mid point, so a foot standing on the upper nosing with the forefoot overhanging read as a lower-tread landing
  with heel gap < 0 -> rays from the heel point. (4) stairs_metrics DESC edges were one tread off (first descending edge at xa+5T+1.2).
- Solid audit (tools/audit_solid.py v5s): height-field-only obstacles remain in ext_real_stairs 548/984 tiles, ext_gauntlet 512/716,
  ext_street_front 221/233, ext_loose_debris 206/618, ext_stairs 82/657, ext_homes 30/89 (+ slopes / wedges, ramps by design); single
  beams, beam fields, stairs_up/down, nosed stairs, logs: all solid. Same data as s3_all8; not changed (user: use the existing routes).

- 09:50 smoke (23,000-23,474, 5-6 s/it, no crash / NaN): goal success 0.44 -> 0.64-0.68, falls 0.29 -> 0.15 (s3_all8 same span
  0.65-0.79 / 0.12-0.18, different family mix); stall 0.002, in-place 0.033-0.044 (watch: must stay near 0); descent far-landing rate
  0.86 -> 0.81, heel gap mean 21.8 -> 19.9 cm, lambda desc_far 1.5 (cap), desc_short 2.0, stance_gap 2.0.
- Scored 23,250 vs release (scores_release/next1_summary.json): 4x4 clean 0/25 vs 4/30, angled good 0/19 vs 0/20, stairs up good 3 vs 3
  (bad 9 vs 15), down heel gap med 16.0 vs 20.6 cm, support < 10 cm 30 % vs 55 %, flat 0.88 vs 0.61 m/s with torso tilt 14 vs 6 deg,
  turn in place 0.55 / 0.38 vs 0.96 / 0.72 rad/s, map use: planned step flips when the obstacle is erased 0.8 % vs 65 %.
  Flat A/B (models/acp/next1/flat_ab.sh): s4x4 23,250 also 0.81 m/s, s3_all8 23,250 also 13 deg tilt and a lost left turn: the
  first checkpoint after release is disturbed in every run; not attributed to the new terms yet. Judge from 23,750 on.
- Coordinator 2026-11-30: beam-length randomisation requested then CANCELLED (no code written). Short-block course added instead:
  scene blocks12 (deploy/hiking/sim/make_scene.py, 12 solid 4x4 blocks 1 ft / 2 ft x yaw 0/20/45), metrics
  models/acp/next1/blocks_metrics.py, in desk_score_next1.sh from 23,500 on. Release: 1 good / 5 bad / 6 missed (lateral drift), fell.
- map_use.py counts occupancy flips separately (planner targets of non-stepping feet are 0; first version mixed them into dz).

## HOW TO RESUME (current at 2026-11-30 09:55 desktop clock)
- Running (desktop): acp-next1 (trainer, 23,000 -> 29,000, ~5.3 s/it: 250 its ~22 min), acp-next1-score (per-250 scorer: beams 3,
  stairs 2, angled 2 + map use, blocks 1, flat 1 walk; ~25 min per checkpoint, may lag), acp-tb (desk_next1 added).
- Per checkpoint: ~/acp_local_runs/next1/next1_scores.md / .jsonl vs ~/acp_local_runs/next1/scores_release/next1_summary.json;
  trend: python3 models/acp/next1/train_trend.py ~/acp_local_runs/next1 100 ~/acp_local_runs/node_s3_all8
- Stop: bash models/acp/code/ops/desk_next1.sh stop; systemctl --user stop acp-next1-score.
- Open: in-place rate ~3.5 %; turn rate and flat tilt after the first checkpoint; 4x4 face contact unchanged so far.
- Nothing committed. Node not touched.
- 2026-11-30 late: best5 (user "best 5 of all ... can't go with zero clips"): data/harvested-motions/best5/ (25 clips, tools/harvest_best5.py;
  weights in its manifest; every broken rule listed per clip; red_flags.npz). Stairs entries marked PENDING (raster stairs, re-harvest
  by another agent). Renders: models/acp/renders_harvest_20261130/best5/ (sheet_*.png, mp4s; red sphere = rule broken at that foot).
  Best 4x4 crossings break only speed / upper-body tilt (penalty 5.9-8.5); best blocks 0.1-5.0; stepping stones 92-108 (every window
  has several straddling / edge / unstable footholds).

## next2 (2026-11-30 late, desktop): walk-quality switches (user: speed band 0.3-0.5, stable-walk credit, stop goal reward after 2 s)
- Code (uncommitted): acp/next_terms.py 5-7 (speed_band l.178, stable_walk l.192, stand_cap l.198; unit tests in next_terms_test.py, ALL PASS);
  env.py 106 (G stable_walk 10), 798 (band replaces g_v), 820 (final-goal cap: 2 s cumulative stable or 6 s inside, then 0; no early end,
  because timeouts are bootstrapped), 857 (stable_walk from torso_link xmat / cvel and pelvis v across the waypoint line; gated by the band).
  tools/reward_table_next2.py (CPU route table), tools/preflight_next2.py, ops/next2_flags.env, ops/desk_next2.sh (copy of desk_next1.sh).
  Scoring: next1/flat_metrics.py walk_share_03_05 / walk_share_gt05 -> summary flat_band / flat_fast (md file keeps the name next1_scores.md in the next2 dir).
- Band per user correction: 1 on 0.3-0.5, 0.5 at 0.6, 0 at 0.7 m/s.
- Preflight (release): walking speed share 0.3-0.5 = 0.40, >0.5 = 0.37; torso pitch median -4.23 deg -> ACP_SW_P0 -0.074; stable_walk mean 0.11
  (0.3-0.5) / 0.03 (0.6-0.7) / 0 (>0.7); after the cap the release earns +0.74 / s (no fall incentive). Route table 6 m: OLD rush 0.5 1240 >
  calm 0.4 1231; NEW calm 0.4 1061 > rush 0.5 swaying 806 > rush 0.6 328 > 0.7 116; slow 0.3 calm 1376 is the new optimum.
- Flat deploy-sim baseline: release 0.61 m/s, band share 0.15; next1 23,250 0.88 m/s, band share 0 (next1 rushed more).
- What went wrong: first next2 start OOMed in warp graph launch (4 times, supervisor restarts) at 8192 envs; next1 already sat at 32.0 of
  32.6 GB. Fix: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in next2_flags.env -> 29.6 GB, no OOM since 10:18. Failed attempt's metrics
  kept as metrics_oom_attempt.jsonl.
- next1 stopped cleanly at ~23,500 (ckpts 23,250 / 23,500 scored; acp-next1-score stopped). Its data, scores, TB kept in ~/acp_local_runs/next1.

## 2026-11-30 late (node 6000 + desktop CPU): data v5t, every obstacle solid; sim realism config and hard gate (LEDGER row 37)
- What went wrong: stairs / street-front / homes / slopes / wedge obstacles were 4 cm height-field steps in the training physics (the
  user saw zigzag nosings in a harvest render). Causes found: (a) stamp_tile flattened the physics raster under an in-raster box only where
  the raster equalled the box top within 3 cm, so the edge cells of rotated / adjacent treads stayed raster columns; (b) every mesh
  (wedges, paving slabs, ring-sector steps, cylinders, rocks, plants) went into the physics raster (as heights or AABB columns); (c)
  terrain-park draws real_stairs' bowed / wedge / sloping treads only in the raster (no box); (d) the v5 rows' tiles sat 2 cm (v2 rows
  ~1 cm) off the raster's cell centres, so raster edges and solid boxes disagreed; (e) the env picked wall slots by box centre distance
  to the route's waypoints (long risers / rails in the middle of a leg were dropped); (f) the old audit counted raised cells, not steps,
  and only the 4x4 families were strict.
- Fix: tools/import_extended_v5.py SOLID_ALL=1 + tools/solid_prims.py: every box and mesh -> solid boxes (wedges/slabs one box per
  top face, roof wedges exact; right wedges (lean > 1 cm) keep their exact raster top and get riser boxes on their faces; cylinders /
  tyres / poles 4-8 box unions; rocks / plants 1-3 layered discs; ring-sector steps one box per arc piece with <= 1 cm sagitta); every
  remaining raster step gets a riser box (traced edge, least-squares straight pieces, top following the upper surface, raster lowered
  8 cm behind the edge so the height field's ramp is inside the box); the physics raster is the floor with every solid cut out and
  refilled from the tile's ground; last resort (counted, 251 in all) a 6 cm box over an isolated step cell. Tiles resampled at 1 cm
  onto the raster grid (pool4). wall_slots 256; acp/data.py wall_order = footprint distance to the route polyline (tools/audit_solid.py
  the same in numpy). Slopes: smooth ground stays raster (exact in a height field); only their steps (driveway curbs) became boxes.
- Data v5t (node data/): goal_tiles_v5t.json, clips/hmap_ext_v5t_{,phys_}40mm.npz, cfg/stage3v5t_sets.json (19 families, without
  ext_stepping_stones / ext_loose_debris / ext_beam_pile / ext_gauntlet, equal weights, Pico sets as v5s, wall_slots 256). Same 5,683
  routes as v5s minus the skipped families (100 turn-station routes moved a few cm: their spot is picked on the realigned scan raster).
  Conversion: 28,166 solid boxes in 590 tiles (11,436 riser boxes, 795 mesh faces, 471 rocks/plants, 122+99 cylinders, 78 ring
  sectors, 452 right wedges kept as raster top + risers, 92 meshes under 3 cm left as raster bumps, 251 last-resort cell boxes).
- Audit (new rule: raster steps > 4 cm and >= 2x the same-signed steps beside them, within 0.6 m of a route polyline, outside every solid
  within 2 cm; plus solids within 0.6 m of a route dropped by the slot cap): v5t 0 tiles in every family (data/solid_audit_stage3v5t_sets.md).
  v5s by the same rule: ext_real_stairs 536/984, ext_stairs 76/657, ext_street_front 198/233, ext_homes 33/89, ext_slopes 66/811,
  ext_wedges 400/400, ext_wedge_field 240/240, ext_gauntlet 490/716, ext_loose_debris 222/618.
- Renders (before v5s / after v5t, height field grey + solid boxes blue): docs/findings/solid_stairs_20261130/{real_stairs_angled_flight,
  ext_stairs_amphitheatre,street_front}.png (repo, desktop). The amphitheatre's v5s nosings are a 4 cm zigzag; v5t: clean arcs of boxes.
- Re-harvest (node 6000, tmux solidv5t, runs/harvest_20261130/run_solid_v5t.sh, code runs/harvest_20261130/code_snapshot_v5t = snapshot +
  wall_order + HARVEST_TERRAIN): ext_real_stairs, ext_stairs, ext_street_front, ext_homes, ext_slopes, ext_wedges, ext_wedge_field on v5t,
  goal lengths 0.85 / 0.9 / 1.0, same release pair and flags; metrics on the v5t terrain; reference_all, release_20261130/provisional and
  strict re-selected from (v7 walks of the other families + v5t walks); the old content of each moved to <folder>/old_raster_v5s/.
  Markers full_v5t/V5T_DONE / V5T_FAILED; per-family counts full_v5t/counts.txt.
  RESULT (done): drive 10,242 walks (3,414 routes x 3 goal lengths), 8,477 successful, 769 s. Clips kept, reference_all (stairs
  families no longer pending; superseded no-stairs build in reference_all/_superseded_nostairs/): ext_real_stairs 653, ext_stairs 721,
  ext_street_front 300, ext_homes 69 (old 73), ext_slopes 1,021 (1,013), ext_wedges 169 (231), ext_wedge_field 47 (118); also now in:
  stairs_up 68, stairs_down 293, ext_nosed_stairs 205; total 4,440 clips / 800 min. provisional new/old: real_stairs 281/233,
  stairs 330/326, street_front 54/64, homes 45/40, slopes 175/170, wedges 60/64, wedge_field 40/20; strict 42/36, 54/59, 4/3, 3/1,
  17/15, 9/8, 4/2. Fewer wedge clips: solid wedge faces now register as stumbles (real contacts, no longer height-field ramps).
  Walk index fix: walks index goal tiles by position; goal set goal_tiles_v5tall.json = v5t + skipped families' v5s tiles (harvest only).
- Sim realism config (user: "a config file that needs to be loaded for every sim ... hard requirement"): config/sim_realism.yaml (repo
  root; node copy /mnt/filesystem-g4/tracks/acp/config/), loader config/sim_realism.py, tests config/test_sim_realism.py (9 pass).
  Loaded by acp/train.py (via acp/realism_gate.py), supervise.sh, supervise_g8.sh, ops/desk_next1.sh, ops/desk_run.sh (env), the
  harvest drive (code_snapshot_v5t), deploy/hiking/sim/run_sim.sh, bridge_run.py, make_scene.py, eval/harness.py. Training requires
  ACP_STRIKE_PERT=1 (P 0.4, zones constants), ACP_VMAX_CAP 0.5, zero height-field obstacles in the trained families; deviation only by
  SIM_REALISM_OVERRIDE / ACP_ALLOW_HEIGHTFIELD (red, recorded). The running next1 (code_frozen) is untouched.
- Open: (1) deploy-sim scenes built from terrain tiles have the same artifact: park 23,244, park_all 43,556, full_v5 52,395 uncovered
  raster steps (beams10, blocks12: 0); make_scene now refuses such a scene on rebuild; make_scene needs the solid_prims conversion.
  (2) eval/harness.py loads the config and records its sha256, but its course geometry is not yet audited. (3) the clip sets' own terrain
  raster (v2h base) is not covered by the goal-tile audit. (4) skipped families (stepping stones, loose debris, beam pile, gauntlet) are
  not converted in v5t. (5) MuJoCo "nefc overflow (njmax 450)" warnings occur in the drive (also in the v5s drive: 96 in drivea).

## HOW TO RESUME (current at 2026-11-30 10:25 desktop clock)
- Running (desktop): acp-next2 (trainer 23,000 -> 29,000 from release, ~5 s/it, first ckpt 23,250 ~10:40), acp-next2-score (per-250 scorer,
  same as next1). Run ~/acp_local_runs/next2; scores next2/next1_scores.md; LEDGER row 36.
- Smoke 23,001-23,066 clean: success 0.587 (next1 same its 0.591), fall 0.232 (0.215); move2goal raw 0.56 (0.83), standatgoal 0.08 (0.25),
  stable_walk raw 0.058.
- Next check: 23,250 / 23,500 scores: flat_band (target up from 0.15), flat_mps (target 0.3-0.5), falls and beams vs next1.
- Stop: bash models/acp/code/ops/desk_next2.sh stop; systemctl --user stop acp-next2-score. acp-tb not yet pointed at next2.
- Nothing committed. Node, robot, G1 not touched.
- 18:40 UTC (node): coordinator / user rounds after the first report, all applied (no re-drive): relaxed tier; obstacle ENGAGEMENT required
  (crossing = swing >= 4 cm above both stances, step up / down >= 4 cm, incline >= 5 deg; flat_turns exempt) with clips cut to the moment
  (5 footfalls before / after; stair flights, ramps and hills whole); in-place turns, START and STOP moments; phase-1 clean tier
  (clean_phase1: no stumble / fall / slip, face contacts counted not rejected) + any_engaged fallback (NOT CLEAN); families the fresh
  run skips (beam_pile, gauntlet, loose_debris, stepping_stones) left out of relaxed / curated / rolling video. metrics_v5.pkl.
- Rolling review: desktop unit harvest-rolling.service (systemctl --user stop harvest-rolling) every 15 min runs
  runs/harvest_20261130/rolling_node.sh on the node: picks (rolling_pick.py, sections START / IN-PLACE TURN / STEPS / RAMPS / OBSTACLES /
  SLOPES / OTHER / STOP), skips if unchanged or the 6000 GPU is in use (any compute app or > 500 MiB), renders with EGL, composes on the
  node, desktop copies all_families_<HHMM>.{mp4,png} to models/acp/renders_harvest_20261130/rolling/ and writes CHANGED. Add the solid
  stairs re-harvest as a top tier with "solid": true in runs/harvest_20261130/rolling_tiers.json when it lands.
- 18:45 UTC: obstacle slots now require a real moment (no start / stop window; beams / logs crossing x2; blocks crossing or step up;
  stairs / ramps / slopes whole moments). all_families_1840 rendered before the user's "count first" request; rolling loop STOPPED
  pending the user's confirmation of the per-family table (planned picks in runs/harvest_20261130/rolling/pick_planned.json). Resume:
  systemd-run --user --unit=harvest-rolling -p MemoryMax=2G --setenv=HOME=$HOME bash models/acp/renders_harvest_20261130/rolling/tools/rolling_desktop.sh
  (after deleting runs/harvest_20261130/rolling/last_sig on the node so the planned pick renders at once).
- 19:30 UTC: reference_all (user decision: fresh model from all-route references): data/harvested-motions/reference_all/, 2,329 whole
  walks, 395 min (tools/harvest_reference_all.py on metrics_v7.pkl). Phase 1 = no stumble / fall / slip. Two definition fixes on the way:
  slip now measured while the foot is still and loaded (the old loaded-run travel counted heel-to-toe roll: slopes 1,344 -> 766 walks
  rejected); stumble frames where a toe / heel touches an obstacle face are not counted (face contacts are not a phase-1 rejection).
  Stumbles still reject 85-95 % of the 4x4 / block walks. Stairs families and street_front pending (no solid re-harvest on the node yet).
  Load test with the own Pico sets passed (acp.data.Dataset, cuda while idle, 21 s: 3,096 clips, 851 prop slots, foot contact 0.69).
  Arm fix: self-collision frames 34,907 -> 3,010 (611 clips still touch). Review video work paused; v6 tiers built, loop stopped.
- Data v5t + sim realism gate (2026-11-30 late): see the section above; re-harvest check: node full_v5t/V5T_DONE and counts.txt; the fresh run uses data/cfg/stage3v5t_sets.json and must pass python -m acp.realism_gate.
- 19:55 UTC: family videos ON HOLD (user: no glitches): stage-1 props were yaw-only, so tilted v5t solids were flattened (wedges 330 / 407
  boxes, wedge field 1,373 / 2,094, slopes 617, real stairs 3,394, street front 441, homes 307, ext_stairs 64, beams 45). Reported; the other
  agent adds full rotation to the props. Ready on my side: harvest_render / harvest_video draw props with "quat"; HARVEST_PROPS selects the
  props file; clip_check2.py checks every clip against the simulator's colliders (foot terrain box + 12 sole spheres: through > 1 cm into
  any box or below the raster, float > 2 cm while still, props vs tile objects within 2 m: missing / misrotated); families_build.py picks
  per family with the check and replaces failing clips. Tested on the current props: logs 13 clips pass (4 replaced), corridor 14 (3),
  single beams fail on "objects" as expected until the fix. Watcher tmux harvest_famfix (runs/harvest_20261130/families_after_fix.sh) waits
  for reference_all/harvest_release_props_quat*.json, then builds picks, renders every family when the GPU is free, composes on the node
  (families/<fam>.mp4, <fam>_1fps.png); marker families_v5t/ALL_DONE, log families_v5t/after_fix.log. Still to do after it: copy to
  models/acp/renders_harvest_20261130/families/, look at every 1 fps sheet, report check numbers per family (must be 0) with paths.

## next3 (2026-11-30 late, desktop): stability as a multiplier (user via coordinator)
- User: stability "should only compete with the speed reward and stand and stop reward at the end". Code: next_terms.py ACP_STABLE_MULT
  (stab_score, stab_mult at the end of the file): move2goal (band + at-goal part) and standatgoal x (0.5 + 0.5 s); s = exp(-k/2), same k as
  stable_walk (sideways measure = |v_lat| while walking, whole pelvis speed inside a waypoint disc). env.py: mult block before tg = dict(...);
  diagnostics dbg_* (weight 0): s while walking and the walking-speed distribution in the flat families (flat_turns, corridor) ->
  metrics raw/goal/dbg_flat_* (share = dbg_flat_x / dbg_flat_walk). Tests 90 PASS. ops/next3_flags.env (STABLE_WALK=0, STABLE_MULT=1), ops/desk_next3.sh.
- Route table (6 m, multiplier): calm 0.4 875 > calm 0.4 swaying 710 > brisk 0.5 674 > rush 0.5 swaying 590 > rush 0.6 235 > 0.7 110; slow 0.3 calm 1130.
- Preflight (release): walking speed share 0.3-0.5 0.395, >0.5 0.377; final-goal reward 32 / s while paying, +0.61 / s after the cap.
- next2 stopped cleanly 11:36 at 23,750 (scores 23,250 / 23,500 / 23,750 by acp-next2-score, still running to finish).
- WHAT WENT WRONG: next3 cannot start. The other agent's sim realism gate (config/sim_realism.yaml, acp/realism_gate.py, also called inside
  acp.train) refuses the data next1 / next2 trained on (cfg stage3next1_sets.json, goal tiles v5s): height-field-only obstacles in
  ext_wedges 400, ext_homes 33, ext_street_front 198, ext_stairs 76, ext_wedge_field 240, ext_real_stairs 536, ext_loose_debris 222,
  ext_gauntlet 490, ext_slopes 66 tiles. 20 refused starts (first diagnosed wrongly as the stall check; desk_next3.sh now runs the gate
  before the unit and passes SIM_REALISM_CONFIG, and the stall check counts from the trainer start). Not overridden (user's hard rule;
  ACP_ALLOW_HEIGHTFIELD would be a user-visible deviation). Escalated to the coordinator: shared data / another agent's gate.
## HOW TO RESUME (current at 2026-11-30 12:15 desktop clock)
- GPU idle: acp-next3 refused by the realism gate (above). Nothing else of mine training. acp-next2-score finishing next2 scores.
- The fix exists on the node: LEDGER row 37 (other agent), data v5t, cfg stage3v5t_sets.json (19 families, all solid, gate passes). Not on the
  desktop yet (I may not touch the node). Once copied to ~/acp_local_data with local paths: cd models/acp/code/ops; systemctl --user
  reset-failed acp-next3; DCFG=<local v5t cfg>.json REFREEZE=1 bash desk_next3.sh start (re-run preflight on v5t first: rm the old
  preflight/DONE, DCFG=... bash desk_next3.sh preflight). next3 then differs from next1/next2 in data too (v5t, 19 families).
- Smoke checks: python snippet on ~/acp_local_runs/next3/metrics.jsonl, raw/goal/dbg_flat_* shares vs deploy-sim flat (next2 23,250 0.404 m/s, 23,500 0.886).
- 2026-11-30 late (desktop): data v5t copied from the single-GPU node (read / copy only): clips/hmap_ext_v5t_40mm.npz + _phys, goals/goal_tiles_v5t.json,
  audit/solid_audit_stage3v5t_sets.{json,md}, cfg/stage3v5t_sets.node.json (original); local cfg ~/acp_local_data/cfg/stage3v5t_sets.json (dir,
  armfix, goal_tiles rewritten, nothing else). The 61 reference files it lists are md5-identical to the desktop copies; the v5t files md5-checked.
  Placed in ~/acp_local_data (the launcher's DATA), not ~/acp_local/data. Realism gate on it (current acp/realism_gate.py, being edited by another
  agent): REFUSED (rc 3): gs2dn_v2_props.json 63 and gs2lo_v1_props.json 78 world solids without "quat"; goal_tiles_v5t.json has no cached object
  audit (*.objaudit_s3_ws256_*.json), not on the node either. The node copies are the same, so the node would refuse too. next3 not started; escalated.

## Full-rotation props + solid everything (data v5u), 2026-11-30 night (ACP props-fix agent)
- Defect: stage-1 props kept only the yaw (gear_sonic/supermimic/terrain.py; harvest_metrics.boxes_of yaw = 2 atan2(qz, qw)), which flattened
  tilted solids. reference_all non-yaw boxes: wedges 3,175/3,663, wedge_field 1,591/2,388, slopes 2,734/5,863, real_stairs 10,148/27,759,
  street_front 5,652/19,091, homes 959/3,292, stairs 1,437/18,496, single_beams 104/437. Also: the per-size mocap slots would need 12,962
  slots for reference_all; v5t still had right wedges / ramps as height field + risers (452), door headers left out, and the 256 wall-slot cap
  dropped street_front solids within 2 m of a route (most on one tile: 368).
- Code (repo models/acp/code, node copy runs/props_quat_20261130/code):
  terrain.py: Terrain stores per clip K boxes (centre, half, quat; rot when tilted); height = vertical-line slab test, penetration in the box
  frame; props "quat" wins over "yaw"; legacy per-size mocap refused above ACP_PROP_SLOTS_MAX 512; cfg "prop_world_slots": true = K per-world
  box geoms (add_world_slots, init quat non-identity: MuJoCo's geom_sameframe otherwise ignores a later quat). assets.build_x2(prop_world_slots),
  env._put_slots (walls and props), data.py (box_top for exclude_step_over; goal walls: a solid within 2 m dropped by wall_slots -> RuntimeError).
  solid_prims._profile_solid (right wedges, ramps, trapezoids: slab + end column + columns, no lean); import_extended_v5 SOLID_EVERYTHING
  (door headers solid). tools/audit_objects.py (per tile: source objects within 2 m of the route vs loaded solids, inside-point coverage
  >= 95 %, icospheres 90 %; flat covers < 4 cm = ground; stair_zone not an object), tools/props_from_tiles.py (3.5 m), tools/clip_props_check.py.
  realism_gate: solid_objects (wall boxes need quat; stage-1 and stage-3 object audits, cached beside the goal tiles by sha256),
  families_or_refuse (goal tiles without a trained family refused); config/sim_realism._cached_audit refuses no goal tiles / no hmap_phys.
- Tests (all pass): python -m acp.terrain_quat_test (20 deg pitched box: mocap + world-slot pose, MuJoCo mj_ray = height query, penetration,
  yaw-only files unchanged, overflow refused); python tools/solid_prims_profile_test.py; python -m acp.realism_gate_test.
- Data v5u (node data/): goal_tiles_v5u.json, clips/hmap_ext_v5u_{,phys_}40mm.npz, cfg/stage3v5u_sets.json (wall_slots 373), same 5,683 routes
  as v5t (0 differences). Object audit stage 3: 0 dropped in every family (cache goals/goal_tiles_v5u.json.objaudit_s3_ws373_0a7d1ab72d36696b.json;
  desktop copy in ~/acp_local_data with cfg/stage3v5u_sets.json; gate passes there: stage3 dropped 0, heightfield 0 in 19 families).
  v5t by the same audit: wedges ~490, wedge_field ~3,189, door headers 331, street_front paving / cap drops (refused, correctly).
- gs2dn_v2_props.json (63) / gs2lo_v1_props.json (78): generated upright corridor walls (yaw 0) given quat [1,0,0,0], node + desktop, backups *.bak_noquat_20261130.
- Stage-1 props from v5u (staging, NOT published): data/harvested-motions/_staging_props_quat/props_quat_v5u.json (4,343 clips, max 373 boxes
  per clip). Stage-1 audit: 25 dropped (ext_stairs 13, ext_street_front 12; objects longer than the 3.5 m pick radius, to fix). Clip check
  (segments; through = corner > 3 cm under on > 5 % frames; floating = stance gap > 3 cm on > 10 %): before (old props + v5t phys) / after
  (v5u props + phys): wedges through 209 -> 4, floating 65 -> 4 of 257; wedge_field 63 -> 8, 13 -> 11 of 89; slopes 3 -> 1, 0 -> 0 of 1,295.
  The coordinator's bar for publishing: 0 through > 1 cm, 0 float > 2 cm, after re-harvesting wedges / wedge_field / homes / street_front on v5u.
- Mistake: a first draft of reference_all/harvest_release_props_quat.json (yaw-matched) existed 19:48-19:55 UTC; the render watcher
  (tmux harvest_famfix) caught it at 19:54:21; moved to _staging_props_quat/draft_v1_walk_near.json; coordinator told.

## v5u re-harvest, whole-object props, physics-truth foot check (2026-11-30 night, ACP props agent 2; LEDGER row 40)
- Re-harvest (node 6000, runs/harvest_20261130/run_v5u4.sh, full_v5u/): ext_wedges, ext_wedge_field, ext_homes, ext_street_front on v5u, same
  release pair / flags / glens 0.85, 0.9, 1.0 / phase-1 filter / arm fix; 2,886 walks, 2,518 successful, 356 s. Clips old (v5t) -> new (v5u):
  wedges 169 -> 176, wedge_field 47 -> 61, homes 69 -> 71, street_front 300 -> 293; reference_all now 4,456 clips; the previous top-level files
  are in reference_all/old_v5t/. Code: runs/harvest_20261130/code_snapshot_v5u = repo models/acp/code (2026-11-30 night) + the 3 inert
  harvest hooks now also in repo acp/env.py (force_clip, harvest_yaw, goal_scale) + harvest tools of code_snapshot_v5t; harvest_metrics.py
  there reads full rotation (boxes_of quat, vertical slab top; was yaw = 2 atan2(qz, qw), flat tops); config_sr/ = repo config/ (node
  config/sim_realism.py is older); tools/simcheck -> /mnt/filesystem-g4/tools/simcheck; gear_sonic/data copied from v5t snapshot.
- Props: tools/props_from_tiles.py keeps boxes within 2 m of route / walk PLUS every box holding an inside sample of any extended_v5 source
  object reaching 2 m (per-tile cache, KD-tree); half extents < 5 mm raised to 5 mm (v5u homes has 12 zero-thickness panels: MuJoCo refuses
  size 0; data defect still in goal_tiles_v5u.json, import_extended_v5 to fix). Staged: data/harvested-motions/_staging_props_quat/
  props_quat_v5u_final.json. Stage-1 object audit: 0 dropped in every family (was 25: ext_stairs 13, street_front 12).
- Clip check (tools/clip_props_check.py, rewritten: 12 collision spheres per foot with exact sphere-box distance, foot terrain box underside,
  4 sole corners; planted = recorded Fz > 30 N from the raw drive files, loader segments aligned): NOT 0. v1 (spheres + corners) per family
  through / floating: e.g. ext_stairs 673 / 245 of 1,133, stairs_down 320 / 68 of 329, ext_slopes 635 / 0 of 1,295, flat_turns 22 / 0 of 94;
  by spheres alone: stairs 453, stairs_down 232, real_stairs 316, wedges 70, slopes 3, flat_turns 0. runs/props_quat_20261130/ccu_out_v1_spheres.json,
  v2 with the foot box (done): through 3,608, floating 1,073 -> 509 of 4,456 (e.g. wedges floating 50 -> 21, stairs_down 68 -> 27); ccu2_out.json.
- Diagnosis: (1) MuJoCo replay of the recorded walks in their own tile model (tools/replay_contact_check.py; rcc_*.json): the SIMULATOR sinks
  feet 1.0-1.2 cm into solid boxes at heel strike (1,193 of 4,397 clips > 1 cm, all box contacts; 2 frames typical, Fz 600-1,200 N); the height
  field only 2-3 mm. Cause: obstacle boxes keep MuJoCo's default solref 0.02, the height field has ACP_HF_FIX solref 0.01 + priority 1. The
  props geometry agrees with the physics (sphere-through counts match the replay: stairs_down 232 vs 238, slopes 3 vs 2). (2) Sole corners are
  not collision geometry: a pitched foot puts a rectangle corner ~1 cm "under" a surface the spheres only touch (flat_turns: corners 22 clips,
  spheres 0; slopes 630 vs 3). Excluding corners from the bar was refused by the permission classifier: needs the user's / coordinator's word.
  (3) "Floating" loaded feet: MuJoCo replay shows the load on the foot terrain box resting on an obstacle edge with every sphere past the edge
  (blocks, beams, homes) -> foot box added to the check (v2). A few have no contact at all in v5s-harvested families (blocks, beams, logs,
  nosed stairs; harvested on v5s physics, never re-harvested solid).
- Fix candidate: ACP_BOX_SOLREF=<s> (gear_sonic/supermimic/terrain.box_contact, repo + snapshot; unset = old behaviour) gives walls, wall slots,
  prop slots and per-world prop slots the height field's contact. Pilot runs/harvest_20261130/pilot_solref (ext_stairs / real_stairs / wedges /
  wedge_field, 25 routes each, glen 1.0): solref 0.02 -> 13 of 25 kept clips > 1 cm, 25 clean of 100; 0.01 -> 0 of 37, 37 clean, falls 2 vs 5.
  Running: full re-harvest of all 19 families with ACP_BOX_SOLREF=0.01 into data/harvested-motions/_staging_reference_all_s01 (run_s01.sh,
  tmux harvest_s01, out full_v5u_s01/, marker S01_DONE / S01_FAILED), then props, audit, clip check (cc_out.json), replay (rcc_*.json).
  NOT done: the same solref in training (env), eval (eval/x2.py) and config/sim_realism.yaml - shared, coordinator's call; publishing.
- Gate item 4 done: models/acp/zone_eval.py gate_course() runs sim_realism.require + harness.solid_gate on every rebuilt course (exit 3);
  pull_eval_s3v5.sh: start gate (config/sim_realism.py check eval_harness), refused() marks a pair REFUSED on exit 3 or a refusal in the log
  (apparatus, routes, zone_eval, strike zone_eval). Test models/acp/zone_eval_gate_test.py: 8 pass (python3 -m pytest, desktop).
- Mistake: a pgrep -f kill of a diag process also matched its own ssh shell (no harm; nothing else killed). Use pids from ps, not -f.

## HOW TO RESUME (previous, 2026-11-30 ~21:40 UTC node clock)
- Running (node 6000): tmux harvest_s01 (GPU drive then CPU props / audit / check / replay; marker runs/harvest_20261130/full_v5u_s01/S01_DONE,
  about 1.5 h from 21:21); tmux harvest_famfix (render
  watcher, not ours, untouched). Nothing published: reference_all/harvest_release_props_quat.json does not exist. Nothing committed.
- Next: read full_v5u_s01/cc_out.json + rcc_*.json. If spheres / foot box through = 0 and floating = 0 (corners reported apart), and the
  coordinator approves ACP_BOX_SOLREF=0.01 for training + eval + sim_realism.yaml (and the corner question), swap the staging set into
  reference_all (old -> reference_all/old_v5u_soft/), write props to a temp name, rename to reference_all/harvest_release_props_quat.json
  LAST, write reference_all/load_test_cfg.json (hmap/hmap_phys v5u, props = that file, "prop_world_slots": true, "props_goal_tiles":
  goal_tiles_v5u.json, Pico 1128 sets as before) and run python -m acp.realism_gate + the Dataset load test (CPU if the watcher uses the GPU).

## HOW TO RESUME (previous, 2026-11-30 ~21:30 UTC node clock)
- Nothing running from this work (tmux acp_v5u finished). Node GPU untouched. Nothing committed.
- Next (coordinator 2026-11-30): re-harvest ext_wedges, ext_wedge_field, ext_homes, ext_street_front on v5u on the 6000 node (GPU idle
  check, one job; same release pair / flags / phase-1 filter / arm fix as runs/harvest_20261130/run_solid_v5t.sh + run_refall_v5t.sh with
  HARVEST_TERRAIN=v5u, a v5uall goal set = v5u + skipped families as v5tall); old clips of those families to reference_all/old_v5t/; then
  props_from_tiles.py on v5u for ALL clips (fix the 25 stage-1 drops: pick every box of an object reaching 2 m, not a fixed radius), audit
  (0 dropped), clip check (0 through > 1 cm, 0 float > 2 cm; tighten clip_props_check thresholds), then write to a temp name and rename
  to reference_all/harvest_release_props_quat.json LAST (render watcher fires on that pattern) and add "props_goal_tiles" + "prop_world_slots": true to the stage-1 cfg.
- Open: gate item (4) zone_eval.py / pull_eval_s3v5.sh must load audited data (not done); audit_solid's 0.6 m / yaw-only reading
  superseded by audit_objects in the gate (audit_solid still runs as the height-field check).
## HOW TO RESUME (current at 2026-11-30 12:40 desktop clock)
- Running: acp-next3 (trainer, data v5u ~/acp_local_data/cfg/stage3v5u_sets.json, 19 families, gate passed: 0 height-field-only; release 23,000 ->
  29,000, 8192 envs, 30.0 GB, ~4 s/it), acp-next3-score (per-250 deploy-sim scorer), acp-next2-score (finishing next2). Launched from the current tree (REFREEZE=1).
- next3 differs from next1/next2 in data (solid v5u, 19 families): compare against release only.
- First rates 23,035-23,049: success 0.744, fall 0.175; flat-family training walk mean 0.432 m/s, share <0.3 0.18, 0.3-0.5 0.51, 0.5-0.7 0.28,
  >0.7 0.03; stability s while walking 0.145. Preflight (release, v5u): walking share 0.3-0.5 0.40, >0.5 0.38; after-cap reward +0.63 / s.
- Flat share from metrics: raw/goal/dbg_flat_x / raw/goal/dbg_flat_walk. Next check: 23,250 / 23,500 deploy-sim flat speed vs training flat speed.
- Stop: bash models/acp/code/ops/desk_next3.sh stop; systemctl --user stop acp-next3-score. Refused-attempt files kept as *.v5s_refused.
- 2026-11-30 late checks (CPU / logs, next3 untouched): (1) turning: training not worse (flat_turns success 0.16 -> 0.55 over 23,000-24,300,
  turn_alt raw 0.0014 -> 0.0022, turn_prog ~0.045 flat); the deploy-sim turn L at 23,750 = refusal (15 deg in 7 s, 0 steps; release 412 deg,
  23,250 416 deg). Turn R at 23,750 129 deg. Cause candidates: the pad's constant re-anchored bearing (never shrinks) is unlike station turns;
  the stand cap removes the final-goal turning incentive after 6 s inside the disc (next2 / next3 only; next1 also declined 0.55 -> 0.33).
  (2) speed: deploy walk = unit goal 1 m ahead refreshed every step (node.py PadGoal), training = approaching waypoints; training flat speed
  0.36-0.38 (share 0.3-0.5 0.63) at the same iterations; deploy flat swings 0.375 / 0.359 / 0.816 (23,250 / 23,500 / 23,750), as in next1 / next2.
  Design for gamepad-style (carrot) routes: docs/EXPERIMENTS_4X4_LIFT.md, last section.

## Contact = floor everywhere, foot ring, collision-only clip check, s01 published (2026-11-30 late, ACP contact agent; LEDGER row 42)
- User rules (via coordinator): boxes get the floor's contact everywhere ("apply same as the floor"); clip check pass / fail on collision
  geometry only (12 sole spheres + foot box), sole-outline corners reported; foot ring approved ("Add them"); sole corners matter (toe bump).
- Config: config/sim_realism.yaml `contact` {solref [0.01, 1], priority 1, solimp null, foot_ring true, foot_terrain false}, in all four
  entries. config/sim_realism.py: contact_settings, set_geom_contact, apply_contact_spec (every colliding non-robot geom; solids also get
  conaffinity bit 2), add_terrain_feet, FOOT_RING / add_foot_ring / add_foot_colliders, check_contact_model (solref, priority, bit 2,
  ring present with exact size / place / bits, box absent; override only SIM_REALISM_OVERRIDE="contact=off"); check_mjcf_scene calls it
  (eval harness solid_gate, zone_eval gate_course, deploy run_sim scene check, make_scene).
- Training: gear_sonic/supermimic/terrain.py contact_params() (floor = ACP_HF_FIX solref 0.01 / priority 1; boxes follow the floor,
  ACP_BOX_SOLREF still overrides), box_contact uses it for walls / wall slots / prop slots / per-world prop slots, add_hfield too;
  assets.build_x2: MJCF floor plane gets the floor contact (it was 0.02 under the height field's zero cells), FOOT_RING behind
  ACP_FOOT_RING=1 (replaces the terrain foot box); acp/realism_gate.check adds solref / priority / foot_ring / foot_terrain to the
  acp_training check and refuses box != floor; check_model() on the compiled model, called in acp/train.py after Dataset.
  ops/nebius_flags.env: ACP_BOX_SOLREF=0.01 ACP_FOOT_RING=1. acp/data.py: goal tile walls' half extents floored at 5 mm.
- Eval: eval/x2.py build() applies add_foot_colliders + apply_contact_spec (terrain plane / height field, walls, solids, loose objects).
  Eval physics changed (stiffer floor and obstacles, ring): pre-change numbers not directly comparable (docs/EVAL.md entry needed: coordinator).
- Deploy sim: make_scene.py applies the same before writing scene.xml; flat scenes get check_contact_model. Rebuilt flat, beam, beam:1.2,
  beams10, beams10_up:6, blocks12, stairs2, park, park_all, full_v5 (docker gr00t-x2sim, run_sim env), all pass the scene gate; old ones in
  deploy/hiking/sim/scenes/_pre_contact_20261130/ (scratch script rebuild_scenes.sh, log scenes/_rebuild_contact.log).
- Ring vs box evidence (MuJoCo C, free foot with the 11 low sole spheres, scratch ring_test.py): toe corner into a post face at 0.5 m/s:
  3.4 cm past with sole spheres only, 0.1 cm box, 0.1 cm ring; thin nosing edge (sole +1.2..+3.0 cm): forward travel in 0.4 s 7.7 cm box,
  9.7 cm ring = spheres only (box snags); heel into a step behind: ring_heel contact; standing: sole spheres only. Decision: ring replaces box.
  Ring geoms {side}_ring_{toe|heel|side}_{i}: toe x 0.133 (NT.foot_part toe region), heel x -0.057, side x 0.006 / 0.070 (y +-0.05).
  CPU step cost +4.4 % (114 vs 109 us, 41 boxes); GPU cost not measured (desktop GPU runs next3).
- Tests: config/test_contact.py (constants = training; training / eval / deploy-sim models: toe into a box face -> ring_toe contact, heel ->
  ring_heel, standing on a box -> sole spheres only; ring missing or soft boxes refused) 4 pass; config/test_sim_realism.py 9;
  eval/test_solid_gate.py 6; models/acp/zone_eval_gate_test.py 8; deploy/hiking/sim/test_scene_gate.py 6 (fixture XML given the contact
  defaults); acp.realism_gate_test, acp.terrain_quat_test pass.
- Clip check (tools/clip_props_check.py, v3 on node as code_snapshot_v5u/tools/clip_props_check_v3.py): THROUGH = spheres or foot box > 1 cm;
  corners reported (corners_over_1cm_reported); new: toe / heel face contacts of the foot box (front / back face within 5 mm of a box);
  --fz-shift diagnosis. s01 staging (5,634 clips, 7,906 loader segments; full_v5u_s01/cc3/cc_shift0.json): through 230 segments
  (stairs_down 100: heel strikes on treads still sink ~1.1 cm at solref 0.01; same as the floor would), floating 1,003 segments, 796 of
  them a single frame. Fz shifted -1 / +1 frame: floating 1,641 / 2,060, so the alignment is right; single frames are touchdown / lift-off
  sampling at 50 Hz (a foot moving 1 m/s covers 2 cm per frame). Rule used: floating on >= 2 frames (1 frame: 1,082 clips would go; 3: 407).
- Dropped (any failing segment drops the clip): 566 of 5,634 -> 5,068: blocks 24/87, corridor 12/359, beam_fields 32/109, ext_blocks 13/94,
  homes 5/85, log_corridors 6/32, nosed_stairs 82/278, real_stairs 114/914, single_beams 26/158, slopes 4/1,044, ext_stairs 62/1,036,
  street_front 8/331, tight_spots 5/87, wedge_field 16/108, wedges 12/213, flat_turns 1/88, logs 23/111, stairs_down 101/324, stairs_up 20/176.
  Corners > 1 cm (reported, segments): e.g. ext_stairs 1,062, real_stairs 938, slopes 666, flat_turns 26. Toe-face contact segments:
  ext_stairs 512, real_stairs 309, stairs_up 165; heel: real_stairs 33, ext_stairs 31.
- Homes walls: 12 tile_walls with half z = 0 (homes_L3_v0 79-86, homes_L7_v0 77-80, 3.2 x 1.3 cm). Fixed in code, not in the data file:
  import_extended_v5.py floors box_half at 5 mm on load (next import), acp/data.py floors goal walls at 5 mm, props_from_tiles already did.
  goal_tiles_v5u.json NOT rewritten (shared; other runs may read it). Also thin (< 5 mm, not zero): loose_debris 368, wedge_field 12, street_front 2.
- Publish: runs/harvest_20261130/s01_publish.sh (tmux acp_pub_s01; code_pub_s01 = repo code + config of this work): published 2026-11-30T23:03:18Z: reference_all = 5,068 s01 clips (old top-level files in reference_all/old_pre_s01/), harvest_release_props_quat.json renamed in last, load_test_cfg.json (v5u hmap / hmap_phys, prop_world_slots, props_goal_tiles goal_tiles_v5u, Pico 1128 x3). Object audit 0 dropped; clip check after filtering 0 through / 0 floating (>= 2 frames; 538 single-frame segments left); realism gate ok (Nebius flags), Dataset load test 7,214 segments, 956 min, prop K 365, contact gate 540 geoms ok. Deploy-sim scenes: first rebuild baked the temp folder into absolute paths (refused scoring walks of next3); paths fixed, 10 scenes gate ok
- Mistake (no harm): a waiter used `pgrep -f` inside an ssh command, which matched its own shell and never ended; stopped the waiter
  (no kill on the node). Use the process count with `grep -v grep` or pids.

## HOW TO RESUME (current at 2026-11-30 ~23:00 UTC node clock)
- Node 6000: nothing of ours running (publish done: PUB_FAILED marker is only the first gate call without the run flags; the gate + load
  test re-ran with ops/nebius_flags.env via s01_gate_load.sh: pub/GATE_DONE, gate.log, load.log);
  tmux harvest_famfix (render watcher, not ours; fires on reference_all/harvest_release_props_quat.json). GPU untouched. Nothing committed.
- Next: coordinator: docs/EVAL.md entry for the contact change (eval physics), FINDINGS entry; the other agent's env.py terms can charge
  {side}_ring_toe_* only. Nebius fresh run picks up ACP_BOX_SOLREF=0.01 ACP_FOOT_RING=1 from ops/nebius_flags.env (gate refuses otherwise).
- Open: GPU speed cost of the ring (measure when a GPU is free); goal_tiles_v5u.json zero walls (re-import or patch when no run reads it).


## s3_ft1 restart work, 2026-12-01 (ACP agent; detail in docs/FINDINGS.md 2026-12-01 entries, models/acp/LEDGER.md rows 45-47)
- LR-only restart LIVE since 13:45 UTC from ckpt_027000: ACP_FT_LR_MAX 2.5e-5 (flags.env, backup flags.env.bak_pre_lr_20261201); lr at cap, kl ~0.0015.
- Crash causes: 11:35 = planner Recorder history slot overflow at odd MAXT 3371 (acp/planner.py, test acp/crash_fix_test.py); 05:39 = label
  cache written by all ranks at once (acp/data.py atomic save, self-healing load). Fixed in the package code, not in the running code_frozen.
- Phantom risers: tools/solid_prims.py raster_risers fixed (slab + caps + lower boxes; no box past its source cells + 3 cm); data v5z
  (v5u families) new files; gate config/sim_realism.py riser_reach in acp/realism_gate.py and eval/harness.py solid_gate. v5u fails, v5z passes.
  v5w (MAX_TILT only), v5x / v5y (box-hungry first versions) are superseded files in data/ (not used; delete only with the coordinator).
- Package switch script: models/acp/code/ops_g8/fresh/ft_switch_r2.sh, PKG=datafix (data v5z + crash fix + riser gate on the live LR,
  wall_slots 512) and PKG=full (adds beam pile, wall-station routes, ACP_SEEN_FOOTMAX; data v5w must be re-imported with the final
  solid_prims first: delete nothing, use a new tag, e.g. TAG=v5zb SKIP without ext_beam_pile, and point DTAG at it). Node staging:
  runs/ft1_r2_prep (code_src, logs, audits), run dir files runs/finetune_ft1/{code_df,flags_df.env,cfg/ft_s3_df.json,DF_PREPARED}.

## HOW TO RESUME (current at 2026-12-01 ~15:00 UTC node clock)
- Running: acp-s3_ft1 (LR 2.5e-5, from 27,000), acp-export-s3_ft1, acp-ftscore-ft1. Nothing else of ours on the GPU.
- Prepared (not switched): PKG=datafix. Go (coordinator, on the user's go):
  ssh <acp8> 'PKG=datafix bash /mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/code_df/ops_g8/fresh/ft_switch_r2.sh go'
  waits for the next checkpoint, STOP, latest.pt = that checkpoint, starts with code_df / flags_df.env / cfg ft_s3_df.json; log
  runs/finetune_ft1/switch_df.log. After go check: [realism] line incl. riser_reach, s/it vs before (wall_slots 373 -> 512), heartbeat.
- Open: PKG=full needs a beam-pile import with the final solid_prims (see above) and a fresh prepare; eval cache rebuild for 'ours' is the
  eval monitor's (scratch rebuild: 0 risers past 3 cm); route_seen_test runs on the desktop only.

## Waist depth student for s3_ft1 28,250 on the single-GPU node "acp" (2026-12-01, helper agent) - PAUSED
- Kit: /mnt/filesystem-g4/tracks/acp/students/kit_ft1 (repo subset, pair_s3_ft1_028250 copy, init/fine_y3_last, venvs ~/acpd_env (cu128) and
  ~/acpd_cpu (CPU torch) on the node). Chain run_ft1.sh: data_r1 (record, extended_v5 training tiles, route-eval tiles excluded) -> data_d1
  (DAgger fine_y3_last) -> ft1_a (fine-tune fine_y3_last, new data only: seen-map labels have walls at real height) -> data_d2 -> ft1_b.
- 2026-12-01 ~17:30 UTC PAUSED on the coordinator's word (GPU for the planner-feedback test): unit acpd-ft1 stopped at data_r1 411/512 courses;
  partial data kept in runs/data_r1_part1 (nothing deleted). GPU free (no compute process). Still running, CPU only, nice 15: baseline scoring
  units acpd-score-base / acpd-score-base2 (teacher 28,250 perfect on ours / ours_v2, fine_y3_last with 28,250 and with release under robot noise).
- HOW TO RESUME: on the coordinator's word, on the node: `systemd-run --user --unit acpd-ft1 --collect -p MemoryMax=180G -p MemorySwapMax=0 bash
  /mnt/filesystem-g4/tracks/acp/students/kit_ft1/run_ft1.sh` (re-collects data_r1 from scratch; or add runs/data_r1_part1/data to the train
  lines). Status: kit_ft1/status.txt. Then post_pkg.sh (ONNX + checks), score.sh (clean/robot/robot_v2), robot package in ~/acp_robot_candidates/ft1_028250_student/.
- Packaging dry run (fine_y3_last + pair 28,250, post_pkg.sh, node CPU): student ONNX parity 9.5e-06 m PASS, tracker.onnx 2.0e-05 PASS,
  obs_check.npz PASS (obs_check_pair.npz missing in the pair, planner not checked), deploy core A1 parity PASS (action 1.5e-05). data_r1_part1 = 821 episodes.

## Planner-feedback switch "pqv2" (2026-12-01, helper agent; LEDGER row 48, docs/FINDINGS.md "Planner feedback: admission ...")
- What: code_pqv2 = code_df + acp/pool.py, planner.py, train.py, env.py, zones.py (switches in the acp/pool.py header); flags_pqv2.env =
  flags_df.env + 2 lines: `ACP_POOL_ADMIT=age ACP_POOL_NEWEST=1 ACP_POOL_REBAL=1 ACP_POOL_ARCH_K=2 ACP_POOL_ARCH_MAX=6e6 ACP_POOL_QV2=1
  ACP_POOL_WMODE=adv ACP_POOL_WALKLOG=<run>/walks/walks_rank{rank}.jsonl` and the TEMPORARY family pause
  `ACP_GOAL_FAM_W=ext_homes:0,ext_street_front:0,ext_tight_spots:0,corridor:0` (user; resume by deleting that line). Same data v5z,
  cfg/ft_s3_df.json, LR 2.5e-5, ARCH_SHARE 0.2. Seen footmax, arm weights 3/3/2, beam pile (v5zb, imported and published, unused),
  wall stations: built, left OUT by the user ("focus on the planner feedback"); FEATURES=1 at prepare adds them.
- Switch: finetune_ft1/code_pqv2/ops_g8/fresh/ft_switch_pqv2.sh (prepare / go / status), armed by /tmp/pqv2_arm.sh when the prepare passes;
  log finetune_ft1/switch_pqv2.log, progress finetune_ft1/pqv2_progress.log, prepare ft1_pqv2_prep/prepare_pqv2.log.
- FALLBACK (back to datafix from the switch checkpoint N): `touch $R/STOP` (R = runs/s3_ft1), wait for the unit to stop, `cp $R/ckpt_N.pt
  $R/latest.pt; mv $R/pool_archive $R/pool_archive_pqv2; cp -al $R/pool_archive_pre_pqv2 $R/pool_archive; rm $R/STOP; MODE=finetune BASE=ft1
  FT_CODE=$F/code_df FT_FLAGS=$F/flags_df.env FT_DATA=$F/cfg/ft_s3_df.json FT_HASH=$F/code_hash_df.txt bash $F/code_df/ops_g8/fresh_run.sh start`
  (F = runs/finetune_ft1; latest_pre_pqv2.pt is the old latest).
- Evidence: 1-GPU 4x4 test on node "acp" (runs/pqv2_4x4_on, then pqv2_4x4_off as control): first rotation 2,774 of 4,525 archive candidates
  entered (direct table count; live run 1-2 %), 452 old walks evicted, 201 newest slots. Metric checks vs raw physics: tools/verify_pool_metrics.py.
- 2026-12-01 19:35:14 UTC: pqv2 STARTED on acp8 from ckpt_029500 (code_pqv2 hash 551c4f1e; flags_pqv2.env = flags_df.env + ACP_POOL_* line + ACP_GOAL_FAM_W pause).
  Started with /tmp/pqv2_switch_fixed.sh startnow (the frozen script's hash check ran sha256sum under setpriv with an unreadable <(...) list;
  fixed copy in the repo models/acp/code/ops_g8/fresh/ft_switch_pqv2.sh). Single node "acp": 4x4 control arm (runs/pqv2_4x4_off) running,
  then the on-arm resumes from its 29,000 with the fixed code (tmux pqv2_resume -> runs/pqv2_test1/resume_on.sh, to 29,600).
  HOW TO RESUME: read finetune_ft1/pqv2_progress.log and switch_pqv2.log; first rotation at 29,750 (pool/rot_* in metrics, [pool-rot] in train.out);
  4x4 reports: python tools/pool_test_report.py <run> 250 28500 (or 29000 for the resumed on-arm); raw checks: tools/verify_pool_metrics.py <run>.
  Open: ascent-landing part (not built), raw-state check of the stairs/* metrics (needs a stairs probe), planned_near_face reward uses the ankle point vs a toe threshold (decision).

## pqv3 build brief (2026-12-01 23:30 UTC; written by the pqv2 helper agent at its context limit, for a fresh agent)
- Running now: s3_ft1 resumed UNCHANGED from ckpt_031000 at 23:19 UTC (code_pqv2 / flags_pqv2.env / cfg/ft_s3_df.json), FT_LEN=12000 -> end 35,000
  (fresh_run.sh start with FT_LEN env; schedule.json still says 31,000: cosmetic). 8.75 s/it. Progress log: finetune_ft1/pqv3_progress.log.
- User GO: build pqv3 = code_pqv2 + flags (off = byte-identical; acp.pad_routes_test strips '# POOL>' / '# PAD>' blocks of planner.py and
  env.py and compares a hash: put every planner.py / env.py edit inside '# POOL>' ... '# <POOL' with no extra blank lines outside), then
  switch the 8-GPU run at its next checkpoint. Template: models/acp/code/ops_g8/fresh/ft_switch_pqv2.sh (prepare / startnow / _go; use the
  plain `head -n -1 $H2 | sha256sum -c -` hash check, NOT under setpriv; run unit tests with `env -u ACP_GOAL_FAM_W`).
- Items (coordinator messages 23:18-23:30; user decisions):
  1. Per-foothold outcome weight in the planner loss: planner.py label_weights / Recorder.flush (tw_next -> QTileReplay.tw, take_w,
     planner_loss_w). Grade at flush time (hindsight) the stance foot's last touchdown before a 4x4 / log / block crossing and the swing
     foot's own last touchdown: face contact / strike / trip / giant step / swing brush / clearance < 3 cm / landing on the top or far edge
     -> low (~0.1); clean -> up (~2); others 1. Needs per-step events in the recorder: zones already computes ct_ (crossing), fsn_q (face
     contact), first (swing brush), margin[...,0] (toe clearance), strike/trip (pq_step cols 0-2); add per-recorded-env event flags with the
     step index (like Recorder.pev) and map them to the footholds via self.c (contacts) in flush.
     Stairs: down BAD = heel within 3 cm of the nosing or past it, or nosing contact; up BAD = sole support on the tread < 80 % (heel off
     the back edge) or a toe / shin / knee strike on the next riser / nosing, or landing on the nosing; NOT toe distance (X2 foot 0.22 m vs
     treads 0.24-0.25 m). zones._stair_pose has the geometry (heel / toe distances, run); fix stairs/up_unsafe_* to this rule.
  2. Stance band in pool.walk_quality_v2 / zones col 9: fault < 5 cm, fine 6-15 cm (today: < 15 cm = fault); giant-step limit 0.40 m and
     1.3 x median (X2 leg hip-ankle 0.60 m; check vs Pico step lengths).
  3. Tracker reward for sole clearance over an obstacle top / nosing while the swing foot passes it (saturating, full at >= 4 cm, 0 at <= 0),
     own flag + ramp (~250 its, like NT.ft_set); reward-hacking table (standing / stepping in place / high-stepping on flat must not earn it)
     in the ledger row; weight from the approach-term scale (zones clearance term AT.clearance, C_FULL 0.05, already exists - check overlap).
  4. Bump-penalty multiplier flag (face_contact_any_phase + strike terms, severity-scaled, ramped): BUILT but at 1.0 (user: "keep it off").
  5. Metrics: stance foothold share by grade, mean planner weight by planned toe-gap bin (0-2, 2-4, 4-7, 7-10, 10-15, 15-20, 20+ cm), corr,
     swing clearance p10 / p50, per-crossing step length; tb_links descriptions. Key check: close stances get clearly less weight than 7-15 cm.
- Known state / pitfalls: pool.py legacy-walk bug (walks without Q2 get Q from the v1 bucket and win adv weights; mixed routes rank on v1;
  docs/FINDINGS.md and the last reports) - fix A/B/C proposals in the coordinator's log; per-tile share rule drops ~50 % of walks.
  Verification tools: tools/verify_pool_metrics.py (probe dumps, ACP_POOL_PROBE_K), tools/pool_table_check.py, tools/pool_test_report.py.

### pqv3 HOW TO RESUME (paused by the user 2026-12-01 ~23:40 UTC; nothing of pqv3 runs; acp-s3_ft1 untouched, still the stopgap)
- Work dir (acp8): /mnt/filesystem-g4/tracks/acp/runs/ft1_pqv2_prep/pqv3/ (777; the agent's sudo to the track user uid 1001 is refused by the permission classifier, so finetune_ft1/pqv3_progress.log could not be written: progress is in pqv3/pqv3_progress.log here). code_pqv3 = code_pqv2 + new acp/pq3.py (all switches and helpers, docstring = spec) + acp/pq3_test.py + edits in planner.py / env.py (inside '# POOL>' blocks), zones.py, pool.py (import), approach_terms.py (swing_clear term), train.py (PQ3.set_it, pq3/* metrics). Local copy of the edited files: the agent's scratchpad (not in the repo).
- Flags (none set yet; flags_pqv3.env NOT written): ACP_PQ3_FHW=1 (per-foothold weights: W_BAD 0.1 / W_GOOD 2.0 on the crossing foot's pre-crossing foothold, its landing and the other foot's stance; crossings graded at the landing: strike/graze/trip, stance face contact, clearance < 3 cm, swing brush, landing on top, feet > 0.55 m apart = bad; stair risers by strikes/trips; stairs down heel < 3 cm of nosing, up support < 80 % or a hit), ACP_PQ3_BAND=1 (v2 stance fault < 5 cm), ACP_PQ_GIANT_M=0.55 (planned: v2 giant limit; 0.40 flags a clean 9 cm beam crossing, feet ~0.43 m apart; not yet checked against Pico steps), ACP_PQ3_CLEAR=1 + ACP_PQ3_IT0=31000 (swing_clear 10 per landing at >= 4 cm, paid only at a landing past the face line, not on top, no hit; ramp 250 its), ACP_PQ3_BUMP left unset (=1.0).
- Tested: py_compile all; acp.pq3_test 12/12 (weights reach the right targets, flags-off label weights unchanged, bins, saturation); acp.pad_routes_test 25/25 incl. the flags-off hash of planner.py / env.py.
- Left (in order): other unit tests with `env -u ACP_GOAL_FAM_W` (list in ft_switch_pqv2.sh step 4); copy ft_switch_pqv2.sh -> ft_switch_pqv3.sh (TG=pqv3, C0=code_pqv2, FL0=flags_pqv2.env, NDIFF = number of pqv3 flag lines, PQV3_FLAGS above, smoke grep for a pq3 line, START_CKPT=31000, FT_LEN=12000, fallback code_pqv2 / flags_pqv2.env from ckpt_031000); prepare (gates, data check, 2-rank CPU smoke with the pqv3 flags); reward-hacking table for swing_clear in LEDGER; then (needs sudo as uid 1001: user or coordinator) STOP + latest.pt = ckpt_031000 (old kept as latest_pre_pqv3.pt) + start. After start: weight-by-bin table pq3/w_bin_* (close bins must be clearly below 7-15 cm). Pending: raw-sim-state check of the new metrics (PQ_PROBE route), tb_links descriptions, nosing contact in the stairs-down rule, far-edge landing.
- Next command after resume (CPU only): cd $W/code_pqv3 && for t in acp.pool_feedback_test acp.crash_fix_test acp.ft_test acp.next_terms_test acp.strike_release_test; do env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$PWD CUDA_VISIBLE_DEVICES= /opt/acp_home/acp_env/bin/python -m $t; done

### pqv3 single-GPU run, HOW TO RESUME (2026-12-02 ~00:30 UTC; acp8 is DOWN; single node "acp", GPU idle)
- Run dir: /mnt/filesystem-g4/tracks/acp/runs/pqv3_1gpu (progress.log = the log for watchers; run.sh launcher; export_watch.sh exports every 500th ckpt to $T/eval/pair_pqv3_1gpu_<it>; flags_pqv3.env = finetune_ft1/flags_pqv2.env + GOAL_FAM_W (ext_single_beams, ext_beam_fields, stairs_up, stairs_down, ext_stairs, ext_real_stairs, ext_nosed_stairs at 1, rest 0), own WALKLOG / PROBE, ACP_PQ3_FHW=1 BAND=1 CLEAR=1 IT0=31000 BUMP=1.0, ACP_PQ_GIANT_M=0.55, ACP_PQ3_SUP_DOWN=0.75). 12,000 envs, 31,000 -> 33,000, ckpt every 250, archive empty, latest.pt = s3_ft1 ckpt_031000.
- Code: run dir code_snapshot/ (hashes in code_hashes.txt) is now the canonical pqv3 code; the source ft1_pqv2_prep/pqv3/code_pqv3 is NOT writable by NODE_USER and lacks the two fixes below (originals in pqv3_1gpu/bak_supdown/).
- What happened: launched 23:51 UTC; relaunched 23:5x with the coordinator's stairs-DOWN rule (pq3.down_unsafe: support on the tread < 0.75, heel < 3 cm of nosing, or nosing contact; also drives stairs/down_unsafe; pq3_test 13/13); crashed 23:56:32 on the first env step at zones.py:869 (P[gi, [1, 0], :2], two advanced indices). Fixed (pg_.flip(1)); tests/pq3_sim_smoke.sh (s3_rules_test part B, 64 CPU envs, real zones.step, flags_pqv3.env) passes 15/15, and reproduces the crash on the pre-fix file. Other tests: pad_routes 25/25 (on the patched snapshot), pool_feedback, crash_fix, ft, next_terms, s3_rules (part A) pass.
- NOT relaunched: coordinator hold (user reconsidering the approach; pqv4 cancelled, nothing of it on the node). Relaunch only when told: `tmux new -d -s pqv3 "bash $T/runs/pqv3_1gpu/run.sh"; tmux new -d -s pqv3x "bash $T/runs/pqv3_1gpu/export_watch.sh"` (rm FAILED is done by run.sh). Watch the first 50 its of train.out; first rotation numbers at ~250 its (pq3/w_bin_*, grades, toe gap mean / p10, clearance p10 / p50, face contacts per walk, success / falls per family, stall / in-place).
- Stop rule: success -5 points or stall / in-place rate doubled for two rotations -> tell the coordinator, do not revert.
- Pending (deferred): raw-sim-state check of the new metrics, tb_links descriptions, reward-hacking table for swing_clear, 0.55 m vs Pico step lengths.
- Arms 28,500-29,600 (pqv2 planner feedback on vs off, 4x4 only): no measurable effect (same window: success 0.618 on vs 0.686 off, contacts/walk 2.80 vs 2.95, strikes/crossing 0.518 vs 0.505).

### smpf_1gpu HOW TO RESUME (step-marked planner feedback, Parts A+B; 2026-12-02 ~01:30 UTC node clock; single node "acp")
Plan: `docs/PLAN_STEP_MARKED_PLANNER_FEEDBACK.md`. Part C, stance band, swing-clearance reward and bump multiplier are NOT built / OFF.
- **Running** (tmux on acp): `smpf_train` = `bash $T/runs/smpf_1gpu/run.sh` (12,000 envs, from s3_ft1 ckpt_031000 to 33,000, ~8.3 s/it,
  ETA ~05:55 UTC); `smpf_export` = `export_watch.sh` (pairs `$T/eval/pair_smpf_1gpu_<it>` every 500); `smpf_verify` = raw-state mark
  check once ckpt_031500 exists -> `verify_smpf_31500.txt` + line in progress.log.
- **Run dir** `$T/runs/smpf_1gpu`: code/ = copy of pqv3_1gpu/code_snapshot (zones.py:869 fix in) + smpf edits (originals in bak_pre_smpf/):
  planner.py new `# POOL>` block counting occupied targets at weight 0, pq3.Log rows `pq3/tgt_n`, `pq3/tgt_w0_share`, zones.py probe fields
  pq3_g/k/gap/clr/sep/land, new `acp/smpf_test.py`, `tools/verify_smpf_marks.py`. Start ckpt latest.pt = ckpt_031000 (it 31000, sha
  d43e079a = backups/s3_ft1_20261201). Archive empty at start.
- **Flags** `flags_smpf.env` = pqv3_1gpu/flags_pqv3.env (s3_ft1 fine-tune limits, LR cap 2.5e-5, archive share 0.2, data v5z ft_s3_df.json,
  4x4 + 5 stair goal families, SUP_DOWN 0.75, ACP_PQ_GIANT_M 0.55 kept from pqv3) with ACP_PQ3_FHW=1 LOG=1 W_BAD=0 W_GOOD=1 BAND=0 CLEAR=0
  BUMP=1.0; WALKLOG / PROBE_DIR repointed to smpf_1gpu.
- **Tests (01:09-01:18 UTC)**: all CPU unit tests pass (smpf_test 13/13, pq3_test, pad_routes 25/25, pool_feedback, test_pool 15/15 as
  script) except pad_sideback_test and route_seen_test (input files not on the node; pre-existing, code untouched); pq3_sim_smoke 16 ALL PASS
  with flags_smpf; realism gate ok (solid 0, riser past_3cm 0, seen 0, settings ok, no override). Weight 0 = target removed from the weighted
  mean of the affordance loss (planner_loss_w), no division by zero (all-zero batch -> 0).
- **What went wrong / finding (it 31046)**: crossings graded BAD 90.8 % (434), flat across planned stance bins (0-2 cm 96 %, 15-20 cm 89 %,
  20+ 88 %). The plan expected 40-55 % weight loss close and 8-16 % far; clearance < 3 cm (clear_p50 3.2 cm) and swing contacts mark nearly
  every crossing, so Part B as specified removes ~90 % of crossing footholds in every bin (8.7 % of all occupied planner targets) and gives no
  stance signal. Run left going; question for the user (via coordinator): keep the grade, or weight only by the stance-related clauses.
- **Next check**: ~02:40 UTC verify_smpf_31500.txt (raw check on more events); ~03:00 UTC (it ~31,500) section-4 metrics vs s3_ft1;
  at 33,000 DONE/FAILED in the run dir.
- **r2 restart (2026-12-02 02:34 UTC, user decision via coordinator "go with your recommendation")**: `ACP_PQ3_W0_CLAUSES=stance` (flag in
  pq3.py, default "all" = old): a crossing gets weight 0 only for toe on the face before lift-off, strike / graze / trip in the swing, giant step;
  clearance < 3 cm, swing brush, landing on top -> grade code 3 (BAD in metrics, weight 1). Stairs unchanged. New metric `pq3/w0_bin_*`.
  Code: `patch_smpf2.py` (originals bak_pre_r2/); smpf_test 17/17, pq3_test, pad_routes 25/25, pool_feedback, crash_fix, pq3_sim_smoke ALL
  PASS, realism gate all 0. r1 stopped at 31500 by kill -TERM of its PID; r1 outputs in `r1/`; latest.pt = ckpt_031500 copy (it 31500);
  planner archive empty again. Raw check at 31500 (r1): 38 events, agree 94.7 %.
- r2 at 31551: weight-0 share of crossings by stance bin 0-2 90 %, 2-4 87 %, 4-7 71 %, 7-10 64 %, 10-15 70 %, 15-20 70 %, 20+ 78 % (n 22-204);
  BAD share still ~90 % flat; targets at weight 0 8.3 %. Strikes / grazes / trips still zero ~70 % of far crossings.
- Watchers (tmux): smpf_train, smpf_export, smpf_verify (raw check at 32000 -> verify_smpf_32000.txt), smpf_ckpt (`ckpt_watch.sh`: per
  500-it window report -> ckpt_reports.jsonl + progress.log, WARN if success falls > 5 pts over two checkpoints; logs only).
  Baseline window 31000-31500 (r1): success 0.492 (4x4 + stair families only), toe on face 0.205, clearance p10 -8.8 cm, plan toe p10 3.1 cm,
  contacts/walk 2.58, stairs down unsafe 0.300.
- Next: ckpt 32000 ~03:50 UTC, 32500 ~05:05, 33000 (end) ~06:20 UTC: read ckpt_reports.jsonl and verify_smpf_32000.txt.
- 32,000 check (04:10 UTC): window vs baseline: zero-contact 4x4 walks 6.7 % vs 4.7 %, low clearance per crossing 0.476 vs 0.470, stairs up
  unsafe 0.390 vs 0.375, success 0.494 vs 0.492; others flat (progress.log). w0 bins 89 / 82 / 75 / 67 / 66 / 64 / 79 %. Raw check 73 events
  agree 93.2 %. FINDING: ~86 % of planner samples are reference walks (harvest_release 32 % of live, other reference sets 54 %), ungraded
  (zones grades goal envs only) -> taught at weight 1; not changed without the user's word.
- PREPARED, not applied: r3 `flags_band.env` (+ACP_PQ3_BAND=1) and `band_switch.sh` (run on coordinator go once ckpt_032500 exists;
  stops train by PID, latest.pt = ckpt_032500, keeps archive and watchers). Tests passed (pq3_test, sim smoke, gate).
- r3 (05:10 UTC): `band_switch.sh` ran: ACP_PQ3_BAND=1 (flags_used.txt), restart from ckpt_032500; r2 flags kept as flags_smpf_r2.env.
  Window 32,000-32,500 (r2): zero-contact 4x4 walks 6.3 %, low clearance per crossing 0.473, stairs up unsafe 0.366, down 0.318, contacts/walk
  2.59, success 0.518 (stairs_up 0.445, stairs_down 0.557, single_beams 0.691, beam_fields 0.617, ext_stairs 0.576, nosed 0.323, real 0.483),
  toe on face 0.201, clearance p10 -8.9 cm, plan toe p10 2.7 cm; w0 bins 88 / 81 / 76 / 68 / 68 / 67 / 79 %.
- NEXT BUILD (user yes 2026-12-02; for a fresh agent - this agent hit its context limit): one flags-only restart from the newest ckpt with
  ACP_PQ3_REF_MARKS=1 + ACP_PQ3_CLOSE_W0=1, BAND=1 kept.
  (a) REF_MARKS: DRAFT patch `$T/runs/smpf_1gpu/patch_smpf3_DRAFT.py` (NOT applied, NOT tested): second Zones instance env.zones_ref stepped on
      recorded reference envs (rm = first rec.n envs & ~gm) in a new env.py POOL block right after self.zones.step; outputs discarded (no reward,
      no strike cost, no metrics; apply_pert only on self.zones -> physics unchanged); dist/gxy zero -> u = heading; family: harvest_release@<fam>
      -> that goal family, other reference sets -> a non-stair family; zones_ref.reset(ids) beside zones.reset; pool_step3 takes reference rows
      from zones_ref (env._ref_mask). Recorder.src_tbl (clip -> 0 goal / 1 harvest / 2 other) set on first call; pq3 bin metrics goal-only;
      new metrics pq3/tgt_w0_share_{goal,harvest,ref,archive} (archive counter in pool.planner_batch). Check before applying: anchor
      "    def step(self" = AcpEnv.step at env.py:847 (helper inserted before it, inside POOL markers); data.clip_set / data.is_goal shapes (C,).
  (b) CLOSE_W0 (user: mark the touchdown the foot lifted from when the executed toe-to-face at lift-off < BAND_M): in zones.py pq3 block latch
      close_ = (pq3_close & ~rs_) | (ct_ & (self.df_lift_a[gi] < PQ3.BAND_M)) per swing like fs_; when ACP_PQ3_CLOSE_W0=1 add close_ to g_bad
      and to w0_ (stance clause). onset_weights already maps the grade to `pre` = the same foot's previous onset (excl[land, e, f]) = the
      touchdown it lifted from; unit test must assert that index (not the other foot's), 3 cm/no contact -> 0, 8 cm clean -> 1.
  (c) Test: ref_marks_test (sim, built like s3_rules_test part_b: 64 envs, Recorder, setup_goals(0.5); step ~300 with the ckpt policy or
      random actions; assert zones_ref.pq3_g > 0 on some reference rows and that a flushed reference walk with a BAD grade gets tw 0 on its
      pre-crossing targets), smpf_test (+CLOSE cases), pq3_test, pad_routes_test (edits inside POOL blocks only), pq3_sim_smoke, realism gate.
  (d) Restart like band_switch.sh (stop train by PID via pgrep pattern in that script, latest.pt = newest ckpt, flags). Verify: no traceback,
      rate, pq3/tgt_w0_share_* (reference was ~0.5 % before), pq3/w0_bin_0_2 and 2_4 near 100 %.
- r4 BUILT (2026-12-02 05:40 UTC, fresh agent): `patch_smpf3.py` (reviewed rework of the DRAFT) applied IN PLACE to `$T/runs/smpf_1gpu/code`
  (user rule 2026-12-02: one code folder; code_r4 test copy folded in and deleted; rollback via the coordinator's git snapshots + flags).
  ACP_PQ3_REF_MARKS=1: env.zones_ref (grading-only Zones on recorded non-goal envs; outputs discarded, perturbation never applied; u = heading;
  family: harvest_release@fam -> fam, set names stair*/gs* -> ext_stairs, others -> blocks). Fixes vs DRAFT: stair reference sets got a
  stair family (DRAFT gave them a non-stair family -> every tread landing = "on top"/close), clearance/step metric values goal-only
  (pool_step3 vmask), zones_ref.stage synced, a stray blank line outside the POOL markers removed (pad_routes "off" hash check).
  ACP_PQ3_CLOSE_W0=1: pq3.close_latch (per swing): toe crossing in a swing whose lift-off toe-to-face df_lift_a < BAND_M -> g_bad and w0_
  (code 1, weight 0 on that foot's pre-crossing touchdown + landing + other foot's stance, as every BAD); not on stair families.
  Tests (CPU): smpf_test 0 failed (+6 CLOSE / per-source cases), pq3_test, pad_routes 25/25, pool_feedback, test_pool, crash_fix (flags off);
  ref_marks_test (sim, ckpt_032500 actor, 300 steps) ALL PASS: 32 ref rows, ref events 37 (14 BAD) -> 23 onsets at weight 0; pq3_sim_smoke
  ALL PASS; realism gate all 0. New metrics pq3/tgt_w0_share_{goal,harvest,ref,archive}. Ledger rows 50-51.
- Chain (tmux smpf_chain4 = chain_r4.sh): at the r3 DONE (33,000) runs r4_switch.sh (flags_r4.env -> flags_smpf.env, r3 flags kept as
  flags_smpf_r3.env, latest.pt = ckpt_033000, watchers restarted). run.sh END default now 40,000.
- NIGHT PLAN (tmux smpf_night = night_plan.py, state night_state.json, log lines "night:" in progress.log): step 1 r4 judged at +500
  (flat/worse -> end) or +1,000; step 2 = + ACP_PQ3_CLEAR=1 (IT0 = restart it; flags_r5_clear.env; reward-hacking table already in
  progress.log); rollback rule (success -5 pts over two windows or -8 in one, in-place x2, clean metric clearly worse) -> restart from the
  step's start ckpt with previous flags, later files moved to rb_<it>_<t>/. Step 3 (Part C, ACP_PQ3_ALT from partc_build/) NOT automated:
  an agent applies it in place as a patch once ready and step 2 has run >= 500 its. clean_report.py <run> a b = zero-contact 4x4 walks,
  low clearance per crossing, per-family success / fall / timeout-stall, in-place rate.
- 2026-12-02 07:26 UTC r4 LIVE (r4_switch.sh, from ckpt_033250; r3 had continued past 33,000 via chain_r4 with r3 flags, run.sh END now
  40,000). Test reruns: pad_routes 23/24 and pool_feedback FAIL with ANY run flags (r2/r3/r4 alike) - bisect: ACP_PAD_SIDEBACK=1 (curve
  carrot check) and ACP_PQ_GIANT_M=0.55 (test asserts default giant values); flags off in code/: 25/25 and PASS -> test assumptions, not r4.
  First numbers (it 33292): no traceback; fps ~30-33k (35k before; CPU load from tests + zones_ref); weight-0 share of occupied planner
  targets goal 0.277, harvest 0.084, other reference 0.124 (were ~0.005), archive 0.038; w0_bin_0_2 0.935, 2_4 0.958 (r3 0.88 / 0.81).
- Window 32,500-33,000 (r3 BAND): 4x4 zero-contact walks 5.5 %, low clearance per crossing 0.476, toe on face 0.200, stairs down / up
  unsafe 0.297 / 0.378, contacts/walk 2.61, success 0.500 (single beams 0.671, beam fields 0.628, stairs_up 0.416, stairs_down 0.571,
  ext_stairs 0.581, nosed 0.354, real 0.476); failures mostly falls (27-51 % per family), timeout/stall 4-14 % (stairs_up / nosed / real
  ~13-14 %); in-place 0.071; plan toe p10 3.1 cm.
- Coordinator 2026-12-02: CLEAR (step 2) HELD; night_plan.py now only judges r4 (+500 rollback triggers, +1,000 verdict; rollback ->
  r3 flags) and never switches CLEAR. Part C: tmux smpf_partc = partc_switch.sh: at the r4 window report 33,750 (+5 min) stops night_plan,
  runs partc_build/run_tests.sh on a /tmp copy, applies patch_partc.py IN PLACE, in-place unit tests, flags_r5_alt.env = step-1 flags +
  ACP_PQ3_ALT=1, restart from the newest ckpt; after 15 min: traceback/FAILED -> restore .pre_partc + step-1 flags + restart; else deletes
  .pre_partc. NO rollback judging for Part C is automated: the next agent judges its windows (pq3/alt_n, alt_clean vs top1_clean_at_bad).
- Swing-brush breakdown (helper agent, CPU rollouts, files $R/ontop_build/analysis/): 30-38 % of brush events are plain touchdown loading
  (detector over-fires on a still-moving touchdown within 4 cm of an obstacle), 26 % vertical taps, ~43 % real edge/face brushes; lead foot
  ~70 %; after landing ~60 %; toe clearance at the brush p50 -0.9 cm. On-top landings 15 % of face-family landings, all 41 edge (0 stable).
  ontop patch ($R/ontop_build/patch_ontop.py, ACP_PQ3_TOP_OK) built + tested, NOT applied (coordinator cancelled: "not now").

### smpf_1gpu HOW TO RESUME (2026-12-02 07:40 UTC node clock)
- Running (tmux on acp): smpf_train (r4: BAND + REF_MARKS + CLOSE_W0, from 33,250 to 40,000, flags_smpf.env = flags_r4.env), smpf_export,
  smpf_ckpt (window reports every 500 -> ckpt_reports.jsonl), smpf_night (night_plan.py: r4 verdict at 33,750 / 34,250), smpf_partc
  (partc_switch.sh: Part C at 33,750 + 5 min). Numbers: `python3 $R/clean_report.py $R a b` + ckpt_reports.jsonl.
- Next: ~08:35 UTC window 33,250-33,750 (r4) -> Part C switch ~08:45; judge Part C on 34,250+ windows (rollback = restart from the Part C
  start ckpt with flags_r4.env after restoring code via git / partc patch reverse). CLEAR held. Code: one folder $R/code (patches in place).

### smpf_1gpu night 2 (2026-12-02 11:38 UTC node clock, fresh agent; tasks: Part C bigger gap, stair-landing reward)
- **r6 LIVE 11:39 UTC** (`altmind_switch.sh`): ACP_PQ3_ALT_MIND=0.10 + ACP_PQ3_ALT_KC=16 (flags only; with KC=4 the top-4 points of the 5 cm
  grid are almost all within 10 cm of rank 1, so MIND 0.10 alone would substitute almost never), MAXD 0.25 kept, from ckpt_034500 (r5 ran
  34,000-34,621, Part C MIND 0.01). Flags: flags_r6_mind.env (= flags_smpf.env); r5 flags kept as flags_smpf_r5.env; start ckpt in
  r6_start_ckpt.txt. Verified: no traceback, flags_used has ALT=1 MIND 0.10 KC 16, it 34530 at 11:48.
- r5 window 34,000-34,500 (baseline for r6 and stair_land): substituted steps clean 0.507 (365k graded) vs top choice at bad spots 0.512
  (359k); success 0.508; 4x4 zero-contact walks 5.3 %, low clearance per crossing 0.480; stairs down / up unsafe 0.291 / 0.410; toe on face
  0.205; contacts/walk 2.59; in-place 0.072, stall 0.003; per family success: beams 0.684, beam fields 0.655, stairs_up 0.428, stairs_down
  0.576, ext_stairs 0.604, nosed 0.341, real 0.480.
- Window reports from ckpt_watch mix rows of the stopped run past the restart ckpt (e.g. 34,500 "iters 569"). New `seg_report.py RUN END
  [FROM]` = ckpt_report + clean_report + Part C sums on the current restart segment only.
- **stair_land built** (`$R/stairland_build/`: patch_stairland.py, stairland_test.py, stairland_sim_smoke.py, run_tests.sh, tlog/,
  tests_summary.txt). ACP_PQ3_STAIR_LAND=1 (default off): approach-term event "stair_land", weight ACP_PQ3_STAIR_LAND_W=8 (= desc_land),
  paid in zones._stair_pose at a settled stair landing (SETTLE_D=5 steps in contact, foot moved < 2 cm since touchdown), up or down, value
  = support on tread scaled 0 at bad threshold (down 0.75, up 0.8) -> 1 at 0.9; down 0 if heel tip < 3 cm from nosing; 0 after a hit in
  that swing (up: pq3_hit, down: nosing contact); per-env latch of the highest (up) / lowest (down) tread landed on this episode (new tread
  = 2.5 cm beyond; every settled landing moves the latch, so a bad landing is not retried and the trailing foot of a step-to gait is not
  paid); one foot per env per step; ramp 0 -> 1 over 250 its from ACP_PQ3_STAIR_LAND_IT0. Needs ACP_DESCENT, ACP_POOL_QV2, ACP_APPROACH,
  ACP_PQ3_LOG (all on in the run flags).
- **Chain tmux smpf_night2 = night2.sh** (log lines "night2:" in progress.log, night2_state.txt, night2_*.json): at ckpt_035000 (+5 min,
  ~13:00 UTC) seg window 34,500-35,000: keep Part C only if alt clean - top1 clean >= 0.05 and success >= 0.458 and up unsafe <= 0.415,
  else ALT=0 (flags_r7_noalt.env) and restart from ckpt_034500 (r6 ckpts moved to rb_r6/). Same restart carries STAIR_LAND=1
  (flags_r8_sl.env, IT0 = start it) if tests_summary passed and the STAIR_LAND_TABLE line is in progress.log; patch applied in place with
  *.pre_sl backups + in-place tests; 15 min verify (traceback -> restore, restart without). Then judges stair_land at S+500 and S+1000:
  rollback (ckpts > S to rb_sl/, restart from S without STAIR_LAND) if success < 0.458 in both windows or in-place >= 0.144 or stall
  >= 0.01 in either.
- 12:03 UTC: night2.sh chain STOPPED before acting (user decision via coordinator took precedence). r6 verdict over 34,500-34,620:
  substituted clean 0.505 vs top 0.511 -> Part C off (no gain at 1 or 10 cm gap).
- **r9 LIVE 12:04 UTC** (`ft_switch_r9.sh`, user decision): from ckpt_034500, flags_r9_ft.env = r6 flags with ALT lines removed + ACP_PQ3_ALT=0,
  ACP_FT_KL 0.02, ENT 0.006, LR_MAX 1e-4, PLR0 1e-4, ANCHOR_W 0, ACP_FT_CLIP and ACP_FT_STD_CAP removed (-> train.py: clip CLIP=0.2,
  std cap off). FT_RAMP/IT0 kept (1000 from 23,000: FT_R = 1 already, so no ramp; the actor LR is the adaptive KL LR capped at LR_MAX,
  not ramped; PLR0 = planner LR at ramp start, planner LR = PLR0 + (1e-4 - PLR0) * FT_R = 1e-4, as before). Verified: realism gate ok,
  no traceback, [ft] line "target_kl 0.02 ent 0.006 clip 0.2 lr_max 0.0001 std_cap False anchor_w 0.0 plr0 0.0001", metrics it 34531:
  ppo/lr 1e-4, ppo/kl 0.0197, anchor_kl 0, alt_n absent; action std 0.222 -> 0.235 in 30 its (no cap now; watch it).
- stair_land tests (tests_summary.txt): patch 8 edits idempotent, stairland_test 0 failed, pq3_test, smpf_test, pad_routes 25/25,
  pq3_alt_test pass; off-hash identical (d0f58fe12a96); sim smoke ALL PASS (32 settled landings, 78 % still, 11 paid; 0 outside stair
  envs); pq3_sim_smoke(sl) was still running at 12:25. STAIR_LAND_TABLE written in progress.log 12:25.
- **Watcher tmux smpf_r9w = r9_watch.sh** ("r9w:" lines in progress.log, r9_win_<it>.json, r10_win_<it>.json): windows 34,500-35,000
  (~13:20 UTC) and 35,000-35,500 (~14:30) on the own segment vs r5 (success 0.508, mean fall 0.373, in-place 0.072, stall 0.003);
  rollback to flags_r7_noalt.env (old FT limits, ALT off) from ckpt_034500 if success < 0.458 in both, mean fall > 0.423 in both or
  > 0.453 in one, in-place >= 0.144 or stall >= 0.01. After two clean windows: stair_land switch (r10, flags_r10_sl.env, from the newest
  ckpt, IT0 = that it), 15-min verify, judged at +500 / +1,000 vs r9's second window (rollback to flags_r9_ft.env).

### smpf_1gpu HOW TO RESUME (2026-12-02 12:30 UTC node clock)
- Running (tmux on acp): smpf_train (r9, loosened FT limits, ALT off, from 34,500 to 40,000), smpf_export, smpf_ckpt, smpf_r9w.
  Stopped: smpf_night2 (not needed). Numbers: `python3 $R/seg_report.py $R <end> [<from>]` (own segment only), r9_win_*.json.
- Next: ~13:20 UTC read r9_win_35000.json (clean-walk numbers, per-family success/fall, in-place, giant/step length, turning) and report;
  ~14:30 r9_win_35500.json; ~14:50 the r10 stair_land switch (watch stairs down/up unsafe, stair-family success, in-place / stall,
  step length on stairs). Check action std (uncapped) each window. Held: ACP_PQ3_CLEAR, on-top patch; strike rule untouched.
- 12:40 UTC (coordinator): r9_watch.sh restarted with the stair_land auto-switch DISABLED (exit 0 after the two r9 windows; window judging
  and rollback unchanged). stair_land goes on only on the user's word. Training untouched.

### smpf_1gpu r10 (2026-12-02 13:59 UTC node clock; user decision via coordinator: halve entropy, stop std climbing)
- What went wrong in r9: action std climbed 0.22 -> 0.50 (uncapped) and KEY instability per handed walk 5.0 -> 6.2, still rising, while the
  clean-step numbers improved (r9 window 34,500-35,000 by r10_extra.py: std mean 0.350 / max 0.465, instability 5.50, strikes/crossing 0.237,
  cross_step_p90 0.448, giant share of 4x4 walks 0.115). Addressed by r10: ACP_FT_ENT 0.003 + std ceiling at the restart weights.
- Code check (no code change): train.py resumes `ac` (l.222) before the FT block (l.411); with ACP_FT_STD_CAP=1, ANCHOR_W 0 and
  ACP_FT_ANCHOR_CKPT empty, ft_ref = copy of the resumed actor, ft_lstd = its per-joint log_std, clamped after every actor step (l.635);
  the anchor KL term (l.619) runs only for W > 0. Startup: "[ft] anchor (start weights): std 0.4929" = ceiling (mean of per-joint caps).
- Restart: r10_switch.sh, from latest.pt at 35,099 (copied to r10_start.pt), flags_r10.env (= flags_r9_ft.env + 3 lines), r9 flags in
  flags_smpf_r9.env. First its: 35,100 kl 0.0119 lr 1e-4 std 0.492; 35,110 kl 0.0133 std 0.487. No traceback.
- Not mine, seen on the node: 7 CPU processes /tmp/flk/flk_roll.py (started 13:32, ~200% CPU each) and the export handover; not GPU jobs.

### smpf_1gpu HOW TO RESUME (2026-12-02 14:07 UTC node clock)
- Running (tmux on acp): smpf_train (r10 to 40,000), smpf_r10w (r10_watch.sh), smpf_export, smpf_ckpt. smpf_r9w stopped (replaced).
- r10_watch.sh: windows 35,250-35,750, -36,250, -36,750, -37,250 on the own segment (seg_report.py -> r10_win_<E>.json, r10_extra.py ->
  r10_extra_<E>.json), "r10w:" lines in progress.log. Rollback to flags_smpf_r9.env from r10_start.pt (r10 ckpts -> rb_r10/) if success
  < 0.462 in two windows, fall > 0.437 in two or > 0.467 in one, in-place >= 0.126 or stall >= 0.01, or clean steps lost in two (toe > 0.179,
  strikes/crossing > 0.287, down/up unsafe > 0.320/0.416). Warns if action_std max > ceiling 0.4929. Exits 0 after 4 windows (r10 kept).
- Next check: ~15:30 UTC r10_win_35750 / r10_extra_35750 (speed ~8 it/min). Held: stair_land (user's word only), ACP_PQ3_CLEAR.

## fix31_1gpu: restart from 31,000 with the fixes (2026-12-02, built and tested, NOT launched)

User (2026-12-02): restart from the 31,000 baseline with the fixes; then, via the coordinator: Fix A as a preference ("a step over the
beam is cleaner than stepping on it"); near-face limit 2 cm ("the closer from object, the better reward as long as it is not within 2 cm").

**Run folder** `$T/runs/fix31_1gpu` (T=/mnt/filesystem-g4/tracks/acp). ONE code folder `code/` = copy of `smpf_1gpu/code` (base hash
`code_hash_base.txt`) + in-place patches, every switch default off: `smpf_1gpu/ontop_build/patch_ontop.py` (ACP_PQ3_TOP_OK),
`smpf_1gpu/stairland_build/patch_stairland.py` (ACP_PQ3_STAIR_LAND), `fix31_build/patch_fix31.py`, `fix31_build/patch_fix31b.py`.
Start `latest.pt` = backups/s3_ft1_20261201/ckpt/ckpt_031000.pt, sha256 d43e079a...bd30 (checked by run.sh and launch.sh);
approach_state.json from runs/s3_ft1 (it 31,149; stance lambda 2.0). Data ft_s3_df.json (v5z sets). Goal families: 2 x 4x4 + 5 stairs.

**Switches (flags_fix31.env = finetune_ft1/flags_pqv2.env + override block):**
- Fine-tune limits (r10 balanced): ACP_FT_LR_MAX 1e-4, PLR0 1e-4, KL 0.02, ENT 0.003, CLIP default 0.2, ANCHOR_W 0. Std ceiling:
  ACP_FT_STD_CAP=1 (start per-joint std, 31,000 mean 0.221) x ACP_FT_STD_MULT=1.6 (new train.py flag) = mean 0.354 per joint.
- Step marks kept (FHW, LOG, W_BAD 0, W_GOOD 1, W0_CLAUSES stance): needed by TOP_OK / TOP_W and by stair_land's hit rule.
  Off: BAND, REF_MARKS, CLOSE_W0, ALT, CLEAR, BUMP (did not help on their own; fewer moving parts so the fixes are attributable).
- Fix A, preference: ACP_PQ3_TOP_OK=1, ACP_PQ3_TOP_W=0.5,0.25 (planner weight: clean step-over 1, stable top 0.5, edge top 0.25,
  strike / graze / trip / toe on face / giant 0); ACP_FIX_STEP_OVER_W=12 (tracker bonus per clean step-over: heel past the face line,
  not on the top, clean grade, not giant; one per env and step; progress latch: waypoint distance >= 0.2 m below the last paid one,
  reset at a waypoint switch / episode reset); ACP_FIX_TOP_EDGE_W=4 (small cost per edge landing on a top); stable top 0.
- Near-face 2 cm: ACP_AT_D_STANCE=0.02, ACP_AT_D_PLAN=0.02; ACP_AT_LIFT_NEAR=0.02,0.03,0.30 (lift-off reward 0 at <= 2 cm, full at
  3 cm, linear to 0 at 30 cm); stance-gap rate = lift-offs within D_STANCE (was literal 15 cm), ACP_AT_GAP_TARGET=0.05,0.02.
  Zone field ("curve field", zones.py field()): stage 0 = W 0, S 0 and ACP_ZONE_AUTO=0, no zone_state.json in the new run: off, no
  conflict with the 2 cm rule. Note S = 0 also means strikes cost only through face_contact_any_phase (88 / s x lambda) and the voided
  lift-off / clearance pay (CAP_ON).
- Planner-side 2 cm (flags only, BAND_M already a flag): ACP_PQ3_BAND=1 + ACP_PQ3_CLOSE_W0=1 + ACP_PQ3_BAND_M=0.02 (walk-score stance
  fault and close-stance weight-0 rule at lift-off < 2 cm; NOTE with BAND off the walk score faulted every lift-off < 15 cm, zones pq_step 9).
- Fix B, stairs up. User 2026-12-02 "Once we are at 2cm threshold, it applies even to stairs": ACP_FIX_STAIR_MASK=0 (mask code kept,
  off; the 2 cm stance / plan rules and the reshaped lift-off reward apply on risers). ACP_PQ3_STAIR_LAND=1 + _UP_ONLY=1, W 8 (support
  0.8 -> 0.9 scaled, 0 after a strike / graze / trip in that swing; a toe scuff on the nosing voids it = the nosing-clearance incentive;
  no separate swing-clearance term added).
- Metrics: ACP_FIX_LIFTBIN=1 (liftbin/n_*, liftbin/hit_*: 4x4 crossings and strike / graze / trip share by executed lift-off bin),
  stairland/*, stepover/*, pq3/top_* (TOP_OK).

**Per-event net reward (tracker, per crossing, stance 0.6 s before lift-off, lambda 2, strike = 0.1 s full face force):**

| lift-off | OLD D 15 cm: step-over = top | OLD strike | NEW: clean step-over | stable top | edge top | strike |
|---|---|---|---|---|---|---|
| 1 cm | -57.1 | -76.7 | -2.9 | -14.9 | -18.9 | -34.5 |
| 2 cm | -48.9 | -68.5 | 14.0 | 2.0 | -2.0 | -17.6 |
| 3 cm | -41.4 | -61.0 | 20.0 | 8.0 | 4.0 | -17.6 |
| 5 cm | -28.1 | -47.7 | 19.6 | 7.6 | 3.6 | -17.6 |
| 10 cm | -2.5 | -25.1 | 18.4 | 6.4 | 2.4 | -17.6 |
| 15 cm | 8.0 | -17.6 | 17.3 | 5.3 | 1.3 | -17.6 |
| 25 cm | 8.0 | -17.6 | 15.1 | 3.1 | -0.9 | -17.6 |

Order clean step-over > stable top > edge top > strike holds at every lift-off distance; closest-but-outside-2 cm pays most.
Stairs up per landing, no mask, D 2 cm, reshaped lift-off, stair_land 8 (0 below 80 % support): full support toe 3 cm +14.0, toe 2.5 cm
+11.0; heel overhang toe 10 cm (68 %) +4.4, toe 15 cm (45 %) +3.3; toe 1.5 cm (inside 2 cm) +3.8. Old (D 15 cm, no stair_land) full support
-47.1 vs overhang toe 15 cm 0: the sign flipped, full support now wins by 7-11 per landing. Stance-gap rate with stairs included = share of
all crossings with lift-off < 2 cm vs target 0.05: on 24-25 cm treads it may stay above 0.05, so lambda can stay at its 2.0 cap; at D 2 cm
that only charges toes inside 2 cm (88 / s per foot at 0 cm), which is the intended push; logged by the watcher (stance_gap_rate, lambda).
pace_near_obstacle fires on stairs (a riser is always within 1 m): r1 31,000-31,500 stairs_up speed near face 0.40 m/s, 47 % of steps over
0.40. Stairs-up failures are falls (success 0.39, fall 0.45), not timeouts, so the pace term is not what limits climbing; proposal: keep it
on stairs (not changed).

**Reward-hacking table (in progress.log of fix31_1gpu):**
| term | (a) stand / step in place at the obstacle | (b) attempt / climb | how it could be gamed | what blocks it |
|---|---|---|---|---|
| step_over +12 | 0 (needs a crossing landing); stall / in_place -50 / s | +12 per clean step-over | back-and-forth over one beam; giant step to land past; step onto top then off | progress latch on waypoint distance (zones `pay_ = ... dist < sod_ - SO_DMIN`), giant_ in g_bad, ~on_top, a drop is not a crossing |
| top_edge -4 | 0 | -4 per edge top landing | refuse to avoid it | -4 < 0.1 s of stall / in-place (50 / s); step-over pays +12 more |
| TOP_W planner | - | top landings taught at 0.5 / 0.25 | - | strike / toe-on-face / giant stay weight 0 |
| near-face 2 cm + lift-off 2/3/30 | stance free outside 2 cm; stall / in_place -50 / s unchanged | lift-off pays most at 3 cm | creep to 2-3 cm and strike more | face contact 88 / s x lambda, CAP_ON voids lift-off + clearance on toe contact, liftbin hit share watched (WARN > 0.30 at 2-4 cm), strikes/cross rollback rule |
| stair_land up 8 | 0 (latch: only a new, higher tread pays) | +8 per new tread at >= 90 % support | step in place, down-up, skip treads, fall and re-climb | per-episode height latch, one foot per env and step, skipping pays once for two treads, a fall ends the episode (critic value ~53 >> 8) |

**Watcher** `fix31_watch.sh` (tmux fix31_watch, "f31w:" lines): per 500-it window `fix31_window.py` vs the 31,000 policy on the same
set-up (smpf r1 window 31,000-31,500, `base_r1_31000_31500.json`: success 0.492, fall 0.383, in-place 0.071, toe 0.205,
strikes/cross 0.323, down unsafe 0.300, up heel 4.1 cm, instability 5.13). Rollback rules in the script header; one automatic fallback
to `flags_fix31_gentle.env` (same fixes, s3_ft1 gentle limits); a second rollback stops the run (STOPPED_BY_WATCHER). Logs lift-off
bins, step-overs paid, top-edge share. Dry-run tested on smpf r10 data (F31_DRY=1): judged two windows, no false rollback.

**Test run** (`fix31_build/run_tests.sh`, tmux fix31_tests, CPU nice 19; summary `fix31_build/tests_summary.txt`, logs `fix31_build/tlog/`, DONE
marker): latest.pt sha ok; unit tests fix31_test (28 checks), stairland_test, pq3_test, smpf_test, pad_routes_test, pq3_alt_test, ontop_test
all pass; then flags-off rollout hash (fix31 code vs a /tmp copy of smpf code, every new switch unset), all-on hash, fix31_sim_smoke at
31,000 and at smpf 36,000 (+ a mask-off copy, now redundant), pq3_sim_smoke with flags_fix31.env, realism gate. Results: see the
"fix31 test results" line below.

**NEXT (coordinator 2026-12-02, user proposal, NOT built): 2 cm sensor buffer replaces the near-face terms.** "make the side spheres big
enough to have that 2 cm buffer next to obstacles and simple rule is to not bump into obstacles". Spec: a sensor-only 2 cm buffer around
the foot ring (no physics change), counting only faces (|normal_z| < 0.5; treads / tops never count); a per-step per-foot "buffer
contact" penalty (stance or swing) + the existing face contact / strike / trip; then OFF: stance_near_face, planned_near_face,
liftoff_distance and the stance-gap constraint (W 0 via ACP_APPROACH_W='{"stance_near_face":0,"planned_near_face":0,"liftoff_distance":0}'
and drop the constraint, or a flag). Keep step_over +12, TOP_W 0.5/0.25, top_edge, stair_land up, descent, stall / in-place, giant, clearance.
Planner 2 cm rules: BAND_M 0.02 matches the buffer (keep, or turn BAND / CLOSE_W0 off if the buffer marks replace them - decide).
Suggested build (cheapest, no MuJoCo change): a geometric sensor in zones.py using `_height` (it includes prop boxes, zones.py:314):
sample the ground at the foot outline inflated by 2 cm (toe front, heel back, both sides; the same 3-line points as pq3.top_points with
TOP_EDGE 0.02) and flag a buffer contact when a point's ground is above the sole bottom + 1 cm while the ground under the sole centre
line is lower (a rise next to the foot = a face, so a foot flat on a tread / top never counts). Alternative per the coordinator: MuJoCo
geom margin 0.02 + gap 0.02 on the ring spheres (env.py ring_toe_parts, F_ring at env.py:512), contacts with |n_z| < 0.5; check it
changes no forces (hash). Size: 1-2 cm near-miss < a real strike (~17.6 per 0.1 s full face force at lambda 2) and > the time cost of a
slightly longer step; tests: toe 1 cm from a face -> buffer, 3 cm -> none, flat on tread / top -> none, flag off -> identical hash.

Buffer notes (coordinator clarification 2026-12-02): ring only (10 spheres per foot, r 1.5 cm, centres at z -0.043 = 3.0 cm above the sole
bottom -0.073: toe x 0.133 y -0.05/0/0.05, heel x -0.057, side x 0.0063 / 0.0697 y +-0.05; gear_sonic/supermimic/assets.py:113-117, contype
TERRAIN_BIT, conaffinity 0 = props / walls only). A 3.5 cm buffer reaches 0.5 cm below the sole: filter by |normal_z| < 0.5 or drop
contact points > 2.5 cm below the ring centre. The "gold sphere" near the toe is the 12th vendor sole sphere of x2_ultra.xml
(class "foot", r 0.5 cm, pos 0.128 0 -0.020 in the MJCF, 4.8 cm above the other sole spheres at -0.068): a toe-cap contact point that
collides like the sole spheres (floor and props). User rule: sole spheres are not buffered; the ring toe spheres' buffer already covers
that region (ring toe buffer reaches x 0.168, z up to -0.008), so leave it out of the buffer.

Buffer geometry DECIDED (user via coordinator 2026-12-02): physical ring unchanged; a SEPARATE set of 10 sensor spheres per foot, no
force (contype 0 + distance query, or margin / gap), one per ring sphere, r 2.0 cm, centred ON the foot outline point (toe x 0.148, heel
x -0.072, sides y +-0.065) at the ring height (z -0.043, 3.0 cm above the sole bottom): reaches exactly 2 cm beyond the outline, bottom
1.0 cm above the sole, so flat on floor / tread / 4x4 top never touches. Obstacle / prop bits only, never the floor; |normal_z| < 0.5
backstop for tilted feet. CPU checks required: toe 1 cm from a face -> touch; 2.5 cm -> none; flat on floor / tread / top -> none; heel
1.5 cm from a riser behind -> touch; flag off -> identical rollout hash. Geometric equivalent without MuJoCo: the 2 cm sphere at outline
point o touches an obstacle iff zones._height (props included) within the disc of radius 2 cm around o reaches above z_o - 2 cm, i.e.
above the sole bottom + 1 cm; sample the disc (centre + 8 rim points + 8 at 1 cm) per sensor: 10 x 17 height lookups per foot per step.

fix31 test run DONE 2026-12-02T19:05Z: all-on hash differs from off (expected); fix31_sim_smoke 36,000 ALL PASS (mask on/off copies);
pq3_sim_smoke ALL PASS; realism gate ok. ONE FAIL: fix31_sim_smoke 31,000 "stair_land up-only: no pay on stairs_down goal envs" (3.0 paid
in stairs_down envs vs 16 up, 18 other stairs; 37 paid of 72 settled landings; step-over 2 clean / 2 paid; top landings 1 edge / 17).
The gate is per landing direction (zones `if PQ3.STAIR_LAND and (isup or not PQ3.LAND_UP_ONLY)`), so these are most likely UP landings
inside stairs_down tiles (a climb to the top platform, or a step back up) and the check's family assumption is wrong - NOT yet verified.
Next agent: confirm (log isup per paid landing in the smoke, or look at a stairs_down route profile); if confirmed, change the smoke check
to "no pay on down landings" and rerun run_tests.sh; launch.sh refuses until tests_summary.txt is all green.
fix31 test results at 2026-12-02 ~18:00 UTC: latest.pt sha ok; fix31_test (28), stairland, pq3, smpf, pad_routes (25/25), pq3_alt, ontop all pass; flags-off rollout hash fix31 = smpf (5111b6847261, identical). Still running (tmux fix31_tests): all-on hash, fix31_sim_smoke 31,000 / 36,000, pq3_sim_smoke, realism gate - read fix31_build/tests_summary.txt and tlog/smoke_*.log (SUMMARY line); launch.sh refuses unless every line is green and DONE is present.

**Buffer build ON HOLD (2026-12-02 18:05 UTC, coordinator: user reconsidering, likely physically larger ring spheres in training
only, face-contact / strike as the only proximity rule, no step-over / near-face / lift-off terms).** Nothing patched, no files changed
on the node. Findings from the design pass, valid for either design:
- What the ring collides with: Terrain prop boxes (data.terrain.boxes/bhalf/quat, per clip) AND the per-world wall slots
  (data.goal_walls[clip], (C, Kw, 10) centre, half, quat wxyz, from goal_tiles_v5z "tile_walls"). The physics raster hmap_phys
  (floor and low things) never touches the ring. All 5 ext goal families have their beams / steps as tile_walls boxes (ext_single_beams
  L0: 6 boxes 4.5 x 4.5 cm x 1.6 m; ext_stairs 23, ext_nosed_stairs 10, ext_real_stairs 21); stairs_up / stairs_down use props
  (treads 30 cm deep). So a sensor or an enlarged ring sees every 4x4 / stair obstacle of the 7 goal families; walls count too.
- Geometric sensor (if it is ever needed): exact Euclidean sphere-to-box distance on those two box sets (not Terrain.penetration, whose
  _box_depth is the L-infinity box distance: counts corner touches up to 2.8 cm), normal from the nearest box point, |n_z| < 0.5 filter.
- Tread fit: inflated foot 0.22 + 2 x 0.02 = 0.26 m < 0.30 m (stairs_up / down) leaves 4 cm; check ext_nosed_stairs (tread ~0.31 m) when
  the ring is enlarged - a heel-to-toe 26 cm footprint on a 31 cm tread with nosing is tight.
- Step-over shaping asked by the user before the hold (far step-overs must not pay): unbuilt; moot if the bonus goes.

### fix31r: padded foot ring, face contact as the only proximity rule, no perturbation (2026-12-02, built, NOT launched)
User (via coordinator): "switch the build to the simple padded-ring design - yes switch to ring design and let's turn off the perturbation
as well for this run". The buffer-reward design and the step-over shaping were dropped (never built).
**Code** (same one folder `code/`, patch `fix31_build/patch_fix31r.py`, 17 in-place edits, every switch default off):
- `ACP_RING_PAD=1`: assets.ring_geometry() builds the 10 ring spheres per foot with r 2.0 cm centred ON the foot outline (toe x 0.148,
  heel x -0.072, sides y +-0.065) at 3.0 cm above the sole = 2 cm beyond the outline, bottom 1.0 cm above the sole; same names, contype 2 /
  conaffinity 0 (prop boxes + tile_walls only, never hmap_phys), massless; 12th vendor sole sphere unchanged. Geometry read from this run's
  `code/config/sim_realism.yaml` new section `foot_ring_pad` (training only; listed in entries.acp_training; eval / harvest / deploy keep
  the true ring - the eval uses the repo's own config and eval/x2.py). sim_realism.check_contact_model expects the padded ring when the flag
  is on; realism_gate compares the built ring with the config and prints "[realism] foot ring: r 2.0 cm, 2.0 cm beyond ... TRAINING PAD;
  strike perturbation OFF, release OFF".
- `ACP_RING_FACE_ALL=1`: face_contact_any_phase charges the horizontal force on ALL ring spheres (toe, heel, side) over 20 N, capped at
  200 N, no toe-near-face gate (before: toe ring force only, gated on the toe within 3 cm of a face ahead, ACP_TOE_ONLY) - so heel and side
  touches count, as the user's "keep obstacles away from the rings".
- `ACP_FIX_STAIR_LAND_FWD=1` (defect fix): the earlier fix31 smoke at 31,000 FAILED "stair_land up-only: no pay on stairs_down" (3 paid
  landings on down routes = back steps UP onto the tread just left; the per-episode latch let one pay per episode). A settled up-landing now
  pays only when the touchdown is >= 5 cm ahead of that foot's lift-off along the walking direction.
- Config (this run's copy): strike_perturbation training_enabled false, training_release false (the release acts only inside the
  perturbation, zones._apply_pert). flags_fix31.env (earlier set) now carries SIM_REALISM_OVERRIDE for the perturbation and the true ring.
**Flags** `flags_fix31_ring.env` (fix31_build/mkring.sh = flags_fix31.env + block): RING_PAD, RING_FACE_ALL, STAIR_LAND_FWD, STRIKE_PERT 0,
RELEASE 0; ACP_APPROACH_W stance_near_face / planned_near_face / liftoff_distance 0 (the stance-gap multiplier scales stance_near_face,
so it acts on nothing); STEP_OVER_W 0, TOP_EDGE_W 0, TOP_OK 0 + TOP_W empty (top landings full planner weight, code 3), CLEAR 0, BAND 0,
CLOSE_W0 0. Kept: face_contact_any_phase (88 / s x lambda face_before_lift, start 2.0 from approach_state.json), clearance (2 per crossing),
move2goal, pace_near_obstacle, stall / in-place 50 / s, descent terms, stair_land up-only 8, giant-step weight 0, W0_CLAUSES stance
(strike / graze / trip / toe on face weight 0), r10 limits + std ceiling 1.6 x. Fallback `flags_fix31_ring_gentle.env` (s3_ft1 gentle limits).
NOTE strike / trip penalty: zone stage 0 means S = 0 (as in the 31,000 recipe), so strikes cost only through face contact (+ the voided
clearance pay); no separate strike / trip term exists in this run.
**Face-contact cost** (88 x lambda x min(F / 200, 1) per s, F > 20 N): per 0.1 s of contact at lambda 2: 10 N 0, 30 N 2.6, 60 N 5.3,
100 N 8.8, >= 200 N 17.6 (lambda 0.5: a quarter). Dev smoke at 31,000 (150 steps, 64 envs): ring-contact horizontal force quantiles
p10 15.6 N, p25 30.6, p50 61.2, p75 110, p90 187, p99 491; 85 % over 20 N. A light padded touch (~30 N) costs ~1/7 of a hard one.
**Watcher**: fix31_watch.sh takes F31_FALLBACK (ring: flags_fix31_ring_gentle.env) and F31_CLEAN_BASE=self (toe-on-face, strikes /
crossing, stairs-down unsafe bases = this run's first window, since the padded ring touches faces 2 cm earlier than the true-ring 31,000
base; success / fall / in-place / stall stay vs the 31,000 base). launch.sh sets both for the ring flags.
**Reward-hacking notes (ring set):** standing far back: nothing pays distance now; stall / in-place -50 / s and move2goal decide; a far
take-off risks a giant step (planner weight 0). Landing on tops (stable or edge): neither paid nor charged by the tracker any more, planner
full weight - top landings may rise (watch pq3/top_* and the strict clean check). Sideways shuffle past a 4x4: the side ring touches -> face
contact charges it. Leaning a padded toe on a riser for support: charged by force (17.6 per 0.1 s at >= 200 N, lambda 2). Hovering just
outside 2 cm: free (no shaping), only time. Back step up on stairs: no longer pays stair_land (FWD rule).

**Tread fit of the padded foot** (fix31_build/tread_fit.py, 40 tiles per family, box geometry along each route, band 1-5 cm above the
tread kept free of nosings): one riser per tread when walking up or down, so free1 = usable - 0.24 m (0.22 outline + 2 cm pad at the riser
end); free2 = usable - 0.26 (a face at both ends). Usable median / p05 and free1 p05 / share < 0: stairs_up 0.267 / 0.246, free1 p05 0.6 cm,
0 % < 0; stairs_down 0.271 / 0.246, 0.6 cm, 2 %; ext_stairs 0.308 / 0.246, 0.6 cm, 1.5 %; ext_nosed_stairs 0.291 / 0.260, 2.0 cm, 1.1 %;
ext_real_stairs 0.255 / 0.153, -8.7 cm, 39 % (many real-stair treads are shorter than 24 cm, some shorter than the true foot: full support
there is only possible with the pad touching the riser, so face contact or heel overhang is forced on those treads). stairs_up / down
treads are 25-30 cm (box spacing min 0.25 m), not 30 cm.
**Ring smoke findings (2026-12-02 19:10):** (1) 1 ring contact 20 m from any box = an env in its reset step (world layout swapped, contacts
from before): smoke now skips the reset step and the next (3 contacts skipped) - test artifact, not a defect. (2) the forward rule still
paid 1 stair_land on a stairs_down route: the left foot stepped 0.40 m back UP the stairs while u pointed back up (u = (0.84, -0.54), the
route runs -x): fixed by also requiring the current waypoint's ground height above the tread the foot left (patch_fix31r "target above")
and no stair_land on pad-driven envs. The pay persisted: the clip is goal_stairs_down_L0_s9_mt, a multi-target down route whose waypoint
1 sits mid-stairs at z 0.245 (the foot left a tread at 0.163), so that climb is a commanded, legitimate up-step. Not a defect; the smoke
check now flags only pays without a higher target waypoint (or on pad envs).

### fix31m: padded tips for rewards / grades, TRUE foot for metrics (2026-12-02)
User: "strikes and toe-on-face still weight 0 - but these will be at the ring sphere tips right?" and "The metrics and evals should only
consider the toe distances instead of the ring tips." Patch `fix31_build/patch_fix31m.py` (20 edits; active only with ACP_RING_FACE_ALL).
Audit (run code lines after the patches) - what each "foot touched a face" signal reads:
- face_contact_any_phase penalty: zones.py:762 fforce = padded ring horizontal force (physics) > 20 N. PADDED.
- strike / graze onset: zones.py:640 hit = horizontal foot force (physics, padded ring included) & airborne & (toe geometrically within 3 cm
  of a face ahead | sole at the top edge | any padded ring touch > 20 N); strike = toe at a face, else graze. Before: only the geometric
  toe/edge test, so heel / side pad touches never counted. PADDED. Trip window (zones.py:705) now seeded by a strike OR a graze.
- crossing grade / step marks / planner weight 0: hs (strike / graze / trip latch) -> g_bad zones.py:1002, w0_ zones.py:1010; toe on face
  before lift-off fsn zones.py:841 (from fforce). PADDED. Stairs riser grade = hs (up: zones.py:463 pq3_hit). PADDED.
- descent nosing flag d_nflag zones.py:385: heel-part force (F_part, includes the padded heel ring spheres) - drives desc_nosing reward,
  the down-unsafe grade AND the stairs-down-unsafe metric: PADDED (not split, documented). Swing brush: off.
- METRICS switched to the TRUE foot: a ring contact is real when its MuJoCo distance <= -(2 cm pad) + 2 mm (env.py:536, the outline at the
  face); true foot forces = foot forces - padded ring + real ring; the original strike / graze / trip / grade-latch / toe-on-face rules
  on those (zones.py:664, 727, 741, 846) feed zone/strikes, grazes, trips, strike_sev, grade_clean / grade_low (zone/strikes_per_crossing),
  approach/rate_face_before_lift (logged true at train.py:859; the lambda still uses the padded rate) and its lead / trail split, liftbin hit
  share (zones.py:1033). Padded counts: ring_pad/strikes, ring_pad/grazes, ring_pad/trips, ring_pad/rate_face_before_lift; true/strikes ...
  Geometric toe-to-face distances (df_lift, edge_min, clearance margins, stair heel / toe) were always true-outline geometry.
- NOT split (documented): walks.jsonl walk-score fields and pq3 grade-code metrics (they are the planner's signal), stairs up / down unsafe
  (grades), d_nflag. The eval is untouched (true size, real contacts).
- Watcher: with the true-size metrics the 31,000 base is comparable again, so launch.sh no longer sets F31_CLEAN_BASE=self for the ring run.
- Tests: ring_test adds "toe 1 cm from a face: padded contact (dist -0.010) but no true contact (threshold -0.018)" and "outline 1 mm into
  the face: true contact (-0.021)"; ring_sim_smoke checks every true contact has the outline within 3 mm of a box, none at >= 4 mm,
  reward-only padded touches exist, face_contact fires on every padded touch > 20 N of a goal env, padded events >= true events.

### fix31_1gpu HOW TO RESUME (2026-12-02 21:30 UTC node clock)
- LAUNCHED 2026-12-02 21:25:31 UTC: fix31_1gpu from ckpt_031000 (sha d43e079a) with flags_fix31_ring.env (tmux fix31_train / fix31_export /
  fix31_watch; fallback flags_fix31_ring_gentle.env; watcher uses the 31,000 base since the logged metrics are true-size). END 36,000.
- Before it: all ring tests green (fix31_build/tests_summary_flags_fix31_ring.txt, DONE 21:24: unit tests, ring_test, pad_routes 25/25,
  flags-off hash 5111b6847261 = smpf = recorded, all-on 0f9d91db4362, ring_sim_smoke ALL PASS, pq3_sim_smoke, realism gate stating the
  training pad and the perturbation off). smpf_1gpu stopped by switch_to_fix31.sh at 21:25 (watchers' tmux first, TERM to the trainer PID;
  smpf had already been rolled back by its r10 watcher at 20:23 to r10_start 35,099 with r9 limits, r10 ckpts in smpf_1gpu/rb_r10/, heartbeat
  35,430). Backups added to backups/smpf_1gpu_20261202/ckpt (read-only, SHA256SUMS refreshed): ckpt_036750 / 037000 / 037250 (from rb_r10),
  ckpt_035250_r9after_rollback.pt, latest_final.pt. Nothing in runs/smpf_1gpu deleted or written.
- First numbers (its 31,001-31,008): lr ramps 5.6e-5 -> 1e-4, kl 0.013-0.020 (target 0.02), action std 0.2215 -> 0.2226 (ceiling 0.354), no
  traceback; lambda face_before_lift 2.0. Padded (reward / grade) vs true (metric) at 31,008: toe on face before lift-off 0.28 vs 0.049 per
  crossing; strikes 904 vs 35, grazes 541 vs 1, trips 718 vs 32 per iteration (2,513 crossings); zone/strikes_per_crossing (true) 0.013.
- Watch next: the f31w window 31,000-31,500 (~1 h at the smpf pace) - success / fall vs base (0.492 / 0.383); padded trips are as many as
  padded strikes + grazes (the trip rule fires after most pad touches) and put those steps at planner weight 0 - if success stalls, check
  whether padded trips over-mark steps. Ring-pad contacts by family; ext_real_stairs treads (39 % shorter than 24 cm) force pad touches.
- To relaunch from scratch: stop fix31 (TERM its trainer PID), restore latest.pt from the backup, `bash $T/runs/fix31_1gpu/launch.sh`.

### fix31ol_1gpu HOW TO RESUME (2026-12-03 ~04:05 UTC node clock)
- Scope (user 2026-12-03 via coordinator): "restart the training run from 31k with the overlift fixes only". LAUNCHED 2026-12-03 03:51:32 UTC
  by the coordinator (user: "launch now", before the overlift sim smoke finished): runs/fix31ol_1gpu from ckpt_031000 (sha d43e079a) with
  flags_fix31_ring_ol.env = flags_fix31_ring.env + ACP_OVERLIFT=1 W=3 M=0.10 (same limits, std 1.6x, arm weights 1/0.5/0.5). tmux fix31ol_train /
  fix31ol_export / fix31ol_watch (fallback flags_fix31_ring_ol_gentle.env). END 36,000. fix31_1gpu stopped by the coordinator 03:27:36 UTC at
  heartbeat 33,450; backup backups/fix31_1gpu_20261203 complete (ckpt_031250-033250, latest.pt, latest_final_033450.pt, DONE).
- Tests: all unit tests green, flags-off hashes match (5111b6847261 / 0f9d91db4362), ring_sim_smoke ALL PASS. The 60-step on-flags hash
  equalled the ring hash (no swing over 10 cm within 1.2 s of reset); 600-step rerun (fix31_build/hash600.sh): ring 3f75dc68cdf7 vs
  overlift f1199264e49c, differs. In training the term pays from it 31,014: overlift/share 0.075, cost/swing 0.043, weighted -0.0115 / step.
  Still running in tmux ol_tests: overlift_sim_smoke 31000 / newest, pq3_sim_smoke, realism gate -> tests_summary_flags_fix31_ring_ol.txt;
  the ring-vs-overlift table is in tlog_flags_fix31_ring_ol/ol_smoke_31000.log ("padded face-contact cost per obstacle swing by peak bin").
- Watcher (fix31_watch.sh, base frozen 31,000 0.533 / 0.378): window lines add overlift share and the curriculum level (mean, gain,
  per family). Plateau (coordinator 2026-12-03) = success not +1 pt over the best AND level gain < +0.1 in the window; logged with a count,
  PLATEAU_3 marker at three, never acted on. The success-drop rollback count also ignores a window whose level rose >= +0.1.
  On fix31's windows the new rule gives plateau count 0 (level gains 0.81 / 0.29 / 0.17).
- Desktop: unit eval-fix31-watch stopped; new transient unit eval-fix31ol-watch (eval/out/fix31ol_watch/watch_fix31ol.sh): pairs
  pair_fix31ol_1gpu_*, every 500th 4x4+stair routes + strict + flat gait (flat_gait.py: stride / cadence / arm swing), table
  eval/out/fix31ol_watch/table.txt. fix31 33,000 for reference: flat stride 0.121 m, cadence 5.56 /s, arm swing 0.062 rad.
- Early gate at the 31,500 desktop eval (report, do not change the run): overlift <= 15 %, routes >= 133/156.
- Parked, NOT in the run (scope change): fix31_build/fix31g_parked/ (gait.py, gait_test.py, patch_fix31g.py: ACP_GAIT_STRIDE, ACP_PQ_SHORT,
  ACP_ARM_SWING, ACP_FT_STD_MULT_ARM/_LEG; default off, never applied, never run; gait_sim_smoke.py not written yet - the patch copies it).
- Snapshot: models/acp/runs_code/fix31ol_1gpu/ (login scrubbed; no commit).

## Queued for next run: metrics_v2 (2026-12-03, user: "fix the metrics to avoid such misleading interpretations")
- Patch: `$T/dev/metrics_v2/patch_metrics_v2.py <code dir>` (desktop master copy `$HOME/acp_local_fs/metrics_v2/`), test
  `metrics_v2_test.py` (copy into acp/, `python -m acp.metrics_v2_test`), parity `hash_test.sh` (rollout hash with / without the patch).
- Metrics only (acp/overlift.py, acp/gait.py, acp/train.py): overlift/share_all, share_cross (crossings, strict_clean's definition),
  share_evalgraded, excess_per_swing_all_m (0 under 10 cm), excess_over_only_m (the old excess_mean, renamed), peak p50/p90/p99 and
  share over 10/15/20 cm (all and crossings), cost_per_swing_raw / _weighted (x W); gait/stride_p50_m, p90, share_stride_over_1m.
  Old keys overlift/share, excess_mean, cost_per_swing, flat_share are removed (renamed); TensorBoard pages need the new names.
- NOT applied to fix31ol_1gpu or gait2_1gpu. Apply it to the next run's code copy before launch and re-run the hash parity there.
- Stride bookkeeping fault (2026-12-03, docs/FINDINGS.md D-metrics): rare ~150 m "strides" (the robot jumps mid-swing without a
  reset) set the mean dbg_gait_stride / td (2.0 m median per iteration in gait2). Queued fix `$T/dev/metrics_v2/patch_stride_smax.py`
  with ACP_GAIT_SMAX=1.0 for the next run (this one changes the reward of the outlier envs, so it needs a LEDGER row when used). Read the
  stride from the median or p50, never the mean. Root-cause probe running on the desktop: `$HOME/acp_local_fs/stride_probe/probe.log`.

### slab19SD_1gpu (stair-descent costs) HOW TO RESUME (2026-12-08 01:35 UTC)
- Running: acp2 tmux slab19SD_train (runs/slab19SD_1gpu, from P2b ckpt_038750 to 40,500, 1 GPU 12,000 envs), slab19SD_export (pairs every 250 -> eval/pair_slab19SD_1gpu_<it>), slab19SD_chain (smoke after 32 rows: SMOKE_SD_OK / ALERT_SD in dev/slab19SD; chain.status). Node acp tmux sd_score (CPU: stair-start garage_down + nist_stairs for SD and P2w2 at 39,000 ... 40,500 -> dev/slab19SD/score/<run>_<it>/sd_ss.log; score.status).
- Desktop: item-6 check = sd_sim_smoke with ckpt_038750 ($HOME/acp_local/slab19SD/smoke/smoke.log, unit slab19sd-smoke38750); the ckpt-34,500 smoke showed toe p50 +10-15 cm past the nose (that checkpoint predates the descent families).
- Code / tables / scripts: models/acp/runs_code/slab19_1gpu/stair_descent/ (README is the module docstring of code/acp/stair_descent.py). LEDGER row 2026-12-08 01:29.
- Still to do: step-down sim set (eval/out/slab19D/stepdown/tools/stepdown.py, teacher det/noisy) and NIST r3 fixed-50 for each pair vs P2w2's same-iteration pair (eval agent for NIST fixed-50).
