# Nebius fresh run (ACP from random weights, stages 1 -> 2 -> 3 on the 8-GPU node)

LAUNCH agent, 2026-11-30 late. Plan of record: docs/EXPERIMENTS_4X4_LIFT.md "What next3 contains vs what the Nebius fresh run will
contain" (items 1-6) and agentic/docs/USER_RULES.md (2026-11-30 late). Status lines: agentic/state/nebius_launch.md.

## Files
- `../fresh_run.sh` - the launcher (prepare / smoke / start / status / stop) and the chain that switches stages. Runs on the node as ubuntu.
- `make_cfgs.py` - builds the stage-1/2 and stage-3 data cfgs on the node from the published harvest and stage3v5u.
- `gate_s1.py` - stage-1 -> 2 rule from training metrics.
- `fresh_export.sh` - pair export loop (frozen code, run flags), every 250 iterations in stage 3, every 1,000 in stage 2.
- `test_deploy_compat.py` - CPU test: an exported pair fits deploy/acp/acp_deploy (input sizes, planner I/O, tracker.onnx == actor.npz,
  PadGoal == training pad mapping, switches without a deploy input).
- `cpu_smoke.sh` - desktop CPU smoke of the chain (2 gloo ranks, stage 1 from random weights -> 2 -> 3 -> export -> compat).

## Order on the node (the coordinator starts the node; nothing here starts it)
1. `agentic/scripts/set_node_ip.sh acp8` (new public address into the git-ignored nodes.local.json; by hand if the cloud CLI needs a login).
2. Stage the code: repo `models/acp/code/` plus the repo's `config/` as `<staged>/config/` on the shared filesystem.
3. `CODE_FROM=<staged> BASE=fresh1 bash ops_g8/fresh_run.sh prepare` - freezes the code into runs/fresh_fresh1/code_frozen (hash in
   code_hash.txt), writes cfg/ and flags.env (= ops/nebius_flags.env + `ACP_SET_W_MULT=`), runs the realism gate on the stage-1 and
   stage-3 cfgs and the CPU unit tests. Any refusal stops here.
4. `BASE=fresh1 bash ops_g8/fresh_run.sh smoke` - 30 iterations of each stage at full size on 8 ranks; report in runs/smoke_fresh1/smoke_report.txt.
5. `BASE=fresh1 bash ops_g8/fresh_run.sh start` - the chain unit (stage 1 until the gate, stage 2 fixed length, stage 3 fixed length).
6. Desktop: `RUN_NAME=s3_fresh1 NODE_EVAL=/mnt/filesystem-g4/tracks/acp/eval NODE_RUN=/mnt/filesystem-g4/tracks/acp/runs/s3_fresh1 bash
   models/acp/code/ops/node_score_loop.sh` (NODE comes from node_addr.sh acp8), tb_serve.sh with NODE_RUN, the eval monitor.

## Data (make_cfgs.py)
- Stage 1 and stage 2 (same data from iteration 0, RECIPE 3): harvested-motions/reference_all (5,068 clips of the release pair on all
  routes of the 19 kept families, s01 filter, props with full rotation, prop_world_slots, v5u raster) as ONE SET PER FAMILY with equal
  shares (60 % in total), plus our own Pico sets (40 %): 2026-11-28 cross / turns flat / turns 4x4 / turns 2x2 (+ variants), the
  terrain-park 4x4, stair (x10, all, mirror, turn) and ramp captures, the 2x2 set. Not used: stepping-stone captures (family skipped this
  run), sets built from third-party clips and sets derived from them (turn-in-place cut, edge stands). Why 60 / 40: the harvest covers
  every family and route with clean contacts; Pico carries the human arm and foot style, turns in place and real 4x4 / stair / ramp
  steps, and the arm-style reward reads the same Pico library. Per-family sets keep the 1,000-clip slope family from drowning the 4x4s.
- Stage 3: stage3v5u_sets.json (raster v5u, hmap_phys, wall_slots 373, goal tiles v5u = the 19 families, equal family shares) with its
  reference half = the stage-1 sets (`REF3=v5u` keeps v5u's old reference sets instead).
- acp/data.py: new optional set key `include_family` (manifest families; one pickle loaded once for all family sets), and `goal_T`
  defined without goal tiles (a stage-1/2 cfg without goal tiles crashed at the first step; found by cpu_smoke.sh).

## Stage schedule (8 ranks, 96,000 envs = 2.7x the 36,000 of the single-GPU history; iteration numbers absolute)
| Stage | Length | Rule | History it is scaled from |
|---|---|---|---|
| 1 | gate_s1.py at every 250: switch at >= 1,500 when the weighted finish >= 0.985 and no set under 0.95 (paper bar); plateau (< 0.5 point in 750) from 2,500; cap 4,000 | tracker, oracle contacts, CSI | ~3,750 iterations at 36k (s1_v1 + s1_v2) |
| 2 | S2 + 6,250: eta_obs from S2+600, eta_rew from S2+1,000, both 1/3,750 per iteration, 1,500 after eta_rew = 1 | planner online from scratch, co-trained | 10,000 at 36k (u_obs 1,000, u_rew 1,700, N 6,000, +2,300) |
| 3 | S3 + 10,000, exports every 250 | --s3-paper 1, goal share 0.5, warm-up 500, replay 8 M / rec-envs 12,000 (POOL) | 15,000 at 36k; the release is s3_v2 at stage-3 +3,782 |
Scaling: each iteration has 2.7x the samples, so the iteration counts are cut by ~1.6 (not 2.7: PPO epochs / minibatches per iteration
are the same, so fewer gradient steps per sample). Estimated wall time (s3_all8 measured 6.75-7.0 s/it in stage 3 at 96k; stage 1/2 are
cheaper): stage 1 ~2,500 x ~3 s = ~2 h, stage 2 6,250 x ~4.5 s = ~8 h, stage 3 10,000 x ~7.5 s = ~21 h; total ~31 h. The smoke
measures the real s/it per stage; scale the lengths if they differ by more than 30 %.

## Early robot tests (user: "we should be able to try on robot early on")
- Every stage-3 checkpoint at a multiple of 250 is exported (fresh_export.sh) and scored on the desktop in the deploy sim
  (node_score_loop.sh builds tracker.onnx) and by the eval monitor (apparatus, routes, clean crossings per family).
- Robot candidates: the first scored checkpoint after the 500-iteration warm-up (S3 + 750, ~13 h after the start), then S3 + 1,500,
  S3 + 2,500 and every 1,000 after; `ops_g8/make_candidate.sh <pair> <name>` makes the folder (actor.npz, tracker.onnx, planner ONNX,
  card, checksums). Stage-2 pairs (every 1,000) are reference-only (goal fades inside 0.3 m) and are for the eval, not the robot.
- Nothing is installed on the robot without the user's word; test_deploy_compat.py PASS is required for every candidate.

## GPU sizing (RTX PRO 6000 Blackwell, 96 GB)
Measured: s3_all8 (v5s, wall_slots 80, box feet) 25.1 GB per GPU at 12,000 envs per rank; next3 (1 GPU, v5s) 30.4 GB at 8,192 envs with
the full 1.5 M replay. Fit: ~1.8 MB per env + ~14 GB for a 1.5 M replay + ~2 GB fixed. Added for this run, per rank: wall_slots 373 and
~365 prop world slots and the foot ring (20 spheres; more contacts) ~0.3-0.7 MB per env (estimate; the ring's GPU cost was never
measured), POOL replay 1 M per rank ~1.5 GB, 1,500 recorder envs ~2.4 GB; the archive is CPU RAM (~3.7 GB per rank, ~30 GB per node).
Estimate at 12,000 envs per rank: 12,000 x 2.1-2.5 MB = 25-30 GB + ~6 GB = ~31-36 GB per GPU of 96. Chosen: 12,000 per rank (96,000):
the GPUs were already 78-84 % busy at 12,000 per rank in s3_all8, so more envs per GPU would mostly lengthen each iteration, not raise
the throughput; the headroom covers the ring / pool estimates. If the smoke shows peak < 45 GB and the s/it scales, ENVS=128000 is the
option (16,000 per rank).

## Smoke test must confirm (runs/smoke_<BASE>/smoke_report.txt)
1. Each stage starts on 8 ranks from the previous stage's checkpoint (stage 1 from random weights), writes checkpoints, no traceback / NaN.
2. Peak GPU memory per stage (max over GPUs) under ~60 GB; s/it per stage (to re-check the time estimate and the stage lengths).
3. No contact / constraint overflow lines with the foot ring (else raise NCONMAX / NJMAX and re-smoke).
4. Ranks identical (ACP_DIST_DEBUG=1: no "drifted"); [pool] and [pad] start lines in stage 3; the realism gate line ok in every stage.
5. A stage-3 pair exports with the run's flags (DONE), and test_deploy_compat.py passes on it once tracker.onnx is built.
6. Node RAM with the POOL archive (8 ranks) and the export / eval jobs together stays under the unit caps.

## Node address (the 8-GPU node's public address changes at every start)
One place: agentic/config/nodes.local.json (git-ignored), read by agentic/scripts/node_addr.sh (`node_addr.sh acp8` -> login@address;
`NODE_ADDR_ACP8=...` overrides). After a start: agentic/scripts/set_node_ip.sh acp8. Users of the 8-GPU address: ops/node_score_loop.sh
(deploy-sim scoring of node pairs), ops/node_stairs_loop.sh, ops/tb_serve.sh (TensorBoard mirror) - all default NODE to node_addr.sh acp8;
eval/node.sh and agentic/scripts/node_check.sh / sync_track_code.sh read nodes.local.json by node name; the dashboard heartbeats come
over the shared filesystem. Desktop user services that hold an address in their own unit or script: fam-puller (~/.local/bin/fam_puller.sh,
the 6000 node, outside the repo) - change it to `N=$(bash <repo>/agentic/scripts/node_addr.sh acp)` when it is next restarted.

## Fine-tune (MODE=finetune) - the Nebius run of record from 2026-12-01
User 2026-12-01: "I feel good about the model we trained so far ... It just needs last mile fine tuning"; then "Any fine tuning has to
be delicate and minute alterations. I feel confident in all the features we added." So: stage 3 only, from the release training
checkpoint s3_v2 23,000, every switch of ops/nebius_flags.env, and gentle settings. The fresh stage-1/2 path above is not used.

Commands (node, as ubuntu; the coordinator starts the node):
    CODE_FROM=<staged code + config/> MODE=finetune BASE=ft1 bash ops_g8/fresh_run.sh prepare
    MODE=finetune BASE=ft1 bash <frozen>/ops_g8/fresh_run.sh smoke      # 8 ranks x 60 iterations, runs/smoke_ft1/smoke_report.txt
    MODE=finetune BASE=ft1 bash <frozen>/ops_g8/fresh_run.sh start      # acp-s3_ft1 + acp-export-s3_ft1 + acp-ftscore-ft1
    MODE=finetune BASE=ft1 bash <frozen>/ops_g8/fresh_run.sh status | stop
Desktop: RUN_NAME=s3_ft1 NODE_EVAL=/mnt/filesystem-g4/tracks/acp/eval NODE_RUN=/mnt/filesystem-g4/tracks/acp/runs/s3_ft1 bash models/acp/code/ops/node_score_loop.sh

- Init: runs/s3_v2/ckpt_023000.pt (else runs/s3_all8/forked_from_ckpt_023000.pt, or INIT=); prepare refuses unless iteration = 23,000
  and sha256 = the desktop copy (dd3ab39c...; ALLOW_INIT_SHA=1 overrides). Copied to runs/finetune_<BASE>/init_ckpt_023000.pt (also the anchor).
- Stage-3 args = s3_v2's (eta 1, anchor 19218, goal share 0.5, --s3-paper 1; s3_start carried, so no second warm-up) + --replay 8000000
  --rec-envs 12000 --probe-envs 720 (POOL); 96,000 envs over 8 ranks; checkpoints and exports every 250; length FT_LEN 8,000 (23,000 -> 31,000).
  Time: s3_all8 measured 6.75-7.0 s/it at 96k (5.0 s/it per rank on the 5090 smoke + sync) -> 8,000 x 6.5-7 s = 14.5-15.5 h; first export 23,250 after ~30 min.
- Data (make_cfgs.py --finetune): ft_s3_v5u.json = stage3v5u (raster v5u, hmap_phys, wall_slots 373, goal tiles v5u = 19 families equal
  shares, armfix) with ACP_SET_W_MULT pico1128:3,turn_place:3 baked into the weights (flags clear ACP_SET_W_MULT). ft_s3_mix.json = the
  same with the reference half = v5u's own sets x 0.5 + harvested-motions/reference_all one set per family x 0.5 (FT_HARVEST), built only
  when the harvest raster is v5u and it has props_goal_tiles; used when the realism gate passes it (MIX=0 forces v5u, MIX=1 requires the
  mix). Choice in runs/finetune_<BASE>/cfg/ft_choice.txt. Why half: the release keeps the reference data it learned its style on (and the
  armfix covers it); the harvest adds clean walks on every route of the 19 families.
- Gentle settings (flags.env ACP_FT_*; acp/train.py and acp/next_terms.py FT blocks; all off when unset):
  | setting | value | release / s3 run | why |
  |---|---|---|---|
  | target KL (adaptive LR) | 0.004 | 0.01 | smaller policy steps |
  | actor LR ceiling | 1.25e-5 (floor 1e-5) | ended at 5.06e-5 | ~1/4 of the release's final LR |
  | PPO policy clip | 0.1 | 0.2 | value clip unchanged |
  | entropy coef | 0.001 | 0.002 | no std push |
  | action std | capped at the release's (mean 0.222) per joint | free | no exploration bump |
  | anchor | KL(pi || frozen release actor) on the reference envs, weight 0.1; ft/anchor_kl logged | none existed | built (about 20 lines) |
  | new-term ramp | 0 -> 1 over 1,000 iterations from 23,000; ft/ramp logged | - | turn_head, turn_prog, arm_*, pad_turn, side_hit, zone, strike and every approach term (app_*, incl. toe-only / capped / descent) weighted x ramp; speed band, stability multiplier, stand cap blended old -> new; pad-route share and strike-perturbation probability x ramp |
  | planner LR | 2.5e-5 -> 1e-4 with the ramp | 1e-4 | gentler planner updates first |
  Not ramped: foot ring and box contact (physics, gate-enforced), turn_alt progress rule, route-adaptive sampling, pool batching.
- Regression vs the release (ops_g8/fresh/ft_score.sh, unit acp-ftscore-<BASE>): the release pair and every export scored with the node
  evalkit (score_g8.sh, STUDENTS=y3), eval_g8/ft_<BASE>/regression.md / .jsonl, REGRESSION flag when apparatus perfect maps drop more than
  4 / 50 under the release on the same evalkit (desktop reference docs/EVAL.md 2026-11-30 late: 42 / 50). Flat speed / turn rate,
  beams / stairs in the deploy sim: node_score_loop.sh on the desktop.
- Smoke (8 x 60, ACP_FT_RAMP 30 there so new terms are at full weight by the end): ft_smoke_check.py prints s/it, peak memory, overflow /
  traceback / drift / NaN, [ft] [pool] [pad] [resume] lines, ft/ramp, and PAD ADMITTED when planner/replay_pad_share > 0; then export.
- CPU smoke on the desktop: ops_g8/fresh/ft_cpu_smoke.sh (2 gloo ranks, release ckpt, local ft_s3_v5u.json, export + deploy compat).
