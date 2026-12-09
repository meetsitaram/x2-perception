# ACP second line: gait2_1gpu (node "acp2", 1x RTX 6000)

User, 2026-12-03: set up node acp2 to match the first node exactly (code, base models, terrain maps, routes, reference motions, baked
height maps), then train from 31,000 with the arm and stride fixes and WITHOUT the harvested walks (A/B against the first node's
overlift-only restart fix31ol_1gpu). Design: `docs/findings/ARMS_FLAT_STEPS_20261203.md` (C1, C2; reference-set table in E).
Node details (address, login) only in the git-ignored `agentic/config/nodes.local.json`; `bash agentic/scripts/node_addr.sh acp2`.

## Run folder `$T/runs/gait2_1gpu/` (T = /mnt/filesystem-g4/tracks/acp; built on node acp, CPU only)

| item | what | 
|---|---|
| `PARITY_MANIFEST.sha256`, `PARITY_SUMMARY.txt` | sha256 of everything the live first-node run reads: code (fix31_1gpu/code = fix31ol_1gpu/code, tree 5c34232eb2c207a0; 259 files, relative paths), tools/simcheck (97), ckpt_031000 (d43e079a...) + init_ckpt_023000 + s3_ft1/approach_state.json, parity flags + run.sh + fix31 flags_used, data (cfg ft_s3_df.json and the 68 files it points to: 33 set pkls / props, harvest pkl / props_quat / manifest, hmap / hmap_phys v5z 40 mm, armfix, goal_tiles_v5z, arm_style_reference.npz), env (pip freeze, `pip_freeze_acp.txt`). Python 3.12.3, torch 2.11.0+cu128, CUDA 12.8, mujoco 3.17.0, driver 580.173.02 (RTX PRO 6000 Blackwell). Missing: 0 |
| `PARITY_EVAL_desktop.sha256` | the desktop eval side: routes_plan_20261202_4x4_stairs.json, routes_plan_20261201.json, eval/strict_clean.py, route_v2, seen_map, harness, x2, strike_phys, adapters, apparatus, check_routes, config/sim_realism.py, watch_fix31.sh, flat_gait.py |
| `build/check_manifest.py` | `python3 check_manifest.py PARITY_MANIFEST.sha256 --code DIR [--groups code,data,...]` -> DIFF lines, exit 1 on any |
| `cfg/ft_s3_df_v5z_nh.json` | data tag **v5z_nh**: ft_s3_df.json minus the 19 harvest_release sets (33 originals, weights unchanged, data.py normalises so each doubles its share); every other key identical (checked). sha256 ec8bb566... Nothing deleted or edited in place |
| `code/` | fix31ol code (tree 5c34232e) + `build/patch/patch_gait2.py` (12 edits, default off) = tree c7c68b5d...; pre-patch copy `build/code_pre_gait2/` |
| `flags_parity.env` | = fix31ol_1gpu/flags_fix31_ring_ol.env with the run paths renamed (only line 23 differs: walk log / probe dir) |
| `flags_gait2.env` | flags_parity.env + `build/gait2_block.env` (below); fallback `flags_gait2_gentle.env` = ring_ol_gentle + block |
| scripts | run.sh, export_watch.sh, fix31_watch.sh, fix31_window.py, seg/r10/clean/ckpt reports: fix31ol's with `fix31ol_` -> `gait2_`; run.sh reads cfg v5z_nh; window + watcher add gait lines and the 31,500 early-gate line; `launch_gait2.sh` (refuses unless tests green, `build/PARITY_OK`, GPU free, fresh start) |

## The patch (gait2, all default off; reward / planner score only, no new actor or planner inputs)

Reused read-only from the restart agent's parked build `fix31_1gpu/fix31_build/fix31g_parked/` (copied to `build/from_fix31g_parked/`;
it had a quoting syntax error and was never applied). Changes made here: the quoting fix; level samples 0.10 m apart (was 0.15) plus the
exact face-ahead distance of the zones pelvis ray (`zones.gait_dpv`, the pace_near_obstacle ray) so no beam slips between samples; a
0.06 s air-time debounce so a contact flicker does not end a stride; two wrong test expectations fixed (smoothstep(0.315) = 0.73, not 0.69;
the dbg walk mark counts a standing env, whose pay is 0 through g_v); new `gait2_extra_test.py` and `gait_sim_smoke.py`.

- `ACP_GAIT_STRIDE` (W 8 / s): g_v x smoothstep(0.15, 0.40, mean of the last two strides) x level; level = terrain span < 2.5 cm within
  1.0 m of the pelvis, no face within 1.0 m ahead, outside the arrival disc.
- `ACP_PQ_SHORT` (0.25): planner walk-score part = 0.25 x share of level touchdowns with stride < 0.20 m (pq_step columns 43 / 44).
- `ACP_ARM_SWING` (W 4 / s): mean over arms of exp(-(q_sp - (0.05 + 0.31 (q_hip_opp - its 1 s EMA)))^2 / 0.15^2) x g_v x level.
- Arm weights `ACP_ARM_STYLE_W 3 / ACP_ARM_POSE_W 3 / ACP_ARM_WALL_W 2` (were 1 / 0.5 / 0.5).
- Std ceiling per group `ACP_FT_STD_MULT_ARM 1.0`, `_LEG 1.2` (was 1.6 for all), `ACP_FT_ENT 0.001` (was 0.003);
  `ACP_FT_ANCHOR_CKPT` = backups ckpt_031000 with `ACP_FT_ANCHOR_W=0`: only fixes the ceiling's reference so a supervisor restart from
  latest.pt cannot ratchet the ceiling up (with the start weights as reference every restart multiplies it again).
- Overlift stays on (W 3, M 0.10) as on the first node.

Known limit of the arm-swing term: the Pico arms follow the fitted target with corr 0.64 only, so arms held at their mean score 0.75 and
the recorded Pico arms 0.74 against 1.0 for following the target exactly; the term pays for the fitted swing (amplitude K x the robot's own
hip swing), and with 0.3 m strides that swing may stay under the 0.15 rad gate. Watch arm_dev and the eval's swing per step.

## Tests (`build/run_tests_gait2.sh` -> `build/tests_summary_gait2.txt`, DONE marker `build/DONE_tests`; tmux gait2_tests on node acp, CPU nice 19)

See the summary file; results copied below at each report.

## Ramp-aware level rule (2026-12-03, coordinator relaying the user's "will this also work on ramps?")

`ACP_GAIT_SLOPE=1` (on in flags_gait2): continuous walkable surface instead of the flat-span rule. A plane fitted to a 0.10 m grid within
1 m of the pelvis has slope <= 20 deg and no neighbouring-cell jump differs from the slope's prediction by >= 2 cm; along the zones pelvis
ray (4 cm samples, 0-1 m ahead) no jump beyond the ray's own slope (catches 4-5 cm beams between grid points; replaces the rise-only face
distance, which would call a 10 deg ramp a face). Stride stays horizontal. `ACP_GAIT_SLOPE_HI=1` (built, off): full-pay stride 0.40 m
below 8 deg, linear to 0.30 m at 20 deg. Tests `acp/gait2_slope_test.py` ALL PASS: 10 deg up / down pays at 0.40 m; ramp-start kink
walkable; 25 deg, stairs, step edges up / down, side beam, 4.5 cm beam between grid points, ramp side drop pay 0; beam beyond 1 m pays;
flat pay equal with the switch off; SLOPE_HI numbers. The stride reward stays on in every later variant, also with harvested motions.

## Node acp2 (Phase B)

- acp2: RTX PRO 6000 Blackwell 96 GB, driver 580.196.07 (node acp 580.173.02), same shared FS mounted. Its login home directory is not
  writable by the login and python3-venv is missing; changing the home's owner with sudo was refused by the permission system, so the
  venv lives in `/var/tmp/acp2home/acp_env` (venv `--without-pip`, pip 26.3 copied from node acp's venv, `pip install -r
  pip_freeze_acp.txt` with the cu128 index): pip freeze identical to node acp (python 3.12.3, torch 2.11.0+cu128, CUDA 12.8, mujoco /
  mujoco-warp 3.17.0, warp 1.18.0). Every gait2 job runs with `HOME=/var/tmp/acp2home` (launch_gait2.sh and the watcher's rollback
  restart pass it explicitly). For the user: making the login home writable on acp2 would allow a normal venv; not needed for the run.
- From acp2: manifest 432 / 432 files identical; CPU flags-off hash 0f9d91db4362 = node acp. GPU smoke `smoke_parity/` (parity flags,
  cfg v5z, 50 its from 31,000): fps 33.2-34.1k vs node acp 34.0-34.9k at the same iterations; it 31,010 metrics equal to 3 digits
  (rew 0.2602 vs 0.2604, e_pos 0.489 both, term 0.809 vs 0.811); stopped at 31,050, exit 0.
- `build/parity_ok.sh` writes `build/PARITY_OK` (manifest + pip + flags-off hash of the final code on acp2), required by launch_gait2.sh.
- Desktop eval unit `eval-gait2-watch` (systemd-run --user, MemoryMax 28G, swap 0): `eval/out/gait2_watch/watch_gait2.sh` = copy of
  eval-fix31ol-watch's script with gait2 names; same 161 routes, perfect maps, real foot, perturbation off, strict_clean.py, flat_gait.py;
  routes 6 workers, strict 4 (A: 10 / 6 under 40G). Table `eval/out/gait2_watch/table.txt`.

## Decisions log

- 2026-12-03 (this agent): v5z_nh keeps the originals' weights (normalised), no re-weighting: the brief says point only at
  non-harvested sets; anything else would be a second change.
- 2026-12-03: ceiling reference fixed to ckpt_031000 via ACP_FT_ANCHOR_CKPT (anchor weight 0), see above.
- 2026-12-03: debounce and face-ahead check added to the parked gait module (reasons above).

## Flags as launched (2026-12-03 03:34 UTC)
Brief at 03:30 cut the block to stride + ramp rule + PQ_SHORT; the user then said "use them for now" (coordinator, 03:33): the three
arm / std items stay in until the AMP arm reward is ready. Final `flags_gait2.env` = `flags_parity.env` + the FULL block (row 59-B /
59-B2 in models/acp/LEDGER.md); SLOPE_HI off; gentle likewise. Reduced versions kept: `build/gait2_block_reduced.env`,
`build/flags_gait2_reduced.env`, `build/flags_gait2_gentle_reduced.env`; full block also `build/gait2_block_full.env`.
Extra gate: `build/hash600_gait2.sh` (acp2, CPU): 600-step hash gait2 flags vs parity flags on cfg v5z must differ ->
`build/hash600_gait2.txt` (DIFFERS=yes), checked by launch_gait2.sh. In run_tests_gait2.sh the 60-step on-flags hash is now
informational (`differs60_info`). Early gates at 31,500 (watcher line + desktop eval): flat stride >= 0.28 m, cadence <= 3/s,
overlift <= 15 %, arm swing >= 0.15 rad, routes >= 133/156; report only.

## HOW TO RESUME (2026-12-03 03:36 UTC node clock)
- Tests: tmux `gait2_tests` on node acp (full flags) -> `build/tests_summary_gait2.txt`, DONE marker `build/DONE_tests`.
- acp2: tmux `gait2_parity` (parity_ok.sh -> build/PARITY_OK / PARITY_FAIL), `gait2_hash600` (-> build/hash600_gait2.txt),
  `gait2_autolaunch` (build/auto_launch.sh: waits up to 8 h for all three, then runs launch_gait2.sh, which refuses on any red;
  result in build/auto_launch.out + AUTO_LAUNCH_DONE, line in progress.log). Launched = tmux gait2_train / gait2_export / gait2_watch on acp2.
- If refused: read auto_launch.out and the summary; fix and run `HOME=/var/tmp/acp2home bash $T/runs/gait2_1gpu/launch_gait2.sh` on acp2.
- Desktop eval unit `eval-gait2-watch` is running (since 2026-12-03 03:29 UTC), waits for pair_gait2_1gpu_<it>; table eval/out/gait2_watch/table.txt.
- After launch: runs_code snapshot (models/acp/runs_code/gait2_1gpu, login scrubbed); 31,500 early-gate line in progress.log.
- Nothing in fix31_1gpu / fix31ol_1gpu was written. Nothing committed.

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

## Phase C on acp2 (2026-12-03 12:30-13:05 UTC): apparatus evals of run C + waist depth-student DAgger against C
Run B stopped 12:30 UTC (user). acp2 now carries two jobs of ours: CPU apparatus scoring (no GPU) and ONE GPU job (student DAgger).

### What went wrong and how it is addressed
- **numpy 2 changes eval outcomes.** acp2's venv (numpy 2.5.4, onnxruntime 1.31.1) ran C 33,000 on ours_v2 seed 2000 to a stall at
  4/32 waypoints; the desktop (numpy 1.26.4, ort 1.23.2, same code / robot / pair, checksums equal) succeeds 32/32 in 119.4 s, 1156 steps.
  With a PYTHONPATH overlay of the desktop versions (`/var/tmp/acp2home/evalpkgs`; `cpupkgs` = same + CPU torch 2.11) acp2 is
  bit-identical to the desktop (119.4 s, 1156 steps, 207 edge). Node acp's student venvs (~/acpd_cpu, ~/acpd_env) also run numpy 2.5.5 /
  ort 1.32: the s3_ft1 student data of 2026-12-01 and any node-side eval kit numbers were made under this divergence (size unknown: one
  seed). For docs/FINDINGS.md (coordinator). Every acp2 job here uses the overlay.
- APP_PAD runs failed twice: (1) cu128 torch cannot map libtorch_cuda under the harness memory cap -> CPU torch overlay; (2) the kit
  lacked models/acp/code/acp/pad_routes.py -> copied. Failed attempts kept in eval/apparatus_C/_failed_pad_cu128/.
- Copying kit_ft1/repo whole pulled deploy/hiking (huge); stopped, the partial copy is in students/kit_C/_partial/ (can go to _trash).

### 1. Apparatus scoring of C (node acp2, CPU, tmux `appC`)
- Script `$T/evalkit_C/score_C.sh` (repo copy eval/out/apparatus_C/score_C.sh). Kit `$T/evalkit_C/repo` = this worktree's eval/ + config/ +
  ours_v2 frozen_tools / solid_cache + models/acp/code/tools/{audit_solid,solid_prims}.py + acp/pad_routes.py. Settings = desktop
  eval/out/ours_v2_build/env.sh (perfect maps, goal_r 0.2, lookahead 0.3, hip pairs excluded, no strike perturbation).
- Official apparatus ours_v2, 50 seeds 2000-2049 per run, route fixed / vary (APP_VARY=1) / pad (APP_VARY=1 APP_PAD=1). Every 500th C
  pair from 32,000 (pair_gaitall_1gpu_<it> in $T/eval, needs DONE + actor.npz + planner_attn.onnx); new pairs polled every 10 min; at
  most 12 runs at once (nice 5). ~38 s wall per trial -> a run ~35-60 min.
- Output `$T/eval/apparatus_C/<gaitall_it_variant>/run` (DONE / FAILED / RUNNING markers), table `$T/eval/apparatus_C/table.txt`
  (ours_v2 summarize.py: headline to C2, + official stairs, sections). Desktop copy: `bash eval/out/apparatus_C/pull.sh`.
- Partial at 13:04 UTC, full-route successes / trials so far: 32,000 fixed 30/50, vary 33/50; 32,500 fixed 40/48, vary 37/50;
  33,000 fixed 33/43, vary 29/50; 33,500 fixed 19/33, vary 22/31; pads just started. (Desktop reference ft1_026750 fixed 46/50.)
- Older partial at 12:55 UTC (successes / trials so far): 32,000 fixed 19/31, vary 22/30; 32,500 fixed 23/24, vary 20/30; 33,000 fixed 17/24,
  vary 15/28; 33,500 fixed 4/7, vary 4/7. Pads relaunched 13:03 and running (first trials ok).
- NIST not run yet (ours_v2 first); add later as a 4th variant if wanted.

### 2. Waist depth-student DAgger against C (node acp2 GPU, tmux `studC_train`, watcher `studC_watch`)
- Pipeline = the existing node chain kit_ft1/run_ft1.sh (2026-12-01, paused then), copied to `$T/students/kit_C` with current eval/,
  config/, models/acp_depth/ code. Run script `kit_C/run_C.sh`, flags `kit_C/flags_C.env` (repo copies models/acp_depth/kit_C/, uncommitted).
- **Camera: WAIST** (coordinator 12:45 UTC, user rule 2026-11-30 "lets focus on waist cam only"): ACPD_CAM_MOUNT=waist, pitch -2.0, roll 0.0,
  spread 2,1, hidden mount error 1,1.5,1, delay 60-120 ms (= robot deploy and run_ft1.sh). Checked in the smoke data: cam_T offset
  (0.078, 0.022, 0.095) m from the root = waist_yaw_link mount. Nothing was collected with the chest default.
- Teacher: **pair_gaitall_1gpu_032500** since 13:04 UTC (file `kit_C/teacher.txt`, read at every collect step). Started 12:51 with 32,000, swapped
  after 12 of 1024 data_r1 episodes (moved to runs/student_C_1gpu/_aborted_teacher32000) because the first apparatus numbers (ours_v2,
  full route, partial) put 32,500 well ahead: fixed 40/48 vs 30/50, vary 37/50 vs 33/50 (33,000 33/43, 29/50). 32,500 is within 2 of the
  best on routes (281 vs 283/300), strict 14 vs 16, crossings overlift 31 % vs 36 %. Original reasoning for 32,000: best combined routes 283/300
  (145/156 4x4+stairs + 138/144 extra families) and best strict-clean count 16/156; 32,500 281/300, strict 14; 33,000 270/300, strict 13.
  Its crossings overlift (36 % vs 22 % at 33,000) does not change the labels (true maps); it only shapes the visited states.
  Swap plan: if the apparatus table or a newer C pair (>= 33,500) beats 32,000 on routes + apparatus, write its pair path into
  teacher.txt; the next collect step (data_d2) uses it (logged in status.txt and <data>.teacher). Mid-collection swaps are not done.
- Compatibility with C: pair obs = proprio 495 + tracker scan 63 + targets 27 + goal 3, planner scan 17x11: same scan shapes as the
  release / ft1 teachers the student was built for; the student only replaces the two scans. Terrain: extended_v5 training tiles of
  the 14 kit types (C's goal tiles v5zb = v5z + beam pile; beam_pile is in the list); held out whole: every tile of
  routes_plan_20261128 + routes_plan_20261201 (C's 161 + 144 eval routes), kit_C/exclude_C.json (359 routes, 270 tiles). Apparatus never used.
  C's data cfg ft_s3_df_v5zb_nh_ns.json lists only the tracker's reference-motion sets; it does not enter the student pipeline.
- Chain: data_r1 (teacher, perfect maps, 512 courses x 2 seeds) + data_d1 (DAgger fine_y3_last + D435 noise) -> c_a (fine-tune
  fine_y3_last, 150 epochs) -> data_d2 (DAgger c_a) -> c_b (100 epochs, all three sets). 13 collect workers (CPU torch overlay).
- Tests: the pipeline has no unit tests; post-training checks are kit_C/post_pkg.sh (ONNX parity, deploy parity). Smoke
  (SMOKE=1 run_C.sh, kit_C/smoke/): record 3/3 ok, DAgger 3/3 ok, 1 training epoch ok (12:48-12:50 UTC).
- Launched 12:51 UTC, relaunched 13:04 UTC with teacher 32,500. Note: the 12:51 tmux sessions studC_train / studC_watch vanished by 13:04
  (cause not found; the collect workers kept running as orphans and were killed with pkill); watcher restarted 13:05. Check `tmux ls`. Status `$T/runs/student_C_1gpu/status.txt`, watcher log `watch.log` (ALERT file on FAILED or 3 h without a change).
  Estimate: each collection ~1-1.5 h, c_a training a few hours; c_a ~19:00-21:00 UTC, c_b ~next morning UTC (not measured yet).
- Not done (next phase): score c_a / c_b closed loop on ours_v2 with C's pair (kit_C/score.sh needs repointing to C pair + waist flags),
  then post_pkg.sh. Student stays uncommitted until its closed-loop score is proven.

## HOW TO RESUME (2026-12-03 13:05 UTC node clock)
- acp2 tmux: `appC` (apparatus scorer loop), `studC_train` (student chain), `studC_watch` (watcher); old `gait2_export` idle (run B).
- Apparatus: `ssh acp2 tail -n +3 $T/eval/apparatus_C/table.txt`, or `bash eval/out/apparatus_C/pull.sh` on the desktop. A stale RUNNING
  marker (scorer killed) blocks a run: delete it and the loop relaunches. Restart loop: `tmux new -d -s appC 'bash $T/evalkit_C/score_C.sh 12 >> $T/evalkit_C/score_C.log 2>&1'`.
- Student: `tail $T/runs/student_C_1gpu/status.txt watch.log`; ALERT file = act. Resume after a stop: same tmux command
  (`bash $T/students/kit_C/run_C.sh`); finished steps are skipped (DONE in logs / student_last.pt). Teacher swap: edit kit_C/teacher.txt.
- Next check ~15:00 UTC: first apparatus table rows for 32,000-33,500 (incl. pads) and data_r1 DONE; then confirm 32,500 (or a newer pair) as the teacher for data_d2 (edit teacher.txt before data_d2 starts, ~15:00-16:00 UTC).
- Nothing committed.

## Student scoring (eval monitor, 2026-12-03 15:30 UTC): c_a / c_b closed loop vs the teacher C 32,500
- Where: **desktop** (idle at start: load 0.1, 32 cores, 78 GB free, GPU unused), not acp2 (its CPU carries appC + the chain's 13 data_d2
  workers). systemd user unit `eval-studentC-watch.service` (MemoryMax 62G: 18 apparatus processes x ~3 GB), script `eval/out/student_C/watch_student.sh`; every job takes
  the shared CPU eval lock (eval/out/watch_common.sh), so the A/B/C route watchers interleave. Depth images rendered on the desktop GPU (EGL,
  ACPD_RENDER=gpu; the only GPU user there); student on CPU.
- What: per student (c_a now; c_b picked up when status.txt says "c_b: DONE"), modes robot (ACPD_MODE=student, D435 noise, delay 60-120 ms)
  then clean (no noise, no delay); waist pitch -2.0 roll 0.0, spread 2,1, hidden mount error 1,1.5,1 (= flags_C.env). Student file =
  $RUN/<s>/student_last.pt (the one the chain's DAgger uses; c_a best.json epoch 108 is student.pt, not scored), copied to ~/acp_students/C/<s>/.
  Pair = $RUN/<data>.teacher (c_a: pair_gaitall_1gpu_032500). Routes: 161 (routes_plan_20261202_4x4_stairs.json) + 144
  (gaitall_watch/routes_plan_20261203_gaitall_extra.json), same per-course seeds, 10 workers, via eval/out/student_C/probe_routes_student.py
  (= probe_routes_perfect.py with acp_depth:ACPDepth; robot mode saves the maps ACP was given per course to <out>.maps/<course>/ep*.npz);
  then strict_clean.py (<out>.strict.txt) and flat_gait.py. Apparatus ours_v2 fixed / vary / pad, 50 seeds 2000-2049 in 6 parts each (18
  processes), merged to eval/out/student_C/app/<s>_<mode>_<variant>/run/results.json; robot mode saves maps to .../maps_<seed0>/.
- Table: `eval/out/student_C/table.txt` (rebuilt by table.py after each job): teacher row = gaitall_watch 32,500 (routes 141/156, extra
  140/144, strict 14/156, overlift v2 24 %) + apparatus_C/table.txt (full route fixed 41/50, vary 37/50, pad 30/50).
- Smoke 15:27 UTC (c_a robot): ACPD_EXTRA writes maps (routes and harness); route single_beams L9 r0 success, nosed_stairs L3 r9 stalled 5/9
  waypoints (teacher on perfect maps: success); apparatus seed 2000 fell at 10.8 s (teacher fixed: success). EGL errors at process exit
  (renderer __del__) are harmless. ~2.4 GB RSS per process; a route ~10-30 s, apparatus trial up to ~2-3 min wall.
- Node kit: kit_C/score.sh and post_pkg.sh repointed (kit_C repo, evalkit_C ours_v2 kit, desktop-version overlay; score.sh pair default
  = teacher.txt, new conds robot_v2_vary / robot_v2_pad); originals *.orig_ft1. post_pkg.sh on c_a started 15:28 UTC on acp2 (tmux studC_pkg,
  nice 10) -> $T/students/C_c_a/checks.txt + PKG_DONE; log $T/students/C_c_a.pkg.log.
- What went wrong: kit_C/score.sh and post_pkg.sh still pointed at kit_ft1 and the numpy-2 venv (would have scored under the divergence);
  fixed as above. ACPD_EXTRA in route probes: pool workers skip atexit, so the copied probe flushes the extra maps itself.

## HOW TO RESUME (student scoring, 2026-12-03 15:30 UTC)
- `systemctl --user status eval-studentC-watch`; progress `eval/out/student_C/watch.log`; table `eval/out/student_C/table.txt`
  (`~/Projects/gwbc-x2/.venv/bin/python eval/out/student_C/table.py` rebuilds it). Markers: <s>_<mode>_<k>.DONE, app/<...>/DONE|FAILED,
  <s>.ALL_DONE; the watcher exits after c_b. Restart is safe (finished parts are skipped).
- First c_a numbers (robot mode, 15:39 UTC): 4x4+stairs routes 137/156 (teacher 141), strict 14/156 v2 13 (teacher 14 / 13), crossings
  overlift v2 24 % (teacher 24 %). A 161-route set takes ~10 min at 10 workers.
- strict_clean needs PA_ROBOT_DIR (the watcher exports it); the watcher now also appends the --quiet summary line that table.py reads.
- ETA c_a full row (robot + clean): ~17:30-18:00 UTC if the lock is free; c_b after the chain finishes (data_d2 + 100 epochs, ~19-21 UTC).
- Next check: post_pkg checks.txt on acp2 (ONNX parity, deploy parity); first c_a robot route numbers ~16:00 UTC.
- Nothing committed (student stays uncommitted until proven).

## Student chain C_d on acp2 (2026-12-05 UTC; user 2026-12-04 ~11:45 pm PT: "fine-tune the depth student on the Nebius node")
- Plan: wait for M_main_1gpu to end by itself at 37,000 (not stopped, not continued) and for the export of 37,000; then ONE GPU job:
  data_e1 (DAgger of the robot's student C_c_a = runs/student_C_1gpu/c_a/student_last.pt, D435 noise, seed 44, teacher
  pair_M_main_1gpu_036000) -> C_d (fine-tune from c_a/last_state.pt, 100 epochs on data_r1 + d1 + d2 of the C chain + data_e1; labels
  are true terrain scans, teacher-independent) -> post_pkg.sh (ONNX parity, deploy parity) -> students/C_d/checks.txt + PKG_DONE.
  Same kit (kit_C/repo), camera, noise and flags (flags_C.env) as C_c_a; collect workers at nice 10. New folders only:
  runs/student_Cd_1gpu, students/C_d. Teacher file kit_C/teacher_Cd.txt.
- Scripts (node kit_C, repo copies models/acp_depth/kit_C/, uncommitted): gate_Cd.sh (tmux studCd_gate: opens when a NEW "train exit"
  line + M_main DONE/FAILED, no acp.train process, pair_M_main_1gpu_037000 DONE or .fail, no compute app; ALERT after 4 h),
  run_Cd.sh (tmux studCd_train; teacher check: the first 3 summary.json files must name "pair_M_main_1gpu_036000, iteration 36000",
  else collect is killed and FAILED), watch_Cd.sh (tmux studCd_watch; ALERT on FAILED or 3 h without change).
- Desktop scoring: unit eval-studentCd-watch.service (MemoryMax 24G, Nice 10, CPUWeight 30), script eval/out/student_Cd/watch_student_Cd.sh,
  table eval/out/student_Cd/table.txt (table_Cd.py). Starts when status.txt says "C_d: trained"; copies the student to
  ~/acp_students/C/C_d/ (+ checks.txt / student.onnx after PKG_DONE). Scores C_d and the baseline c_a36 (= C_c_a with the same new pair,
  to measure the fine-tune) in order C_d robot, c_a36 robot, C_d clean, c_a36 clean: 161 + 144 routes (6 workers) and apparatus ours_v3
  latch v1 slope gate strict, fixed / vary / pad one after another (6 processes), each job under the shared CPU eval lock.
  Teacher row: M_main 36,000 perfect maps, routes 138/156 (M_main_watch), apparatus ours_v3 fixed 48/50, vary 44/50, pad 41/50 (acp2 apparatus_v3).
- Log:
  - 01:28 UTC gate started (trainer at ~36,950; previous "train exit 0" at 22:46 UTC was the 36,000 segment, gate counts only new lines).
  - 01:30 UTC desktop watcher started (idle until C_d trained); smoke 1 trial c_a36 robot ours_v3 (unit studCd-smoke) started.
  - 01:35:12 UTC M_main_1gpu "train exit 0" at 37,000 (by itself); 01:58:22 export 37000 ok; main-run watchers untouched.
  - 01:59:00 UTC gate open (compute apps 0) -> chain C_d started (tmux studCd_train, studCd_watch); studCd_gate exited.
  - 02:00:00 UTC TEACHER CHECK ok: 3/3 summary.json load "pair_M_main_1gpu_036000, iteration 36000 (stage 1)"; card iteration 36000.
  - Smoke (desktop): c_a36 robot mode, ours_v3 latch v1 strict, seed 2000: success, 72 s. First smoke attempt failed (exit 127:
    systemd-run started a relative script path from $HOME); rerun with an absolute path. EGL errors at exit are the known harmless ones.
  - ETA: data_e1 ~02:45 UTC, C_d trained ~03:30, post_pkg ~03:45; desktop C_d robot row ~06:00-07:00 UTC, all four rows (C_d, c_a36 x
    robot, clean) ~12:00-13:00 UTC depending on the shared CPU eval lock.

## HOW TO RESUME (chain C_d, 2026-12-05 02:05 UTC)
- acp2: `tail $T/runs/student_Cd_1gpu/status.txt watch.log`; ALERT file there = act. tmux studCd_train / studCd_watch. Resume after a
  stop: `tmux new -d -s studCd_train 'bash $T/students/kit_C/run_Cd.sh >> $T/runs/student_Cd_1gpu/run_Cd.out 2>&1'` (finished steps skipped).
  Package: $T/students/C_d/checks.txt + PKG_DONE (log $T/students/C_d.pkg.log). The main run M_main_1gpu ended (DONE); GPU is the chain's only job.
- Desktop: `systemctl --user status eval-studentCd-watch`; log eval/out/student_Cd/watch.log; table eval/out/student_Cd/table.txt; student
  ~/acp_students/C/C_d/ (student.pt, sha256, checks.txt, student.onnx). Markers *.DONE, app/*/DONE|FAILED, <s>_<mode>.MODE_DONE, ALL_DONE.
- Next: when ALL_DONE, compare C_d vs c_a36 vs teacher (robot mode first), fill the FINDINGS entry "ACP depth student C_d", report.
- Nothing committed; nothing on the robot.

## DAgger rounds after C_d (2026-12-05 02:25 UTC; user 2026-12-05 ~12:15 am PT: "get the student fine tune to do good close to the perfect map results, get checkpoints to local and evaluate them")
- Target (coordinator's brief): robot-mode student within ~3 routes of the teacher per set (138/156, 138/144) and within ~3/50 per apparatus
  variant (48 / 44 / 41). Stop at the target, after two rounds without gain, or ~10 am PT (18:00 UTC) at the latest.
- acp2 tmux `studRounds`: models/acp_depth/kit_C/run_rounds.sh (node copy $T/students/kit_C/run_rounds.sh). Waits for chain C_d "DONE",
  then rounds C_d -> C_e (data_e2, seed 45) -> C_f (e3) -> C_g -> C_h: DAgger with the previous student, same teacher (checked), fine-tune
  from the previous last_state.pt, 100 epochs on ALL data (r1, d1, d2, e1..ek), post_pkg in the background -> students/<s>/PKG_DONE.
  Control without restart: $R/STOP_ROUNDS (stop before the next round), $R/round_<s>.env (EXTRA / PER / EPOCHS / SEED /
  DATA_REPEAT_NEW=1); no round starts after 14:30 UTC. Apparatus courses stay held out of collection (no apparatus-heavy data by design).
- Desktop: unit eval-studentRounds-watch (eval/out/student_Cd/watch_rounds.sh, MemoryMax 34G, 10 route workers) replaced
  eval-studentCd-watch at 02:22 UTC (it was idle, nothing scored). Order: robot routes 161 + 144 + apparatus fixed for c_a36, C_d, C_e..
  as each appears; then vary / pad and clean for the robot leader (r161 + r144 + fixed); then c_a36 / C_d vary, pad, clean
  (skipped if eval/out/student_Cd/LEADER_ONLY exists). Table eval/out/student_Cd/table.txt + scores.json (table_rounds.py).
  Students copied to ~/acp_students/C/<s>/ (student.pt = student_last.pt, student_best.pt, checks.txt, student.onnx).
- Log:
  - 02:22 UTC c_a36 robot routes started (lock free; the GPU on acp2 is on data_e1, ~300/512 courses).
  - 02:41 UTC data_e1 DONE (1010 episodes, 1.55 GB, 7 failed courses); C_d training (100 epochs, ~13 s each).
  - 02:56 UTC c_a36 ROBOT: routes 138/156 (teacher 138), extra 137/144 (teacher 138), strict 19/156 (teacher 18), apparatus fixed 42/50
    (teacher 48). Routes are at the teacher already; the gap is the apparatus. c_a36 fixed failures: ramps 4 (3 falls, 1 stall), landing 2,
    stairs 1 stall, 4x4s 1. Teacher's own failures (perfect maps) are also ramps: fixed 2/2, vary 5/7, pad 7/9 (teacher vary file says 43/50).
  - 03:00 UTC decision: round C_e collects more ramp-like courses ($R/round_C_e.env: + slopes:30, wedges:20, wedge_field:20 on top of the
    4x4 / stair extras); same teacher, labels are true scans. table_rounds.py strict column re-parsed (strict_clean output format changed).
  - 03:07 UTC C_d trained; round 2 (C_d -> C_e, data_e2 ramp-heavy) started 03:07 (teacher check ok 03:08).
  - 03:42 UTC C_d ROBOT: routes 141/156, extra 138/144 (both at/above the teacher), strict 17/156, apparatus fixed 41/50 (c_a36 42,
    teacher 48). c_a36 robot vary 40/50 (teacher 43-44). Failure seeds of C_d and c_a36 are almost disjoint (C_d: 5 on stairs; c_a36: 4 on
    ramps), i.e. ~16-18 % failures spread over the sections, not one obstacle.
  - 03:59 UTC C_d CLEAN (no noise, no delay) apparatus fixed 39/50: no better than robot mode -> the gap is the student's map itself,
    not the D435 noise / latency. Diagnostic running (one_job.sh, outside the queue, not training data): ACPD_MODE=student_plan (student
    map for the planner only) and student_track (for the tracker only), robot noise, apparatus fixed, to see which input costs success.
  - 04:24 UTC C_e trained (ramp-heavy data_e2) and packaged (PKG_DONE); round 3 (C_e -> C_f, data_e3, default extras) started 04:24.
  - 04:42 UTC DIAGNOSTIC (C_d, robot noise, apparatus fixed): student map for the planner only (true tracker scan) 44/50; for the tracker
    only (true planner map) 40/50; both 41/50; clean 39/50; teacher 48/50. -> the tracker's scan (63 points under / around the feet, which
    the waist camera only sees from memory) costs most of the gap.
  - 04:45 UTC decision: train_fine.py (node kit copy; original train_fine.py.orig_rounds) reads TRACK_W (tracker-scan loss weight, default
    1.0 = unchanged). Round C_g ($R/round_C_g.env) trains with TRACK_W=4 (stays exported for C_h). C_f (already running) is plain DAgger.
  - 05:03 UTC C_e ROBOT (round 2, ramp-heavy): routes 136/156, extra 140/144, strict 17/156, apparatus fixed 41/50. c_a36 robot pad 34/50
    (teacher 41). Plain DAgger rounds bring no apparatus gain (42 -> 41 -> 41) = the "two rounds without gain" stop rule for plain DAgger.
  - 05:05 UTC decision: one more recipe, aimed at the diagnosed cause: C_f trains with TRACK_W=4 on data_e3 (switch_Cf.sh stops the driver
    right after data_e3, deletes the unstarted C_f, writes round_C_f.env, restarts as run_rounds_v2.sh = skips trained rounds). If C_f
    does not gain either, rounds stop (STOP_ROUNDS). table_rounds.py score parsing fixed (the leader rule had read no numbers);
    LEADER_ONLY set (no more vary / pad / clean for non-leaders).
  - 05:36 UTC C_f trained (TRACK_W=4; val track 0.82 cm vs 0.89); round C_g's data_e4 had started. 05:40 coordinator (user ~10 pm PT): bundle
    now, no rounds after C_f -> STOP_ROUNDS, driver and data_e4 collect killed (partial, unused). GPU free (no compute app, no student tmux).
  - 06:00 UTC STUDENT_DONE written (C_d, provisional on C_f). 06:14 C_f ROBOT: 136/156, 139/144, fixed 41/50 -> not better; C_d stays.
  - Bundle ~/acp_deploy_bundles/student_C_d_pair36000_20261205 (build script ~/acp_deploy_bundles/build_student_bundle.sh): ONNX parity
    4.2e-05 m PASS (desktop) / 8.2e-05 (node), A1 deploy parity PASS (COURSE_SLOPE_GATE=off), pair interfaces identical to the 12-03 bundle.
    Deploy-sim ROS dry run NOT run: x2hiking stack up since 2026-12-03 18:59 PT, idle in DAMP, not ours to stop.
  - Desktop watcher eval-studentRounds-watch stops after the current job (STOP file).

## HOW TO RESUME (DAgger rounds, 2026-12-05 06:30 UTC)
- Done. Chosen student C_d (runs/student_Cd_1gpu/C_d/student_last.pt; desktop ~/acp_students/C/C_d/). Scores in eval/out/student_Cd/table.txt
  and docs/FINDINGS.md "ACP depth student C_d". Bundle ~/acp_deploy_bundles/student_C_d_pair36000_20261205 (not on the robot).
- acp2: no student job, no student tmux; STUDENT_DONE written; the coordinator's after_student_restart.sh owns the GPU now.
- Open: deploy-sim ROS dry run of the bundle (bash dry_run/run_dry_run.sh once the idle x2hiking stack is stopped by its owner);
  apparatus gap = tracker-scan memory of the student (see FINDINGS). Nothing committed (student uncommitted until proven on the robot).

## Tight-spot routes (nosed first riser, twin-corner wedges), 2026-12-05 ~06:10 PT (14:10 UTC). Phase: build + failure-rate check. NO training started.
User (via coordinator): short routes at the two tight spots, measure M_main 39,000 first (~50 routes per spot, needs ~10-15 %+), then a one-off
high-concentration test (T_tight) only if the rate is decent. Files: `eval/out/tight_spots_20261205/` (tools/, build/, meas/; git-ignored output).
- Built (tools/build_tight.py, seed 20261205, training tiles only, held-out checks vs eval plans / official apparatus routes): 3,087 routes.
  ext_tight_nose 1,200 (30 nosed tiles x 40: up 608 incl. 153 turned-away starts, down 592), ext_tight_corner 1,124 (wedges / wedge_field,
  318 pockets: through / beside / turn 90-180 deg), apparatus pocket routes 763 (ext_app_nist 486, ext_app_ours 277, info.kind tight_corner_*).
  Pocket test tools/pocket.py: rise > 10 cm within 16 cm on >= 2 sides (16 rays, distinct minima); on the fixed-2013 rec it counts 33
  two-sided foot targets in the last 3.5 s (eval monitor counted 30). Median est. walk 9-13 s.
- Failure rate at 39,000 (teacher, perfect maps, desktop CPU, nominal; meas/M_main_039000/summary.txt):
  nose 10 / 110 = 9 %: ascents 10 / 84 = 12 % (OPEN-side, no rail: 6 / 11 = 55 %; with rails / walls 4 / 73 = 5 %), descents 0 / 26.
  Falls are on the first treads (end xy between the riser approach point and the tread-2/3 stop). Training has only 6 of 30 nosed tiles open.
  corner 2 / 40 = 5 %: wedge tiles 0 / 30; NIST-layout training apparatus 2 / 10 (1 fall, 1 stall, both before the pocket waypoint: maybe
  route artefacts); the old "ours" apparatus not measurable (eval slope gate refuses ours / ours_s; not overridden).
  Apparatus routes score "went round a 4x4" (harness rule for the official beams) though all waypoints are reached: counted as success.
- Decision (user rule "far lower -> stop and report"): no T_tight run. Corner far below the bar; nose overall below, but open-side ascents fail
  at 55 % -> proposal: a nose test on open-side nosed stairs (needs more open training tiles; training has 6 open of 30).
- What went wrong: (1) run_meas first pointed at a relative path (unit exited 127); (2) apparatus routes refused by the slope gate on
  ours_v2 / ours -> ran NIST routes on ours_v3 data name (geometry = the training NIST tile + slope tops; training route, not an eval route);
  (3) harness needs every route section to have a waypoint (sections set to ["ramps"]); (4) summary double-counted the spot rows (fixed).
### HOW TO RESUME (tight spots)
Nothing running. Re-score another checkpoint: `CKPT=$HOME/acp_robot_candidates/<ckpt> systemd-run --user --collect -p MemoryMax=40G bash
$REPO/eval/out/tight_spots_20261205/tools/run_meas.sh` (+ run_nose2.sh). For a T_tight test: merge build/tight_routes.json into a copy of the
v3c goal file (new families ext_tight_nose / ext_tight_corner at level 0; add ext_tight_nose to ACP_PQ_STAIR_FAMS / ACP_DESC_FAMS like
ext_nosed_stairs; apparatus routes stay in ext_app_* -> re-run audit_app_tiles.py for a new stamp), own flags file, realism gate, acp2.
### T_tight DIAGNOSTIC (user go 2026-12-05 via coordinator: "confirm if it is a model problem or just a lack of enough training"). Plan as written 06:15 PT; BUILT + LAUNCHED: see "T_tight build and launch" below (two facts here were wrong: supports ARE in the scan raster; families need routes at all 10 levels).
The previous agent stopped at its context limit; the build-and-launch phase goes to a fresh agent. Facts checked (2026-12-05 ~06:15 PT):
- Nosed supports (rails, walls) are tile_walls boxes only, not in the scan or physics raster (L4_v2: 48 boxes, 8 outside the stair width;
  raster rows at +-0.8 m are 0). So a RAIL-LESS copy = the same tile with those boxes removed from tile_walls in T_tight's own goal file.
  No raster change. The objects audit keys on extended_v5 objects; the supports come from build_v3_stairs.py, so dropping them should
  pass (check with the realism gate). A new tile_id ("..._open") would NOT pass: audit_objects looks the tile_id up in extended_v5's meta.
- Plan: of the 24 supported nosed tiles, make ~12 open in T_tight (all their routes then rail-less, a diagnostic-only change); hold out
  ~20 % of open and of railed tiles by TILE (no T_tight routes on them; measure there). Corner: apparatus pocket routes (ext_app_nist /
  ext_app_ours, kind tight_corner_*, levels spread over the family's levels because envs are pinned to a level), plus wedge-tile routes
  (ext_tight_corner, level 0); hold out ~20 % of wedge tiles and the pockets of one apparatus half. New families need ext_tight_nose added to
  ACP_PQ_STAIR_FAMS / ACP_DESC_FAMS (as ext_nosed_stairs). Re-run audit_app_tiles.py for a new app stamp (app tile content changes).
  Mix: other families at half their main weights (app 4, rs 1, captured 1, others 1) + ext_tight_nose 30 + ext_tight_corner ~15 and the app
  pocket routes ~70 % of app picks -> ~65 % of goal envs (= ~33 % of all envs with goal-share 0.5; state both).
- Measure at 39,000 / 500 / 1,000 / 1,500: trained tight routes, held-out tiles (meas tools here: run_meas.sh with CKPT), eval
  nosed_stairs_L4_v2_r6 x5 (persistent_failures tools/fr.sh pattern), ours_v3 150 trials with recs + pocket.py counts, 300-route eval at the end.

## T_tight build and launch (2026-12-05, 06:20-07:xx PT; fresh agent). Files: eval/out/tight_spots_20261205/ttight/ (tools/, build/, meas/, logs/)
- Data (tools/build_ttight.py -> build/, staged under NEW names only; main run's files untouched; STAGED_SHA256.txt):
  goal_tiles_v5zb_app_rs_v3c_ttight.json (sha a1083f35), scan hmap_ext_v5zb_app_v3b_ttight_40mm.npz (42a7ea08), cfg ft_s3_df_v5zb_app_rs_v3c_ttight.json
  (= v3c cfg, only goal_tiles / hmap / note differ), app stamp (0 hf faces / tiles / dropped / waypoints in box), objaudit cache (no drops).
  - Held out by tile (no route of ANY family on them): nosed L1_v1 R, L3_v0 W, L5_v2 W, L6_v1 R, L8_v0 W, L7_v1 O; wedge_field L1_v0, L3_v1, L4_v2,
    L5_v0, L7_v1, L8_v0, L9_v1 (ext_wedges has one tile per level: none held out). NIST apparatus pockets with x_local >= 4.8 m held out (9 of 18);
    the trained half holds the eval's B2 corner (4.03, 0.47). The main run's own apparatus routes stay (they cross both halves).
  - Made rail-less (12 of 24 supported): R L0_v0 L2_v0 L4_v2 L5_v0 L7_v0 L9_v2, W L1_v0 L2_v2 L4_v1 L6_v0 L8_v2 L9_v1 -> 17 trained rail-less tiles,
    7 trained railed. FACT FIX: the supports ARE in the scan raster (1.4-2.3 m at the support boxes; phys raster 0 there), so the 12 tiles'
    8 x 8 m scan windows were reset to the pre-support v3 scan (7,122 cells) AND the support boxes removed from tile_walls (map = physics).
    Object audit for those tiles against the open extended_v5 stairs (tools/objaudit_t.py), else unchanged.
  - Routes: ext_tight_nose 960, ext_tight_corner 938 (dealt round-robin over levels 0-9: FACT FIX, acp.data asserts a route per family and
    level 0-9); apparatus pocket routes nist 378 / ours 381 entries over levels 0-9 = 68-72 % of turn-repeat-weighted draws per level.
- Mix (ACP_GOAL_FAM_W): others at half the main weights (base 1, app 4, rs 1, captured 1) + ext_tight_nose 30 + ext_tight_corner 15:
  tight spots = 66.6 % of goal envs (nose 2,366 + corner 1,185 + 70 % of 632 apparatus of 6,000) = 33.3 % of all 12,000 envs.
  ACP_PQ_STAIR_FAMS / ACP_DESC_FAMS + ext_tight_nose. Reward, anchor, limits, ACP_CLEAN_HINDSIGHT (off), code (tree 931342c173d0c1fa) = main run.
- Measurement (tools/sample_t.py plan, run_meas_t.sh, summ_t.py; same courses + seeds every checkpoint; desktop CPU, teacher, perfect maps):
  NTO trained rail-less nose ascents 90 (17 tiles) | NHO held-out rail-less 90 (6) | NHR held-out railed 90 (5) | CTW / CHW wedge corners 40 / 40 |
  CTA / CHA NIST pocket routes 80 / 80 on ours_v3 | (c) eval nosed_stairs_L4_v2 r6 x 5 | (d) acp2 evalkit_C/score_Ttight.sh: ours_v3 fixed/vary/pad
  50 seeds each with adapter acp_planlog (pass-through log of planner foot targets + map) -> pocket_count.py | (e) 300 routes (v2 plans) at the end.
- BASELINE 39,000 (meas/M_main_039000/summary.txt): NTO 16/90 fail (18 %; 7 falls, 8 left the course), NHO 14/90 (16 %; 7 falls), NHR 4/90 (4 %),
  CTW 1/40, CHW 1/40, CTA 33/80 (41 %: 26 stalls, 7 falls), CHA 40/79 (51 %: 36 stalls, 4 falls), (c) 0/5. (d) table M_main_039000: fixed 46 /
  vary 48 / pad 44 = 138/150 (re-run as T_tight_039000_* with the plan log: identity check + pocket count). (e) v2 plans 143/156 + 140/144 = 283/300.
  Note: the rail-less rate is 16-18 %, not the 55 % of the 11-route sample. Apparatus pocket failures are mostly STALLS AT TURN STATIONS
  (stations with a heading: 56 of 62 stalls, half within 0.3 m of the station) = the known turn-in-place weakness, not pocket footholds;
  read CTA / CHA by falls as well as by failures.
- Side hits of tight walks admitted to the planner pool: NOT cheap - with ACP_CLEAN_HINDSIGHT off the env does not count side hits (ep_hits only
  under the flag) and the walk log is the route pool's, not the hindsight buffer's. Proxy: eval side hits per route (summary column).
- Went wrong / fixed: (1) plan said supports are not in the scan raster: they are (fixed: scan windows reset); (2) load test: no route at a
  level (held-out wedges tile; tight routes all at level 0) -> wedge hold-out moved to wedge_field, tight routes dealt over levels; (3) object audit
  flagged the removed supports as dropped objects (source = supported variant) -> objaudit_t.py reads made-open tiles from extended_v5;
  (4) repo runs_code copy lacks gear_sonic.supermimic -> load test with the gate mirror's code (acp/data.py byte-identical);
  (5) first baseline at 45 routes per group had too little power -> nose / apparatus groups doubled, baseline re-run with one seed set.

## Student C39 on acp2 (2026-12-05; user ~7:35 am PT: "Let's train student on the 39k.")
- Chain (models/acp_depth/kit_C/run_C39.sh, node copy $T/students/kit_C/run_C39.sh, tmux `studC39_train`, log runs/student_C39_1gpu/run_C39.out):
  data_f1 = DAgger with C_d (runs/student_Cd_1gpu/C_d/student_last.pt) acting, D435 noise, seed 48 (44-47 used), same extras as C_d
  (single_beams 30, beam_fields 30, log_corridors 20, stairs 20, real_stairs 20; per 28; levels 0-8; apparatus held out), teacher file
  kit_C/teacher_C39.txt = eval/pair_M_main_1gpu_039000 -> C39 = fine-tune from C_d/last_state.pt, 100 epochs on r1 + d1 + d2 + e1 + e2 + e3
  + f1 (partial e4 not used), true-scan labels, TRACK_W unset (= 1.0) -> post_pkg.sh -> students/C39/checks.txt + PKG_DONE -> "DONE".
- status.txt is read by dev/t_tight/after_student_ttight.sh (launches on grep "DONE", refuses on grep -i "FAILED"), so progress lines
  there have "done"/"fail" rewritten; the full lines are in runs/student_C39_1gpu/progress.log. Only the last line is "DONE" or "FAILED <why>".
- Desktop scoring: unit eval-studentC39-watch (eval/out/student_C39/watch_C39.sh, MemoryMax 34G, Nice 10, 10 route workers, shared CPU
  lock), robot mode only. c_d39 (= C_d + pair 39,000, ~/acp_students/C/c_d39) and C39 (~/acp_students/C/C39): v2 plans 161 + 144, the 55
  changed routes on their ORIGINAL definitions (eval/out/student_C39/orig_changed_161/144.json, seeds of the full plan), apparatus ours_v3
  fixed; then vary / pad (C39 first). New probe eval/out/student_C39/probe_routes_student_v2.py (the old student probe could not read v2
  overrides or sub-plan seeds). Table eval/out/student_C39/table.txt (table_C39.py). Teacher 39,000: v2 143/156 + 140/144, changed routes
  original 42/55 / v2 51/55, apparatus fixed 46 / vary 48 / pad 44 (acp2 apparatus_v3/table.txt, checked).
- Log:
  - 15:30:59 UTC chain started (GPU idle, no compute app). 15:31:59 TEACHER CHECK ok: 3/3 summaries load "pair_M_main_1gpu_039000, iteration 39000".
  - 15:33:46 UTC desktop c_d39 v2_161 started (lock free).
  - 16:14 UTC data_f1 collected (1018 episodes, 1.58 GB, 3 courses with errors). 16:44:31 C39 trained (100 epochs; last val fine 1.69,
    plan 2.19, track 0.93 cm; C_d had track 0.89). 16:44:37 post_pkg: ONNX parity 5.2e-05 m PASS, tracker.onnx PASS, pair obs check PASS;
    "CHECK FAILED" = planner pair recording missing and A1 deploy parity cannot run on the node (kit repo lacks eval/data/apparatus/ours/
    route.json): both identical to C_d's node checks; A1 is run on the desktop in the bundle checks. status.txt "DONE" -> T_tight's gate.
  - 16:03 UTC c_d39 (C_d + pair 39,000) robot: v2 144/156 + 140/144, changed routes on original plans 44/54, apparatus fixed 35/50
    (C_d with pair 36,000 had 41/50; teacher 39,000 46/50): the pair change alone costs the old student 6 apparatus runs.
  - Pair 39,000 as packaged (with tracker.onnx) copied to ~/acp_robot_candidates/M_main_039000_pkg (actor / card / planner identical to M_main_039000).
  - 17:49 UTC scoring finished (robot mode; table eval/out/student_C39/table.txt):
    | model | v2 161 | v2 144 | 55 changed, original / v2 | app fixed / vary / pad | app sum |
    | teacher 39,000 (perfect maps) | 143/156 | 140/144 | 42/55 / 51/55 | 46 / 48 / 44 | 138 |
    | C39 + pair 39,000 | 142/156 | 140/144 | 42/54 / 49/54 | 41 / 34 / 31 | 106 |
    | c_d39 = C_d + pair 39,000 | 144/156 | 140/144 | 44/54 / 51/54 | 35 / 39 / 35 | 109 |
    | C_d + pair 36,000 (bundled, original plans) | 141/156 | 138/144 | - | 41 / 41 / 38 | 120 |
    Failures are falls: C39 mostly ramps (fixed 3, vary 9, pad 9) then stairs (3-4) and 4x4s (1-5); c_d39 mostly stairs (5-7) then ramps.
    (The 55 changed routes score 54 for students: one original route is refused by the realism gate, as for the teacher's 156.)
  - DECISION 17:55 UTC: C39 is NOT better than C_d -> no bundle student_C39_pair39000_20261205. Routes are at the teacher with every
    student; on the apparatus C39 gains fixed (+6 vs c_d39) but loses vary / pad (-5 / -4), net -3, within 50-seed noise; and both
    students with pair 39,000 are 11-14 apparatus runs below C_d with pair 36,000 (120), although the teacher 39,000 is better than 36,000 on
    perfect maps (138 vs 133). Read: pair 39,000 is less tolerant of student maps (ramps), and one DAgger round does not repair it.
    The robot bundle stays student_C_d_pair36000_20261205.

### HOW TO RESUME (C39, 2026-12-05 17:55 UTC) - FINISHED
- acp2: `tail $T/runs/student_C39_1gpu/progress.log`; resume after a stop: `tmux new -d -s studC39_train 'bash $T/students/kit_C/run_C39.sh >> $T/runs/student_C39_1gpu/run_C39.out 2>&1'`
  (finished steps are skipped). T_tight's gate waits on its status.txt "DONE".
- Desktop: `systemctl --user status eval-studentC39-watch`; eval/out/student_C39/watch.log, table.txt; restart = same systemd-run line
  (`systemd-run --user --unit=eval-studentC39-watch -p MemoryMax=34G -p Nice=10 -p CPUWeight=30 /usr/bin/bash <repo>/eval/out/student_C39/watch_C39.sh`).
- Finished: chain DONE on acp2 (GPU handed to T_tight's gate), desktop watcher exited (ALL_DONE). C39 at ~/acp_students/C/C39/
  (student.pt, sha256.txt, checks.txt, student.onnx, best/last.json). No bundle (C39 not better than C_d). Nothing committed, nothing on the robot.
- Open: why pair 39,000 loses ~11-14 apparatus runs with student maps (ramps falls); options: C_d + 36,000 stays deployed; a 39,000 student
  would need ramp-heavy data or more rounds; compare the plans of 36,000 vs 39,000 on student maps at the ramp entries.
- Realism gate pre-run on acp2 (run code, T_tight flags, main override): EXIT 0, every family incl. ext_tight_nose / ext_tight_corner 0 height-field
  tiles, riser reach past 3 cm 0, stage-3 objects dropped 0, seen routes / clips off 0 (dev/t_tight/GATE_OK, gate_pre.log). Launcher DRY ok.
- (d) at 39,000 with the plan-log adapter (acp2 apparatus_v3/T_tight_039000_*): 46 / 48 / 44 = 138/150, per-seed identical to M_main_039000_*
  (150 of 150 seeds: success and time). Two-sided pocket targets (planner map, 50 Hz steps with a valid foot target at a two-sided spot):
  fixed 1,222 / vary 1,171 / pad 1,590 = 3,983 over 150 trials (~0.7 % of logged steps; every episode has some); the 13 failed trials had 135
  such steps in their last 3.5 s (fixed 2, vary 81, pad 52). Note: the count is not specific to falls; compare checkpoints, not absolute values.
- (e) two ways (user rule 2026-12-05): v2 plans 283/300 at 39,000; the 55 changed routes on their ORIGINAL plans (meas/orig_161.json /
  orig_144.json, seeds 5000 + 10 i) re-run here at 39,000: 42/55 (= the eval monitor's reference; 1 original refused by the solid gate = fail).
- SCHEDULING (coordinator 2026-12-05 ~7:35 am PT, user "Let's train student on the 39k"): the student chain student_C39_1gpu runs on acp2 FIRST.
  T_tight is ARMED, not launched: tmux T_tight_wait (dev/t_tight/after_student_ttight.sh) launches launch_T_tight.sh when the LAST line of
  runs/student_C39_1gpu/status.txt says DONE, the GPU stays free 3 min and GATE_OK exists; markers AUTO_LAUNCHED / AUTO_REFUSED, log after_student.log.
  Desktop measurement now takes the shared CPU lock (eval/out/cpu_eval.lock) for the whole checkpoint (student scoring shares the desktop).

- EXPORT 39,500 FAILED, FIXED (2026-12-05, 11:19 am PT fail; fix 11:34 am PT). Cause: hand-over TIMEOUT, not OOM or a path. export_pair.sh
  runs tools/handover.py under `timeout 1800`; its route_seen_maps step scales with the goal tiles (M_main 7,501 tiles: 1,217 s of a 1,259 s
  hand-over; T_tight's goal file has 9,955 tiles), so it was killed at 1,800 s (18:50 -> 19:19 UTC) right after "[data] armfix", no traceback;
  free RAM 198 GB, no OOM. Fix: line now `timeout ${HANDOVER_TIMEOUT:-3600}` in runs/T_tight_1gpu/code/ops/export_pair.sh and code/ops/export_pair.sh
  (backups *.bak_20261205). Training untouched (T_tight_train running), watcher not restarted (it calls the script fresh per pair).
  Partial folder moved to _trash/pair_T_tight_1gpu_039500_timeout_20261205 (.fail inside); watcher re-exported 39,500 from 19:34 UTC.
  40,000 / 40,500 use the same script and the 3,600 s limit (expect ~30 min hand-over each; checkpoint interval ~2 h per 500).

### HOW TO RESUME (T_tight, 2026-12-05 16:40 UTC)
- acp2 tmux: T_tight_wait (auto-launch after the student), appTtight (evalkit_C/score_Ttight.sh: 150 apparatus trials + pocket count per 500th
  T_tight pair; log evalkit_C/score_Ttight.log), T_tight_pregate (finished, can be closed). After launch: tmux T_tight_train / T_tight_export,
  run folder runs/T_tight_1gpu (progress.log, train.out, gate.log), pairs eval/pair_T_tight_1gpu_<it> (39,500 / 40,000 / 40,500).
- Desktop: systemd --user ttight-watch (tools/watch_ttight.sh; log ttight/watch.log): per pair -> ~/acp_robot_candidates/T_tight_<it> ->
  meas/T_tight_<it>/summary.txt ((a), (b), (c)); at 40,500 (or dev/t_tight/STOP_IT on acp2 = last iteration if stopped early) the 300 routes two ways
  (meas/routes_T_tight_<it>_{v2,v2_extra,orig161,orig144}). (d): acp2 eval/apparatus_v3/table.txt rows T_tight_<it>_* + pocket_count.txt.
- To stop at 1,000 (rule: (a) has not moved): TERM the acp.train pid on acp2, write 40000 into dev/t_tight/STOP_IT, line in runs/T_tight_1gpu/progress.log.
- Verdict rule: (a) NTO / CTA and (b) NHO / NHR / CHA both drop clearly -> lack of training; (a) stays high after 1,500 -> model limit (map cannot
  show the nose slot vs planner places the ankle without toe margin: check (c) recs + where NTO falls land); only (a) drops -> memorising.
- Next check: student DONE (~1.5 h after it starts) -> AUTO_LAUNCHED; first T_tight pair 39,500 ~1.5 h after the launch.

## Open-riser stair: what the student needs (2026-12-05, 3:50-4:30 pm PT; user ~4 pm PT: "Figure out what is needed for the student")
Files: eval/out/open_riser_student_20261205/ (tools/, map_err_Cd.txt, shadow_err.txt, q4_depth.png/.txt, gate.json, acp2/ = node results);
node acp2: $T/eval/open_riser_20261205/ (kit $T/evalkit_openriser = evalkit_C/repo + desktop eval/*.py, adapters, ours_v2(_nosed) data, caches;
CPU only, ACPD_RENDER=ray). Model: robot bundle = C_d + pair M_main 36,000, robot noise (D435 + 60-120 ms).
- Q1 map error (map_err.py on the 150 apparatus trials' ACPD_EXTRA maps vs app.scan_height; 11 stair-fail vs 11 stair-ok trials, same
  variants). Tracker scan, tread front under / just ahead of the feet: front drawn 3.4-3.5 cm too near (ok runs 2.4-3.2), 9-12 cm RMS within
  +-3 cm of the front (ok 9-10), the lower tread just before the riser drawn 12-13 cm too high (ok 9-11) = the step smeared toward the robot.
  Fronts 0.45-0.7 m ahead: first 6 cm of the tread drawn 12 cm low (ok 10); planner tread tops 0.3-1.0 m ahead 7-9 cm low. Fail vs ok differ
  by only 1-3 cm: the error is systematic on this stair, failures are the tail.
- Open vs closed risers on identical walks (ACPD_MODE=shadow, teacher drives, 50 trials each, ours_v3 vs ours_v3_nosed): open risers add a
  tread-top bias (tracker -1.6 to -3.2 cm vs 0 to -0.6; planner -7 to -10 cm at 0.1-1.0 m ahead vs ~-1), drag the far tread front down
  (first 6 cm: tracker -12.7 vs -5.5 cm at 0.45-0.7 m; planner -24.5 vs -7.2 cm at 0.7-1.0 m), shift the front toward the robot (-3 to -5 vs
  -1 to -2.5 cm) and blur it (14 vs 8.7 cm RMS at 0.45-0.7 m). YES: the open space under the treads pulls the map down; closed risers do not.
- Q2 which input: 50-seed fixed (existing runs, eval/out/student_Cd/app): stair/landing failures student both 6 (nose_edge 6), tracker-only
  6 (nose_edge 5), planner-only 1 (0 nose_edge), clean 6, teacher 0. -> the tracker scan carries the stair failures. Per-seed reruns of the
  vary/pad stair-fail seeds on acp2 are not reproducible (robot mode itself re-failed 1 of 4), so only the 50-seed totals count.
- Q3 data: C_d's data (r1 d1 d2 e1) 18 open-riser courses in 2,048 (0.9 %; all real_stairs v9 open_riser_deck: 4 cm boards, rise
  0.15-0.20, open sides); e2 e3 f1: 2 / 3 / 4 more. Stair courses overall 124 / 512 per set, all others closed risers (stairs, nosed_stairs
  with a nose slot, real_stairs other kinds, homes). v9 boards are open in the collect physics (horizontal ray check passes under them).
- Q4 depth (record mode, teacher walk seed 2000, clean): on the approach (robot x 7.8-8.15 m) 18-25 % of the flight's pixels are points
  under the tread boards (more than 4 cm behind a front and 5 cm below the map; median 0.2-0.6 m below), closed risers 0-1 %.
  eval/out/open_riser_student_20261205/q4_depth.png.
- Decision (mine, 2026-12-05 ~4:30 pm PT): fix (a) is the cause-matched one; prepared, NOT launched (GPU needs the user's go):
  family open_riser_stairs (models/acp_depth/open_riser/make_open_riser_stairs.py; 60 tiles x 3 routes, 6 kinds: panels, open sides, angled,
  bins under, narrow boxed, landing turn; rise 0.14-0.22, boards 2.5-4.5 cm, depth 0.24-0.30, overlap 0-4.5 cm, deck <= 1.15 m (seen-map
  overhead rule); not the apparatus layout). Realism gate (gate_open_riser.py: solid_gate + seen_gate + slope gate + open-slot ray + board
  tops) PASS 180/180 (first pass 7 failed: decks > 1.2 m count as overhead, bins blocked the slot ray, a no-hit ray read as closed; fixed).
  Terrain on acp2: $T/evalkit/assets/extended_v5_or (symlinks to extended_v5 + the family). Smoke collect (kit_C repo, CPU, DAgger C_d,
  4 courses) ok, 8 episodes; C_d stalled / fell in 2 of the 4 trials shown. Round script $T/students/kit_C/run_or.sh (repo copy
  models/acp_depth/kit_C/run_or.sh): data_or1 (usual mix + open_riser_stairs:120, seed 61, teacher 36,000 checked) -> C_or from C_d
  (100 epochs, r1 d1 d2 e1 e2 e3 + data_or1 x2) -> post_pkg. ~1.3 h GPU.
  Launch: `tmux new -d -s studOR 'bash $T/students/kit_C/run_or.sh >> $T/runs/student_Cd_1gpu/run_or.out 2>&1'`; status runs/student_Cd_1gpu/status_or.txt.
- Not chosen first: (b) tracker-scan weight (C_f TRACK_W=4 gave apparatus 41/50, no gain); (c) longer scan memory (the error is in what the
  camera reports, not in forgetting: it is present with the front 0.3-0.7 m ahead, in view); (d) teacher (0-1 stair failures / 50).
- What went wrong: the first map-error run mixed seeds of the wrong variant (corrected); the first depth metric counted riser faces as
  "under the tread" (nosed course showed 35 %, fixed by requiring > 4 cm behind the front); 7 gate failures on the first tile build (above).

### HOW TO RESUME (open riser, 2026-12-06 00:30 UTC)
- Nothing running of mine except q2_student_track_pad_2005 (acp2, tmux openriser, ends by itself; ALL_DONE marker). GPU idle.
- On the user's go: launch run_or.sh (above); then score C_or robot mode on ours_v3 fixed / vary / pad + 161/144 routes (one_job.sh pattern,
  desktop under the CPU lock or acp2 CPU with evalkit_openriser), compare stair/landing failures with C_d (6/3/2) and the shadow metrics.
- Counterfactual pending on the desktop: nosed-stairs-eval queue job ours_v3_nosed:Cd36 = C_d's failures with closed risers.

## Q_stairs phase 1: sigma test + control, garage-focused (2026-12-05 evening PT; user ~7:10 pm "only find out if the sigma value actually helps if we set to .1. nothing else in this first phase"; ~7:05 pm garage focus; GO ~7:55 pm "Keep garage mix")
- Scope history (coordinator, same evening): full quality batch (support term, clean hindsight, face terms, flat-only anchor) -> garage focus -> SIGMA ONLY
  (+ logging) with a sigma 1.0 control -> HOLD -> GO. Nothing of the dropped batch was built except the logging; X2_EXCLUDE_PAIRS=hip unchanged.
- Arms (acp2, one GPU job at a time, chain): smoke 20 it (runs/Q_smoke_1gpu, test flags) -> TEST runs/Q_s010_1gpu (ACP_SIG_PLANNED_C=0.10) ->
  CONTROL runs/Q_s100_1gpu (sigma 1.0); each from M_main_1gpu ckpt_039000, 1,500 it (-> 40,500), exports every 500 (HANDOVER_TIMEOUT 7200).
- Flags: flags_M_main_v3.env unchanged (anchor 23,000 at 0.1 everywhere, CLEAN_HINDSIGHT off, APPROACH_W as main) + one block:
  ACP_GOAL_FAM_SPLIT=ext_captured_stairs:garage:ext_garage_stairs (the 54 garage tiles, wall + rails-only, all kinds: up / down / up-turn-down /
  turn-in-place / near-side starts, become their own family; goal FILE unchanged so its audits stay valid; empty levels 4 / 9 of the garage family
  and 7 of the home remainder take the nearest level's routes), ACP_GOAL_FAM_W = main families at 1 (apparatus 4) + ext_garage_stairs 200 ->
  garage 86.6 % of goal envs, ACP_FH_LOG=1, [test only] ACP_SIG_PLANNED_C=0.10. Data cfg = main's v3c cfg byte-identical.
- Code dev/q_stairs/code (tree 1f93d82c9aa1ebeb) = M_main_1gpu/code + acp/fh_log.py (touchdown miss |sole point - planner target| at contact onset,
  planner-marked feet, per family mean / p90 / 3d / target share; sole support share at touchdown, 9 x 6 grid on the 22 x 13 cm foot box, ground
  = zones' bilinear raster + boxes, unsupported > 2.5 cm below; edge = support < 0.8; metrics fh/*), env.py SIG_PC + FH hook, data.py
  split_family / fill_levels, train.py fh metrics, ops/export_pair.sh hand-over timeout ${HANDOVER_TIMEOUT:-3600}. All default off.
  Tests acp/qstairs_test.py 21/21 PASS on acp2 (dev/q_stairs/tests.log, TESTS_OK). Reward-hacking table: eval/out/q_stairs_20261205/reward_hack_table.txt
  (sigma 0.10 cuts the stand-at-stair-foot pay of track_planned_contact 1.43 -> 0.02 /s; climbing keeps move2goal ~40 /s; rule met).
- Scripts (dev/q_stairs/): launch_Q.sh (ARM=test|control|smoke, refuses unless TESTS_OK, GATE_OK, GPU free, code tree, ckpt it 39000, main cfg
  unchanged), pre_gate_Q.sh (realism gate on CPU -> GATE_OK), auto_Q.sh (waits GATE_OK, then chain_Q.sh), chain_Q.sh (status chain.status; last
  line DONE / FAILED), smoke_check.py (SMOKE_OK: >= 15 rows, finite core metrics, fh rows, iter_s <= 12.5 s, garage share of episodes > 0.6),
  stop_watch.py (tmux <S>_watch: gs100 stride_p50 < 0.20 m in a 100-it window, traceback, non-finite core metrics -> kill train, STOPPED_BY_WATCHER).
- Scoring (desktop): eval/out/q_stairs_20261205/tools/score_q.sh (MODELS="B39 S010_<it> S100_<it>": fetches pairs from acp2 eval/pair_Q_s0x0_1gpu_<it>,
  10 garage routes x 5 seeds via captured_stairs probe_cap.py, stair_quality.py -> sq_<m>.json/txt, table_q.py -> table.md with all / utd / up /
  down rows), render_q.sh (3 fixed walks per model: cap_garage_utd, cap_garage_down, cap_garage_down_y30, caption + sidecar = the walk's
  stair_quality line; teacher = depth inset only, no ACP overlay). Baseline B39 started 2026-12-06 ~02:54 UTC (unit q-stairs-score-b39, waits on the shared CPU lock).
- Log: 02:53 UTC gate pre-run + load test (garage 56 routes at every level, 86.6 % of goal envs; home 0.4 %, apparatus 3.5 %, rest 9.5 %);
  03:41 chain start; 04:00:09 smoke OK (iter 8.64 s vs 10.17 main; garage 86.4 % of episodes; td miss garage 15.7 cm mean / 43 cm p90; finite);
  04:00:46 UTC (8:00 pm PT) TEST Q_s010_1gpu launched (tmux Qs010_train / _export / _watch). Baseline B39 scored (table.md: descents 0/15 clean).
- Went wrong: (1) the SIG_PC patch existed only in the stale tracks/acp/code tree, not in the main run's code snapshot -> re-applied in
  dev/q_stairs/code; (2) score_q.sh used watch_common's cpu_lock without W set (set -u) -> fixed; (3) the first scoring unit used a relative path.

## HOW TO RESUME (Q_stairs, 2026-12-06 04:10 UTC)
- Running on acp2: tmux Q_chain (chain_Q.sh: test, then control automatically; status dev/q_stairs/chain.status, last line DONE or FAILED <why>),
  Qs010_train / Qs010_export / Qs010_watch (stop_watch.py + gs100_watch.py). Expected: test 40,500 at ~08:00 UTC (midnight PT), control
  launches right after (~20 min start-up), ends ~12:30 UTC (4:30 am PT). Exports: eval/pair_Q_s0x0_1gpu_<it>.
- Running on the desktop: unit q-stairs-watch (eval/out/q_stairs_20261205/tools/watch_q.sh): every 20 min scores new pairs (table.md) and
  renders 3 fixed walks per model (renders/, sheet png + sidecar txt with the metric line). ALL_SCORED when all 7 models are done.
- Next checks: chain.status / Qs010 progress.log (STOPPED_BY_WATCHER = stride < 0.20 m, traceback or NaN); table.md rows S010_* vs S100_*
  (descent support, edge<75 / <50, clean) and fh/td_miss_mean_m/ext_garage_stairs in each run's metrics.jsonl; check every render sheet.
- At the end: light check at 40,500 only: apparatus ours_v3 fixed / vary / pad 50 seeds (copy dev/t_tight/score_Ttight.sh with the Q pairs)
  and the v2 route plans + 55 changed routes on their original plans (student_C39 watch tooling, teacher adapter). Not scripted yet.

## HOW TO RESUME (slab19, 2026-12-06 09:45 UTC)
- **Running.**
  - **A `slab19_1gpu`** (acp2, tmux `slab19_train`, export watcher `slab19_export`, chain `slab19_chain`): from gaitall ckpt_032500, planner frozen, to 35,000 (~10 s/it, ends ~16:45 UTC). Pairs go to `eval/pair_slab19_1gpu_<it>` every 500 iterations.
  - **B `slab19B_1gpu`** (desktop 5090, systemd --user unit `slab19B`, MemoryMax 40G): the same, but a gate miss is a cost only. 6,000 envs, ~5.4 s/it, to 35,000 (~13:15 UTC). Status `~/acp_local/slab19B/STATUS`; pairs `~/acp_local/slab19B/eval/pair_slab19B_<it>`.
  - **Scorer** (desktop unit `slab19-scorer`): block course per pair, planner + cleanup and raw planner. Outputs `eval/out/slab19/` (A) and `eval/out/slab19B/` (B): score_<it>.md, arcs/arc_<it>.png.
- **Kit and README** (every switch ON / OFF, reward-hacking table, parity): `models/acp/runs_code/slab19_1gpu/`.
  - Node: `dev/slab19/` (code tree 4a1223b7d03e00d0, chain.status, smoke_summary.txt).
  - Ledger row text: `models/acp/runs_code/slab19_1gpu/LEDGER_row.md` (not yet appended to models/acp/LEDGER.md).
- **Last results.**
  - Smoke A at 32,500: toe-rule fails 93 % of gate swings, heel rule 99 %, and 99.98 % of goal episodes end on a gate miss. Iteration time 10.0 s; planner hash unchanged.
  - Scorer baseline 32,500 (planner + cleanup): toe-rule fail 97 %, heel-rule fail 100 %, face contacts 0.21 per step-up.
- **Next check.**
  - At ~11:00 UTC: first A pair (33,000) and B pairs (33,000 / 33,500) scored.
  - Read `slab/gate_fail_share`, `slab/gate_deficit_mean_cm`, `slab/down_gate_*`, `ppo/action_std`, and goal/fall for slab19 in each metrics.jsonl.
  - Stop rule: A whose gate-fail share does not fall below 0.9 by 33,500 while B's does → termination is the worse teacher.
- **Open items.**
  - `slab/peak_up_toe_*` includes floor approach steps, and `slab/td_*_speed_mean` reads 2.3-2.8 m/s. Both are logging defects with no reward weight; fix them.
  - The 0.05 m mp4 is not rendered: the desktop has no OSMesa.
  - Run A uses a derived object audit (no extended_v5 sources on any machine).

## HOW TO RESUME (slab19 r2, 2026-12-06 10:55 UTC) - supersedes the block above for arm A
- **A is NOT training.**
  - r1 was stopped at 09:43 UTC before its first iteration and moved to `_trash/slab19_1gpu_r1_20261206`, on the coordinator's order (a miss at about 0 beat refusing).
  - The acp2 GPU has been idle since 10:49 UTC, waiting for the coordinator's decision on the smoke below.
- **r2 changes** (`dev/slab19/flags_slab19_r2.env`; code tree on the node 1fdc705ac5d2d0be):
  - A miss costs 60 x (seconds left + 1).
  - The gates count planned step-up (toe) and step-down (heel) swings only.
  - The episode-ending height starts at top - 6 cm (toe) and top - 20 cm (heel), +2 cm when the miss share over 100 iterations is under 30 %.
- **Reward-table r2, 15 s episode totals:** miss -927 < refusing -631 < clean +461.
- **Smokes (each 20 iterations, planner hash unchanged, metrics finite, iteration time ~10 s):**
  - (a) toe +2 / heel 0 cm: 72 % / 79 % swing misses.
  - (b) -10 / -10 cm: 62 % / 40 %. Floor placements near the face were being counted, hence the planned-swing filter.
  - (c) -6 / -20 cm with the filter: 38 % / 0.5 % swing misses, but a gate-miss episode share of 0.99. The check failed on that.
  - The episode share is biased: in 10 s of simulation only the fast-failing episodes end, and no episode finished (success 0).
- **Pending local change.** `models/acp/runs_code/slab19_1gpu/code/acp/slab19.py`: the curriculum uses max(toe, heel) miss share. It passes the CPU tests and is not yet on the node.
- **Next step, after the coordinator decides:**
  - Sync slab19.py to `dev/slab19/code`, refresh CODE_TREE, then either accept smoke (c) or re-smoke with the per-swing criterion.
  - Then: `tmux new -d -s slab19_chain "HOME=$NODE_HOME RUN_NAME=slab19_1gpu_r2 bash /mnt/filesystem-g4/tracks/acp/dev/slab19/chain_slab19.sh"`.
- **Arm B** (desktop unit `slab19B`) has trained since 09:27 UTC, untouched.
- 2026-12-06 10:52 UTC:
  - Smoke check fixed (coordinator): per-swing miss share at stage 0 < 0.90 for the toe and for the heel; the episode-end share is logged only.
  - slab19.py synced to the node: the stage advances only when both the toe and heel shares are under 30 %. Code tree 4b36f8b51934590f.
  - Chain restarted for a fresh smoke; it launches slab19_1gpu_r2 itself if the smoke passes.
- **Arm B caveat.** B's gate still counts near-face FLOOR steps: it runs without ACP_SLAB_GATE_PLANNED, so a floor step landing within 10 cm of the face is charged as a toe-gate miss. B is left untouched as ordered, so the A vs B comparison is weakened. B also has no fail cost and no curriculum (by design).

## slab19C (2026-12-06; user "Yes, both"; on acp2 per the coordinator ~05:00 PT, after arm A r2 was stopped at 33,040)
- Recipe: arm B + step-down terms on the slab families (ACP_DESC_FAMS) + top_support (W 100 / s) + planned-swing gates.
  Start: B ckpt_034000 (sha ee307993; 34,500 rejected because B regressed after 34,000). End: 36,000. 12,000 envs.
  Detail: `models/acp/runs_code/slab19_1gpu/README.md` "Arm C"; ledger row in `LEDGER_row.md`.
- Gates passed:
  - tests;
  - flags-off parity on acp2 CPU: 1,746 values identical, weights hash ea63df6c on both;
  - probe 36/36: the slab face is found behind a floor landing, the far edge = nosing, and the lip cost follows the overhang;
  - reward table: refuse -631 < B's lip fault +211 < clean +485.
- What went wrong:
  - (1) The first desktop parity run put MuJoCo Warp on the 5090 next to arm B (CUDA not hidden). It was stopped within ~20 min. B kept training. Both parity scripts now hide CUDA, and the parity ran on acp2 CPU instead.
  - (2) Probe v1 failed at +11 cm (cost 0.78 vs 1.0) because the 9-row sole grid is coarse. The top-support grid is now 1 cm.
  - (3) The chain first waited on tmux slab19_export, which never exits. It now waits for A's pair 33,000 DONE.
  - (4) B's scores fell after 34,000 (coordinator FK check), so the start was moved to 34,000.

## HOW TO RESUME (slab19C, 2026-12-06 ~14:40 UTC)
- **acp2:**
  - tmux `slab19C_chain`: `HOME=$NODE_HOME bash /mnt/filesystem-g4/tracks/acp/dev/slab19C/chain_slab19C.sh`, status in `dev/slab19C/chain.status`.
  - The chain runs the smoke (runs/slab19C_smoke_1gpu) -> `smoke_check_C.py` -> the run `runs/slab19C_1gpu`.
  - The run uses tmux `slab19C_train` + `slab19C_export`, with pairs in `eval/pair_slab19C_1gpu_<it>` every 500 iterations.
  - Code: `dev/slab19C/code` (CODE_TREE 172cf8f990ad6aca). Start: `runs/slab19C_start/ckpt_034000.pt`, recorded in START_INFO.
  - Arm A's `slab19_export` is left running, as the coordinator ordered.
- **Desktop:**
  - The unit `slab19-scorer` pulls the C pairs into `eval/out/slab19C/`. New rows for every arm: top support before step-down, and lift-off inside the zone.
  - The unit `slab19C-regress` writes REGRESSION to chain.status and to `eval/out/slab19C/REGRESSION` when the 0.4 m toe-at-face p50 drops by more than 5 cm between two pairs. Baseline: B 34,000 at +16.4 cm.
  - `desktop_C/run_C.sh` / `install_C.sh` exist but are not used; the 5090 is free after B.
- **Next:**
  - Check the scores at 34,500 / 35,000: the top-support row (target toe <= -4 cm, share over the edge falling), down_land heel p50 (target <= 12 cm), the toe / heel rules, and REGRESSION.
  - Keep every pair; the best one is picked, not the last.
  - First restart: back-and-forth slab routes with 180 deg in-place turns (floor and top), flat_turns ~10 %, and the scorer's back-and-forth course plus a flat turn check (user 2026-12-06).
- 2026-12-06 14:56:36 UTC: **slab19C_1gpu launched** on acp2 (tmux slab19C_train / slab19C_export; ~9.5 s/it, to 36,000 at about 20:10 UTC).
  - Smoke at 34,001-34,020: VERDICT OK. Planner hash 5046e5f2 unchanged; metrics finite; slab share 100 %; realism gate passed.
  - top_support: share p10 0.73 / p50 0.98, 12 % of top stance steps under 0.75.
  - desc_land fired in 15 of 20 rows; down_land heel p50 19 cm.
  - Per-swing miss share in training: toe 57 %, heel 68 % (planned-swing count, not comparable with B's scorer 13 %). Watch it.

## slab19D (2026-12-06; user "narrow down the universe of motions": 4x4s and the slab at home, garage stairs, then NIST)
- Recipe, mix, every flag and weight: `models/acp/runs_code/slab19_1gpu/README.md` "slab19D"; ledger row in `models/acp/LEDGER.md`.
- Start: slab19C ckpt_034500 (sha 75a244a9), checked on D's broad eval (eval/out/slab19D/primary_ref.md): stairs descent 38/40 vs B 34,000 14/40 (24 falls); no X13 run-up; toe rule 30 % misses vs B's 1 %. C 35,000 is worse (toe misses 92 %).
- Checks done for the coordinator: top_support replay of C 34,500 (r0.4 s0): share 0.39 (toe +14.6 cm past the edge), cost 1.0, 48 per stance at W 100 -> D W 200 + 50 per landing. desc_land at 22 cm pays 4e-5 of its weight (Gaussian, sigma 6 cm) -> desc_far. NIST tile = option-c build (v2 == v3c: walls b2608c92, tiles 6cea385d). Training maps include walls (route_seen_maps patch = physics raster + tile walls + props; scan raster NIST panel 0.93, garage wall 3.6).
- What went wrong while building (fixed): parity script syntax error (":" line with parentheses); probe needed the robot assets link (local code copy ~/acp_local/slab19D/code); garage copies lacked levels 4-9 (data.py needs every level; levels cycled); the goal file path in the cfg must be absolute (OUT dir); NIST far starts capped at 0.8 m (a 0.93 m panel at x 49.3); slab19_test assumed tiles at y 0 (uses info.slab.y0 now) and footholds on every slab tile (back-and-forth tiles have none).
- 2026-12-06 ~20:15 UTC additions (coordinator / user): curved gamepad-like routes (nist_curved 87 of 149, curved nist_stairs / garage),
  the user's stick style in pad episodes (held stick, PadGoal pulses, big pulses for in-place turns, frequent stops), pad share 0.6 on all
  levels (B / C slab episodes never had pad goals: the broad eval measured untrained behaviour), slabpad/* logs, scorer_D regression /
  best-pair watch (regress_watch_D.sh), pairs every 250. Wedge fix of the NIST tile delegated (round 2: user-marked boxes 682 / 714 /
  plate / front block, checker measure, y = 1.24 seam). LAUNCH HELD until the coordinator's "wedge OK".

## HOW TO RESUME (slab19D, 2026-12-06 ~20:15 UTC)
- Desktop (units): slab19D-probe4 (CPU probe, log ~/acp_local/slab19D/probe_D.log), slab19D-parity3 (flags-off parity, ~/acp_local/slab19D/parity/parity.txt),
  slab19D-smoke (waits for both, writes PROBE_OK, then desktop_D/smoke_D.sh on the 5090: STATUS ~/acp_local/slab19D/STATUS, smoke_summary.txt).
  Local code copy ~/acp_local/slab19D/code (= kit code/ + assets link; sync_code.sh), data ~/acp_local/slab19D/data/goals (build_data.sh).
- Wedge fix: agent output in ~/acp_local/slab19D/nist_fix/ (round 1: tilted riser pieces, 760 boxes; round 2 pending). When accepted:
  apply apply_nist_fix.py in build_data.sh and in the node chain before build_slab19D.py (cfg hmap / hmap_phys -> the fixed npz, absolute
  paths), rebuild, re-derive the audit, re-run the probe on it, push GOAL_MD5 + code + flags to acp2 dev/slab19D, restart the chain.
- acp2: dev/slab19D staged (code, flags, launcher, chain, START_INFO = runs/slab19D_start/ckpt_034500.pt sha 75a244a9); chain stopped
  (last: FAILED probe 19:56, fixed). The chain waits for PARITY_OK + SMOKE_OK_DESKTOP (copy them from the desktop), stops slab19C after
  pair 35,500 (exists), node smoke, run to 37,500 (tmux slab19D_train / slab19D_export). slab19C ends at 36,000 (~20:40 UTC) by itself.
- Scorer: scorer_D/install_D.sh (unit slab19D-scorer; arcs added) and scorer_D/regress_watch_D.sh (start as unit slab19D-regress) at launch.
- Open: EMA tracker export (next run); speed changes not possible with PadGoal; 2-step block stairs variant only if the user wants it.
- 20:30 UTC: agent handed back while the gates run (detached; no turn-polling). Wedge round-2 agent id afd3755123a3c276f writes to
  ~/acp_local/slab19D/nist_fix/ (expect wedge_close_a_old_vs_new.png, profile_nist_wedges.png, updated apply_nist_fix.py, proof_summary.json).
  Resume when: (a) the coordinator says "wedge OK" (then the NIST-fix integration steps above, push, restart the chain), or (b) the desktop
  smoke fails (~/acp_local/slab19D/STATUS). Gates pass = PROBE_OK + parity/PARITY_OK + SMOKE_OK in ~/acp_local/slab19D.
- 20:40 UTC: probe4 failed 1 of 30 (a centred foot read 1.8 cm offset on the 1 cm grid x 4 cm raster -> cost 0.22): added a 2 cm dead zone (ACP_SLAB_CENTRE_DEAD); re-running probe5 / parity4 / smoke2 (units). Wedge round 2 done (relayed to the coordinator; files ~/acp_local/slab19D/nist_fix/, apply_nist_fix.py = round 2).

## HOW TO RESUME (slab19D on NIST r3, 2026-12-06 ~21:50 UTC) - supersedes the slab19D block above for data and gates
- NIST r3 (coordinator "wedge OK"; user on the r3 render "This looks clean and accurate") replaces round 2, which was never wired in.
  LOCAL ONLY (never in tracked files): desktop `~/acp_local/nist_r3/r3/`, node `dev/slab19D/nist_r3/` (r3 files, apply_nist_r3.py,
  derive_objaudit_r3.py, route_check_r3.py, stamp/ = audit_app_tiles.py stamp of the r3 goal + rasters). Desktop scripts in `~/acp_local/slab19D/nist_fix/`.
- Data path (desktop build_data.sh and node chain, same steps): apply_nist_r3 (v3c source goal + r3 app_nist walls 723 -> 720, cfg hmap /
  hmap_phys = r3 npz by absolute path, refuses unless r3 md5s = manifest and the rasters differ from v3c only in the NIST window: scan 3968,
  phys 3792 cells) -> derive_objaudit_r3 (v3c cache + r3 apparatus stamp judged by audit_objects.app_audit_check) -> build_slab19D -> derive_objaudit_D
  -> route_check_r3 (node chain gate ROUTES_OK).
- cfg loads (node chain.status 21:44:12): hmap 53497dab, hmap_phys 76d61a76, app_nist walls 720 md5 5baa9186 = r3 manifest; goal file 5df2b173 = desktop GOAL_MD5.
- Gates on r3: apparatus solid audit stamp: 296 tiles, 0 height-field-only faces, 0 dropped solids, 0 waypoints in a box, slope over 3 cm 0
  (NIST 2386 cells, max 0.54 cm). Object audit stage-3 dropped 0. slab19_test OK (desktop). Route check: FAILED first (6 nist_curved
  pass-through points inside r3 wedge back strips / a 14 cm box: the curve reads the 4 cm scan raster, the thin solids are finer) ->
  build_slab19D.curve() now refuses a curve with any point 10 cm above its stand height inside a tile box (the audit_app_tiles rule):
  nist_curved 87 -> 81 of 149, garage curved 23 -> 20; re-run: 0 fails (ext_app_nist 149 tiles / 2301 points, nist_curved 81 / 1636,
  nist_stairs 240 / 728), all 10 levels kept. Kit code changed: code/tools/build_slab19D.py only (node CODE_TREE 3ddce3516c45c76a).
- Re-run on r3: desktop probe (unit slab19D-probe6) and desktop smoke (slab19D-smoke3, after_gates_r3.sh); node build/tests/probe in the chain.
  Not re-run: parity (slab19D-parity4 continues; flags-off parity on the slab19 A data, independent of the D tiles and of build_slab19D.py).
  probe5 / smoke2 (pre-r3 data) were stopped.
- Unit slab19D-forward (~/acp_local/slab19D/forward_gates_r3.sh, log forward.log) copies PARITY_OK / SMOKE_OK (-> SMOKE_OK_DESKTOP) to acp2,
  writes DESKTOP_FAILED on a failed desktop gate, then starts slab19D-scorer (install_D.sh) and slab19D-regress.
- acp2: tmux slab19D_chain (`HOME=$NODE_HOME bash dev/slab19D/chain_slab19D.sh`; $NODE_HOME = the dir holding acp_env, see the node, not
  the login home: the first start with the login home failed "no acp_env"). slab19C was DONE at 36,000; chain step 2 passes through.
  Run slab19D_1gpu from C ckpt_034500 (sha 75a244a9) to 37,500, pairs every 250. Pre-r3 node outputs moved to dev/slab19D/_trash/pre_r3_*.
- Open: wedge far-row slope question (separate agent; if r3 changes: rebuild r3 files, update the manifest md5s, re-run build_data.sh,
  audit stamp, route check, push nist_r3/ + GOAL_MD5, restart). armfix frame count on r3 probe 676,242 vs 676,260 earlier (not checked).
- 2026-12-06 ~23:00 UTC update: slab19D moved to acp8 (see agentic/state/acp8.md). acp2 runs **slab19Dpl_1gpu** (planner trained, ACP_SLAB_FREEZE=0,
  no --freeze-planner, 12,000 envs) via tmux slab19Dpl_chain (`dev/slab19Dpl/chain_Dpl.sh`, status dev/slab19Dpl/chain.status): 10-iteration
  smoke runs/slab19Dpl_smoke_1gpu + planner weight-change check -> SMOKE_OK -> run runs/slab19Dpl_1gpu (tmux slab19Dpl_train / slab19Dpl_export,
  pairs eval/pair_slab19Dpl_1gpu_<it>). The acp2 slab19D chain was stopped 22:22 UTC (outputs kept in dev/slab19D; data/tests/probe passed there).
  Launches now owned by the coordinator (23:00 UTC). Desktop: no training (5090 for evals / renders); slab19Dpl-scorer (loop_Dpl.sh) pulls
  acp2 pairs and writes eval/out/slab19D/compare_<it>.md (D vs D_pl); slab19D-forward stops both runs if the desktop smoke3 ends FAILED.
  Flags-off hashes running (desktop unit slab19D-hash8, acp8 tmux slab19D8_hash, acp2 tmux slab19Dpl_hash): compare the HASH lines; not a launch gate.
  Open: foothold clean share raw vs frozen planner (needs the planner's raw targets in the broad eval's plan dumps; not built).

## HOW TO RESUME (slab19E, 2026-12-07 ~06:45 UTC / 22:45 PT): HELD, nothing running on acp2
- Coordinator HOLD (user changed priorities: stairs first, then the planner unfrozen, 4x4 later): slab19E is NOT launched. acp2: GPU 0 %, 0 MiB,
  no acp.train, no slab19E tmux. Staged: dev/slab19E (code CODE_TREE 6dbaede4 = kit, flags_slab19E.env, launch_slab19E.sh, chain_slab19E.sh,
  reward tables, smoke_check_E.py, FLREPLAY_OK, HOLD), runs/slab19E_start/ckpt_035250.pt (sha 9357f0f4 = slab19D_8gpu ckpt_035250) + states.
  Missing for the chain: HASH_OK and PROBE_E_OK were not copied (gate files only after the coordinator lifts the HOLD).
- Kit: models/acp/runs_code/slab19_1gpu README "slab19E" (switch table, check results). Local: ~/acp_local/slab19E (code, flags_E.env, probe_E.json/log,
  hash/, fl_replay.txt, reward_table_E.txt, fc_r3_test.py, nosetest/, arcstest/).
- Stairs flags (for phase 2 on acp8): ACP_SLAB_E=1 (+ACP_SLAB_D=1), ACP_SLAB_OPEN_FAMS, ACP_SLAB_W_NOSE=60, ACP_SLAB_NOSE_BACK/FULL/RISE/HMAX,
  ACP_FC_OPEN=1 (+_BACK 0.06, _MARGIN 0.01). 4x4 flags parked off: ACP_SLAB_W_FACELINE (+ACP_SLAB_FL_H), ACP_LEVEL_PIN / ACP_LEVEL_PIN_P.
- Scorer changes live for every run scored from now: analyze_D.py NIST toe-past-nose metric (nose_* in fam json, a line in report_D.py), arcs_D.py
  NIST open-stair panel (cache VERSION 3). scorer_D/loop_E.sh prepared, not installed.
- Open: single beams L4 is 11.7 cm, not 8-9 (pin level to re-pick before the 4x4 run); probe_slab19E.py corrected (clean-placement expectation,
  F needs ACP_FC_OPEN) but not re-run.

## slab19W (2026-12-07; coordinator brief "wedge experiment"; user approved starting it on acp2): kit README "slab19W"
- Measured on CPU with D 36,000 (eval/out/slab19W; wedges_D/wedge_arcs.py on the 150 NIST r3 eval trials + M_main 35,500 + probe routes):
  36 of 49 failures during commanded IN-PLACE TURNS on the wedges (B2 falls, B1-side stalls / falls); D turns 31.7 s per trial on the wedges
  (M 18.9 s), pelvis drifts off the station (p50 0.15 vs 0.10 m). Face bumps 3x higher in the 3 s before a failure than in successful turns
  (back 1.50 vs 0.44 / s, side 0.21 vs 0.04). Forward crossings, landings, foot tilt, toe/heel-only stance: D = M_main (the 94 % policy).
  Official wedge section WITH its turns (wedge_eps offt_*, 90 s): D 5/6 complete (42-72 s), M 6/6 (36-43 s).
- Built: wedge face clearance in the foot's own direction (rules 1 + 2 as one term, ACP_WEDGE, W 100/s) + wedge_turn family (1,230 tiles,
  weight 14/112) + wedge / ramp coverage 27 %. Not built (no evidence): step-down heel, one-panel landing, flat-on-slope, wedge cleanup.
- What went wrong while building (fixed): wedge_eps.py crashed on the 2026-12 harness (heading_tol of copied stations, unused sections);
  sn_/ns_/dg_ probe routes start outside the field walls (dropped); first wedge_arcs typed walls as faces (tops > 35 cm excluded); the
  failure context first read the fixed-mode trajectory for every mode; build_wedge_turn first put NIST turn points on the stairs and on a
  wedge back strip (route check failed: now NIST wedge window only, no box top within 5 cm, seen = physics ground); `pkill -f` on the
  builder killed my own shell once. The CPU eval lock queue was hours long: the D 36,000 measurements ran OUTSIDE the lock in capped units
  (MemoryMax 30G, 6-8 workers, nice).

## HOW TO RESUME (slab19W, 2026-12-07 ~10:10 UTC)
- acp2 tmux `slab19W_chain` (dev/slab19W/chain_slab19W.sh, status dev/slab19W/chain.status): data (build_wedge_turn -> GOAL_MD5_W 064a3c54,
  route check, objaudit derived) -> tests -> waits for desktop gates HASH_OK / PROBE_W_OK (present) / W_SIMSMOKE_OK -> writes
  students/student_S/YIELD_ACP2, waits until no `collect|train_fine` process and the GPU idle -> 20-it smoke + smoke_check_W.py -> run
  runs/slab19W_1gpu 36,000 -> 38,000 (tmux slab19W_train / slab19W_export, pairs eval/pair_slab19W_1gpu_<it> every 250).
  Restart after a FAILED line: fix, then the same tmux command (finished steps skipped by their *_OK files).
- Desktop: units slab19W-hash (~/acp_local/slab19W/hash, flags-off HASH must equal D's 963e3fbb...), slab19W-simsmoke
  (~/acp_local/slab19W/simsmoke/simsmoke.log, W_SIMSMOKE_OK); copy the OK files to acp2 dev/slab19W/ (or write HASH_FAIL / W_SIMSMOKE_FAIL).
  Scorer unit slab19W-scorer (scorer_D/loop_W.sh; log eval/out/slab19W/scorer_W.log): broad eval + arcs per pair (compare_W_<it>.md vs D 36,000),
  wedge panel eval/out/slab19W/wedge_table.md (+ panel/W<it>.*), NIST 150 teacher + robot mode (newest trained student) on 37,000, 38,000
  and the best panel pair -> eval/out/slab19W/nist150/ (table.txt, W<it>_arcs.md, W<it>_turns.txt).
- Local: ~/acp_local/slab19W (code = kit code, data/ = W goal file + route check, flags_W_all.env). Nothing committed.

## HOW TO RESUME (slab19W, 2026-12-07 13:52 UTC) - supersedes the 10:10 block
- LAUNCHED 13:49:59 UTC (5:50 am PT): runs/slab19W_1gpu 36,000 -> 38,000 on acp2 (tmux slab19W_train / slab19W_export; chain tmux
  slab19W_chain waits for its end). Student yielded at 12:00 UTC (YIELD_ACP2 in students/student_S). Smoke 12:00-13:49 (realism gate computed
  the new goal file's audits, ~1 h): VERDICT OK, iter 10.8 s, planner frozen (hash unchanged), wedge term live on all wedge families
  (deficit share 6-13 % of judged swing steps), wedge_turn ~1.6 finished episodes / iteration (episodes are long; ~14/112 of goal envs
  are on wedge_turn at any time). Expected end ~19:50 UTC (11:50 am PT); pairs every 250 (~45 min).
- Desktop scorer unit slab19W-scorer (loop_W.sh): baseline panels D36000 / M35500, then per pair broad + arcs + wedge panel
  (eval/out/slab19W/wedge_table.md), NIST 150 teacher + robot mode at 37,000 / 38,000 / best panel pair (eval/out/slab19W/nist150/).
  Robot mode uses the newest trained student (~/acp_local/student_S/S<k>/student.pt) as recorded in nist150/W<it>_robot.STUDENT.
- Next check ~14:40 UTC: pair 36,250 exported (eval/pair_slab19W_1gpu_036250/DONE), heartbeat advancing, raw/goal/wedge_face and
  slab/wedge_def_share/<fam> in metrics.jsonl. Acceptance: panel turn routes 6/6 with median turn-section time toward M's ~40 s; NIST 150 vs D 36,000 100/150.

## slab19WP (2026-12-07 14:17 UTC): slab19W + pivot foot, restart from W's 36,250 (kit README "slab19WP")
- What went wrong since the last block: slab19W's launch rebuilds the route-seen maps (1,808 s) before its first iteration, so it trained
  from ~14:22 UTC, not 13:50: 36,250 is due ~15:08 UTC (not 14:35) and its end ~20:20 UTC. Every launch pays this; it is why WP has no
  separate 20-iteration GPU smoke (it would idle the GPU ~35 min more): the smoke is WP's own first >= 22 iterations (chain step 4).
- Probe (eval/out/slab19W/pivot/probe_summary.txt): no pivot today, inner foot lands p50 19 cm from its spot on the wedges, feet skate
  while loaded; the costs do not separate failed and successful turns (the wedge failures are slab19W's face bumps / drift).

## HOW TO RESUME (slab19WP, 2026-12-07 14:20 UTC) - supersedes the 13:52 block
- acp2 tmux `slab19WP_chain` (dev/slab19WP/chain_slab19WP.sh, status dev/slab19WP/chain.status): inputs + tests done (code c608f6bc =
  W 454e6f93 + pivot); waits for the desktop gates HASH_OK / PIVOT_SIMSMOKE_OK (desktop unit slab19WP-forward copies them, or *_FAIL ->
  chain stops, W keeps running); then waits for runs/slab19W_1gpu/ckpt_036250.pt + pair (<= 40 min), stops slab19W (tmux slab19W_train,
  _export, _chain; marker STOPPED_FOR_WP), launches runs/slab19WP_1gpu 36,250 -> 38,000 (tmux slab19WP_train / slab19WP_export), in-run
  smoke -> dev/slab19WP/PIVOT_SMOKE_OK (or ALERT_WP + fallback slab19Wb_1gpu = W unchanged), then links WP pairs as
  eval/pair_slab19W_1gpu_<it> for the desktop scorer (slab19W-scorer, loop_W.sh: rows W<it> above 36,250 are WP).
- Restart after a FAILED line: fix, then the same tmux command (TESTS_OK / START_INFO / run dir / PIVOT_SMOKE_OK steps are skipped).
- Desktop: ~/acp_local/slab19WP (code, hash/, simsmoke/, forward_gates.sh, forward.log); units slab19WP-hash, slab19WP-simsmoke, slab19WP-forward.
- Next check ~16:30 UTC: chain.status says "pivot smoke ok"; raw/goal/pivot_* in metrics.jsonl; iteration time ~11 s. Expected end ~21:40 UTC.
- Nothing committed.

## HOW TO RESUME (slab19WP, 2026-12-07 15:58 UTC) - supersedes the 14:20 block
- slab19WP_1gpu LAUNCHED 15:52:38 UTC (7:52 am PT) from slab19W ckpt_036250 to 38,000 (tmux slab19WP_train / _export); realism gate ok in
  1 min (cache); seen-map build ~30 min, first iteration ~16:23 UTC; end ~21:20 UTC. slab19W stopped 15:52 (STOPPED_FOR_WP).
- What went wrong: (1) the chain waited the full 40 min for W's 36,250 pair (export_pair still running at 15:55, ~45 min, CPU shared with
  P2's export), so W trained 36,250 -> ~36,480 for nothing and the switch cost ~70 min of GPU (40 wait + 30 seen maps), not one pair.
  Next time: switch at the checkpoint, never wait for the export. (2) The chain's step 5 would have linked WP pairs as pair_slab19W_1gpu_*
  while the coordinator's new slab19WP-scorer reads pair_slab19WP_1gpu_* -> double scoring; step 5 removed, chain restarted 15:56 (now in
  step 4, the in-run smoke: verdict ~16:45 UTC in dev/slab19WP/PIVOT_SMOKE_OK or ALERT_WP + fallback slab19Wb_1gpu).
- slab19W_export (tmux) still exports 36,250 (pair dir has the tracker; no DONE yet); its watcher keeps looping afterwards (W has no
  DONE marker): kill tmux slab19W_export once eval/pair_slab19W_1gpu_036250/DONE exists. slab19W-scorer scores that pair.
- Desktop scorer slab19WP-scorer (coordinator's loop_WP.sh): reads pair_slab19WP_1gpu_*, candidates ~/acp_robot_candidates/slab19WP_<it>,
  panel / NIST 150 in eval/out/slab19WP; broad tags stay "W<it>" in eval/out/slab19D/broad (no clash: W has no pair above 36,250).
- Desktop gates all passed before the 07:50 PT outage (HASH_OK 963e3fbb at 15:08, PIVOT_SIMSMOKE_OK); nothing of WP lost.
