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
