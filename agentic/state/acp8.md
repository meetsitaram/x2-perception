# acp8 (8 x RTX PRO 6000 node): setup check for taking over the main gait run (2026-12-04, node clock UTC)

One phase: verify the node and prepare the move of M_gait2 to 8 GPUs. Nothing was launched; nothing is running on the node.
Scratch: `/mnt/filesystem-g4/tracks/acp/dev/acp8_setup/` (372 MB: code copy, cfg copy, gate, hash, four smoke folders, `summary.txt`, `DONE`).

## Environment (not rebuilt; user: "we should have the env ready")
- Venv `/opt/acp_home/acp_env` from the earlier 8-GPU runs, used as it is with `HOME=/opt/acp_home`. `pip freeze` (49 packages) is
  identical to the shared lock `tracks/acp/env/requirements.lock.txt`: python 3.12.3, torch 2.11.0+cu128, mujoco 3.17.0,
  mujoco-warp 3.17.0, warp 1.18.0, numpy 2.5.4. torch sees 8 GPUs, NCCL 2.28.9, driver 580.196.07; tmux and numactl present
  (2 NUMA nodes, GPUs 0-3 / 4-7).
- Jobs run as uid 1001: `sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home <cmd>` (the login cannot read
  the track's code files). tmux sessions of uid 1001 are listed with the same prefix.
- Shared filesystem mounted (both mount names), 187 GB free; local disk 262 GB free.

## Checks (all in `dev/acp8_setup/summary.txt`)
- Code tested: copy of `dev/stride_fix/code`, tree `bcea253ca4f0014b` = the code M_gait2_1gpu was launched with (the launcher's dry
  run reads the same hash from the run's own code folder).
- Flags-off hash (`acp.pq3_alt_sim_smoke hash`, C_tg cfg, 60 steps from 31,000, CPU): acp8 `3d4aef101b9c` = build node `3d4aef101b9c`
  = turn_arm tree `3d4aef101b9c`. PASS. Note: the fix-flags-on hash is the same value on both nodes (the hash covers the simulated
  state under a fixed policy, which the reward-only stride flags do not change); it is not a test that the fix is active.
- Realism gate dry run with the main run's cfg (`ft_s3_df_v5zb_nh_ns.json`), M_gait2's flags and `SIM_REALISM_OVERRIDE=v_max_cap_mps=0`:
  rc 0, settings ok, solid audit 0 on every family (`gate/gate.log`).
- Smokes from the 31,000 baseline with M_gait2's flags (8 iterations; 6 for the two larger ones), realism override as the run:

  | job | GPUs | envs total (per GPU) | env-steps/s | s / iteration | iterations / h | peak GPU memory | rc / tracebacks / NaN |
  |---|---|---|---|---|---|---|---|
  | s1_12k | 1 | 12,000 | 35,249 | 8.2 | 440 | 31.8 GB | 0 / 0 / 0 |
  | s8_96k | 8 | 96,000 (12,000) | 272,704 (7.7 x) | 8.4 | 426 | 28.0 GB | 0 / 0 / 0 |
  | s8_128k | 8 | 128,000 (16,000) | 312,000 (8.9 x) | 9.8 | 366 | 33.2 GB | 0 / 0 / 0 |
  | s8_192k | 8 | 192,000 (24,000) | 366,600 (10.4 x) | 12.6 | 286 | 43.9 GB | 0 / 0 / 0 |

  Each number is from the one logged row of a short run (first iterations), so read them to about 10 %. For reference M_gait2_1gpu on
  acp logged 31,965 env-steps/s at iteration 31,040.
- Process-group path: 8 ranks via `torchrun --standalone` + `ops/dist_rank.sh` (sets `ACP_DIST=1`), NCCL group initialised, all-reduce
  on every update. Per-rank debug (`ACP_DIST_DEBUG=1`) at iteration 31,008: KL, value loss, actor / planner weight sums and
  normaliser sums identical on ranks 0, 3 and 7; replay sizes differ per rank as designed. The single-GPU path (no process group)
  also ran clean with the same code, so the ST_time fault (all-reduce without a group) does not occur in either direction here.
- Same LR (6.7e-5) gave KL 0.0143 on 1 GPU and 0.0103 on 8 GPUs (96k), 0.0082-0.0086 at 128k / 192k: larger batch, smaller KL.

## Recommendation: 96,000 envs (12,000 per GPU)
- It is the recipe of the earlier 8-GPU runs (s3_all8, s3_ft1), every rank keeps the 1-GPU sizes, memory is 28 of 96 GB, and
  iterations per hour stay at the 1-GPU rate (426 vs 440). 192,000 gives only 1.34 x the experience per second and costs a third of
  the iterations per hour; with a fixed end iteration and checkpoint-based evals every 250 iterations that slows the feedback loop.
- What 8 GPUs buy: 8 x the experience per iteration (per-family batches 8 x larger, less noisy gradients), not more iterations per
  hour. Reaching 36,000 from 31,000 takes about 11.7 h on either machine.

## Launcher (written, dry run passed, NOT run)
`/mnt/filesystem-g4/tracks/acp/dev/acp8_setup/move_M_gait2_to_8gpu.sh`
- Resumes `runs/M_gait2_1gpu/latest.pt` in a new folder `runs/M_gait2` (the 1-GPU folder stays untouched): same code folder (hash
  checked), cfg, flags file (only walk-log / probe paths change) and train arguments, read from the 1-GPU `run.sh`.
- Changes, as s3_all8 / s3_ft1 did: `--envs 96000`, `--replay 8000000`, `--rec-envs 12000`, `--probe-envs 720` (the trainer divides
  each by 8), launch through torchrun + `ops/dist_rank.sh`. No LR or batch scaling (none was ever used on 8 GPUs here).
- Adaptive LR / KL: minibatch count stays 8 and epochs 5, so each minibatch holds 8 x the samples with gradients averaged over ranks.
  The rule is unchanged (KL > 2 x target 0.01: LR / 1.5; KL < target / 2: LR x 1.5; KL = mean over ranks); the checkpoint's LR
  carries over (`ACP_FT_LR0` fires only at 31,000). Expect a lower KL at the same LR and the LR to step up one or two notches
  (x 1.5 each) in the first tens of iterations. Check LR, KL and std after 50 iterations against the 1-GPU log.
- Carried over: goal levels (12,000-env levels are re-mapped per family by train.py), `pool_archive` (rank 0 only; ranks 1-7 start
  empty), approach / zone state. The planner replay starts empty on every rank, as at any restart.
- Refuses when: not uid 1001, GPUs busy, target folder exists, the 1-GPU log or heartbeat is younger than 5 minutes, code has no
  multi-GPU path, arguments cannot be rebuilt. `DRY=1` prints the checks and the train arguments (passed 2026-12-04 03:45 UTC:
  iteration 31,000, code `bcea253ca4f0014b`, flags `flags_M_gait2.env`).
- It starts the run's export / gait100 / gs100 watchers on acp8 (copied from the 1-GPU run, folder name replaced). Not verified on
  this node: that `export_watch.sh` works beside 8 busy GPUs (it was written for a 1-GPU node).

## Open / to decide
- Whether to move at all: iterations per hour do not rise; the alternative use of the node is 8 separate 1-GPU experiments.
- If moved: who stops M_gait2_1gpu on acp (tmux `M_gait2_train`, its `acp.train` pid, `M_gait2_export`) and at which checkpoint; the
  desktop and acp2 eval watchers keyed on `M_gait2_1gpu` must be repointed to `runs/M_gait2`; ledger row in `models/acp/LEDGER.md`.
- The node bills while idle; stop it if the move is not decided soon.

## HOW TO RESUME
- Running on acp8: nothing (no tmux server for uid 1001, 8 GPUs at 0 MiB, checked 2026-12-04 03:47 UTC).
- To move the main run (after stopping the 1-GPU trainer on acp and waiting 5 minutes), on acp8:
  `sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home DRY=1 bash /mnt/filesystem-g4/tracks/acp/dev/acp8_setup/move_M_gait2_to_8gpu.sh`
  then the same without `DRY=1` (options: `ENVS=96000`, `ST_END=36000`, `SRC=`, `NAME=`).
- First check after a move: `runs/M_gait2/progress.log` ("realism gate ok; train on 8 GPUs"), `train.out` iteration lines within
  5 minutes, `rank1..7.out` free of tracebacks, 8 GPUs at about 28 GB; after 50 iterations compare lr / kl / std with the 1-GPU log.
- Stop: `tmux kill-session -t M_gait2_train` as uid 1001, then confirm `nvidia-smi` lists no process (kill the torchrun pid if it does).
- To repeat the checks: `bash dev/acp8_setup/setup8.sh` as uid 1001 in tmux (move the old smoke folders to `_trash` first; it skips
  smokes that have `SMOKE_DONE`).

## HOW TO RESUME (M_main: move to 8 GPUs + apparatus tiles, 2026-12-04 13:20 UTC; PREPARED, NOT DONE)
- User 2026-12-04: "Use the 8 GPU only for the main run", "Add the apparatus tiles as well this time to the main run".
- NOT launched: acp8 stayed STOPPED for 2 h (11:07-13:15 UTC, 22 start attempts by the desktop loop, `~/.local/share/x2-nebius/loop.log`; no UP marker).
  `set_node_ip.sh acp8` also failed (cloud CLI error). The address in nodes.local.json is stale: its host key changed, so it now belongs to another machine. Do not log in to it.
- The main run T_anchor_1gpu keeps training on acp2 (32,500 at 13:05 UTC, END 36,000, about 6 it/min). It was NOT stopped. acp2 is therefore NOT free.
- Move launcher: `$B/dev/acp8_setup/move_main_app.sh` (dry run passed on acp2 11:14 UTC, output `dryrun_main_app.txt` beside it). It refuses unless the 1-GPU trainer has exited.
  New folder runs/M_main, 8 GPUs, 96,000 envs, replay 8,000,000, rec 12,000, probe 720; flags = flags_T_anchor.env + one block (family weights, own walk log / probes).
  Code: tree bcea253ca4f0014b -> 931342c173d0c1fa, only tools/audit_objects.py (sha d4751a8cec2a, from dev/app_tiles_gate); acp/ 71992c6cc2b8b650 unchanged. The slope check is read from the stamp, no extra file.
  Data: ft_s3_df_v5zb_app.json; differs from ft_s3_df_v5zb_nh_ns.json only in goal_tiles.file, hmap, hmap_phys, wall_slots (768). Scan 93633c2b, goal 4f34ea53 checked.
  Families: the 20 at 2, ext_app_ours / ext_app_nist at 8 = 16 of 56 pattern turns = 28.6 % of goal envs (pattern runs over the global env index, so the share is the same on 8 GPUs).
  Memory: NOT measured at 768 slots on 8 GPUs. Known: 28.0 GB at 512 slots / 12,000 per GPU, 43.9 GB at 24,000 per GPU, C_app 32.8 GB on one GPU at 768. Check the first minutes.
- When acp8 is up (UP marker; set the address; if login fails, stop and tell the user):
  1. acp2: wait for a fresh latest.pt (every 250 its or 20 min; no save on TERM), TERM the pid from `ps -eo cmd | grep -E "python -m [a]cp\.train"`, write the reason into T_anchor_1gpu/progress.log, wait for "train exit".
  2. acp8: `sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home DRY=1 bash $B/dev/acp8_setup/move_main_app.sh`, then without DRY=1.
  3. Verify: progress.log "realism gate ok; train on 8 GPUs", train.out fps / KL / LR / std, rank1..7.out 0 tracebacks, goal/episodes/ext_app_* in metrics.jsonl, first gs100 line, GPU memory.
  4. Evals (prepared, not started): acp2 `tmux new -d -s appMmain "bash $B/evalkit_C/score_Mmain.sh 6"` (pairs pair_M_main_<it>, ours_v3, latch v1, eval/apparatus_v3/M_main_*).
     Desktop: stop eval-tanchor-watch once T_anchor last pair is scored (31,500 scored; 32,000 / 32,500 pending), then
     `systemd-run --user --unit eval-mmain-watch -p MemoryMax=24G -p WorkingDirectory=<worktree> /usr/bin/bash eval/out/M_main_watch/watch_M_main.sh`.
  5. Ledger row in models/acp/LEDGER.md (user rule; no reward term changes, only data + family share), then tell the coordinator acp2 is free for the pace-zone tests.

## HOW TO RESUME (M_main_1gpu: main run on acp2 with apparatus tiles + ramp-stand routes, 2026-12-04 15:40 UTC; supersedes the 13:20 block except for the acp8 notes)
- **DONE on acp2 instead (1 GPU), 2026-12-04 15:26 UTC (7:26 am PT)**: user "do those three as you recommend" (the 8-GPU node did not start).
  Main run = `$B/runs/M_main_1gpu` (tmux M_main_train / _export / _gait100 / _gs100), resumed from T_anchor_1gpu latest.pt at 33,376
  (T_anchor stopped cleanly: TERM, "train exit 143", reason in its progress.log, newest numeric checkpoint 33,250). END 36,000, 12,000 envs.
  Data `ft_s3_df_v5zb_app_rs.json` (apparatus tiles + ramp-stand routes, wall_slots 768); families: 20 at 2, ext_app_* at 8 (26.7 % of goal
  envs), ext_rs_* at 2 (6.7 %; ramp-stand routes incl. those inside the apparatus families 10.2 %). Flags = flags_T_anchor.env + one block
  (`flags_M_main.env`); flags_used identical except FAM_W / walk log / probe dir. Code 931342c173d0c1fa (acp/ byte-identical).
  Start-up takes about 12 min (route patches 577 s). First iteration 33,380 at 15:39 UTC: KL 0.016, LR 7.6e-5, std 0.223, 0 tracebacks, 33.2 GB GPU.
- Launcher and checks: `$B/dev/m_main_1gpu/` (launch_M_main_1gpu.sh, switch.sh + switch.log, preflight.py/.out, shares.py/.out,
  reward_stand_vs_slide.py/.out). Checks: T_FAMS all; TURN_REPEAT is 4 in the main recipe (kept; effect 10.2 % vs 9.8 % ramp-stand);
  label cache of the app cfg not reusable, rebuilt under the new name; stand 59.3 / s vs slide 24.9, creep 49.4, dither 48.8.
- Evals: acp2 tmux `appMmain` (evalkit_C/score_Mmain.sh 6, ours_v3, latch v1, out eval/apparatus_v3/M_main_<it>_*), pairs `pair_M_main_1gpu_<it>`
  every 500 from 33,500. Desktop: unit `eval-mmain-watch` (eval/out/M_main_watch/watch_M_main.sh, same pair names; table eval/out/M_main_watch/table.txt);
  unit `eval-tanchor-stopper` stops `eval-tanchor-watch` once T_anchor's 33,000 is in its scored list.
- Read: `grep "^it " $B/runs/M_main_1gpu/train.out | tail -2`; `grep gs100 $B/runs/M_main_1gpu/progress.log | tail -2`; goal stats per family in
  metrics.jsonl (`goal/episodes|success_rate|level/ext_app_ours|ext_app_nist|ext_rs_slopes|ext_rs_wedges`; new families start at level 0).
  Watch: station time-outs / success of ext_rs_* (a dither at a station pays 48.8 / s for up to 8 s), stride in gs100 (was 0.225-0.227 m).
- Stop (only if asked): reason into progress.log, TERM the pid from `ps -eo pid,cmd | grep -E "python -m [a]cp\.train"`, then the M_main_* tmux sessions.
- If acp8 comes up: `$B/dev/acp8_setup/move_main_app_from_Mmain.sh` (a copy; move_main_app.sh untouched): SRC = M_main_1gpu, same cfg and
  family weights, train line from train_args.txt. DRY=1 passed on acp2 at 15:42 UTC (dryrun_from_Mmain.txt beside it); it refuses unless the 1-GPU trainer has exited.
  First gs100 of M_main_1gpu (33,400, 24 walks only): stride 0.218 m, cadence 2.80; at 33,400: KL 0.0164, LR 7.6e-5, std 0.223, 30,900 fps, 34.0 GB. After a move the pairs are `pair_M_main_<it>` again: revert the pair names in score_Mmain.sh and watch_M_main.sh.
- Not mine: the pace-zone waiters (zq_wait / pq_wait) were cancelled by the coordinator at 15:19 UTC (stride work closed); dev/pace_zone untouched.

## HOW TO RESUME (slab19D_8gpu, 2026-12-06 ~22:35 UTC)
- Coordinator 2026-12-06 (user "I got the 8x node up and running. Shift the main training run there"): slab19D runs here, not on acp2.
- Staging `dev/slab19D8/` (uid 1001): gate8.sh (code copy, cfg md5s vs the r3 manifest, realism gate, 8-rank 20-iteration smoke with
  ACP_DIST_DEBUG=1 + smoke_check8.py: no NaN / traceback, actor and planner sums equal on ranks 0 / 3 / 7, frozen planner identical to the
  start ckpt), hash/ (flags-off `acp.pq3_alt_sim_smoke hash`, 60 steps, compared with the desktop and acp2 -> HASH_OK), launch8.sh, arm8.sh.
  Status: `dev/slab19D8/gate8.status`, `chain.status`.
- Run: runs/slab19D_8gpu from C ckpt_034500 (sha 75a244a9) to 37,500, 96,000 envs (12,000 per GPU), replay 8,000,000, rec 12,000, probe 720,
  no LR scaling, planner frozen on all ranks (--freeze-planner), ckpt + pairs every 250 (eval/pair_slab19D_8gpu_<it>), tmux slab19D8_train /
  slab19D8_export (uid 1001: prefix `sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home`).
  Same code (CODE_TREE 3ddce3516c45c76a), cfg (NIST r3; cfg loads hmap 53497dab, hmap_phys 76d61a76, app_nist walls 720 5baa9186, goal 5df2b173),
  flags as slab19D. Family shares: env.setup_goals runs the family pattern over the GLOBAL env index, so shares equal the 1-GPU run's;
  per-env levels from the 12,000-env checkpoint are re-mapped per family by train.py.
- Arm: tmux slab19D8_arm (arm8.sh) starts launch8.sh (dry run first) within 10 s of dev/slab19D8/SMOKE_OK_DESKTOP (desktop forwarder unit
  slab19D-forward copies it from the desktop smoke3); refuses on DESKTOP_FAILED or a missing HASH_OK / GATE8_OK / SMOKE8_OK / PARITY_OK.
- Scorer: desktop slab19D-scorer (loop_D.sh, now pair_slab19D_8gpu_*, read through acp2 = same filesystem), slab19D-regress writes to
  dev/slab19D8/chain.status.

## HOW TO RESUME (slab19P2_8gpu = phase 2, armed 2026-12-07; updated 10:21 UTC)
- User-approved run (USER_RULES 2026-12-06: "unfreeze and train planner first", "start at 100% cleaned"); + user "heel over nose" and the
  coordinator's coverage mix (2026-12-07). Kit README "slab19P2", LEDGER row 2026-12-07. Node staging `dev/slab19P2/` (uid 1001): code
  CODE_TREE 95f6125e3e36f179 (= slab19E 6dbaede4 with ACP_FC_OPEN + acp/phase2.py + hooks in slab19.py / planner.py / env.py / train.py), flags_slab19P2.env,
  flagsP2.sh, gateP2.sh, smoke8P2.sh, launchP2.sh, armP2.sh, export_watch_P2_acp2.sh, probes. Status: `gateP2.status`, `chain.status`, `launch.log`.
- Armed: acp8 tmux `slab19P2_arm` (uid 1001): waits for runs/slab19D_8gpu/DONE (D at 37,040 at 10:20 UTC, ~240 it/h -> ~12:15 UTC) and free GPUs ->
  waits for GATEP2_OK (gate tmux `slab19P2_gate` still in its last step, the E probe, slow on the saturated CPU; refuses on a FAILED line) ->
  smoke8P2.sh (8 ranks, 40 its from D latest.pt, planner trained; smoke_check_P2.py ranks 0,3,7, keys wac / wpl) -> desktop markers (HASH_OK,
  DESKTOP_SMOKE_OK, LABELS_OK: all on the node) -> start pick = eval/out/slab19D/BEST as it stands (forwarded as BEST_PARTIAL; 36,000 at 10:00
  UTC; coordinator: do not wait for the late pairs) -> launchP2.sh DRY then real: runs/slab19P2_8gpu, START + 3,000, tmux slab19P2_train.
- Pair exports on acp2 (not acp8, FINDINGS X23): acp2 tmux `slab19P2_export_acp2` (uid 1001, HOME=/var/tmp/acp2home) waits for
  runs/slab19P2_8gpu/START_IT, then exports pair_slab19P2_8gpu_<it> every 250 (handover limit 3 h).
- Disarm: `touch dev/slab19P2/DISARM` (uid 1001; also stops the acp2 waiter before the launch). Re-arm: kill the tmux, remove DISARM, start armP2.sh.
- Desktop units: slab19P2-forward (markers + BEST to the node), slab19P2-scorer (scorer_D/loop_P2.sh: per pair cleanup-on + RAW broad eval,
  p2 metric -> eval/out/slab19P2/compare_P2_<it>.md, p2_curve.png). Work dir ~/acp_local/slab19P2.
- First checks after the launch: progress.log "realism gate ok ... planner trained (phase 2)", train.out "[phase2] ... planner trained",
  metrics.jsonl p2/grp_*/dist_p90, p2/rec/bad_matched > 0, planner/loss_affordance, rank*.out free of tracebacks; goal success per family incl.
  the re-added wedge / apparatus families (start at their checkpoint levels).

## HOW TO RESUME (slab19P2b_8gpu = phase 2 + stair alignment, switch armed 2026-12-07 17:25 UTC)
- Restart of slab19P2_8gpu (user "Yes, restart P2" via the coordinator). Kit: models/acp/runs_code/slab19_1gpu/stair_align/ (README section
  "slab19SA"; acp8_P2b/ scripts). Node staging `dev/slab19P2b/` (uid 1001): code CODE_TREE ea900a005c684136 = dev/slab19P2/code (95f6125e3e36f179)
  + acp/stair_align.py, stair_align_test.py, tools/build_stair_flights.py, env.py / pad_routes.py hooks (code_diff.txt proves only those),
  flags_slab19SA.env, launchP2b.sh, switchP2b.sh, smoke_check_SA.py; STAGE_OK (unit test on node data).
- Switch: acp8 tmux `slab19P2b_switch` (uid 1001) -> dev/slab19P2b/switch.status. Waits for HASH_SA_OK (forwarded by the desktop unit
  slab19SA-forward from ~/acp_local/slab19SA/hash; HASH_SA_FAILED = exit, P2 untouched) -> next 250-boundary ckpt of slab19P2_8gpu written ->
  stops P2 (runs/slab19P2_8gpu/STOPPED; its run.sh then writes FAILED, which only ends its acp2 export watcher after the last pair) ->
  launchP2b.sh DRY + real (runs/slab19P2b_8gpu, END 39,000, tmux slab19P2b_train) -> smoke at START + 35 (smoke_check_SA.txt) -> failure:
  plain P2 as slab19P2c_8gpu (launchP2b.sh PLAIN=1) + ALERT_P2B. Second check at the first latest.pt rewrite (planner changed).
- Disarm before the switch: touch dev/slab19P2b/DISARM (uid 1001).
- Exports: acp2 tmux `slab19P2b_export_acp2` and `slab19P2c_export_acp2` (uid 1001, HOME=/var/tmp/acp2home; dev/slab19P2b/export_watch_P2b_acp2.sh
  NAME); the P2 watcher `slab19P2_export_acp2` keeps exporting P2's last pairs.
- Desktop: unit slab19P2b-scorer (scorer_D/loop_P2b.sh): merged P2 -> P2b p2 curve eval/out/slab19P2b/p2_curve.png every 10 min, stair
  metrics sa_train.md / sa_curve.png, per pair compare_P2b_<it>.md (+ probe_SA rows). slab19P2-scorer still scores P2's pairs.
  Garage-down watch (P2 36,500 / 36,750): unit slab19SA-gd -> ~/acp_local/slab19SA/gd.
- First checks after the launch: progress.log "realism gate ok ... stair alignment", train.out "[stair_align] N clips with M flights",
  "[stair_align] side starts", "[resume] ... at iteration <SW>", metrics raw/goal/stair_yaw, dbg_sa_zone > 0, p2/all/dist_p90.

### slab19P2b status 2026-12-07 21:16 UTC (supersedes the "switch armed" lines above)
- RUNNING: runs/slab19P2b_8gpu (tmux slab19P2b_train), stair alignment only (code ea900a005c684136; overhang work paused, not staged), from
  slab19P2_8gpu ckpt_038250 (P2 stopped 20:31 UTC, STOPPED file; its acp2 watcher exports pair 38,250 then ends), END 39,000.
- Restarted once at 21:14 UTC after a false smoke alarm (checker bug: NaN goal/level/<family>); see LEDGER. metrics.jsonl: the first 37 rows
  (38,251-38,287) are the stopped first start.
- Smoke: tmux slab19P2b_smoke (dev/slab19P2b/smoke2P2b.sh) -> switch.status "SMOKE OK (restart)" / fallback plain P2 as slab19P2c_8gpu +
  ALERT_P2B; second check at the first latest.pt rewrite. Expected ~21:50 UTC.
- 21:51 UTC: SMOKE OK (restart): 37 [dbg] iterations equal on ranks 0/3/7, planner sum changing, [resume] at 38,250, stair_align 844 clips /
  992 flights, stair terms live (zone 12 % of goal steps, |e| to desired 19.6 deg, |lat| 12.4 cm, stair_yaw 0.051 / stair_lat 0.019 per goal
  step), no NaN outside goal/level. 11.8 s/it -> 39,000 at ~00:10 UTC. Second check pending (first latest.pt rewrite, ~20 min).

## HOW TO RESUME (slab19P2w_8gpu, 2026-12-07 23:42 UTC; supersedes slab19P2b)
- RUNNING runs/slab19P2w_8gpu (tmux slab19P2w_train, uid 1001): from slab19P2_8gpu ckpt_036250 (planner + Adam), END 38,500, pairs every 250;
  code = dev/slab19P2b/code (ea900a005c684136, stair alignment only); flags dev/slab19P2b/flags_slab19P2w.env (= P2b's + fair wedge share).
  Launch / switch log: dev/slab19P2b/switch_slab19P2w_8gpu.status. Scripts: dev/slab19P2b/launchP2w.sh (SRC_RUN / END / FLAGS_FILE /
  FLAGS_RUN overrides), smoke2P2w.sh (RUN / FALLBACK), goP2w.sh. Smoke watcher tmux slab19P2w_smoke; fallback = slab19P2c_8gpu (P2b flags).
- slab19P2b_8gpu STOPPED at 38,812 (ckpts to 38,750); slab19P2_8gpu STOPPED at 38,250. Their acp2 export watchers end after their last pairs.
- acp2: tmux slab19P2w_export_acp2 (export_watch_P2b_acp2.sh slab19P2w_8gpu). Desktop: unit slab19P2w-scorer (loop_P2w.sh; slab19P2b-scorer stopped).
- 23:48 UTC: REPLACED by **slab19P2w2_8gpu** (same flags) from slab19P2b_8gpu ckpt_038750, END 40,500 (tmux slab19P2w2_train; smoke tmux
  slab19P2w2_smoke -> dev/slab19P2b/switch_slab19P2w2_8gpu.status; go script goP2w2.sh). slab19P2w_8gpu stopped before its first iteration.
  acp2 tmux slab19P2w2_export_acp2; desktop unit slab19P2w2-scorer (loop_P2w.sh now NM slab19P2w2_8gpu, eval/out/slab19P2w2).
- 2026-12-08 00:25 UTC: slab19P2w2 SMOKE OK (36 rows from 38,750; ranks 0/3/7 equal, planner training, stair terms live: zone 10 %, |e| 19.1 deg,
  |lat| 12.7 cm; stair_yaw 0.040 / stair_lat 0.018 per goal step), 11.1 s/it -> pair 39,000 ~01:05 UTC, END 40,500 ~05:20 UTC.
- 01:20 UTC: P2w2 at 39,055; ckpt_039000 written; pair_slab19P2w2_8gpu_039000 exporting on acp2 (planner onnx done, handover running).
- NEXT restart: stage dir **dev/slab19P2r** (CODE_TREE f3c8128b2421db27 = dev/slab19P2b/code + acp/route_seen.py cache + route_seen_cache_test.py;
  code_diff_vs_P2b.txt), launch with `STAGE_DIR=$B/dev/slab19P2r` (launchP2w.sh there). Route-seen cache file already beside the goal tiles:
  dev/slab19D/cfg/goal_tiles_v5zb_app_rs_v3c_slab19D.json.routeseen_04cb067c213f96c1.pt (1.1 GB, md5 cf93c6ec...); ACP_ROUTE_SEEN_CACHE=0 = off.

## HOW TO RESUME (slab19R_8gpu on acp8 + slab19RN_1gpu on acp2, 2026-12-08 ~06:50 UTC = 22:50 PT Dec 7)
- User 2026-12-07 22:28-23:00 PT: start from the robot model (slab19D_8gpu ckpt_036000, planner frozen), all terrains 60/40, more weight on
  NIST 4x4s / wedges / stairs, new wedge-drill and station-A1 routes, cleaner off on wedges, raw-first FH mix; "tonight ... more routes and
  training, rather than code changes" -> code = slab19D's tree 3ddce3516c45c76a UNCHANGED (my split_family / FH_RAW_FAMS patches + tests are
  parked unused in dev/slab19R/unused_code_changes/).
- Stage dir `$B/dev/slab19R` (B = /mnt/filesystem-g4/tracks/acp): code/, cfg/ (ft_s3_df_v5zb_app_rs_v3c_slab19R.json -> goal file
  goal_tiles_v5zb_app_rs_v3c_slab19R.json md5 ac1e5dfc, + derived objaudit cache), gen_drills.py (builds the goal file from slab19D's),
  derive_objaudit_R.py, route_check_R.log (ROUTES_OK, 0 fails), flags_R_over.env / flags_RN_over.env, gateR.sh (realism gate + 8-rank smoke
  in parallel -> GATER_OK / SMOKER_OK, gateR.status), launchR.sh (DRY passed), armR.sh (tmux slab19R_arm: launches when both markers exist),
  chainRN.sh (acp2 tmux slab19RN_chain: waits GATER_OK -> own realism gate -> 1-GPU 20-it smoke (smoke_check1.py) -> launches slab19RN_1gpu).
  Repo copies: models/acp/runs_code/slab19R/.
- Data: ext_app_nist kinds beams / ramp_stand / stairs relabelled nist_beams 24 / nist_ramps 18 / nist_stair_routes 30 tiles (rest ext_app_nist
  77); + nist_wedge_drills 214 tiles (turns 96 at 3 points 90/180/360 both ways, circles 31, lines 84, rectangle 3 - the rectangle mostly fails
  the 0.20 m wall clearance at the x 6.09 / x 3.65 panels), + nist_station1 120 (3 starts x left/right turn at A1 x 10 levels x 2 jitters).
  PNG eval/out/slab19R/new_wedge_routes.png.
- Cleaner: FH mix raw 0.6 / clean 0.3 / script 0.1 applies only to ACP_SLAB_JITTER_FAMS (slab19.py src_fam); wedge families ext_wedges,
  ext_wedge_field, ext_rs_wedges, nist_ramps, nist_wedge_drills are not listed -> raw targets only. Open: ext_app_nist tours that cross the
  wedges still get the 0.3 clean share.
- Runs: slab19R_8gpu (tmux slab19R_train, 96k envs, END 39,000, weights 309 units), slab19RN_1gpu (acp2 tmux slab19RN_train, 12k envs, END
  39,000, NIST-only weights 32 units). Exports every 500 on node acp (tmux slab19R_export / slab19RN_export, export_watch_R.sh). Evals: node acp
  tmux evalR (node_R.sh slab19R_8gpu R: NIST r3 150 fixed/vary/padall, extended routes, wedge panel 20, sway) and acpc tmux evalRN (same for RN;
  acpc has no extended_v5 tree, its routes step fails). Results: <eval tree>/eval/out/p2_nist150/STATUS lines "R ..." / "RN ...", sway_R.txt.
  Red flags vs D 36,000: wedge/stair failures doubling, foot lift (swing_p50) > 10 cm.
