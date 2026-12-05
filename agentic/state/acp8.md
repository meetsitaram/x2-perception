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
