# exp_culprit: which change grows the shuffle / high swings / top landings / still arms (2026-12-03)

User 2026-12-03: "Try some experiments and figure out what is the culprit. You can use the free node for any of these runs if needed."
Design: docs/findings/REWARD_REVIEW_20261203.md section 4 (E0-E5) + E6 (coordinator, arms). Base = run C (gaitall_1gpu) exactly: its code
(tree d19d5f6d14132f54), flags_gaitall.env, cfg ft_s3_df_v5zb_nh_ns.json, 20 families, stage-3 learning settings, seed 0, start ckpt_031000,
12,000 envs. One change per experiment, 31,000 -> 31,500 (FIX_END default 31500 in each run.sh). CONTROL = C's own 31,500 checkpoint and evals
(not rerun). Node acp only (run A's folder untouched; B/C untouched). Nothing committed.

## E0 (CPU, done 2026-12-03 ~13:00 UTC; section 5 of the review doc, eval/out/exp_culprit/E0_summary.txt, raw in $T/runs/exp_e0_cpu)
- Shuffle: STABLE_MULT pays it. Flat walking s 0.23 (31,000) -> 0.58 (C 31,500) / 0.67 (A 32,500); multiplier 0.62 -> 0.79 / 0.83;
  move2goal +9.4 / s (5.5-6.8 of it the multiplier). Net the shuffle earns +10.8 / s (C), +8.8 / s (A). gait_stride + arm terms pay the
  normal gait only 1.1-2.1 / s more. Planner walk score does NOT favour the shuffle (stab part equal, giant ~0).
- High swings: pooled they pay less per second (+4.6 vs +12.2 / s); face_contact_any_phase pays them more (-9.0 vs -12.4 / s; in A -8.4 vs
  -17.2), clearance +0.8, in_place +0.4; overlift -2.2 and lost move2goal -6.7 against. Caveat: only 2-8 % of training-env crossings exceed
  10 cm (route eval 30-55 %). Arm-term split still vs swinging arms (coordinator ask) not in E0: E6 tests ARM_STYLE directly.
- Effect on the order: E1 (STABLE_MULT) stays first; E3 (face contact) is the high-swing suspect but stays last (diagnostic only, user rule).

## Experiments (node queue $T/runs/exp_queue, T=/mnt/filesystem-g4/tracks/acp)
| id | change (only diff of flags_used vs C) | envs | folder |
|---|---|---|---|
| E1 | ACP_STABLE_MULT=0 | 12,000 | runs/exp_E1_1gpu |
| E6 | ACP_ARM_STYLE=0 (ARM_SWING etc. kept) | 12,000 | runs/exp_E6_1gpu |
| E2 | ACP_POOL_QV2=0 ACP_PQ3_FHW=0 (one switch, review's definition) | 12,000 | runs/exp_E2_1gpu |
| E5 | none: C at 36,000 envs (this IS the 36,000 control; compared to C at 12,000). Memory: C uses 31.8 GB at 12,000 -> 36,000 may not fit 96 GB; OOM = FAILED, queue goes on | 36,000 | runs/exp_E5_1gpu |
| E4 | ACP_DR2=0 | 12,000 | runs/exp_E4_1gpu |
| E3 | ACP_APPROACH_W adds face_contact_any_phase 0. DIAGNOSTIC ONLY (user rule 2026-12-03: face contacts above overlift); never in a real run | 12,000 | runs/exp_E3_1gpu |

Order on the GPU: E1, E6, E2, E5, E4, E3 (order.txt; E6 placed second, after E1 and before E3, coordinator 2026-12-03).
Expected (UTC, 2026-12-03/04; C took 84 min for 31,000-31,500 incl. start): prep phase ends ~14:00-14:30; E1 ~15:45, E6 ~17:10, E2 ~18:35,
E5 ~21:30-23:00 (3x samples per iteration), E4 ~00:30, E3 ~02:00 (12-04). Each desktop eval ~45-60 min after its export, one at a time with A/B/C's watchers.

## Checks per experiment (setup_exp.sh -> runs/exp_<ID>_1gpu/build/prep.txt, PREP_OK / PREP_FAIL)
1 code tree == C's d19d5f6d14132f54; 2a C's flags computed in a clean env == C's flags_used.txt; 2b flags diff vs C == exactly the change
(flags_diff.txt); 3 run.sh differs only in dir / END 31500 / flags file / envs; 4 CPU smoke gaitall_family_smoke 120 steps x 40 envs (SUMMARY,
no Traceback). Once for the shared code: flags-off hash (gait2 flags_parity.env, cfg v5z, 60 steps) must be 0f9d91db4362 (exp_queue/HASH_OK).
run.sh itself runs the realism gate and refuses a busy GPU. E1/E6/E2 passed checks 1-3 at 13:08; smokes and E5/E4/E3 prep running.

## Evals (desktop)
Transient unit `exp-culprit-watch` (eval/out/exp_culprit/watch_exp.sh, MemoryMax 24G, shared CPU lock eval/out/cpu_eval.lock): per exp
the 161 routes (same as A/B/C), strict_clean, flat_gait; window json from the node. Table eval/out/exp_culprit/table.txt (build_table.py;
control row filled: C 31,500 stride 0.157 m, 4.17/s, swing 0.042, pitch 0.53, roll 0.163; >10 cm 0.220, >20 cm 0.021, top/cross 1.41;
strikes/cross 0.0076, success 0.690, fall 0.313; routes 140). Fixed-level 5090 eval skipped (queue long).

## Log
- 2026-12-03 13:07 UTC: queue started on node acp (tmux exp_queue); 13:10 desktop watcher started. Fix during start: run.sh check allowed
  only 2 changed lines (E5 changes 3), set to 3 before E5's prep ran.

## 2026-12-03 16:41 UTC: queue bug found and fixed (what went wrong)
- Cause: queue.sh `status()` set `D` (loop over experiments.txt) without `local`, and phase 2 called `status` after computing `D`, so every
  pick ran `$D/run.sh` of the LAST experiments.txt line. Before 15:37 that was E3: the "E6" slot 15:13-16:29 actually trained E3 in
  exp_E3_1gpu with E3's own flags (valid E3 run; pair_exp_E3_1gpu_031500 exported). After the coordinator appended E7 (15:37) the last line
  was E7: at 16:29 E2/E7/E5/E4/E3 all ran exp_E7_1gpu/run.sh and hit E7's realism refusal (v_max_cap 0 without override). E1 ran by hand: unaffected.
  The E7 prep itself overwrote nothing shared.
- Fix: `local id envs kv D st` in status(); guard before each run (run.sh must hold `T=$R/exp_<ID>_1gpu;`) plus a "runs in" log line
  (backup queue.sh.pre_fix1629). Markers relabelled: E6.DONE -> _failed_1629/E6.DONE.was_really_E3, new E3.DONE; failed markers and
  QUEUE_DONE -> $Q/_failed_1629/; E7's attempt (latest.pt, FAILED, .started, gate.log, progress.log, flags_used) -> exp_E7_1gpu/_failed_1629/.
- E7 only: `SIM_REALISM_OVERRIDE=v_max_cap_mps=0` appended to exp_E7_1gpu/flags_exp.env (release speed rule, user-approved, same as C);
  gate tested on CPU (rc 0, override recorded), live gate ok 16:41:20, written to its launch_flags.txt. No experiment's ACP_/X2_ change touched.
- Restarted 16:41:15 UTC; E7 START 16:41:16. Order E7 E2 E6 E5 E4 (E3 done). E6 (arms) has NOT run yet.
- Desktop watcher restarted 16:42:59 with ids E1 E3 E7 E2 E6 E5 E4 (scored.txt reset to E1; backups *.pre_fix1629); E3 pair copied, scoring.
  Note: E3's export logged "pair_eval for obs_check_pair FAILED (pair published without it)".

## HOW TO RESUME (2026-12-03 16:45 UTC)
- Node acp: `tmux exp_queue` runs `$T/runs/exp_queue/queue.sh`. Read `$T/runs/exp_queue/status.txt` (one line per exp) and `progress.log`
  (START / "runs in <dir>" / STOP lines). Markers `<ID>.DONE` / `<ID>.FAILED`, `QUEUE_DONE`; `HASH_OK`; per-exp `build/prep.txt`.
  Reorder: edit `order.txt` (re-read before each pick). Stop after the current exp: `touch $T/runs/exp_queue/STOP`.
- Running: E7 from 16:41 UTC (~75 min, ends ~17:57), then E2 (~19:15), E6 (~20:30), E5 36,000 envs (FAILED marker if OOM), E4 (~22:00+).
- Each START must be followed by "<ID> runs in .../exp_<ID>_1gpu" and that folder's own progress.log; anything else = stop the queue.
- Desktop: `systemctl --user status exp-culprit-watch`; `eval/out/exp_culprit/watch.log`, `table.txt`; `WATCH_DONE` at the end.
- If the queue died: `tmux new -d -s exp_queue "bash $T/runs/exp_queue/queue.sh > $T/runs/exp_queue/queue.out 2>&1"` (an interrupted
  run's folder has latest.pt and .started: move them aside, never delete, before it can rerun).
- Next phase (analysis agent): when table.txt has E1, E3, E7, E2 (~20:00 UTC), compare each row with C; verdict per habit; then E6/E5/E4.
