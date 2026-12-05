# ACP third line: gaitall_1gpu (run C, node "acp3", 1x RTX PRO 6000 Blackwell 96 GB)

User, 2026-12-03: "train same as B, but on our full terrain map tiles with all families excluding - stepping stones, loose debris and
gauntlet. get that node ready." Then (relayed by the coordinator): "lets return to the stage 3 settings on the C node" and "lets do
adaptive then". Node details only in the git-ignored `agentic/config/nodes.local.json`; `bash agentic/scripts/node_addr.sh acp3`.
Phase status: PREPARE only (build, audit, test). Nothing launched. Nothing committed.

## What C is
C = run B (`agentic/state/acp2.md`, `$T/runs/gait2_1gpu`, T = /mnt/filesystem-g4/tracks/acp) with four changes:
1. **Goal families**: goal tiles `goal_tiles_v5zb.json` (= v5z + ext_beam_pile; the 19 shared families' 5,683 tiles are identical,
   `hmap_ext_v5zb*_40mm.npz` byte-identical to v5z's), all 20 families weight 1 (`build/gaitall_block.env`). B trained 7.
2. **Stride fix** `dev/metrics_v2/patch_stride_smax.py`, `ACP_GAIT_SMAX=1.0` (changes the stride reward of outlier envs only).
3. **metrics_v2** `dev/metrics_v2/patch_metrics_v2.py` (metrics only; old keys overlift/share, excess_mean, cost_per_swing, flat_share renamed).
4. **Learning settings = stage 3** (Table S6, train.py line 178) instead of B's fine-tune limits (`build/stage3_block.env`): target KL 0.01,
   entropy 0.002, policy clip 0.2 (CLIP), actor LR adaptive x1.5 / 1.5 on KL vs target, bounds 1e-5..1e-2 (`ft_lr_max or 1e-2`), start
   1e-4 (new flag `ACP_FT_LR0=1e-4 ACP_FT_LR0_IT=31000`, applied only when the resume iteration is 31,000; ckpt_031000 carries 2.5e-5;
   patch `build/patch_lr0.py`, default off), no std ceiling (ACP_FT_STD_CAP=0, no STD_MULT*), no anchor (W 0, CKPT unset), planner LR as B
   (ACP_FT_PLR0 1e-4, ramp finished). The effective values are computed from train.py's own lines by `acp/gaitall_ft_effective.py`
   (test line `ft_effective`, must print STAGE3_SETTINGS yes).
Everything else as B: overlift W 3 / M 0.10, stride (ramp-aware level rule) + PQ_SHORT, arm swing W 4, arm weights 3/3/2, no harvest
(33 original sets), start ckpt_031000, 12,000 envs, goal share 0.5, END 36,000.
Fallback `flags_gaitall_gentle.env` = B's gentle (s3_ft1 limits, B's std ceilings) + the family block + SMAX, WITHOUT the stage-3 block.

## Families (goal tiles; full map = goal_tiles_v5 / v5s / v5tall, 23 families)
Kept (20, tiles in v5zb): stairs_up 240, stairs_down 240, logs 240, corridor 240, blocks 120, flat_turns 120, ext_single_beams 278,
ext_beam_fields 243, ext_blocks 142, ext_wedges 400, ext_tight_spots 74, ext_log_corridors 102, ext_homes 89, ext_street_front 233,
ext_stairs 657, ext_nosed_stairs 230, ext_wedge_field 240, ext_beam_pile 480, ext_real_stairs 984, ext_slopes 811 (total 6,163; see
tests `envs per family` for the exact env counts; equal weights -> 6,000 goal envs / 20 = 300 each, 5 %).
Excluded (3, the user's names, not in v5zb at all): ext_stepping_stones 336, ext_loose_debris 618, ext_gauntlet 716 (counts from goal_tiles_v5.json).
Mapping notes: beam pile is NOT one of the three (user 2026-11-30 called beam pile + gauntlet "scattered"; 2026-12-01 "i like the beam pile.
Add beam pile back"), so it is IN. Left out pending the coordinator: `logs_sq` (240 tiles, only in goal_tiles_v5s_lsq.json, a training-only
square-log family of the s3_all8 run, not part of the extended map) and the wall-station routes (built, never in a goal-tile file). The four
families paused on 2026-12-01 (ext_homes, ext_street_front, ext_tight_spots, corridor; "TEMPORARY") are back at weight 1 as the brief says.

## Reference coverage (no harvest), from docs/findings/ARMS_FLAT_STEPS_20261203.md E4
No non-harvested crossing reference: ext_wedges, ext_wedge_field, ext_homes, ext_street_front, ext_tight_spots; ext_beam_pile (no pile set;
nearest the terrain-park 4x4 sets); ext_nosed_stairs only partly (stair sets without nosing). Covered: blocks / ext_blocks, logs /
ext_single_beams / ext_beam_fields / ext_log_corridors, stairs_up / ext_stairs / ext_real_stairs, stairs_down, ext_slopes; corridor /
flat_turns by the flat walking sets. Nothing invented.

## Run folder `$T/runs/gaitall_1gpu/`
- `build/setup_gaitall_run.sh` (rebuilds code, cfg, flags, scripts from B; refuses if latest.pt exists), `build/patch_window_watch.py`,
  `build/patch_lr0.py`, `build/gaitall_family_smoke.py`, `build/gaitall_ft_effective.py` (copied into code/acp by setup).
- `code/` = gait2_1gpu/code + smax + metrics_v2 + lr0 + the two new test modules; `cfg/ft_s3_df_v5zb_nh.json`.
- `flags_gaitall.env` = B's flags_gait2.env (paths renamed) + gaitall_block + stage3_block; `flags_gaitall_gentle.env`.
- `run.sh`, `export_watch.sh` (pairs `pair_gaitall_1gpu_<it>`), `fix31_watch.sh` + `fix31_window.py`: window lines per 500 its with success /
  fall / in-place, per-family [success, level], overlift (metrics_v2: all graded + crossings), gait (stride p50 / p90 / > 1 m share), learning
  (lr first / mean / last, kl mean, action std). With F31_BASE_SELF=1 (launch sets it) all rollback bases come from C's own first window
  (B's base `base_frozen_031000_runB_families.json` was measured on 7 families); window 1 judged only by the stall rule.
- `launch_gaitall.sh` (run ON acp3): refuses unless tests all green (incl. realism gate rc=0, family smoke rc=0, STAGE3_SETTINGS yes),
  `build/ACP3_PARITY_OK`, GPU free, no acp.train, no gaitall tmux, no latest.pt.
- Desktop eval `eval/out/gaitall_watch/watch_gaitall.sh` (worktree funny-edison-4f12a2, like B's): all 305 courses of
  routes_plan_20261201.json (14 extended types incl. beam_pile, wedges, wedge_field, slopes, homes, street_front, tight_spots), per-type
  table `.table.md`; NOT started. The six v1/v2 families have no route plan on extended_v5.

## Early check, first hour after launch (coordinator 2026-12-03, from the s3_v2 logs)
lr 5e-5 to 7.6e-5, kl 0.012-0.015, action std about 0.22 (window "learning" line; train.out `[ft]` line shows lr_max off, std_cap False,
anchor_w 0 and `[ft] actor lr at the start 2.50e-05 -> 1.00e-04`).

## Checks (results)
See "HOW TO RESUME" for where; filled at each report.

## Decisions log
- 2026-12-03: v5zb chosen as "the full map": it is the only goal-tile file with every family except the three excluded (v5 / v5s / v5tall
  carry the three and pre-date the phantom-riser fix, data v5z). Beam pile in (above).
- 2026-12-03: rollback bases from C's own first window (F31_BASE_SELF=1): B's base was from 7 families.
- 2026-12-03: start LR via new default-off flag ACP_FT_LR0 (the checkpoint carries 2.5e-5; the coordinator asked for start 1e-4).
- 2026-12-03: tests and the parity smoke run on acp3's CPU / GPU (keeps node acp's CPU free for run A).
- 2026-12-03 (user): turn-station stalls fixed in a continuation run `gaitall_tg_1gpu` (ACP_TURN_GATE=1); start checkpoint: user chose 32,500, then 34,000 (best on
  the apparatus); plus ACP_STABLE_MULT=0 (user, from E1 data). END raised 36,000 -> 40,000 (ours: C's END would leave ~3,500 its; the plateau
  stop rule governs). Plateau stop rule stays valid; rollback / stop bases = the new run's own first window (F31_BASE_SELF=1).

## Run C-tg: gaitall_tg_1gpu (2026-12-03, turn-station gate)
Why: docs/findings/C_TURNS_STANDING_33000.md - a training station advanced after 1 s in the 0.2 m disc with no heading check (env.py
1229-1232), so in-place turns were never finished; the eval stops 20-44 deg short and stands until "stalled".
Patch (`$T/runs/gaitall_tg_1gpu/build/patch_turn_gate.py`, insert-only `# POOL>` blocks in acp/env.py; `acp/turn_gate.py`, default off):
ACP_TURN_GATE=1 DEG 15 TMAX 8: at a non-final station (not a pad phase) (1) the 1 s hold counts only while faced within 15 deg (eval 20);
(2) move2goal's in-disc pay and standatgoal are paid only within the gate; (3) 8 s after first entering that station's disc without
advancing, the episode terminates as a failure (no bootstrap; eval "stalled"), counted in info goal_turn_tmo, NOT in goal_fall / per-family
falls. Pass-through and final waypoints unchanged.
Reward per second at a turn station (C flags, acp/turn_gate_rps.py; mult 1): stand 30 deg short 45.0 -> 5.0 (turn_lead only), turning
0.6 rad/s 60.5 -> 20.5 (turn_prog 15 + lead 5 + alt 1 - drift 0.5), facing 59.7 -> 59.7. Before, standing short paid 75 % of facing
indefinitely and the station advanced anyway.
Flags = C's flags_gaitall.env + ACP_TURN_GATE=1 DEG 15 TMAX 8 + ACP_STABLE_MULT=0 (+ walklog / probe paths to the new folder). Gentle
fallback = C's gentle + the same. STABLE_MULT=0 confirmed in code: mult = ones unless NT.STABLE_MULT; only weight-0 dbg_ flat-speed
diagnostics disappear.
Tests (`build/run_tests_tg.sh` -> `build/tests_summary_tg.txt`): see report; smoke from ckpt_032500 (build/test_ckpt.pt; the summary header's
"smoke ckpt" hash is stale, it was 34,000 when the file was written).
Backup: `$T/backups/gaitall_1gpu_20261203/` ckpt_032500 (a47fe3e2), ckpt_034000 (91f8a730), ckpt_034250 (df36bfb2), latest.pt (cf7d727f, differs from 34,250),
approach_state.json / zone_state.json (C's at stop, 34,370, also used for the 32,500 start), SHA256SUMS.

## HOW TO RESUME (2026-12-03 ~14:50 UTC)
- C (gaitall_1gpu) stopped by the stop rule 14:38 UTC (coordinator); its export watcher left running.
- START = ckpt_034000 (user, 2026-12-03 ~14:50 UTC; apparatus fixed / pad / vary 45 / 41 / 41 of 50 vs 32,500's 43 / 30 / 37).
  acp3 tmux `tg_autolaunch` waits for DONE_tests, then `START_IT=34000 bash launch_tg.sh` -> build/launch_tg.out (rc= line).
- gait100 watcher (tmux gaitall_tg_gait100, gait100_watch.py; user's concern "the shuffle may be harder to unlearn from 34,000"): "g100:"
  lines per 100 its (level short-step share, touchdowns/s) and EARLY GATE 34,500 (EARLY_GATE_34500.json): PASS = short share < C's
  33,500-34,000 value 0.738 AND cadence < 3.86 /s (verified against C's metrics.jsonl; C 33,900-34,000: 0.733 / 3.84). Report only.
- acp3 tmux `tg_tests` (build/run_tests_tg.sh -> DONE_tests). Launch = `START_IT=<34000|32500> bash launch_tg.sh` (refuses on any red
  test; copies the start from the backup, checks its sha256). After launch: tmux gaitall_tg_train / gaitall_tg_export (pairs
  `pair_gaitall_tg_1gpu_<it>` > START_IT) / gaitall_tg_watch (fix31_watch, F31_BASE_SELF=1, plateau counter, rollback to ckpt_<START_IT> with the
  gentle flags). Logs: $T/runs/gaitall_tg_1gpu/{progress.log,train.out,hb.json}.
- Launch: `ssh <acp3> 'START_IT=<it> bash /mnt/filesystem-g4/tracks/acp/runs/gaitall_tg_1gpu/launch_tg.sh'`.
- Desktop eval: repoint eval/out/gaitall_watch/watch_gaitall.sh pairs from `pair_gaitall_1gpu_` to `pair_gaitall_tg_1gpu_` (coordinator).
- Next check: first window 32,500-33,000 (f31w lines); turn-station time-outs (train.out / TB goal_turn_tmo) should fall; eval turn routes.

## Run C_app: C_app_1gpu (2026-12-03, user: "Apparatus fine-tune - do this")
From C_tg ckpt_035250 (sha b3dc558993ef), END 40,000, node acp3. Flags = C_tg flags_used.txt; `build/flags_diff_vs_C_tg.txt` shows only
ACP_GOAL_FAM_W and the walklog / probe paths as differences. ACP_GOAL_FAM_W: the 20 v5zb families at 2 each and ext_app_ours / ext_app_nist at 8 each, so 16 of 56 pattern
turns (28.6 % of goal envs) are apparatus. Data `cfg/ft_s3_df_v5zb_app.json` (goal 4f34ea53, apparatus hmaps), **wall_slots 512 -> 768**.
Code = C_tg code plus `tools/audit_objects.py` from dev/app_tiles_gate. run.sh exports SIM_REALISM_OVERRIDE=v_max_cap_mps=0, the same stated override C_tg
ran with, so that a watcher rollback carries it.
What went wrong at launch (fixed at the cause):
1. 21:58 UTC: the gate refused v_max_cap (run 0, config 0.5). C_tg had passed with the override, so I put the same override into run.sh.
2. 21:59 UTC: the gate passed, but the trainer refused at data load: tile ext_app_ours_L5_v0_r00 has 577 solids within 2 m of its route and wall_slots was 512.
   The apparatus tiles hold up to 765 solids, all within 2 m. The stamp audit (audit_solid, 1 m rule) had passed them at 512.
   Fix: wall_slots 768 in the node data cfg and the run cfg (old cfg kept as *.prev_ws512). `eval/tools/audit_app_tiles.py` now uses APP_WALL_SLOTS (default 768)
   and counts a tile with more solids than slots as dropped. Re-run: 0/0/0/0, goal sha unchanged. New stamp on the node; old stamp kept as *.prev_ws512; goal audit caches moved to
   data/goals/_old_audit_cache_20261203_ws512. GPU memory 32.8 GB at 768 slots, fps about 32-36k.
First it: `it 35260 fps 35901 rew 0.5291 ... kl 0.0163 lr 7.6e-05 std 0.301` (about 22:34 UTC). By it 35,272: 493 goal episodes had ended, 51 of them apparatus (ours 31, nist 20).
That is 10 % of ended episodes against 28.6 % of envs; apparatus routes are long, so they end less often. Watch goal/episodes/ext_app_* in metrics.jsonl.

**2026-12-04: C_app_1gpu stopped at 36,180 and not resumed** (it trained on apparatus tiles whose planner map had slabs on the wedge ramps). Successor C_app2_1gpu (fresh from C_tg 35,250 with the fixed map) is prepared but NOT launched (user: apparatus run paused for the main run); see agentic/state/apparatus_tiles.md and LEDGER row 65-Capp2. C_app folder and checkpoints are kept.

## HOW TO RESUME (2026-12-03 22:36 UTC)
- acp3 runs C_app_1gpu, launched 21:59 UTC by `$T/runs/C_app_1gpu/launch_capp.sh` (build script in build/). Training started about 22:34 UTC, after the gate.
  tmux sessions: C_app_train (run.sh, END 40000), C_app_export (pairs `pair_C_app_1gpu_<it>`, every 500th after 35,250), C_app_watch (fix31_watch,
  F31_BASE_SELF=1, fallback flags_C_app_gentle.env), C_app_gait100 (g100 lines; reference C_tg 34,750-35,250 short share 0.798, cadence 3.61 /s).
  Logs: progress.log, train.out, gate.log, hb.json, metrics.jsonl (per family: goal/*/ext_app_ours|nist).
- Evals: on the desktop, systemd --user unit `eval-capp-watch` (eval/out/C_app_watch/watch_C_app.sh: 161 routes plus 144 extra routes per 500th pair, table.txt /
  table_extra.txt). eval-camp2-watch was stopped 22:00 UTC; its only pair, 35,500, was scored. On acp2, tmux `appCapp` = evalkit_C/score_Capp.sh 6
  (ours_v2 fixed / vary / pad, 50 seeds, out eval/apparatus_C/C_app_<it>_<v>). The first pair is 35,500.
- Next checks: f31w first window (35,750), the g100 early gate at 35,750, eval of 35,500 (routes and apparatus), and the apparatus level and success per family.
- C_tg (gaitall_tg_1gpu) is stopped (18:56 UTC, for C_amp). Its checkpoints are kept.
