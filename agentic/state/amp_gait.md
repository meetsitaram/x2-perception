# AMP style reward for ACP (build + test phase, 2026-12-03)

Design and numbers: `docs/findings/AMP_GAIT_DESIGN_20261203.md`. Everything below is on node acp under
T=/mnt/filesystem-g4/tracks/acp; nothing committed; not launched; running runs untouched (C on acp3, E7 on acp, E2 on acp2).

## What exists
- `$T/dev/amp_gait/code` = C's code (`$T/runs/gaitall_tg_1gpu/code`, copy in `base/`) + `patch_amp.py` (env.py 5 hooks, train.py 4,
  next_terms.py 1 = ACP_SPEED_BAND_VHI, zones.py 1 + pool.py 2 = ACP_PQ_STYLE) + `acp/amp.py`, `acp/amp_test.py`, `acp/amp_sim_smoke.py`,
  `acp/pq_style_test.py`. Copies of the new files at the top of `$T/dev/amp_gait/`. `code_old_*` = superseded build (delete at will).
- Reference: `$T/data/amp_ref/x2_relaxed_walk.pkl` (BONES-SEED A057, X2, 50 fps; sha256 53b1339d...) and `x2_ultra_relaxed_walk_forward_v1.pkl`
  (same walk with rests, 30 fps). Never in the repo.
- Flags for the next C restart: `$T/dev/amp_gait/flags_next_amp.env` (C flags + speed band no cap + VHI 0.25 + PQ_SHORT + stride 40 +
  AMP at the launch weight + PQ_STYLE; see the design doc section 5/6 for the values and the planner-weight conflict).
- Tests: `run_tests_amp.sh` (unit + C suites, hashes, collect smokes, family smoke, realism gate) -> `tests_summary_amp.txt`, `tlog/`,
  `DONE_tests` / `FAILED_tests`. Smoke over checkpoints: `run_smoke_amp.sh` -> `smoke/disc.json`, `smoke/table.md`, `smoke/DONE`.
- Watcher for the run: `amp100_watch.py RUN REF_RUN START_IT` (lines "amp100:" in RUN/progress.log, RUN/amp100.jsonl).

## Not built (open) - superseded 18:55: built, see the last HOW TO RESUME
- Planner learning proof (coordinator item 2, 2026-12-03 late): per window (a) share of planner training samples from walks with mean D
  above a threshold, (b) planned level stride from planned footholds (as probe_stride.py), (c) executed level stride; (b)+(c) in the
  watcher with an early check at +500. Owner: next build agent. Inputs: env.zones.pq_step last two columns hold style sum / count per
  walk when ACP_PQ_STYLE=1; Recorder p2 carries them into the pool.

## (superseded 18:55) HOW TO RESUME
- 2026-12-03 18:40 UTC: built; unit tests and C's suites pass on the patched tree. Running on acp, CPU only: tmux `amp_tests`
  (run_tests_amp.sh, quick pass SMOKET=100) then tmux `amp_smoke` (run_smoke_amp.sh, 5 checkpoints x 1,000 steps, D smoke, table,
  planner ranking). Markers: `$T/dev/amp_gait/DONE_tests|FAILED_tests`, `smoke/DONE|FAILED`, `smoke/DONE_pq`. No watcher on our side.
- Next check (next build agent, after about 2-3 h): read tests_summary_amp.txt (hash lines must say identical=yes), smoke/table.md
  (sweet-spot W*, reference high, 34,000 low, 31,000 / 21,000 / release between), smoke/pq_rank.md; fill section 4 of the design doc;
  set ACP_AMP_W in flags_next_amp.env (2W) and the PQ weights (option b recommended); re-run run_tests_amp.sh on the final tree
  (full SMOKET); then build the planner learning proof (Not built, above). Launch = a separate launch agent with C's restart.

## Coordinator note 2026-12-03 ~19:15 UTC (user decisions)
- Planner walk-cost weights (user: "go with recommendations"): ACP_PQ_SHORT_W 0.5 (set in flags_next_amp.env), ACP_PQ_STYLE_W 0.3 (set), strike weight 1.0 (was 0.5): NOT yet settable, since PQ_W in code/acp/pool.py is hard-coded; the next agent adds ACP_PQ_STRIKE_W (default 0.5) and sets 1.0 in the flags, then re-runs the tests on the final tree.
- ACP_SPEED_BAND_VHI back to 0.3 (the user agreed; reference steady pace 0.60 m/s).
- Still to build: the planned- vs executed-stride learning proof (window watcher), then the final test pass; launch on the user's go.

## 2026-12-03 18:40-18:55 UTC build agent (time cut; user "see if you can cut down time", "one single tile")
- Smoke: old serial amp_smoke (a waiting loop) stopped; quick test pass stopped after its hashes (all identical=yes on the pre-strike tree;
  its "recorded=0f9d91db4362 match=NO" is old and also fails for C's own code). New `run_smoke_par.sh` (tmux amp_smoke_par): CORRIDOR ONLY
  (same seed 0 for every checkpoint), 5 collects concurrently x 2 threads (21,000 / release 23,000 / 31,000 / C 34,000 / C_tg 34,500), then
  disc, table, planner ranking -> `$T/dev/amp_gait/sc/smoke/{table.md,disc.json,pq_rank.md,DONE,DONE_pq}`, logs `sc/tlog/`.
- Strike weight flag: pool.py PQ_W strike = ACP_PQ_STRIKE_W (default 0.5 = C); flags_next_amp.env ACP_PQ_STRIKE_W=1.0 (also in patch_amp.py).
  New `acp/pq_rank_test.py` (recorded corridor walks from sc/smoke): 21k-like >= 2 buckets above each shuffle; clean short-step above long
  step + strike (FAILS at strike 0.5, passes at 1.0 on placeholder numbers); flag default check.
- Learning proof (`patch_amp_learn.py`, active only with ACP_PQ_STYLE=1, bookkeeping only): walk style per replay slot; train logs
  amp/pool_style_hi_share (sampling probability on walks with style > ACP_AMP_POOL_THR 0.3), amp/pool_style_mean, amp/pool_style_known.
- Guard (`acp/amp_guard.py` + `patch_amp_guard.py`, ACP_AMP_GUARD=1 set in flags_next_amp.env, G weight 0 = metrics only): torso roll /
  tilt (mean, share above edges -> p95), tilt rate, pelvis sideways speed (STABLE_MULT's quantities), level touchdowns: executed stride,
  planned stride (planner target at lift-off, as probe_stride.py), steps > 0.55 m, stride bins -> p95.
- Watcher `amp100_watch.py` (+ copy in the run folder at launch): per 100 its "learn ..." line, GUARD_ALERT (> 1.5 x C_tg = the run's
  first 50 its at AMP weight 0), STEP_ALERT (level stride p95 > 1.15 x AMP_REF_P95, default 0.83 m = reference p90, stand-in until the
  reference p95 is computed), EARLY_GATE +500 (pool style up, executed stride up, no alerts -> PASS else CHECK). Tested: amp_guard_test.
- Big-step check (user rule: nothing bigger than the relaxed walk on floors / ramps): (a) gait_stride saturates at HI 0.40 m (smoothstep,
  no pay above), below the reference p50 0.785 m: no push past it; (b) AMP pays for being indistinguishable from the reference windows,
  not for exceeding them; (c) the 0.55 m weight-0 giant rule (zones PQ3) applies only at graded crossings (faces), NOT on plain floors
  or ramps; there the walk score's giant part (0.25 per step > 0.55 m and > 1.3 x median) ranks such walks down. No term pays longer
  steps, so no cap added; the watcher's STEP_ALERT and giant100 cover it.
- Final tests: `run_tests_final.sh` (tmux amp_final) -> tests_final.txt, tlogf/, TESTS_GREEN (tree + flags hash) / TESTS_RED. Shortened:
  family smoke on corridor + ext_single_beams only (its 2 family-coverage checks are excluded by design; family mix = C's, unchanged).
- Launch: `launch_C_amp.sh` (run on acp3 after C_tg's trainer is stopped, on the user's go): refuses unless TESTS_GREEN matches the
  current code and flags hashes, tests_final has no failure, sc/smoke/DONE, GPU free, no acp.train, no C_amp_* tmux, runs/C_amp_1gpu new.
  Start = newest gaitall_tg checkpoint; pool starts empty; END 40000 (AMP_END); fallback flags = AMP W 13. Refusal path tested.

## (superseded 20:50) HOW TO RESUME
- Running on acp (CPU 12-23 only): tmux amp_smoke_par (corridor smoke; ETA DONE about 19:40 UTC), tmux amp_final (final tests: unit
  tests now, waits for sc/smoke/DONE_pq, then hashes + family smoke + realism gate; ETA TESTS_GREEN about 20:15 UTC), tmux amp_qstop
  (exits by itself). Experiment queue (exp_queue) untouched.
- Next check (~20:15 UTC): `cat $T/dev/amp_gait/tests_final.txt`, `ls $T/dev/amp_gait/TESTS_*`, `cat sc/smoke/table.md sc/smoke/pq_rank.md`.
  Then: fill section 4 of docs/findings/AMP_GAIT_DESIGN_20261203.md with the D table; if the sweet spot W* says ACP_AMP_W != 26, change
  flags_next_amp.env and RE-RUN run_tests_final.sh (the launch script refuses on a changed flags hash). Compute the reference's level
  stride p95 and set AMP_REF_P95 in launch_C_amp.sh's amp100 line if it differs from 0.83.
- Launch = `bash $T/dev/amp_gait/launch_C_amp.sh` on acp3 after stopping C_tg, on the user's go only.

## 2026-12-03 20:20-20:50 UTC: C_amp stopped, C_amp2 launched (user: "We need to fix the shuffle")
- What went wrong in C_amp: route eval at 35,500 93/156 (C_tg 144-148), extra 95/144; stalls 22 vs 2, falls 15 vs 9; style 0.27 -> 0.07,
  giant100 1.08-1.53 vs 0.54. Stopped by the stop rule at 35,810. Also found: C_amp's flags pointed ACP_POOL_WALKLOG / PROBE_DIR at
  gaitall_tg_1gpu (C_amp appended its walks to C_tg's walks.jsonl, bookkeeping only); C_amp2 writes its own ($N/walks.jsonl, $N/probe).
- Change (user): flags_next_amp.env ACP_AMP_W 26 -> 6.5 (same ramp FROM 50 / RAMP 200), ACP_PQ_SHORT_W 0.5 -> 1.0 (backup
  flags_next_amp.env.pre_camp2). Everything else as C_amp.
- pq_rank_test (new weights): ALL PASS. 21k-like Q 0.575 bucket 2; shuffle tg_34500 Q 1.143 bucket 4, 34000 Q 1.193 bucket 4 (2 buckets);
  clean short-step bucket 4 above long + strike bucket 6. Log tlog2/pq_rank_camp2.log.
- Final tests (run_tests_final.sh, old record kept as tests_final_C_amp.txt / tlogf_C_amp): TESTS_GREEN 20:41 (code 098372764f13, flags
  6c0e749f58d2); hashes identical, family smoke rc 0 (guard non-zero), realism gate ok.
- Launch: launch_C_amp2.sh (gated copy of launch_C_amp.sh) 20:42:45 UTC on acp3 from C_tg ckpt_035250 (sha b3dc558993ef), END 40000.
  Fallback flags_C_amp2_W.env = AMP 3.25. amp100 step-down text: 6.5 -> 3.25 (thresholds are stride / cadence / success, not weight).

## HOW TO RESUME
- acp3: tmux C_amp2_train / C_amp2_export / C_amp2_watch (fix31 f31w window) / C_amp2_amp100, run /mnt/filesystem-g4/tracks/acp/runs/C_amp2_1gpu.
  First it line 35260 at 20:50 UTC, GPU 87 %, 0 tracebacks, realism gate ok.
- Desktop: systemd --user eval-camp2-watch (eval/out/C_amp2_watch/watch_C_amp2.sh, transient unit, MemoryMax 24G). eval-camp-watch keeps
  running until the C_amp 35,750 pair is scored, then may be stopped. ab-fixedlevel drop-in RUNS now M:C_amp2_1gpu (daemon-reload done;
  takes effect at the service's next restart, not restarted to avoid killing a running eval).
- Next check: amp100 EARLY_GATE at 35,750 (+500) in progress.log; first route eval of C_amp2 35,500 (eval/out/C_amp2_watch/table.txt) vs
  C_tg 144-148 / 156 and extra ~138 / 144; stop rule as C_amp.

## Single-tile tests (2026-12-03 21:40 UTC; user: "For quick tests just try one single tile - may be simple beams or corridor walks", "Do it")
- Why: C_amp and C_amp2 show the same guard alerts (giant100 1.0-1.5 vs 0.5, tilt95 14 -> 19-20, exec err up, pool_hi down) and the flat
  stride barely moves; we cannot tell whether the AMP style reward or the new planner ranking terms cause it. Split them, on simple tiles.
- Launcher `$X/launch_ST.sh ST_amp|ST_pq` (copy in each run folder): C_amp2's flags_C_amp2.env + a single-tile block + one run block; code =
  tested dev/amp_gait/code (098372764f13, as C_amp2); start C_tg ckpt_035250 (sha b3dc558993ef); END 36750; train command = C_amp2's
  (12000 envs); SIM_REALISM_OVERRIDE as in C_amp2 only; realism gate ran and passed. Terrain ACP_GOAL_FAM_W corridor 2 : flat_turns 1 :
  ext_single_beams 1, all other families 0 (no plain "flat" family exists). Walk log / probes in each run's own folder.
- ST_amp on acp2 (runs/ST_amp_1gpu, launched 21:39:57): AMP W 6.5 (as C_amp2); planner ranking back to C_tg: PQ_STYLE_W 0 (PQ_STYLE=1 kept
  so the pool_style bookkeeping exists), PQ_STRIKE_W 0.5 (= unset default), PQ_SHORT_W 0.25, PQ_SHORT_M 0.20.
- ST_pq on acp (runs/ST_pq_1gpu, launched 21:39:36): AMP_W 0 (ACP_AMP=1 kept: D trains, so the walk style columns PQ_STYLE ranks on
  exist; no style reward), planner ranking as C_amp2 (STYLE_W 0.3, STRIKE_W 1.0, SHORT_W 1.0, SHORT_M 0.25).
- flags_used.txt diff ST_amp vs ST_pq: only ACP_AMP_W, ACP_PQ_SHORT_M/_W, ACP_PQ_STRIKE_W, ACP_PQ_STYLE_W, plus the two own-folder paths.
- No fix31 fallback watcher (report-only test). Exports every 500 its to eval/pair_ST_*_1gpu_<it>.

### HOW TO RESUME (single-tile tests)
- acp: tmux ST_pq_train / ST_pq_export / ST_pq_amp100; acp2 (HOME=/var/tmp/acp2home): tmux ST_amp_train / ST_amp_export / ST_amp_amp100.
  Run folders /mnt/filesystem-g4/tracks/acp/runs/ST_{amp,pq}_1gpu: progress.log (amp100 lines, GUARD_ALERT, EARLY_GATE at 35,750),
  amp100.jsonl, train.out, DONE / FAILED markers. First it 35,260 at about 21:46 UTC on both, 0 tracebacks, GPU 91 % / 67 %, 32 GB; at C_amp2s pace (~7.5 it/min) 36,750 at about 01:10 UTC.
  First amp100 window line about 35,350 (~22:00 UTC), EARLY_GATE at 35,750 (~22:55 UTC).
- Read: `grep amp100 runs/ST_*_1gpu/progress.log | tail`; compare per run giant100, tilt95, exec, pool_hi, stride_mean / cadence against
  each run's own first 50 its (amp100 baseline) and against C_amp2. Which run reproduces C_amp2's alerts names the culprit.
- Do not touch C_amp2 on acp3.

## ST_time (2026-12-03 22:50 UTC; user: "Cut down the timeouts for flat terrain walks without obstacles and it will figure out a way to walk fast")
- Old time rule (data.py, ACP_GOAL_T_FAMS=all): one clock per ROUTE, episode time = max(15 s, route length / 0.3 m/s + 2 s + 1 s per
  station). The episode always runs to that time (no early end on arrival); success = goal latch set before it. Time-out = truncation
  (value bootstrapped, train.py) and counts as not successful (goal/success_rate, curriculum level, planner's recorded successes).
  Separate: turn gate ends an episode 8 s after entering a station disc (ACP_TURN_GATE_TMAX, unchanged); padded side/back phases add time.
- New (flag ACP_GOAL_FLAT_T=1, acp/flat_time.py, default off): routes of ACP_GOAL_FLAT_FAMS (default corridor,flat_turns; level floor, no
  obstacle on the route, corridor walls beside it) get episode time = min(old, sum over legs of [d / 0.45 m/s + 1.5 s + at a station
  |heading change| / 0.6 rad/s + 1.0 s hold]), no 15 s floor. Heading change = station heading minus arrival heading (leg direction;
  previous heading for a turn in place). 0.6 rad/s = middle of the paid turn band 0.4-0.8; 1.0 s = STATION_STEPS. The min() is ours:
  without it flat_turns (many short legs, 1.5 s slack each) would get 17.8 s mean vs 15.6 s now. Effect on v5zb: corridor 240/240
  shortened, 15.8 -> 10.9 s (needs 0.34 m/s average); flat_turns 34/120 shortened, 15.6 -> 15.4 s; all 360: 15.7 -> 12.4 s (8.4-20.1).
  ext_single_beams and every other family unchanged (they have obstacles). No reward term added; per-step rewards unchanged.
- Hash check (dev/st_time/hashcheck.log, goal_T of the full Dataset on CPU, C_tg cfg+flags): C_tg code cae4eb9780b4aa26 = new code flag
  off cae4eb9780b4aa26; flag on 02f47c96219cb7e6 (360 flat routes). Flag off also adds no metrics (counters exist only with goal_flat).
- Metrics: goal/flat_budget/{episodes,success,timeout_rate} per iteration (timeouts without success on flat-budget routes). Cheat watch
  (fast shuffle): g100 lines (short share, cadence) and amp100 gait columns (cadence, stride mean per touchdown, giant100, tilt) from
  the existing dbg_gait_* metrics; existing stride / short-step terms as in C_tg, nothing new.
- Run ST_time on acp (runs/ST_time_1gpu): C_tg code + flat_time (dev/st_time/code), C_tg flags_gaitall_tg.env + single-tile block
  (corridor 2 : flat_turns 1 : ext_single_beams 1) + ACP_GOAL_FLAT_T=1, cfg ft_s3_df_v5zb_nh_ns.json, C_app's run.sh (SIM_REALISM_OVERRIDE
  v_max_cap_mps=0, realism gate passed), start C_tg ckpt_035250 (b3dc558993ef), END 36750. Launcher dev/st_time/launch_ST_time.sh.
- ST_pq stopped 22:47 UTC (TERM, tmux killed, ckpts 35250/35500 kept, reason in its progress.log). First start 22:50 crashed at the
  first metrics row (my bug: all_reduce without a process group); fixed (all_reduce only with ACP_DIST=1), restarted 22:54 UTC.

- First window (its 35,251-35,269, 23:00 UTC): 798 flat-budget episodes ended, 660 timed out (83 %), 127 succeeded (16 %; C_tg had
  corridor 0.83, flat_turns 1.0 at 15+ s); level cadence 3.68 /s, stride per touchdown 0.133 m, short share 0.814 (C_tg ref window
  0.798 / 3.61). The first ends are the shortest budgets (corridor 8-11 s), so the share is biased high; read again at 35,350.
  Watch: flat curriculum levels will fall while timeouts are high; the push to walk faster acts through success / level / planner
  successes and the time-fraction observation, not a reward penalty (time-outs bootstrap).

### HOW TO RESUME (ST_time)
- acp: tmux ST_time_train / ST_time_export / ST_time_gait100 / ST_time_amp100. Folder runs/ST_time_1gpu: progress.log (g100, amp100,
  GUARD_ALERT, EARLY_GATE at 35,750), metrics.jsonl (goal/flat_budget/*), train.out, DONE / FAILED.
- Read: `grep "g100\|amp100" runs/ST_time_1gpu/progress.log | tail`; `tail -1 metrics.jsonl` -> goal/flat_budget/timeout_rate,
  goal/success_rate/corridor|flat_turns, raw/goal/dbg_gait_*. Success = cadence not up while stride up and corridor success holds;
  cheat = cadence up with short share up.

## Why the style reward did nothing (2026-12-03 22:40-23:30 UTC, diagnosis agent; no run touched)
Detail: `docs/findings/AMP_WHY_NO_EFFECT_20261203.md`. Scripts / outputs: `$X/why/` (why_amp*.py, m.py, out/, out3/).
- Reward path is correct (DT x W x gate x style x g_v matches weighted/goal/amp_style; one DT, weight applied). No bug there.
- Root cause: the discriminator scores every policy walk the same. Training discriminators (5 checkpoints) on the recorded walks:
  good 21,000 / 23,000 style 0.08-0.31, shuffles 0.06-0.29, gap +0.03 on average (range -0.10 to +0.18); the design assumed 0.52.
  The 0.52 came from a discriminator trained on one walk (238 windows); trained on all five walks the gap is 0.09, AUC 0.48.
- Why: reference and policy differ in posture constants and gait amplitude on every feature group (shoulder yaw 0.83 vs 0.3 rad =
  5 sd, held by the arm command; elbow, hip yaw, ankle pitch; knee range 1.20 vs 0.45 rad). Any one group separates with AUC >= 0.996.
  The reference stepping in place still scores 1.00.
- Gate: 4 % (C) / 10 % (ST) of goal steps, so a perfect style would be 2.2 % of the goal reward at W 26, 0.6-1.3 % at W 6.5.
- Log bug: `amp/pay_per_s_goal` is 50 x too large (amp.py Amp.update: `50.0 * w * a[3] / a[2]` should be `w * a[3] / a[2]`).
- Pool: style cost is a flat +0.28 on walks with any level walking and 0 on walks with none (pool.py line 285); does not rank.
- Offline fixes (negatives = all five walks): raw-window variants (gait-only inputs, noise, more gradient penalty, small net,
  WGAN-GP) all fail (AUC 0.34-0.69, gap <= 0.13). Working: discriminator on 12 gait summaries per window, 64-64, noise 0.3 sd
  (gap 0.26, AUC 0.85, policy style 0.31); fixed distance to the reference on 9 gait summaries (gap 0.24, AUC 0.85).
- Limits: one recorded walk per checkpoint, flat ground, 2 seeds. Not built, not launched.
- Separate degradation (tilt, giant steps): not diagnosed; happens with AMP weight 0 and with pool style weight 0.

### (superseded 2026-12-03 23:55 by the gait style block at the end) HOW TO RESUME (AMP diagnosis)
- Nothing of this agent is running. The previous agent's why_amp.py / why_amp2.py finished (out/DONE, out/DONE2).
- Next (needs a build agent and the coordinator's go): (1) gait-summary discriminator input in acp/amp.py behind a flag, with
  its unit test and the reward-hacking table; (2) fix pay_per_s_goal; (3) pool style: unknown walks get the pool mean;
  (4) gate on the whole window being on level ground; (5) re-run `$X/why/why_amp3.py` on more recorded walks before sizing W.

## Gait style score without a discriminator (2026-12-03 23:00-24:00 UTC; findings docs/findings/GAIT_STYLE_SCORE_20261203.md)
- Why: the AMP discriminator scores posture, not gait (AMP_WHY_NO_EFFECT). User: no reward for a reference's tilt or arm pose; consider
  the Pico walks as the target source. Coordinator 23:35: the tilt / giant-step drift of the AMP-tree runs came with ACP_GAIT_STRIDE_W 40
  and ACP_SPEED_BAND 1, not with the code tree; the new score must not pay for giant or tilted steps.
- Phase A (work folder `D=/mnt/filesystem-g4/tracks/acp/dev/gait_style`, outputs `D/A/`): gait table per source and the AMP score
  matrix per candidate reference are in the findings doc. Result: Pico supplies step size / cadence / knee / hip / arm-swing targets
  against speed, the relaxed walk the upper step limit, upright the torso target, the robot's own stance the feet gap.
- Phase B build: `D/code` = C_tg's code (runs/gaitall_tg_1gpu/code) + `acp/gait_style.py`, `acp/gait_feats.py`, tests, hooks from
  `D/patch_gait_style.py` (env.py, train.py, zones.py, pool.py). NOT the AMP tree; no discriminator. Reused from the AMP package:
  the hook points, the last-two-columns pattern for the planner pool, the ACP_PQ_STRIKE_W flag. Rebuilt: the score, the pool part
  (mean gait score per walk; walks without level walking get the running mean), the log (no x 50).
- Flags that differ from C_tg (`D/flags_gait_style.env`): ACP_GAIT_STYLE=1, ACP_GAIT_STYLE_W=30, ACP_PQ_GSTYLE=1, ACP_PQ_GSTYLE_W=1.5,
  ACP_PQ_STRIKE_W=1.0. Unchanged on purpose: ACP_GAIT_STRIDE_W 8.0, ACP_SPEED_BAND 0, ACP_PQ_SHORT_W 0.25, STABLE_MULT off.
- What went wrong while building: (1) a `pkill -f` pattern matched my own remote shell and killed the first test pass (restarted; no
  training process was matched, ST_time's trainer checked alive); (2) the guard metrics (tilt95, giant100) exist only in the AMP tree
  and its patch does not apply to C_tg's tree, so `gait_style.py` logs its own: gait_style/tilt95_deg, roll95_deg,
  giant_per_100_windows (spread > 0.85 m), big_step_per_100_windows (spread > 1.25 x target). They are not the same measure as
  amp100's giant100 / tilt95: compare with this run's own first window, not with C_tg's amp100 numbers.
- Tests: `D/run_tests_gs.sh` -> `D/tests_gs.txt`, `D/tlog/`, `D/TESTS_GREEN|TESTS_RED` (unit tests on the recorded walks, planner
  ranking, C suites, flags-off hash against C_tg, family smoke, sim smoke on the single-tile mix, realism gate dry run).
- Launcher: `D/launch_ST_gait.sh` (refuses without TESTS_GREEN for the current tree and flags; `DRY=1` runs the checks only). Watchers:
  export_watch, gait100_watch, `gs100_watch.py` (every 100 its -> progress.log "gs100:" and gs100.jsonl: stride mean / p50 / p90,
  cadence, short share, arm swing, giant windows per 100, roll95, tilt95, gait score, its share of the goal reward).

## HOW TO RESUME
- State 2026-12-04 00:20 UTC: Phase A and Phase B done; `D/TESTS_GREEN` = tree f759b816e989fa13, flags 770cf6938d3193ed (all gates
  passed: unit tests, planner ranking, flags-off hash identical, family smoke, sim smoke, realism gate on a rerun). `DRY=1 bash
  D/launch_ST_gait.sh` passes on acp2.
- NOT done: ST_amp still runs on acp2 and ST_gait is NOT launched. The coordinator relayed the user's "Start it"; the permission
  system refused my stop-and-launch command, and I did not work around it. Nothing on acp2 was changed (no line was written to
  ST_amp's progress.log).
- To launch (coordinator or user, on acp2; the app* scorer tmux sessions stay): append "replaced by ST_gait (user: Start it)" to
  runs/ST_amp_1gpu/progress.log; `tmux kill-session` ST_amp_train, ST_amp_export, ST_amp_amp100; TERM the ST_amp `acp.train` pid;
  when the GPU is free: `bash /mnt/filesystem-g4/tracks/acp/dev/gait_style/launch_ST_gait.sh` (it refuses on a busy GPU, an existing
  runs/ST_gait_1gpu, or a changed tree / flags). It starts tmux ST_gait_train / _export / _gait100 / _gs100.
- First checks after launch: train.out first iteration line 35,260; `grep gs100 runs/ST_gait_1gpu/progress.log` at 35,350 (stride
  mean / p50 / p90, cadence, short share, arm swing, giant per 100, roll95, tilt95, gait score, share of the goal reward).
  Target: stride >= 0.28 m and cadence <= 3.0 / s; tilt95 / roll95 within 1.5 x of 9.0 / 4.0 deg (the start checkpoint in the smoke),
  giant windows near 0; success on ext_single_beams not falling.
- Open: the gait term's share at the shuffle is 2.1 % of the level-step reward at W 30 (asked: 5-10 %; needs W about 73). Raise
  ACP_GAIT_STYLE_W in `D/flags_gait_style.env` only with a new test pass (the launcher checks the flags hash). Ledger row for
  models/acp/LEDGER.md not written (no run started). Nothing committed.
- Leftovers on acp (CPU, finished): tmux gs_A, gs_A2, gs_stamp, gs_tests may still be listed; no process of mine is running.

## M_gait evals + turn-rate cap / arm symmetry build (2026-12-04 01:36-02:10 UTC; findings docs/findings/TURN_CAP_ARM_SYM_20261204.md)
- M_gait (user started it): `runs/M_gait_1gpu` on acp from the 31,000 baseline, C_tg flags + ACP_GAIT_STYLE W 100 + PQ_GSTYLE 1.5 +
  PQ_STRIKE 1.0, code f759b816e989fa13, END 36,000; about 12 s per iteration at the start, so a pair about every 100 min. Its
  progress.log LAUNCH line says "single tiles + gait style W 30": the text is stale, flags_M_gait.env ends with ACP_GAIT_STYLE_W=100
  and all C_tg families.
- Evals started for it: desktop systemd --user unit `eval-mgait-watch` (`eval/out/M_gait_watch/watch_M_gait.sh`, MemoryMax 24G, shared
  CPU lock; 161 routes + 144 extra per 500th pair; table `eval/out/M_gait_watch/table.txt`, `table_extra.txt`); acp2 tmux `appMgait`
  (`evalkit_C/score_Mgait.sh 9`, out `eval/apparatus_C/M_gait_<it>_<fixed|vary|pad>`, 50 seeds each, shared `table.txt`).
  Course label: both use the OLD course ours_v2 (the fixed ours_v3 + hold latch v2 had no finished run on the desktop when they were
  started); acp2 uses its kit's frozen eval code (latch v1). Re-score on ours_v3 when the eval monitor releases it.
- Three extra numbers per checkpoint in `table.txt`: flat stride / cadence (flat_gait.py, as before), mean yaw rate in station turns
  and the right / left shoulder-pitch range ratio (flat, 4x4, stairs) from two apparatus replays (`eval/out/M_gait_watch/turn_arm.py`,
  ours_v2 fixed 2005 + vary 2006 with ACP_HOLD_LATCH=1 and COURSE_SLOPE_GATE=off so they compare with the recorded baselines; out
  `eval/out/M_gait_<it>_turnarm/`). Checked on the recorded replays: 31,000 0.39 rad/s, 1.3x; C 34,000 0.32, 1.1x; C_app 36,000
  1.23, 2.7x. Baselines: 0.315 m / 2.6 per s, 0.40-0.42 rad/s, 1.1-1.3x.
- Built for the next restart (not live; M_gait untouched): `B/dev/turn_arm` = copy of dev/gait_style/code + `acp/turn_arm.py`
  (ACP_TURN_RATE_CAP, ACP_ARM_SYM; formulas, weights, test numbers, reward-hack table and the mirrored-clip coverage in the findings
  doc), `patch_turn_arm.py` (5 hooks in env.py, 1 in train.py), `turn_arm_test.py`, `ta_smoke.py`, `run_tests_ta.sh`,
  `flags_turn_arm.env`, `restart_M_gait_ta.sh`, `mirror_cov.py`, `cases.py` + `turn_arm_cases.npz` (recorded replays).
- Reused: the gait-style test runner, hash smoke, family smoke and realism gate as they were; the render-review replays as test
  cases. Rebuilt: nothing in the existing tree; the two terms are new files plus hooks.
- Tests 2026-12-04 02:10 UTC: `B/dev/turn_arm/TESTS_GREEN` (tree a2936e3f3a32e607, flags 9976fac34a0b185d): unit tests, gait-style
  tests, 10 C suites, flags-off hash identical to M_gait's tree (4d4f1b87726a), family smoke, realism gate. Share of the goal
  reward at weights 6 / 3 / 3: 31,000 0.33 %, C_app 35,500 4.7 % (19.8 / s inside turns of 55 / s).
- Went wrong: first arm dead-bands charged 31,000 while standing in holds (widened to 0.20 / 0.25); one synthetic test threshold
  was too tight (mine); ours_v3 not ready, scorers on ours_v2 (labelled).

## HOW TO RESUME (2026-12-04 02:15 UTC)
- Running: M_gait on acp (tmux M_gait_train / _export / _gait100 / _gs100); desktop unit eval-mgait-watch; acp2 tmux appMgait.
  First pair `pair_M_gait_1gpu_031500` expected about 03:15-03:30 UTC (none existed at 02:10). ST_gait still trains on acp2.
- Next check: `eval/out/M_gait_watch/table.txt` (routes, strict, flat stride / cadence, turn rate, shoulder ratio) and
  `B/eval/apparatus_C/table.txt` rows M_gait_*; compare with 31,000: 0.315 m / 2.6 per s, 0.40-0.42 rad/s, 1.1-1.3x.
- To restart M_gait with the turn cap + arm symmetry (decision for the coordinator / user; not run): stop tmux M_gait_train and its
  acp.train pid, then `bash B/dev/turn_arm/restart_M_gait_ta.sh` on acp (`DRY=1` first). Then write the LEDGER row
  (models/acp/LEDGER.md; reward-hack table is in the findings doc) and RECIPE if kept. Watch `turn_arm/turn_yaw_rate_mean` (target
  under 0.8), `turn_arm/sp_sd_ratio_R_over_L` (target under 1.5), flat_turns success not falling.
- Open: re-score M_gait pairs on ours_v3 when released; mirrors for chains_far / tp_stairs_x10 and equal mirror weights (proposal
  only); pad turn phases away from stations are not covered by the cap. Nothing committed.

## M_gait stride drop -> M_gait2 (2026-12-04 02:30-03:40 UTC; findings docs/findings/M_GAIT_STRIDE_DROP_20261204.md)
- Went wrong: M_gait lost its level stride (0.221 -> 0.203 -> 0.190 m over 31,100-31,300) while the gait score rose. Evidence (GPU
  probes in `B/dev/stride_drop`, tables in the findings doc): the shrink is on level ground in all 18 families (31,000 0.257 m, M_gait
  0.192 m, ST_gait31 0.26 m on the same mix); the score's step-size target scaled with the window's own speed and nothing pays pace
  above 0.1 m/s, so slower + shorter kept full marks (0.874 against 0.886); the old score paid the shuffle 0.5 / s more than the 31,000
  walk on level steps; pace_near_obstacle paid 1.1 / s per goal step for slowing. Speed bins: level steps at 0.35 m/s or more fell 45 % ->
  21 % and stride at the same speed fell 13-15 % below 0.45 m/s (unchanged above). Station turns do not latch it in training
  rollouts (stride is shortest BEFORE any turn); the gamepad latch is untested on the deploy path.
- Done: M_gait stopped 02:32 UTC (folder kept). Fix built in `B/dev/stride_fix` (= dev/turn_arm/code + `patch_stride_fix.py` + test):
  ACP_GAIT_STYLE_VREF=0.35, ACP_GAIT_STYLE_SMULT=1, ACP_GAIT_STYLE_V1=0.50, ACP_GAIT_STYLE_W=200. Fixed score on the same
  checkpoints: 31,000 0.202, M_gait 0.115; level pay 18.5 against 11.8 / s. Tests green (tree bcea253ca4f0014b, flags af8c573f19bd62e4).
- Reused: turn_arm tree and its test runner pattern, M_gait's run.sh / export watcher / gs100 watcher, the smoke scripts. Rebuilt: nothing;
  new: three default-off switches in gait_style.py, `gait_style_vref_test.py`, probes.

## HOW TO RESUME (2026-12-04 03:40 UTC)
- Running: **M_gait2** on acp (`B/runs/M_gait2_1gpu`, launched 03:37:32 UTC from the 31,000 baseline, END 36,000; tmux M_gait2_train /
  _export / _gait100 / _gs100); desktop unit eval-mgait2-watch; acp2 tmux appMgait2 (ours_v3, latch v1, out eval/apparatus_v3).
  ST_gait still trains on acp2 (not touched). M_gait is stopped; its folder stays for comparison.
- Check: `grep gs100 B/runs/M_gait2_1gpu/progress.log`. Pass = stride_mean at 31,200 not under 0.22 m (M_gait: 0.221 -> 0.203 ->
  0.190) and rising toward 0.28 m by 31,500; guards: giant_per_100 near 0, tilt95 within 1.5 x of 9.9 deg, goal success not falling,
  `gait_style/level_share_goal` not rising above about 0.10 with falling success, turn_arm/turn_yaw_rate_mean under 0.8.
- If the stride still falls after 200 iterations: stop tuning the score; see "Open" in the findings doc (V1 0.60 or the level radius, one
  at a time) and the deploy-path latch test.
- Pairs: first `pair_M_gait2_1gpu_031500` about 05:05-05:20 UTC; tables `eval/out/M_gait2_watch/table.txt`,
  `B/eval/apparatus_v3/table.txt` rows M_gait2_*.
- Open: gamepad latch test on the deploy path (no owner yet); RECIPE not updated (change not yet proven). Nothing committed.

## HOW TO RESUME (2026-12-04 03:50 UTC; replaces the 03:40 block)
- M_gait2 on acp was STOPPED by the coordinator at iteration 31,050 (03:48:26 UTC) to move the main run to the 8-GPU node (acp8,
  96,000 envs, resume from latest.pt). No gs100 line exists yet, so the stride fix is NOT verified. acp's GPU is idle, its tmux
  sessions are gone. `B/runs/M_gait2_1gpu` holds code bcea253ca4f0014b, flags_M_gait2.env, latest.pt (about 31,050).
- For the acp8 run (coordinator): same code tree and flags file; start gs100_watch.py and export_watch.sh there with its run folder;
  point desktop `eval-mgait2-watch` (running, reads pair_M_gait2_1gpu_* via the acp address) and acp2 `appMgait2` (running, reads
  `B/eval/pair_M_gait2_1gpu_*` on the shared filesystem) at the pair names that run exports.
- Check when it has 200 iterations: gs100 stride at 31,200 not under 0.22 m; guards as in the 03:40 block. If it still falls, do not
  keep tuning the score: findings doc section 5.
- Open: gamepad latch test on the deploy path (no owner). Nothing committed. Leftover CPU / GPU jobs of mine on acp: none.

## U_gait: does the fixed score unlearn the shuffle on the full mix? (2026-12-04 04:05 UTC)
- Launched 04:05:51 UTC on acp (`B/runs/U_gait_1gpu`, launcher `B/dev/stride_fix/launch_U_gait.sh`, copy in the run folder). Exactly M_gait2:
  code tree bcea253ca4f0014b (checked against dev/stride_fix/code and M_gait2_1gpu/code), flags = M_gait2_1gpu/flags_M_gait2.env with the
  run name replaced; `flags_used.txt` diff against M_gait2_1gpu: only ACP_POOL_WALKLOG and ACP_POOL_PROBE_DIR (141 lines each). ONLY
  difference: start = C_tg `ckpt_035250.pt` (sha b3dc558993ef, the shuffling checkpoint) with C_tg's approach_state.json /
  zone_state.json; START_IT 35250, END 37250, 12,000 envs. Realism gate ok 04:06:12 UTC (same stated v_max_cap override as C_tg / M_gait2).
- Reused: M_gait2's run.sh, export watcher, gait100 / gs100 watchers, cfg; the stride-fix launcher. Rebuilt: nothing. Changed: the export
  watcher's glob is `ckpt_[0-9]*.pt` (numeric names only; `ckpt_start_from_*.pt` broke the 8-GPU run's export loop).
- Reward-hacking check: no new term or weight; the per-term table for these flags is in the M_GAIT_STRIDE_DROP findings doc, section 2.
- Not touched: M_gait2 on acp8, acp's tmux M_gait2_export (CPU export watcher for the 8-GPU run), acp2. Nothing committed.

## HOW TO RESUME (U_gait, 2026-12-04 04:10 UTC; the 03:50 block still holds for M_gait2)
- Running on acp: tmux U_gait_train / _export / _gait100 / _gs100. Live check: `ps -eo cmd | grep -E "python -m [a]cp\.train"` (never pgrep -f).
- Read: `grep gs100 B/runs/U_gait_1gpu/progress.log` (one line per 100 iterations, first at 35,350), `grep "^it" train.out | tail -1`,
  `grep -c Traceback train.out` (0 at launch). Start values: level stride about 0.13-0.16 m, cadence 3.6 / s (gait100 reference line:
  short share 0.798, cadence 3.61 / s over C 34,750-35,250).
- Pass: stride_mean rising toward 0.22 m or more by 36,750 (ST_gait: 0.22 m in 1,500 iterations on single tiles, old score, W 100) with
  cadence falling; guards as for M_gait2 (giant_per_100 near 0, tilt95 within 1.5 x of 9.9 deg, goal success not falling,
  turn_arm/turn_yaw_rate_mean under 0.8). No movement of the stride in 500 iterations = the score alone does not undo a learned shuffle
  on the full mix; then the options are in the findings doc section 5, one at a time.
- Pairs: export watcher writes `B/eval/pair_U_gait_1gpu_<it>` every 500 iterations (first 35,500). No eval watcher is pointed at them yet (open, eval monitor).
- Stop: `tmux kill-session -t U_gait_train` then `_export`, `_gait100`, `_gs100`; confirm with the ps line above; the folder stays.
  Restart after a stop: `HOME=$HOME FLAGS=B/runs/U_gait_1gpu/flags_U_gait.env FIX_END=37250 bash B/runs/U_gait_1gpu/run.sh` in tmux (resumes latest.pt).
- Ends by itself at 37,250 (DONE marker); the export watcher exits after the last pair.

## L_gait: is the approach-multiplier reset / ramp what shortens the stride? (2026-12-04 04:50 UTC; findings M_GAIT_STRIDE_DROP section 6)
- Went wrong (found, not caused here): every restart from the 31,000 baseline (C, M_gait, M_gait2) copied only the checkpoint, not
  approach_state.json. The run that produced 31,000 (s3_ft1) had the approach multipliers constant at face_before_lift 2.0, stance_gap
  2.0, desc_far 1.5, desc_short 2.0, desc_nose 0.5 over 30,400-31,100 (`runs/s3_ft1/metrics.jsonl`); the restarts reset them to 0.5 / 0.5 /
  1.0 / 1.0 / 1.0 and they climbed back to the caps in about 150 iterations, the window in which the stride falls. The "0.9 -> 2.0" in
  the findings doc 1.3 was that reset ramp. stance_gap scales a term whose base weight is 0 in these flags (no effect).
- Addressing: L_gait on acp2 (`B/runs/L_gait_1gpu`, launched 04:50:31 UTC, launcher `B/dev/lam_hold/launch_L_gait.sh`, copy in the run
  folder). Exactly M_gait2 (tree bcea253ca4f0014b, flags, 31,000 baseline sha d43e079a0fca, 12,000 envs), END 31,750. ONLY change:
  approach_state.json seeded with the s3_ft1 values and `ACP_APPROACH_FREEZE=1` (new, default off; `patch_lam_hold.py`: two lines in
  `acp/approach_terms.py`, the update of lam is skipped, the EMA still logged). Tree d037c0ebfe3c7331; `flags_used.txt` diff against
  M_gait2_1gpu (run name replaced): one line, ACP_APPROACH_FREEZE=1. Tests (`dev/lam_hold/build.out`, TESTS_GREEN): unit test off =
  same multipliers as the unpatched class, on = held; flags-off 60-step hash 3d4aef101b9c = stride_fix's.
- Reward-hacking check: no new term or weight; the multipliers are at the values the baseline was trained with (face contact at its cap
  from iteration 0, never below as in M_gait2's first 150 iterations), so standing at an obstacle is not paid more than in s3_ft1.
- Reused: stride_fix code, M_gait2's run.sh / cfg / flags / watchers, U_gait's launcher pattern. New: the switch, `lam_hold_test.py`, the
  gs100 watcher copy with face_per_crossing, ringpad_face_per_crossing, strikes_per_crossing, trips_per_crossing, face / pace reward
  per goal step, pace_near_face and the multipliers. Not touched: M_gait2 (acp8), U_gait (acp), acp2's app* scorer sessions. Nothing committed.
- First lines: it 31,010 at 04:54 UTC (fps 36,484, kl 0.0154, 0 tracebacks, GPU 58 %, 31.8 GB); multipliers logged 2.0 / 2.0 / 1.5 / 2.0 / 0.5.

## HOW TO RESUME (L_gait, 2026-12-04 04:55 UTC; the U_gait 04:10 and M_gait2 03:50 blocks still hold)
- Running on acp2: tmux L_gait_train / _export / _gait100 / _gs100. Live check: `ps -eo cmd | grep -E "python -m [a]cp\.train"`.
- Read: `grep gs100 B/runs/L_gait_1gpu/progress.log` (one line per 100 iterations; about 15 min each: 31,100 about 05:07, 31,200 about
  05:22, 31,300 about 05:37 UTC; ends at 31,750 about 06:45 UTC with a DONE marker), `grep -c Traceback train.out`.
- Verdict rule: stride_mean at 31,200 / 31,300 at 0.22 m or more (M_gait 0.203 / 0.190; M_gait2 8-GPU 0.202 at 31,200) = the reset ramp is
  the cause -> every restart must copy approach_state.json with its checkpoint (seed file: `runs/L_gait_1gpu/approach_state_seed.json`),
  and the main run should be restarted from 31,000 with it (coordinator's decision, 8-GPU node). Stride falling as before = not the ramp;
  the remaining suspects are the capped face price itself and pace_near_obstacle (user rule: not to be weakened; findings doc 5).
  Price to read beside it: face_per_crossing, strikes_per_crossing, face_weighted_per_goal_step against M_gait2's metrics.jsonl
  (`approach/rate_face_before_lift`, `zone/strikes_per_crossing`).
- Stop: `tmux kill-session -t L_gait_train`, then `_export`, `_gait100`, `_gs100`; confirm with the ps line; the folder stays.
  Restart after a stop: `HOME=$HOME FLAGS=B/runs/L_gait_1gpu/flags_L_gait.env FIX_END=31750 bash B/runs/L_gait_1gpu/run.sh` in tmux
  (resumes latest.pt and the run folder's approach_state.json; the multipliers stay held while the flag is set).
- Open: no eval watcher on its pairs (diagnostic). Ledger row written (`models/acp/LEDGER.md`); nothing committed.
- First gs100 line of L_gait (05:07:32 UTC, it 31,100): stride_mean 0.225 m, cadence 2.84, short_share 0.458, gait_score 0.097, tilt95 9.9 deg, giant_per_100 0.196; price: face_per_crossing 0.078 (M_gait2 8-GPU, same window: 0.069), strikes_per_crossing 0.0079 (0.0092), face reward per goal step -0.084 (-0.061, multiplier mean 1.55 there), pace_near_face 0.366 m/s (0.363); multipliers 2.0 / 2.0 / 1.5 / 2.0 / 0.5 as held. Not yet discriminating: M_gait and M_gait2 also read 0.221 at 31,100; the 31,200 (about 05:22 UTC) and 31,300 (about 05:37 UTC) lines decide.

## T_lim / T_pace: limits and pace single-change tests from 31,000 (2026-12-04 05:30 UTC; findings M_GAIT_STRIDE_DROP section 7)
- Went wrong (found): L_gait fell like M_gait2 (0.225 -> 0.209 m at 31,200), so the multiplier reset is not the main cause. U_gait did
  not unlearn the shuffle (0.132 -> 0.141 -> 0.138 m, 35,350-35,750). Both stopped 05:29:46 UTC (TERM, reason in progress.log, folders
  and checkpoints kept: U_gait newest ckpt_035750, L_gait ckpt_031250).
- Went wrong (brief): "s3_ft1 / fix31 limits = KL 0.02, LR 1e-4, std ceiling, anchor" mixes two runs. s3_ft1 (produced 31,000,
  flags_pqv2.env): KL 0.004 (reached 0.0015), LR ceiling 2.5e-5, clip 0.1, entropy 0.001, std ceiling at the anchor's std (0.2215
  constant), anchor 0.1 to init_ckpt_023000. fix31: KL 0.02, LR 1e-4, entropy 0.003, std ceiling 1.6 x, no anchor, and it lost the
  stride (ARMS_FLAT_STEPS: 99 % short steps at 32,500). T_lim uses s3_ft1's. Full diff table: findings doc section 7.
- Went wrong (mine): T_pace's first start died in the realism gate at 05:30:55 (the launcher wrote ACP_APPROACH_W without single
  quotes, so the JSON lost its double quotes). Fixed in `flags_T_pace.env` and `dev/t_lim/launch_T.sh`; restarted 05:31:55 UTC from the
  untouched 31,000 copy (sha checked).
- s3_ft1's metrics have no gait terms, so its stride over 30,500-31,000 cannot be read there; its KL, LR, std and anchor KL are flat.
- Running: **T_lim** on acp (`B/runs/T_lim_1gpu`, 05:30:48 UTC) = M_gait2 flags + s3_ft1's limits; **T_pace** on acp2
  (`B/runs/T_pace_1gpu`, 05:31:55 UTC) = M_gait2 flags + pace_near_obstacle weight 0 (diagnostic only; user rule: face contacts have
  priority). Both: tree bcea253ca4f0014b (no code change), 31,000 baseline sha d43e079a0fca, 12,000 envs, END 31,600, baseline
  approach multipliers carried (approach_state.json from L_gait's seed), NOT frozen. Launcher `B/dev/t_lim/launch_T.sh T_lim|T_pace`.
- Reused: stride_fix code, M_gait2's run.sh / cfg / flags / export and gait100 watchers, L_gait's gs100 watcher (with the price
  fields) and seed. Rebuilt: nothing. New: the launcher, `dev/t_lim/stop.sh NAME "reason"`, `dev/t_lim/m.py` (window means from metrics.jsonl).
- Reward-hacking check: T_lim has no reward change. T_pace removes a penalty on pelvis speed above 0.40 m/s within 1 m of a face;
  standing or stepping in place pays 0 with or without it, so standing at an obstacle cannot gain against crossing.

## HOW TO RESUME (T_lim / T_pace, 2026-12-04 05:35 UTC; M_gait2 03:50 block still holds; U_gait and L_gait are stopped)
- Live check on each node: `ps -eo cmd | grep -E "python -m [a]cp\.train"` (never pgrep -f). tmux: T_lim_train / _export / _gait100 /
  _gs100 on acp; T_pace_* on acp2. Do not touch acp's M_gait2_export or acp2's app* sessions.
- Read: `grep gs100 B/runs/T_lim_1gpu/progress.log` and the same for T_pace (one line per 100 iterations, about 14-15 min each:
  31,100 about 05:46 / 05:47, 31,200 about 06:03, 31,300 about 06:17 UTC; both end at 31,600 about 07:00 UTC with DONE).
  T_lim also: `python3 B/dev/t_lim/m.py v ppo/kl,ppo/lr,ppo/action_std,ft/anchor_kl` style window means.
- Verdict rule: stride_mean at 31,200 and 31,300 at 0.22 m or more (M_gait2 0.202 / 0.191, L_gait 0.209 at 31,200) names that run's
  change as the cause. T_lim holds -> the loose limits let the stride go; next test = the std ceiling alone (limits otherwise M_gait2's),
  because s3_ft1's full limits also stop the obstacle skills learning (2026-12-02). T_pace holds -> a user-rule question (the price is
  in the same gs100 line: face_per_crossing, strikes_per_crossing; compare L_gait 0.078 / 0.0079 at 31,100), not a setting to adopt.
  Both fall -> the reward-side rows of the section-7 table one at a time (STABLE_MULT, speed band / cap, families).
- Stop: `bash B/dev/t_lim/stop.sh T_lim "reason"` on acp, `... T_pace "reason"` on acp2 (TERM, waits, kills only that run's four tmux
  sessions, logs to progress.log; folders stay). Restart after a stop: `HOME=$HOME FLAGS=B/runs/T_lim_1gpu/flags_T_lim.env FIX_END=31600
  bash B/runs/T_lim_1gpu/run.sh` in tmux T_lim_train (acp2: HOME is the job home; resumes latest.pt and the folder's approach_state.json).
- Open: no eval watcher on their pairs (diagnostic; one pair each at 31,500). Nothing committed.
- First gs100 lines (it 31,100; not yet discriminating: M_gait / M_gait2 0.221, L_gait 0.225 there). T_lim 05:48:49 UTC: stride_mean 0.237 m, cadence 2.84, short_share 0.425, gait_score 0.102, tilt95 10.7 deg, face_per_crossing 0.075, strikes_per_crossing 0.0083, multipliers 2.0 / 2.0 / 0.5 / 1.5; optimiser over 31,050-31,100: KL 0.0030, LR 2.5e-5 (1.0e-5 at 31,100), std 0.2215, anchor KL 0.113. T_pace 05:48:51 UTC: stride_mean 0.234 m, cadence 2.87, short_share 0.432, gait_score 0.103, tilt95 9.8 deg, face_per_crossing 0.074, strikes_per_crossing 0.0079 (L_gait: 0.078 / 0.0079), pace reward 0 (L_gait -0.043 per goal step), pace_near_face 0.377 m/s (0.366); KL 0.014, LR 5.3e-5, std 0.224. 0 tracebacks in both. Due: 31,200 about 06:03, 31,300 about 06:17 UTC.

## C_ft1 / T_anchor: exact control and anchor-only test from 31,000 (2026-12-04 06:35 UTC; findings M_GAIT_STRIDE_DROP section 8)
- T_lim and T_pace both hold at 31,300 (stride_mean 0.233 and 0.230 m; M_gait2 0.191). Not stopped; both end on their own about 07:01 UTC.
- Prepared, waiters armed (nothing launched yet at 06:35): **C_ft1** on acp = s3_ft1's own code_pqv2 (hash file ok) + flags_pqv2.env
  (372b375b5c29) + ft_s3_df.json (16 families) + s3_ft1's approach / zone state as of 31,112 (none exists at 31,000), empty pool archive and
  replay, 12,000 envs, no realism override. **T_anchor** on acp2 = M_gait2 flags + `ACP_FT_ANCHOR_CKPT=init_ckpt_023000 ACP_FT_ANCHOR_W=0.1` only.
- Reused: launch_T.sh (T_anchor case added in a copy), T_lim's run.sh train line, M_gait2 watcher functions, dev/stride_drop/probe3.
  New: `dev/c_ft1/{launch_C.sh, launch_T_anchor.sh, probe_C.sh, wait_launch.sh}`, `eval/out/C_ft1_watch/watch_C_ft1.sh` (desktop).
- Went wrong: nothing in the runs. Open risks, unverified until the launch: code_pqv2 has not been run on 1 GPU / 12,000 envs without
  ACP_DIST before; its export at 250 steps and the desktop adapter on its pairs are as s3_ft1's but untested for this folder.

## HOW TO RESUME (C_ft1 / T_anchor, 2026-12-04 06:35 UTC; T_lim / T_pace 05:35 block still holds until they end)
- Waiters: tmux `C_ft1_wait` (acp), `T_anchor_wait` (acp2); logs `B/dev/c_ft1/wait_after_T_lim_1gpu.log`, `..._T_pace_1gpu.log` (last line
  "launcher rc=0" = launched). Expected launch about 07:03 UTC. If a launcher refused (rc != 0), the reason is in that log; rerun
  `bash B/dev/c_ft1/launch_C.sh` on acp or `bash B/dev/c_ft1/launch_T_anchor.sh T_anchor` on acp2 once the node is free.
- Verify first iteration: `tail -3 B/runs/C_ft1_1gpu/progress.log` ("realism gate ok"), `tail -1 .../metrics.jsonl | cut -c1-80`
  (it 31,001+, envs 12000), `grep -c Traceback .../train.out`; `diff <(grep -v WALKLOG B/runs/C_ft1_1gpu/flags_used.txt) <(grep -v WALKLOG
  B/dev/t_lim/ft1_flags_used.txt)` must be empty. T_anchor: `grep ANCHOR B/runs/T_anchor_1gpu/flags_used.txt` (0.1 and the 23,000 file),
  `grep -E "FT_(KL|LR|STD_CAP|CLIP|ENT)" ...` must equal M_gait2's; `python3 B/dev/t_lim/m.py` window means should show ft/anchor_kl > 0.
- Read T_anchor: `grep gs100 B/runs/T_anchor_1gpu/progress.log` (31,100 about 07:18, 31,200 about 07:33, 31,300 about 07:47 UTC).
- Read C_ft1: desktop `eval/out/C_ft1_watch/table.txt` (unit `eval-cft1-watch`; 31,000 baseline first, then 31,250 about 08:00 and 31,500
  about 08:45 UTC plus eval time); node `grep "probe:" B/runs/C_ft1_1gpu/progress.log` after the run ends (about 08:30; five probes, about
  1 h, tmux `C_ft1_probe`; acp's GPU is in use by them until `runs/C_ft1_1gpu/PROBE_DONE`).
- Stop (only if asked): `bash B/dev/t_lim/stop.sh T_anchor "reason"`; C_ft1: TERM the `python -m acp.train` pid of C_ft1_1gpu, then
  `tmux kill-session -t C_ft1_train` / `_export` / `_probe` (stop.sh would look for gait100 / gs100 sessions it does not have; harmless).
- LAUNCHED and verified 07:09 UTC: C_ft1 07:04:53 (gate ok 07:05:23; it 31,008, 8.0 s/it, KL 0.0029, LR 2.5e-5, std 0.2214, anchor KL 0.104; flags_used = ft1_flags_used.txt except the walk log; 0 tracebacks); T_anchor 07:06:00 (gate ok 07:06:22; it 31,006, 8.0 s/it, KL 0.017, LR 1e-4, anchor KL 0.130; flags differ from M_gait2 only in the two anchor lines and own walk log / probe paths; 0 tracebacks). Both end about 08:26 UTC; C_ft1 probes until about 09:30. Waiter sessions have exited.

## T_ctrl: launcher control (2026-12-04 08:00 UTC; findings M_GAIT_STRIDE_DROP section 9)
- Went wrong (found): the held / lost comparison had no control. M_gait (multipliers reset, older tree) and M_gait2 (8 GPUs, 96,000 envs)
  are not like-for-like with the T runs; only L_gait is, with two readings. Launcher diff (section 9 table): no difference explains the
  split; the LR0 1e-4 start is present in T_pace and T_anchor too, seed 0 and the train line are identical everywhere.
- Addressing: T_ctrl = T launcher with an empty block. Nothing running was touched; nothing committed.

## HOW TO RESUME (T_ctrl, 2026-12-04 08:00 UTC; the C_ft1 / T_anchor 06:35 block still holds)
- acp2: tmux `T_ctrl_wait` launches `B/dev/t_ctrl/launch_T_ctrl.sh T_ctrl` when T_anchor ends (about 08:33 UTC); log
  `B/dev/t_ctrl/wait_after_T_anchor_1gpu.log` (last line "launcher rc=0" = launched; otherwise the refusal reason, rerun by hand).
- Read: `python3 -c` over `B/runs/T_ctrl_1gpu/gs100.jsonl` or `grep gs100 .../progress.log`: 31,100 about 08:52, 31,200 about 09:06, 31,300
  about 09:20, DONE about 10:00 UTC. Check `diff <(sed s/T_ctrl_1gpu/RUN/ runs/T_ctrl_1gpu/flags_used.txt | sort) <(sed s/M_gait2_1gpu/RUN/
  runs/M_gait2_1gpu/flags_used.txt | sort)` is empty and `grep -c Traceback train.out` is 0.
- Verdict: 0.22 m or more at 31,200 / 31,300 = T_lim / T_pace / T_anchor "holds" are not evidence (spread about 0.02 m; next = repeat
  L_gait without the freeze to 31,300); about 0.21 / 0.19 = the changes are real. Stop: `bash B/dev/t_lim/stop.sh T_ctrl "reason"`.

## T_band + slope-stand test on the single-change pairs (2026-12-04 09:20-10:20 UTC; findings M_GAIT_STRIDE_DROP section 10)
- T_ctrl ended (DONE 10:14 UTC): 0.225 / 0.202 / 0.194 / 0.187 / 0.187 / 0.193 m. T_band (acp, `B/runs/T_band_1gpu`, 09:25:05 UTC) = M_gait2 flags
  + `ACP_SPEED_BAND=1 ACP_VMAX_CAP=0.5` only; realism gate with no override (run.sh's default override line emptied for this run; set: cap 0.5 =
  the yaml). 0.236 / 0.224 / 0.216 m at 31,100-31,300: slows the loss to about half, does not hold. Reused: launch_T_ctrl.sh + one case. No reward-hacking
  table: the band and the cap are s3_ft1's own settings, and with the band a robot stepping in place (under 0.1 m/s) still earns 0 progress.
- Slope stand (desktop, 49 drives): the slide does not follow the stride (table in section 10). Planned first step 0.126-0.148 m for all.
- Went wrong: wave unit on a relative path; unit python without numpy / mujoco; T_pace pair never exported (done by hand); 2 clock-slip drives dropped.

## HOW TO RESUME (2026-12-04 10:20 UTC; replaces the T_ctrl 08:00 block)
- Running: only T_band on acp (tmux T_band_train / _export / _gait100 / _gs100); ends at 31,600 about 10:56 UTC with DONE, pair at 31,500 into
  `B/eval/pair_T_band_1gpu_031500` about 10:55. acp2 is idle (T_ctrl DONE). Desktop: no s10 unit, no ramp_ container left.
- Read: `grep gs100: B/runs/T_band_1gpu/progress.log` (31,400 about 10:28, 31,500 10:42, 31,600 10:56). Levels off at about 0.21 m = the band is a
  partial hold; reaches 0.19 m = no hold. Add the three numbers to the section-10 table.
- To put T_band through the slope test: `systemd-run --user -p MemoryMax=24G --setenv=HOME=$HOME --setenv=PATH=$PATH bash
  <repo>/eval/out/ramp_start_20261204/s10_wave.sh T_band` (absolute path; pulls the pair, 2 drives per slope, analysis), then
  `python3 fig_s10.py` after adding a `Tbandx31500` row to ORD. Replay: `planner_replay_s10.py <derived dir> out.json "NAME=PAIR_DIR"`.
- Stop (only if asked): `bash B/dev/t_lim/stop.sh T_band "reason"`.
- Open: why the zero-goal stand slides on a slope (check whether training has zero-goal stands on slopes); C_ft1 against T_anchor on 12 deg
  (recipe or spread; more drives); the std ceiling alone; the stand-back terms alone are not to be re-tried as a fix (user, 2026-12-03).
  Diagnosis only (user rule 2026-12-03 10:20 pm PT); nothing committed.


## H_lean: hip-led lean test (2026-12-04 10:55-11:45 UTC; findings docs/findings/HIP_LEAN_TEST_20261204.md)
- User: "Can we use the other GPU to test the tilting theory and see if we can improve the load share and pass onto the hips?" One test run.
- Built (default off): `acp/hip_lean.py` = ACP_ORIENT_TERRAIN (flat_orientation against a ground-following pelvis target; K 0.6 up, 0.2 down, dead band
  1.5 deg, cap 12 deg) + ACP_WAIST_NEUTRAL (-15 x relu(|waist pitch| - 0.06)^2) + the hip_lean/* log. Tree `B/dev/h_lean/code` 3fd32b2bc0db9a0b =
  T_anchor's bcea253ca4f0014b + module, test and hooks (`patch_hip_lean.py`). Tests `B/dev/h_lean/tests_hl.txt` green (TESTS_GREEN).
- Reused: launch_T_anchor.sh's checks and copy steps, T_anchor's flags / cfg / run.sh / watchers (read only), run_tests_sf.sh, ta_smoke.py pattern,
  stairs_lean.py, run_ramp.sh, analyse_ramp.py, lean.py, the watcher route functions. New: `B/dev/h_lean/{hip_lean.py, hip_lean_test.py, hl_smoke.py,
  patch_hip_lean.py, run_tests_hl.sh, flags_h_lean.env, launch_H_lean.sh, probe_hl.sh}`, `eval/out/hip_lean_20261204/{measure.sh, table.py}`.
- Scale (31,000): new terms 0.33 % of the goal reward on flat, 0.92 % uphill. Hack table in the LEDGER row. T_anchor (main run, acp2) not touched.
- First readings 11:45 UTC: gs100 at 31,100 0.233 m = T_anchor 0.233 m; uphill waist 0.074 -> 0.053 rad, pelvis +0.9 -> +0.4 deg, torque shares unchanged (waist 0.44, hips 0.16) after 100 iterations.

## HOW TO RESUME (H_lean, 2026-12-04 11:45 UTC; the 10:20 block above holds for everything else, except that T_band has ended)
- Running on acp: tmux H_lean_train / _export / _gait100 / _gs100 (run `B/runs/H_lean_1gpu`, launched 11:26:41 UTC, END 32,000 about 13:35 UTC,
  DONE marker, pairs `B/eval/pair_H_lean_1gpu_031250 ... 032000` every 250) and tmux H_lean_probe (CPU; `B/dev/h_lean/probe/<label>.log`, `probe/DONE`).
- Running on the desktop: user unit `hip-lean-measure` (MemoryMax 24G): T_anchor 32,000 stairs + slope, then H_lean 31,500 and 32,000 stairs, slope,
  161 + 144 routes; log `eval/out/hip_lean_20261204/measure.log`, rows `table.txt`, end marker `DONE` + `summary.txt` (expected about 16:00 UTC).
- Read: `grep gs100: B/runs/H_lean_1gpu/progress.log` against T_anchor's 0.233 / 0.229 / 0.229 / 0.225 / 0.227 (31,100-31,500);
  `python3 eval/out/hip_lean_20261204/table.py` at any time; `grep ^SUMMARY B/dev/h_lean/probe/*.log` (hip_lean/up_waist_torque_share,
  up_waist_near_limit_share, up_hip_torque_share, up_pelvis_pitch_deg per checkpoint; before = ft_31000 and T_anchor_31500).
- Verdict rule: the theory holds if, at equal or better stair routes and stride, the uphill pelvis pitch rises toward +6 deg, the waist angle and
  the waist torque share fall and the hip torque share rises. If the stride falls below T_anchor's by more than 0.02 m or routes drop, the terms
  cost too much: halve ACP_WAIST_NEUTRAL_W first. Then fill the table in the findings file, the FINDINGS entry and the LEDGER outcome.
- Restart if the unit died: `systemd-run --user --unit=hip-lean-measure2 -p MemoryMax=24G --setenv=HOME=$HOME --setenv=PATH=$PATH bash
  <repo>/eval/out/hip_lean_20261204/measure.sh` (skips what is done). Stop the run (only if asked): `bash B/dev/t_lim/stop.sh H_lean "reason"`.
- Open: the before / after table; standatgoal's flat stand pose and the fitted climbs' waist-at-limit clips were not changed. Nothing committed.

## Pace zone build and Z runs (2026-12-04 12:25 UTC; docs/findings/PACE_ZONE_20261204.md)
- Built (default off, tests green 12:19 UTC, tree fda6578f8ef5cf54 = bcea253ca4f0014b + patch, flags-off hash identical): `ACP_PACE_ZONE`
  (pace penalty only with a face within 0.5 m along the pelvis velocity, met within about 45 deg; 15 % of goal steps against the old
  rule's 27 % on the same rollout, charge -1.33 against -2.29 / s) and `ACP_PACE_OPEN` (6 / s for 0.45-0.60 m/s toward the waypoint
  outside the zone; +1.5 / s, 3 % of the goal reward). Logs `pace_zone/*`.
- Correction: the old term charged on about 27-37 % of goal steps, not 90 % (90 % is the gait rule's non-level share).
- Reused: launch_T_ctrl.sh (as launch_Z.sh), M_gait2 run.sh / watchers, L_gait gs100 watcher (+ pace_zone keys), run_tests_sf.sh pattern.
  Rebuilt: acp/pace_zone.py, its test, hooks in approach_terms.py / zones.py / train.py (patch_pace_zone.py).
- Went wrong: first test pass red on my own smoke criterion (assumed 90 %) and on arm_terms_test (fails the same in the main run's tree).

## HOW TO RESUME (pace zone / Z runs, 2026-12-04 12:25 UTC)
- Files: `B/dev/pace_zone/` (code, patch_pace_zone.py, run_tests_pz.sh, tests_pz.txt, TESTS_GREEN, launch_Z.sh, zq_wait.sh, zq_acp.log,
  zq_acp2.log, claims/); repo copy `models/acp/code/acp/pace_zone*.py`, `models/acp/code/ops/pace_zone/`. Nothing committed.
- Running: no Z run yet. tmux `zq_wait` on acp (gate: H_lean_1gpu DONE / FAILED, about 14:15 UTC) and on acp2 (gate: the file
  `B/dev/pace_zone/FREE_acp2`, touched by the coordinator after the main run has left acp2; T_anchor_1gpu is never judged over from a
  quiet GPU). Order Z_pace, Z_ctrl2, Z_zone, Z_open, Z_anchor_pace; each node takes the next unclaimed run when it is free (ps for
  `python -m acp.train`, no GPU app, 3 checks). About 100 min per run. The 8-GPU node is not used for tests (user).
- Next check: about 14:35 UTC, `grep gs100: B/runs/Z_pace_1gpu/progress.log` (31,100); decisive at 31,300 (T_ctrl 0.194, T_anchor 0.23).
  Compare stride_mean, face_per_crossing, zone_share, speed_outside, stride_after_zone_* against T_ctrl / T_anchor / Z_ctrl2.
- Cancel the queue: `touch B/dev/pace_zone/WAITER_CANCEL`. Stop a run: `bash B/dev/t_lim/stop.sh <name> "reason"` on its node.
- If a launch fails: the reason is in zq_<node>.log; remove `claims/<name>` to let it be retried.
- Open: LEDGER rows for the Z runs when they start (reward table is in the findings, section 4); weight 6 -> 10 if Z_pace half-holds.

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

## P_paper (paper-recipe restart from the 23,000 release): PREPARED, NOT RUN (2026-12-04 15:25 UTC)
- Cancelled by the user before any launch ("We don't have too much compute budget anymore. Take a loss and note down the weird
  small-step walk is unsolved."). No run folder exists, no claim was taken, no waiter is armed. The small-step walk stays unsolved.
- Left on the node in `B/dev/p_paper/`: `flags_P_paper.env`, `pq_wait.sh` (queue waiter, not running; do not start without a new user
  decision), `smoke.sh`, `smoke/` (gate log), `CANCELLED.txt`, `SKIP_P_paper`, `SKIP_P_paper_orig`. `launch_P.sh` was NOT written.
- What was established: start = `runs/s3_v2/ckpt_023000.pt`, sha256 dd3ab39c0d12 (= `runs/finetune_ft1/init_ckpt_023000.pt`).
  s3_v2's own code (`runs/s3_v2/code_snapshot`) has no realism gate and cannot load solid boxes / wall slots, so the plan was the
  M_gait2 tree (`dev/stride_fix/code`, bcea253ca4f0014b) with every later flag off: s3_v2's four flags (X2_EXCLUDE_PAIRS=hip,
  ACP_PLANT=mc_20261024, ACP_HF_FIX=1, ACP_PAPER_DR=1) + the gate's physics (ACP_BOX_SOLREF=0.01, ACP_FOOT_RING=1, ACP_RING_PAD=1) +
  ACP_VMAX_CAP=0 + the 20 families at weight 1; `--stage 3 --s3-paper 1`, no ACP_FT_* (Table S6 limits), cfg ft_s3_df_v5zb_nh_ns.json.
  The realism gate passed on CPU with these flags and the recorded override v_max_cap_mps=0 (the main run's). NOT checked: that the
  tree with flags off gives s3_v2's rewards step for step; the CPU training smoke was stopped unfinished.
- P_paper_orig needs no training: s3_v2 itself ran on to 26,500 on its own code and terrain (`runs/s3_v2/ckpt_024000.pt` ...,
  pairs `eval/pair_s3_v2_023000` ... `_024000`); probe3 and the desktop flat_gait on those would give the stride. Not run.
- To run later: write launch_P.sh on the pattern of `dev/c_ft1/launch_C.sh` (export every 250, probe3 after the run on the M_gait2
  tree), remove the SKIP markers, finish the CPU smoke first.
- Pace-zone queue on acp: tmux zq_wait was replaced by pq_wait at 15:17 UTC and both are now stopped (coordinator); claims hold
  Z_pace only. Z_ctrl2 / Z_zone / Z_open / Z_anchor_pace will not start unless `zq_wait.sh acp Z_pace_1gpu` is re-armed by hand.

## HOW TO RESUME (main run = M_main_1gpu on acp2, 2026-12-04 15:40 UTC; T_anchor_1gpu ended at 33,376)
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
