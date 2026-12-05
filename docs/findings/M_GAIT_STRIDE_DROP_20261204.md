# M_gait lost its stride while the gait score rose (2026-12-04): cause, fix, relaunch as M_gait2

Work folders on the shared filesystem (`B=/mnt/filesystem-g4/tracks/acp`): diagnosis `B/dev/stride_drop` (probe, tables in `out/`),
fix build `B/dev/stride_fix` (patch, tests, flags, launcher). Nothing committed.


## ROOT CAUSE (2026-12-04, confirmed by a no-change control)
Every restart since the first fine-tune (fix31, then A / B / C / C_tg / M_gait / M_gait2) removed the two things that held pace and
stride up in the run that produced 31,000 (s3_ft1) - the anchor to the 23,000 release (ACP_FT_ANCHOR_W 0.1; 23,000 steps 0.39 m) and
the speed band (ACP_SPEED_BAND 1, VMAX_CAP 0.5: progress paid in full only from 0.3 m/s) - and kept pace_near_obstacle, which charges
speed near faces on about 90 % of goal steps. With nothing resisting it, the policy slows and shortens its steps within ~200 iterations.
The gait rewards act on the ~10 % of level steps and could not hold against it (why the flat single tiles held and the full mix did not).

| run from 31,000 (12,000 envs, 1 GPU) | change to the failing recipe | gs100 level stride 31,100 -> 31,600 |
|---|---|---|
| T_ctrl | none (control) | 0.225 -> 0.202 -> 0.194 ... 0.193 m: drops |
| C_ft1 | exact s3_ft1 code + flags + 16 families | 0.256 -> 0.254 m (31,000 = 0.255); route eval 0.318 -> 0.330 m: holds |
| T_anchor | + anchor 0.1 to 23,000 only | 0.233 -> 0.231 m: holds (KL 0.013, learns normally) |
| T_lim | + s3_ft1 learning limits (incl. the anchor) | 0.237 -> 0.231 m: holds, but barely moves (KL 0.003) |
| T_pace | + pace_near_obstacle off | 0.234 -> 0.239 m: holds; face contacts per crossing not higher (0.066-0.074 vs 0.073-0.078) over 600 iterations |
| T_band | + speed band / 0.5 cap only | 0.236 -> 0.224 -> 0.216 m: halves the loss |
Ruled out before: gait score variants (M_gait, M_gait2), 8x envs, approach-multiplier reset (L_gait), STABLE_MULT (E1 partial), planner walk score (E2 small), face penalty (E3), arm style (E6), speed rule off (E7), AMP style reward, flat time limits.
On the robot this showed as a slow walk, not a shuffle: median step 0.13 m at 2.6 steps/s (the planner sizes steps from the body's recent speed, so slow stays slow).
Separate, not explained by this: standing on a slope slides (T_pace keeps its stride and slides most; C_ft1 slides on 12 deg); see STRIDE_ROBOT_AND_RAMP_20261204.md.
Detail: docs/findings/M_GAIT_STRIDE_DROP_20261204.md sections 7-10; tweak inventory agentic/dashboard/night_ledger/tweaks.json.

## Verdict

- **Cause.** The gait score asked for a step size relative to the window's own speed, and nothing pays speed (move2goal is all-or-nothing
  above 0.1 m/s). So "slow down and shorten the step" kept full marks: a window at 0.20 m/s with a 0.29 m foot spread scored 0.874
  against 0.886 for a normal walk at 0.40 m/s. In the full mix the obstacle terms pay for exactly that slowing (pace_near_obstacle
  -2.33 -> -1.07 per second on non-level steps), level walking is only 7-10 % of goal steps, and on those steps the old score paid the
  shuffle 0.5 / s MORE than the 31,000 walk (15.4 against 14.9 / s). The score rose through the torso and step-limit parts, not the stride.
- **Pace is half of it** (coordinator's gamepad evidence, checked in 1.5): the level speed distribution moved down (level steps at
  0.35 m/s or more: 45 % -> 21 %) AND the stride at the same speed fell (0.188 -> 0.162 m at 0.25-0.35 m/s); at 0.45 m/s and above the
  stride is unchanged (0.32 m). Nothing in the route reward pays pace above 0.1 m/s. In M_gait the short step is strongest right after a
  non-level stretch (0.170 m in the first 1.2 s of level walking, 0.234 m after 6 s); at 31,000 it did not depend on that (0.25-0.27 m).
- **Fix (M_gait2).** Three switches in `acp/gait_style.py` and the weight: `ACP_GAIT_STYLE_VREF=0.35` (the step-size target is taken at
  max(v, 0.35 m/s)), `ACP_GAIT_STYLE_SMULT=1` (score x min(1, spread / (edge x target)), so it cannot rise while the step shrinks),
  `ACP_GAIT_STYLE_V1=0.50` (the score's speed ramp reaches 1 at 0.50 m/s instead of 0.15, so open level ground pays a normal pace),
  `ACP_GAIT_STYLE_W` 100 -> 200. Numbers below marked "VREF + SMULT" are without the pace ramp; section 2.1 has the final flags. On the same two checkpoints the fixed score pays the 31,000 walk 4.0 / s more than M_gait's shuffle
  on level steps (24.5 against 20.5 / s); before it paid 0.5 / s less.
- **Not shown yet:** that this is enough against the obstacle-side gain (about 1.1 / s per goal step for slowing near obstacles against
  about 0.6 / s per goal step from the level terms). The first 200 iterations of M_gait2 decide; see the last section.

## 1. Diagnosis

### 1.1 The shrink is on level ground in every family (not a mix artefact)

Probe (`dev/stride_drop/probe.py`, GPU, 4,096 envs x 750 steps, M_gait's restart flags and code, deterministic actor, all C_tg families):
level stride (the gs100 measure: lift-off to touchdown on level-walking steps), cadence, clean 1.2 s windows.

| checkpoint | level share of goal steps | stride m | short share | cadence / s | speed in clean windows m/s | score per clean window |
|---|---|---|---|---|---|---|
| 31,000 baseline | 0.099 | 0.257 | 0.35 | 2.71 | 0.242 | 0.306 |
| M_gait latest (about 31,320) | 0.107 | 0.192 | 0.58 | 2.87 | 0.212 | 0.282 |
| ST_gait31 latest (single tiles, same flags), run on the full mix | 0.10 | 0.26 | 0.33 | 2.47 | 0.281 | 0.440 |

Per family, stride 31,000 -> M_gait -> ST_gait31 (m): corridor 0.284 -> 0.183 -> 0.263; flat_turns 0.249 -> 0.210 -> 0.257; logs 0.260 ->
0.182 -> 0.277; ext_slopes 0.263 -> 0.203 -> 0.254; ext_single_beams 0.255 -> 0.193 -> 0.260; ext_blocks 0.253 -> 0.174 -> 0.267; stairs_up
0.201 -> 0.160 -> 0.231; stairs_down 0.315 -> 0.217 -> 0.300; ext_real_stairs 0.270 -> 0.156 -> 0.257. All 18 families with level
touchdowns shrank in M_gait (0.16-0.24 m); none is flat-only noise.

- "Level" (`acp/gait.py`, ACP_GAIT_SLOPE=1): a continuous walkable surface within 1.0 m of the pelvis and no height jump on the 1 m ray
  ahead, while walking to a waypoint. Stairs, beams, block faces and the last metre before them are excluded already, so short steps that
  are right (stairs, beams, tight spots) are NOT in the gs100 stride. ext_tight_spots and ext_log_corridors have no level steps at all.
- gs100's stride is the same measure in both runs, but the mix differs: level walking is 7.4 % of goal steps in M_gait and 15 % in
  ST_gait31, and 46 % of M_gait's level steps are flat_turns + ext_slopes + logs. The comparison of means is fair; the reward share is not
  (2.7 % against 5.7 % at the same weight).
- ST_gait31 keeps the 31,000 stride on every family when run on the full mix, including families it never trained on. So the walk is
  not lost by time or by the gait terms; it is lost by training on the obstacle families with a level term too weak to hold it.

### 1.2 Score components (mean z^2 per clean window, deterministic probe; higher = worse)

| part (weight) | 31,000 | M_gait | ST_gait31 |
|---|---|---|---|
| step size too small (3) | 0.77 | 1.07 | 0.47 |
| cadence too high (1) | 1.47 | 1.98 | 0.90 |
| foot clearance too low (1) | 1.33 | 1.46 | 1.25 |
| knee range (2) | 0.96 | 0.92 | 0.54 |
| hip range (1) | 0.36 | 0.39 | 0.30 |
| double support (0.5) | 0.41 | 0.53 | 0.36 |
| pitch mean (1.5) | 0.47 | 0.16 | 0.20 |
| roll mean (1.5) | 0.26 | 0.16 | 0.10 |
| step over the upper limit (3) | 0.13 | 0.04 | 0.08 |
| pitch sway (0.5) | 0.09 | 0.06 | 0.04 |

In M_gait the parts that carry the stride (step size, cadence, clearance, double support) all got worse; the score was held up by the
upright-torso parts (pitch mean, roll mean, 3 of 15.5 weight units) and by fewer over-limit steps. In training the logged
`score_level` rose 0.164 -> 0.190 because, on top of that, more level steps had a clean window (fresh share 0.38 -> 0.42; a level step
without a clean window pays the held score, 0 after a reset). ST_gait31 improved the stride parts AND the torso parts.

Why the step-size part did not stop it: the target is T(v) = clip(0.25 + 0.98 v, 0.30, 0.77) at the window's own speed, full marks from
0.65 T. M_gait's mean window: speed 0.212 m/s, spread 0.299 m, full marks from 0.298 m. 31,000: 0.242 m/s, 0.349 m, full marks from
0.317 m. By walking 0.03 m/s slower the shuffle stays at the edge of full marks. Unit case (`gait_style_vref_test`): v 0.20 m/s with
spread 0.29 m scores 0.874; v 0.40 m/s with spread 0.45 m scores 0.886.

### 1.3 Which reward terms pay for shorter steps (per second; `dev/stride_drop/out/*.json`, weights applied)

| term | where | 31,000 | M_gait | change |
|---|---|---|---|---|
| pace_near_obstacle | non-level steps (90 % of goal steps) | -2.33 | -1.07 | +1.26 |
| move2goal | non-level steps | 28.6 | 31.6 | +3.0 (also fewer falls; not only gait) |
| face contact, any phase | non-level steps | -0.87 | -0.80 | +0.07 |
| overlift | non-level steps | -0.14 | -0.13 | 0 |
| gait_stride (W 8) | level steps (10 %) | 2.44 | 1.19 | -1.25 |
| arm_swing | level steps | 1.34 | 0.76 | -0.58 |
| gait_style (W 100) | level steps | 14.9 | 15.4 | **+0.5** |
| move2goal | level steps | 34.9 | 35.9 | +1.0 |

Per goal step: slowing near obstacles gains about 1.1 / s from pace_near_obstacle alone; the level terms charged the shuffle
0.1 x (1.25 + 0.58 - 0.5) = 0.13 / s. The face-contact multiplier (`approach/lambda_face_before_lift`) went 0.9 -> 2.0 (its cap) in the
first 150 iterations in both runs, which doubled the face-contact cost (-0.036 -> -0.075 per step in M_gait, 3 x the gait pay of 0.025;
ST_gait31: -0.010 -> -0.026 against 0.046-0.060). Strikes and overlift are small. The pace term is wanted (face-contact priority); the
defect is that the level-ground terms did not hold the stride against it.

### 1.4 Planner side

Pool walk cost in M_gait (means): total 4.3-5.3, of which contact 2.8-3.5, cross 0.7-1.2, gstyle 1.12-1.24, trip 0.3-0.47, strike
0.25-0.41, short 0.009-0.018. The gait part separates walks by 1.5 x the score difference; with the old score the 31,000 walk and the
shuffle differed by 0.02-0.06 of score = 0.03-0.09 of cost, under one bucket (0.25), while obstacle parts move the cost by 1-2. The
short-step part (0.25 x short share) is 0.3 % of the cost. So in the full mix the pool does not rank by gait at all. With the fixed
score the ranking test gives: 21,000 bucket 3, 23,000 bucket 4, 31,000 bucket 5, C 34,000 and tg 34,500 bucket 6, 21,000 gait + 1 strike
bucket 7 (face-contact priority kept). Ranking weights were left as they are.

### 1.5 Speed, pace and time on level ground (probe v2, 4,096 envs x 500 steps; `out/v_*.json`)

Level touchdowns by pelvis speed at the touchdown (share of level steps; stride m; cadence / s):

| speed m/s | 31,000 | M_gait latest |
|---|---|---|
| under 0.15 | 15 %; 0.217; 2.94 | 16 %; 0.190; 2.85 |
| 0.15-0.25 | 12 %; 0.154; 2.11 | 27 %; 0.132; 2.46 |
| 0.25-0.35 | 27 %; 0.188; 2.15 | 37 %; 0.162; 2.88 |
| 0.35-0.45 | 20 %; 0.251; 2.61 | 13 %; 0.218; 3.11 |
| 0.45-0.60 | 19 %; 0.322; 3.16 | 6 %; 0.319; 3.50 |
| over 0.60 | 6.5 %; 0.396; 4.12 | 1.5 %; 0.459; 3.49 |

Both happen: the speed distribution shifts down and, below 0.45 m/s, the stride at the same speed falls 13-15 % with a higher cadence.
The ability is not lost: at 0.45 m/s and above M_gait steps as long as 31,000. What sets the pace on routes: the route speed limit is
0.8 m/s for 90 % of routes (2.0 for the rest; ACP_VMAX_CAP 0), so it does not bind; move2goal pays the same from 0.1 m/s up
(ACP_SPEED_BAND 0); pace_near_obstacle charges pelvis speed over 0.40 m/s (full at 0.60) within 1 m before a face; the route time budget
is 750 steps by default. So the cheapest policy walks slowly everywhere: the 31,000 walk already does 0.24-0.26 m/s on level route
stretches (0.41 m/s and 0.315 m stride on the flat gait check, 0.6-0.7 m/s on the gamepad).

Level stride by time since the last non-level step (m; flat = flat_turns + corridor, obst = the other families):

| time on level | 31,000 flat | 31,000 obst | M_gait flat | M_gait obst |
|---|---|---|---|---|
| under 1.2 s | 0.243 | 0.249 | 0.188 | 0.170 |
| 1.2-3 s | 0.266 | 0.253 | 0.204 | 0.182 |
| 3-6 s | 0.243 | 0.265 | 0.189 | 0.201 |
| over 6 s | 0.299 | 0.271 | 0.256 | 0.234 |

65 % of level steps in the mix are within 1.2 s of a non-level stretch: level walking in the full mix is short pieces between obstacles
and turns. M_gait learned a short-step mode there that fades only after about 6 s of open ground; this matches the gamepad trail
(shuffle among the beam / block tiles, normal after a stand). Section 1.6 has the split by station turns.

### 1.6 Is it a gait mode latched by a turn? Not in the training rollouts (probe v3, 4,096 envs x 750 steps; `out/t_*.json`)

Coordinator's hypothesis from one gamepad trail (shuffle starts around a turn, persists under a forward command, cleared by a stand).
Level stride by time since the episode's last station-turn step (turn mask of `acp/turn_arm.py`: station waypoint within 0.5 m):

| | 31,000: stride m (touchdowns) | M_gait: stride m (touchdowns) |
|---|---|---|
| before any station turn | 0.247 (6,580) | 0.183 (8,047) |
| under 2 s after a turn | 0.248 (1,114) | 0.213 (907) |
| 2-5 s after | 0.302 (522) | 0.270 (416) |
| over 5 s after | 0.284 (208) | 0.201 (348) |

In M_gait the shortest strides are BEFORE any station turn; after a turn the stride is longer, not shorter. So on training routes the
turn does not switch the shuffle on, and routes with station turns against straight single tiles is not the explanation for M_gait.
What does separate the two: obstacles nearby (1.5) and pace. Not tested here (no budget; owner: deploy / eval side): scripted gamepad
sequences walk -> turn -> walk on flat with the 31,000, C 32,500 and M_gait pairs (a), the flat_gait split before / after the first
station turn (b), and where a latch could live on the deploy path (adapter hold-heading / face latch, PadGoal, planner contact schedule)
(c). The tracker and planner here have no recurrent state between steps other than the planner's contact plan and the 5-frame history.


## 2. Fix

Chosen: make the score unable to rise while the step shrinks (candidates 1 and 2 of the brief), not a higher stride weight.

- `ACP_GAIT_STYLE_VREF=0.35`: the "at least" step-size target uses max(v, 0.35 m/s). Full marks then start at a spread of 0.385 m,
  which is a gs100 stride of about 0.28 m (spread is 1.36 x stride in the probe), the gs100 target. A normal walk at 0.40 m/s is unchanged.
- `ACP_GAIT_STYLE_SMULT=1`: score x min(1, spread / (0.65 x target)).
- `ACP_GAIT_STYLE_W=200`: level walking is half as frequent as on single tiles, where W 100 (5.7 % of the goal reward) held the stride.
- Not changed: the upper step limit (still on the window's own speed: 1.25 x target, at most 0.85 m, relaxed walk), upright torso
  targets, ACP_GAIT_STRIDE_W 8 (40 gave giant, tilted steps), ACP_SPEED_BAND 0, STABLE_MULT off, planner weights, face-contact terms,
  turn-rate cap and arm symmetry (on, as in M_gait since 31,250), families (all C_tg; no apparatus tiles).
- Not chosen: gating stairs / approaches out (they are out already, 1.1); a stronger planner ranking alone (the planner picks footholds
  on routes, the shrink is in the tracker's own gait on level ground, and ST_gait31 held the stride with the same ranking).

Fixed score on the same checkpoints (probe, 4,096 envs x 600 steps, `fix_b31000.json`, `fix_M_latest.json`):

| | 31,000 | M_gait latest | difference |
|---|---|---|---|
| score per clean window, old | 0.306 | 0.282 | 0.024 |
| score per clean window, fixed | 0.261 | 0.197 | 0.064 |
| gait_style per second on level steps, old (W 100) | 14.9 | 15.4 | -0.5 |
| gait_style per second on level steps, fixed (W 200) | 24.5 | 20.5 | +4.0 |

### 2.1 Pace ramp added after the coordinator's gamepad evidence (final flags)

`ACP_GAIT_STYLE_V1=0.50`: the score's speed factor is smoothstep(v; 0.05, V1); V1 was 0.15, so everything from 0.15 m/s up counted as
walking. With 0.50 the level-ground gait pay grows with pace up to 0.50 m/s and no further (no pay for running; the route limit is
0.8 m/s). It acts only on level-walking steps: within 1 m of a face the term is off and pace_near_obstacle (over 0.40 m/s) still
slows the approach, so "normal pace between obstacles, short steps for the last metre" is what is paid. Chosen over ACP_SPEED_BAND=1
because that band acts on move2goal everywhere, including in front of faces, and came with the giant / tilted steps of the AMP-tree runs.

Final flags on the same checkpoints (probe v2, 4,096 envs x 500 steps, `fix2_*.json`):

| | 31,000 | M_gait latest | difference |
|---|---|---|---|
| score per clean window, old | 0.306 | 0.282 | x 1.09 |
| score per clean window, final | 0.202 | 0.115 | x 1.76 |
| gait_style per second on level steps, old (W 100) | 14.9 | 15.4 | -0.5 |
| gait_style per second on level steps, final (W 200) | 18.5 | 11.8 | +6.7 |
| move2goal per second on level steps (for scale) | 35.7 | 36.5 | |

Final score by window speed at 31,000: 0.06 at 0.15-0.25 m/s, 0.20 at 0.25-0.35, 0.32 at 0.35-0.45, 0.33 at 0.45-0.60, 0.42 above.
Per goal step the level terms now charge M_gait's shuffle 0.12 x (6.7 + 1.25) = 0.95 / s, against the 1.1 / s it gains from
pace_near_obstacle (before: 0.13 / s). Unit checks added: a good walk at 0.50 m/s scores 0.896 against 0.367 at 0.25 m/s; the ramp never
pays more than without it; giant / tilted steps stay under a tenth of the good walk. Dwelling slowly on level ground now pays
200 x 0.02-0.06 = 4-12 / s against 18.5 / s for the 31,000 walk and 60-80 / s for a good walk at 0.5 m/s.

Reward-hacking check (per second, this term only; rule of 2026-11-14; "fixed" column = VREF + SMULT before the pace ramp, which only lowers it):

| behaviour under a walking command | old (W 100) | fixed (W 200) |
|---|---|---|
| standing at an obstacle foot | 0 | 0 (speed gate; not level within 1 m of a face) |
| stepping in place at an obstacle foot | 0 | 0 |
| attempting / climbing the obstacle | 0 | 0 (not level; every other term unchanged) |
| slow shuffle on the run-up (0.20 m/s, spread 0.20 m; unit case) | 41 | 15 |
| slowing with a shorter step (0.20 m/s, spread 0.29 m; unit case) | 87 | 82 x 0.5 = 41 |
| measured: M_gait's shuffle / the 31,000 walk on level steps | 15.4 / 14.9 | 20.5 / 24.5 |

Standing or stepping in place never pays more than climbing (both 0). Dwelling slowly on level ground instead of reaching the obstacle
pays less per second than walking normally (7.5 against 24.5 / s at 0.10 m/s). Per metre of level ground the slow walk still collects
more, because move2goal pays per second above 0.1 m/s (that is the old incentive, not new): 550 against 202 per metre before the fix
(2.7 x), 425 against 240 after (1.8 x). Watch: level share of goal steps must not rise above about 0.10 while success falls.

Tests (`dev/stride_fix/run_tests_sf.sh` -> `tests_sf.txt`, `tlog/`): new unit test `acp/gait_style_vref_test.py` (9 checks: normal walk
unchanged, slowing with a shorter step loses over 40 %, slow shuffle under a fifth, standing 0, giant / tilted / slow-giant not paid
more, score never rises as the step shrinks, slowing at a fixed short step gains under 0.03), turn_arm_test, gait_style_test (flags
off), planner ranking with the old and the fixed score, the 10 C suites, fix-flags-off hash against M_gait's tree, family smoke, sim
smokes, realism gate dry run. Result and tree / flags hashes: see the launch section.

## 3. Relaunch

- M_gait stopped 2026-12-04 02:32:20 UTC (TERM, exit 143, reason in its progress.log; newest checkpoint 31,250, latest.pt about 31,320;
  folder `B/runs/M_gait_1gpu` kept; its export / gait100 / gs100 tmux sessions closed).
- Tests green 03:36:58 UTC: `B/dev/stride_fix/TESTS_GREEN` = tree bcea253ca4f0014b, flags block af8c573f19bd62e4. All unit suites pass
  (12 checks in the new test); fix flags off = hash identical to M_gait's tree (3d4aef101b9c); family smoke, sim smokes and the realism
  gate pass. The 60-step hash is the same with the fix flags on, as expected: the first clean 1.2 s window needs 61 steps; the 400-step
  smoke shows the term live (5.8 / s per goal step at W 200 in the flat-heavy test mix).
- **M_gait2 launched 2026-12-04 03:37:32 UTC** on acp: `B/runs/M_gait2_1gpu`, from backups/s3_ft1_20261201 ckpt_031000 (sha
  d43e079a0fca), all C_tg families (no apparatus tiles), 12,000 envs, END 36,000, own walks.jsonl / probe folder, realism gate ok
  03:37:55. Launcher `B/dev/stride_fix/launch_M_gait2.sh` (copy in the run folder). tmux M_gait2_train / _export / _gait100 / _gs100.
- Flags diff against M_gait (flags_used.txt, walk-log paths aside): `ACP_GAIT_STYLE_W` 100 -> 200, plus `ACP_GAIT_STYLE_VREF=0.35`,
  `ACP_GAIT_STYLE_SMULT=1`, `ACP_GAIT_STYLE_V1=0.50`. Code diff: `acp/gait_style.py` (3 switches, default off) + the new test file.
- Evals: desktop unit `eval-mgait2-watch` (`eval/out/M_gait2_watch/watch_M_gait2.sh`, table `eval/out/M_gait2_watch/table.txt`; the
  old unit eval-mgait-watch was already not loaded); acp2 tmux `appMgait2` (`evalkit_C/score_Mgait2.sh 9`, course ours_v3, latch v1,
  out `eval/apparatus_v3/M_gait2_<it>_<fixed|vary|pad>`). appMgait and the other scorers were not touched.

## 4. First gs100 lines of M_gait2

**None from this launch.** The coordinator stopped M_gait2 on acp at iteration 31,050 (03:48:26 UTC, progress.log: "the run moves to the
8-GPU node acp8 ... resumes from latest.pt in runs/M_gait2 with 96,000 envs"), before the first gs100 window. So whether the stride holds
is NOT verified. What the 54 iterations on acp show (means over 31,001-31,054, no stride number yet): trainer healthy (9.0 s per
iteration, kl 0.015, std 0.222), level share of goal steps 0.077, logged score on level steps 0.107, gait_style 19.5 / s on level steps
(0.027 per goal step, M_gait's first window: 0.021), tilt95 9.8 deg, giant windows 0.11 per 100, turn yaw rate 0.33 rad/s, shoulder ratio
1.16, planner gstyle part 0.98. The check stands for the acp8 run: gs100 stride at 31,200 not under 0.22 m (M_gait: 0.221 at 31,100,
0.203 at 31,200, 0.190 at 31,300). With 96,000 envs the level-walking sample per iteration is 8 x larger; the reward and flags are the same.
On acp8 the gs100 watcher, export watcher and both eval watchers must point at the run folder used there.

## 5. Open

- Gamepad latch hypothesis (1.6): not supported by the training rollouts, not tested on the deploy path. Owner needed on the deploy / eval
  side for the scripted walk -> turn -> walk replays.
- If the stride holds but does not lengthen: the next lever is the same ramp with a higher top (V1 0.60) or the level radius (1.0 m)
  so more of the ground between obstacles counts as level (level walking is 7-12 % of goal steps). Not both at once.
- Ledger row and RECIPE: `models/acp/LEDGER.md` row written; RECIPE only if the change is kept.


## 6. Approach multipliers (2026-12-04 04:40-05:00 UTC; diagnostic run L_gait)

**How they work** (`acp/approach_terms.py`, `ApproachWeights`; updated once per training iteration in `acp/train.py`). One bounded
multiplier per constraint scales one approach term's base weight. Each iteration: rate = events per crossing (descent: per descent
landing), EMA over about 50 iterations, then `lam += 0.05 x (ema - target)` when the EMA is above the target, `lam += 0.05 x (ema -
(target - band))` when it is below the band, unchanged inside the band; clamped to [lo, hi]. Iterations with fewer than 50 crossings (20
descent landings) do not move it. The state is written to `<run>/approach_state.json` every iteration and loaded at start **only if that
file is in the run folder**; with no file the multipliers start at `init` or `lo`.

| constraint | term it scales | target, band | lo, hi | start with no state file |
|---|---|---|---|---|
| face_before_lift | face_contact_any_phase (penalty) | 0.10, 0.03 | 0.5, 2.0 | 0.5 |
| stance_gap | stance_near_face (base weight 0 in these flags: the multiplier has no effect) | 0.05, 0.02 (flag) | 0.5, 2.0 | 0.5 |
| desc_far | desc_land (reward) | 0.30, 0.10 | 0.5, 1.5 | 1.0 |
| desc_short | desc_support (penalty) | 0.10, 0.03 | 0.5, 2.0 | 1.0 |
| desc_nose | desc_nosing (penalty) | 0.10, 0.03 | 0.5, 2.0 | 1.0 |

**What the 31,000 baseline had** (`runs/s3_ft1/metrics.jsonl`, 100-iteration means, identical in every window from 30,400 to 31,100):
face_before_lift **2.0**, stance_gap 2.0, desc_far 1.5, desc_short 2.0, desc_nose 0.5, i.e. at the caps (desc_nose at its floor), with
rate EMAs 0.23 (face, target 0.10), 0.29 (desc_short), 0.85 (desc_far), 0.03 (desc_nose). The backup `backups/s3_ft1_20261201` holds
checkpoints only, no approach_state.json.

**What the restarts from 31,000 did.** `launch_M_gait2.sh` (and M_gait, C before it) copies only `ckpt_031000.pt`; no
approach_state.json. So the multipliers were reset: face 2.0 -> 0.5, desc_short 2.0 -> 1.0, desc_nose 0.5 -> 1.0, desc_far 1.5 -> 1.0,
and climbed back to the caps in about 150 iterations (M_gait2 1-GPU log, 50-iteration means: face 0.67, 0.94; coordinator's 8-GPU
numbers: 1.25 -> 1.85 -> 2.0 by 31,150). Section 1.3's "0.9 -> 2.0" is this reset ramp, not a rise above what 31,000 was trained with:
the baseline policy was trained at 2.0. So the policy and its critic saw face contact at a quarter to a half of its trained price for
the first 100-150 iterations, then the price doubled again, in exactly the window where the stride falls. The targets are also not met
by the 31,000 policy on this mix (face EMA 0.27-0.34 against 0.10), so with an adaptive rule the cap is where it always ends.

**L_gait** (`runs/L_gait_1gpu`, acp2, launcher `dev/lam_hold/launch_L_gait.sh`): exactly M_gait2 (tree bcea253ca4f0014b, its flags, the
31,000 baseline, 12,000 envs), END 31,750, with one change: `approach_state.json` seeded with the s3_ft1 values above and
`ACP_APPROACH_FREEZE=1` (new switch, default off, two lines in `acp/approach_terms.py`: the multiplier update is skipped, the rate EMA
is still computed and logged). This removes the reset and the ramp; it does not weaken face contact (the penalty is at its cap from
the first iteration; ring geometry, base weights and pace_near_obstacle are untouched). Tests: unit test off = identical multipliers
to the unpatched class over 400 updates, on = held; flags-off 60-step hash equal to the stride-fix tree's.

Reading: stride at 31,200 / 31,300 holding at 0.22 m or more (M_gait: 0.203 / 0.190; M_gait2 8-GPU: 0.202 at 31,200) = the reset ramp is
the cause, and every restart must carry the multipliers (copy approach_state.json with the checkpoint). Stride falling the same way =
the ramp is not the cause; the cap value itself or the pace term is, and that is a different (user-rule) question. The gs100 lines of
L_gait also carry face contacts and strikes per crossing and the face / pace reward per goal step, so the price is visible.

First gs100 line of L_gait (05:07:32 UTC, it 31,100): stride_mean 0.225 m, cadence 2.84, short_share 0.458, gait_score 0.097, tilt95 9.9 deg, giant_per_100 0.196; price: face_per_crossing 0.078 (M_gait2 8-GPU, same window: 0.069), strikes_per_crossing 0.0079 (0.0092), face reward per goal step -0.084 (-0.061, multiplier mean 1.55 there), pace_near_face 0.366 m/s (0.363); multipliers 2.0 / 2.0 / 1.5 / 2.0 / 0.5 as held. Not yet discriminating: M_gait and M_gait2 also read 0.221 at 31,100; the 31,200 (about 05:22 UTC) and 31,300 (about 05:37 UTC) lines decide.

## 7. Limits and pace tests (2026-12-04 05:26-05:50 UTC; diagnostic runs T_lim and T_pace)

**Why.** L_gait (multipliers held at the baseline's caps) fell like the others: 0.225 -> 0.209 m at 31,200. So the multiplier reset is
not the main cause. Memory rule "check training limits first": diff the limits against the run that kept the behaviour.

**Correction to the brief.** The run that produced 31,000 (s3_ft1, last restart on `flags_pqv2.env`, sha 372b375b5c29) did NOT use
KL 0.02 / LR 1e-4. It used the tight fine-tune limits; fix31 used the loose ones (KL 0.02, LR ceiling 1e-4, entropy 0.003, std ceiling
1.6 x, no anchor) and fix31 did not keep the stride (ARMS_FLAT_STEPS_20261203.md: 99 % of flat steps under 0.20 m at 32,500, shuffle
already at 31,500; smpf kept 0.31 m for 3,000 iterations on the tight limits). So "s3_ft1 / fix31 limits" are two different things; T_lim
uses s3_ft1's, the only ones under which the stride is known to have held.

**Flags diff, s3_ft1 (effective `flags_pqv2.env`) against M_gait2_1gpu (`flags_used.txt`)**; node copy `dev/t_lim/ft1_flags_used.txt`.

| group | s3_ft1 (produced 31,000) | M_gait2 (= C / C_tg / M_gait for these rows) | measured |
|---|---|---|---|
| target KL (`ACP_FT_KL`) | 0.004 | unset = stage 3's 0.01 | KL reached: 0.0015 against 0.014 (9 x) |
| actor LR | ceiling 2.5e-5 (`ACP_FT_LR_MAX`), pinned there | no ceiling (1e-2), start 1e-4 (`ACP_FT_LR0`) | 2.5e-5 against 5.2e-5 (fix31: 1e-4) |
| planner LR0 (`ACP_FT_PLR0`) | 2.5e-5 | 1e-4 | no effect after the ramp (FT_IT0 23,000 + 1,000) |
| policy clip (`ACP_FT_CLIP`) | 0.1 | unset = default | |
| entropy (`ACP_FT_ENT`) | 0.001 | unset = stage 3's 0.002 | |
| std ceiling (`ACP_FT_STD_CAP`) | 1 (at the anchor's std) | 0 | std 0.2215 constant against 0.222 -> 0.240 in 250 its (fix31: 0.35) |
| anchor (`ACP_FT_ANCHOR_W`, `_CKPT`) | 0.1 to init_ckpt_023000 | 0, none | anchor KL 0.092-0.095, flat over 30,000-31,100 |
| families (`ACP_GOAL_FAM_W`) | 16 on, 4 off (ext_homes, ext_street_front, ext_tight_spots, corridor) | all 20 on | |
| data cfg | ft_s3_df.json | ft_s3_df_v5zb_nh_ns.json (apparatus tiles) | |
| stability multiplier (`ACP_STABLE_MULT`) | 1 | 0 | |
| speed band / cap (`ACP_SPEED_BAND`, `ACP_VMAX_CAP`) | 1, 0.5 m/s | 0, 0 (release speed rule) | |
| strike perturbation / release | 1 / 1 | 0 / 0 | |
| foot ring (`ACP_RING_PAD`, `ACP_RING_FACE_ALL`) | off | 1, 1 (padded ring, face contact on all ring parts) | |
| arm terms | style 1.0, pose 0.5, wall 0.5 | style 3, pose 3, wall 2, + ARM_FWD 3, ARM_SWING 4, ARM_SYM 3 | |
| gait terms | none | GAIT_STYLE (W 200, VREF, SMULT, V1), GAIT_STRIDE (W 8), GAIT_SLOPE, OVERLIFT (W 3) | |
| turn terms | none | TURN_GATE (15 deg, 8 s), TURN_RATE_CAP (0.8 rad/s, W 6) | |
| approach base weights (`ACP_APPROACH_W`) | defaults | stance_near_face, planned_near_face, liftoff_distance = 0 (+ AT_* tunables) | |
| planner quality (PQ3 / PQ_*) | pqv2 only | PQ3 block (STAIR_LAND W 8, FHW, BUMP ...), PQ_SHORT, PQ_GSTYLE, PQ_GIANT, PQ_STRIKE_W | |
| step fixes (`ACP_FIX_*`) | none | LIFTBIN, STAIR_LAND_FWD, STEP_OVER_DMIN 0.2 | |
| train arguments | 96,000 envs / 8 ranks, replay 8e6, rec 12,000, probe 720 | 12,000 envs, replay 1e6, rec 1,500, probe 90 (8-GPU run: as s3_ft1) | rest identical |

Reading: the optimiser block is the one group that separates every run that kept the stride (s3_ft1, smpf r1-r8: tight) from every run
that lost it (smpf r9, fix31, C, C_tg, M_gait, M_gait2, L_gait: loose), across different reward sets. The reward-side rows changed in
steps over those runs and the stride fell in each. Most likely single culprit: the limits (std ceiling + KL / LR), i.e. T_lim's change.
Caveat for T_lim: under these limits the policy moves about 9 x less per update, so "stride holds" over 600 iterations shows the loose
limits are what lets the stride go, not that the gait reward can lengthen it; whether the tight limits still let the obstacle skills
learn is the 2026-12-02 finding (they did not: LR pinned, strikes flat). A middle setting (std ceiling alone) is the next test if T_lim holds.

**s3_ft1's own stride over its last 500 iterations: not available from its metrics** (`metrics.jsonl` has no gait terms; they were added
with C). What it shows for 30,000-31,100, 100-iteration means: KL 0.00152-0.00153, LR 2.5e-5, action std 0.2214-0.2215, anchor KL
0.092-0.095, all flat, so the policy was nearly stationary there; the stride evidence is the eval (0.315 m at 31,000) and smpf's 0.31 m.

**Stopped** (TERM, checkpoints and folders kept, reason in each progress.log, 05:29:46 UTC): U_gait on acp (level stride 0.132 -> 0.141
-> 0.138 m over 35,350-35,750: the fixed score does not unlearn the shuffle on the full mix; newest ckpt_035750) and L_gait on acp2
(0.225 -> 0.209 m; newest ckpt_031250).

**Launched** (`dev/t_lim/launch_T.sh T_lim|T_pace`, copy in each run folder; no code change, tree bcea253ca4f0014b; 31,000 baseline sha
d43e079a0fca; 12,000 envs; END 31,600; approach_state.json = the baseline's multipliers 2.0 / 2.0 / 1.5 / 2.0 / 0.5, not frozen):
- **T_lim**, acp, `runs/T_lim_1gpu`, 05:30:48 UTC: M_gait2 flags + `ACP_FT_KL=0.004 ACP_FT_LR_MAX=2.5e-5 ACP_FT_PLR0=2.5e-5
  ACP_FT_CLIP=0.1 ACP_FT_ENT=0.001 ACP_FT_STD_CAP=1 ACP_FT_ANCHOR_CKPT=runs/finetune_ft1/init_ckpt_023000.pt ACP_FT_ANCHOR_W=0.1`, and
  `ACP_FT_LR0` / `ACP_FT_LR0_IT` emptied (the checkpoint's LR 2.5e-5 is kept, as in s3_ft1's restarts). No reward change.
- **T_pace**, acp2, `runs/T_pace_1gpu`, 05:30:50 UTC: M_gait2 flags + `"pace_near_obstacle":0` in `ACP_APPROACH_W`. Diagnostic only, not
  a proposed setting (user rule: face contacts have priority). Reward-hacking check: the term is a penalty on pelvis speed above
  0.40 m/s within 1 m before a face; standing or stepping in place pays 0 with or without it, so removing it cannot make standing at
  an obstacle pay more than crossing. The gs100 lines carry face_per_crossing, strikes_per_crossing, face / pace reward per goal step.

Verdict rule (stride_mean in gs100; M_gait2 0.221 / 0.202 / 0.191 and L_gait 0.225 / 0.209 at 31,100 / 31,200 / 31,300): a run at 0.22 m
or more at 31,200 and 31,300 names its change as the cause; both falling = neither, next the reward-side rows one at a time.

First gs100 lines (it 31,100; not yet discriminating: M_gait / M_gait2 0.221, L_gait 0.225 there). T_lim 05:48:49 UTC: stride_mean 0.237 m, cadence 2.84, short_share 0.425, gait_score 0.102, tilt95 10.7 deg, face_per_crossing 0.075, strikes_per_crossing 0.0083, multipliers 2.0 / 2.0 / 0.5 / 1.5; optimiser over 31,050-31,100: KL 0.0030, LR 2.5e-5 (1.0e-5 at 31,100), std 0.2215, anchor KL 0.113. T_pace 05:48:51 UTC: stride_mean 0.234 m, cadence 2.87, short_share 0.432, gait_score 0.103, tilt95 9.8 deg, face_per_crossing 0.074, strikes_per_crossing 0.0079 (L_gait: 0.078 / 0.0079), pace reward 0 (L_gait -0.043 per goal step), pace_near_face 0.377 m/s (0.366); KL 0.014, LR 5.3e-5, std 0.224. 0 tracebacks in both. Due: 31,200 about 06:03, 31,300 about 06:17 UTC.

## 8. Exact control and anchor-only test (2026-12-04 06:20-06:35 UTC; diagnostic runs C_ft1 and T_anchor, prepared, waiters armed)

**Why.** T_lim and T_pace both held their stride at 31,200 and 31,300 (0.233 / 0.233 and 0.230 / 0.230 m against M_gait2's 0.202 / 0.191).
Two facts frame what that means: (1) s3_ft1 itself was shortening slowly (eval flat stride 0.388 m at 23,000 -> 0.315 m at 31,000,
ARMS_FLAT_STEPS B4), and the restarts lose about 3 cm in 200 iterations; (2) no restart of 31,000 on s3_ft1's exact code and flags has
ever been run, so "how much does a plain restart cost" is unknown. No new reward terms or features in either run.

**C_ft1 (acp, `runs/C_ft1_1gpu`, after T_lim ends): the exact control.**
- Code: `backups/s3_ft1_20261201/setup/code_pqv2`, every file checked against `setup/code_hash_pqv2.txt` (0 mismatches; identical to
  `runs/finetune_ft1/code_pqv2`). Which tree produced 31,000: s3_ft1's supervisor log shows the trainer started 2026-12-01 21:29:41 UTC
  with `code_pqv2/config/sim_realism.yaml` and exited rc=0 at 23:17:45 (31,000); the pqv2 switch was at 19:35 from 29,500. Not code_df.
- Flags: `setup/flags_pqv2.env` (sha 372b375b5c29) unchanged, plus one last line pointing `ACP_POOL_WALKLOG` at the run's folder. Its
  effective ACP_ / X2_ set is identical to `dev/t_lim/ft1_flags_used.txt` (diff empty). Tight limits, anchor 0.1, speed band, 0.5 m/s cap.
- Data: `runs/finetune_ft1/cfg/ft_s3_df.json` (the path s3_ft1's gate used; byte-identical to the backup copy; 16 families on, ext_homes /
  ext_street_front / ext_tight_spots / corridor off by `ACP_GOAL_FAM_W`). No `SIM_REALISM_OVERRIDE`; the tree's own realism gate must pass.
- State: `approach_state.json` and `zone_state.json` of s3_ft1 **as of 31,112** (the run went on 112 iterations after 31,000; no copy at
  31,000 exists anywhere). Multipliers 2.0 / 2.0 / 1.5 / 2.0 / 0.5 are at their caps; zone stage 0, fixed (`ACP_ZONE_AUTO=0`).
- Not the same as s3_ft1 (as in every 1-GPU restart): 1 GPU / 12,000 envs (8 ranks / 96,000), replay 1e6 (8e6), rec 1,500 (12,000), probe 90
  (720), and an **empty** pool archive and replay (s3_ft1's 16 GB archive is not carried, as in M_gait2 / T_lim / T_pace). Train arguments
  otherwise s3_ft1's (the argument lists of the two trees are identical).
- Stride measurement (this tree has no gait metrics):
  1. Desktop: pairs exported at 31,250 and 31,500 (`runs/C_ft1_1gpu/export_watch.sh`, every 250th) -> the 161-route eval + `flat_gait.py`,
     the settings of `eval/out/M_gait2_watch`; unit `eval-cft1-watch` (25 GB cap), table `eval/out/C_ft1_watch/table.txt`. Baseline through
     the same eval: s3_ft1's own 31,000 pair (started 06:25 UTC).
  2. In the simulator, after the run ends (one GPU job at a time): `dev/c_ft1/probe_C.sh` runs `dev/stride_drop/probe3.py` (750 steps, 4,096
     envs) on the M_gait2 tree with M_gait2's flags and mix as one measuring stick for 31,000, C_ft1 31,250 / 31,500 / 31,600 and M_gait2
     31,500; lines "probe: <tag> level stride ..." in `runs/C_ft1_1gpu/progress.log`, JSON in `dev/stride_drop/out/c_*.json`. Earlier
     reading of 31,000 on this probe (`t_b31000`): level stride 0.252 m, short share 0.366, cadence 2.77 /s. About 12 min per probe.
- Reading: C_ft1 keeps 31,000's stride (desktop about 0.315 m, probe about 0.25 m) -> a restart alone is free and the loss is in what the
  restarts changed. C_ft1 loses about 3 cm by 31,250 -> the restart itself (empty pool / replay, 12,000 envs) costs it, and every
  single-change test must be read against C_ft1, not against 31,000.

**T_anchor (acp2, `runs/T_anchor_1gpu`, after T_pace ends): the anchor alone.** M_gait2's code (tree bcea253ca4f0014b) and flags plus one
block: `ACP_FT_ANCHOR_CKPT=runs/finetune_ft1/init_ckpt_023000.pt ACP_FT_ANCHOR_W=0.1`. KL target, LR ceiling and start LR 1e-4, clip,
entropy and std ceiling stay M_gait2's (loose). Same watchers as T_lim (export, gait100, gs100 with the price fields), same seed for
the approach multipliers. No reward change (the anchor is a KL pull on the policy, as s3_ft1 had), so no reward-hacking table applies.
Verdict rule as section 7: 0.22 m or more at 31,200 and 31,300 names the anchor as what holds the stride.

**Launchers** (node, `dev/c_ft1/`): `launch_C.sh` (C_ft1; DRY=1 passed 06:24 UTC), `launch_T_anchor.sh T_anchor` (= `dev/t_lim/launch_T.sh` +
the T_anchor case; DRY=1 passed on both nodes), `probe_C.sh`, `wait_launch.sh RUN "command"`: waits until RUN has DONE / FAILED, no
`python -m acp.train` process (ps, not pgrep -f) and no GPU compute app on three checks 20 s apart, then launches; it never stops anything.
Waiter sessions: tmux `C_ft1_wait` on acp (after T_lim_1gpu), `T_anchor_wait` on acp2 (after T_pace_1gpu); logs
`dev/c_ft1/wait_after_<run>.log`. Expected: T_lim / T_pace end about 07:01 UTC, launches about 07:03, both runs end about 08:30 UTC,
C_ft1's probes hold acp's GPU until about 09:30 UTC.

**Launched and verified (07:09 UTC).** C_ft1 07:04:53 (gate ok 07:05:23; it 31,008, 8.0 s/it, KL 0.0029, LR 2.5e-5, std 0.2214, anchor KL 0.104; flags_used = ft1_flags_used.txt except the walk log; 0 tracebacks); T_anchor 07:06:00 (gate ok 07:06:22; it 31,006, 8.0 s/it, KL 0.017, LR 1e-4, anchor KL 0.130; flags differ from M_gait2 only in the two anchor lines and own walk log / probe paths; 0 tracebacks). Both end about 08:26 UTC; C_ft1 probes until about 09:30. Waiter sessions have exited.

## 9. Is the held / lost split a launcher artefact? (2026-12-04 07:50-08:00 UTC; diagnosis only, control run T_ctrl armed)

**Concern.** Three single changes hold the stride (T_lim, T_pace, T_anchor) and three runs lose it (M_gait, M_gait2, L_gait); the held ones
all come from `launch_T.sh`. No run with the T launcher and no change existed.

**Stride per 100 iterations (gs100.jsonl; stride_mean m / short share):**

| run | 31,100 | 31,200 | 31,300 | 31,400 | 31,500 | 31,600 |
|---|---|---|---|---|---|---|
| M_gait (1 GPU) | 0.221 / 0.474 | 0.203 / 0.539 | 0.190 / 0.591 | | | |
| M_gait2 (8 GPU, 96,000 envs) | 0.221 / 0.468 | 0.202 / 0.540 | 0.191 / 0.587 | | | |
| L_gait | 0.225 / 0.458 | 0.209 / 0.512 | stopped 31,257 | | | |
| T_lim | 0.237 / 0.425 | 0.233 / 0.448 | 0.233 / 0.447 | 0.227 | 0.230 | 0.231 |
| T_pace | 0.234 / 0.432 | 0.230 / 0.450 | 0.230 / 0.447 | 0.234 | 0.242 | 0.239 |
| T_anchor | 0.233 / 0.438 | 0.229 / 0.465 | (running) | | | |

**What is identical in all six** (checked on the run folders): start checkpoint sha d43e079a0fca, START_IT 31000, cfg folder (hash
535a720e629c), `--seed 0`, run.sh after replacing the run name (hash d051c49ab499 for the five 1-GPU runs: same train line, 12,000 envs,
replay 1e6, rec 1,500, probe 90), empty pool archive and replay at start, zone state fresh (stage 0 from 31,000). `--iters` (END 36,000 /
31,750 / 31,600) is used only as the loop end in `acp/train.py`, not by any schedule.

**Differences found:**

| | M_gait | M_gait2 | L_gait | T_pace | T_anchor | T_lim |
|---|---|---|---|---|---|---|
| launcher | launch_ST_gait | launch_M_gait2 + move to acp8 | launch_L_gait | launch_T | launch_T (+case) | launch_T |
| code tree | a2936e3f (no stride fix) | bcea253c | d037c0eb (= bcea253c + 2-line freeze switch in approach_terms.py) | bcea253c | bcea253c | bcea253c |
| flags vs M_gait2 | no VREF / SMULT / V1, style W 100 | - | ACP_APPROACH_FREEZE=1 | pace_near_obstacle 0 | anchor 0.1 | s3_ft1 limits |
| approach multipliers at 31,001 | reset 0.5 / 0.5 / 1 / 1 / 1, at caps by ~31,200 | 0.9 / 1.0 / 1.5 / 1.4 / 1.0 (carried from 54 1-GPU iterations), caps by ~31,100 | 2 / 2 / 1.5 / 2 / 0.5 held | 2 / 2 / 1.5 / 2 / 0.5 free (stayed) | same | same |
| GPUs / envs | 1 / 12,000 | 8 / 96,000 (replay 8e6) from 31,054 | 1 / 12,000 | 1 / 12,000 | 1 / 12,000 | 1 / 12,000 |
| LR at 31,001-31,010 | 7e-5, 3e-5 | 4e-5 (8 GPU: 3e-5 .. 1e-4) | 7e-5, 7e-5 | 7e-5, 4e-5 | 7e-5, 7e-5 | 2.5e-5 |
| KL / std at 31,200 | 0.016 / 0.2306 | 0.010 / 0.2354 | 0.013 / 0.2311 | 0.014 / 0.2297 | 0.015 / 0.2227 | 0.003 / 0.2215 |
| gs100 watcher | M_gait's (8 lines differ: price fields) | M_gait2's | L_gait's | L_gait's copy | L_gait's copy | L_gait's copy |

**Reading.**
- The start-rate jump (ACP_FT_LR0 1e-4 at 31,000) is NOT what splits them: T_pace and T_anchor have it (LR 3e-5 to 7e-5 from the first
  iteration, KL 0.012-0.016, same as M_gait / L_gait) and hold. Only T_lim lacks it.
- Seed, env count, cfg, train line, pool / replay and flag quoting do not split them either (identical, or differ only for M_gait2's 8-GPU move).
- M_gait and M_gait2 are not like-for-like with the T runs: multipliers reset, and M_gait2's readings are from the 8-GPU run.
- **L_gait is the like-for-like lost run and is already almost the control**: same launcher pattern, same seed file for the multipliers
  (sha bcaa8d1c108e), same run.sh, same flags but the freeze switch, and the free multipliers in T_pace / T_anchor never left the held
  values. Its evidence is thin: two readings (0.225, 0.209), stopped at 31,257. Against it the three T runs are already 0.008-0.012 m
  higher at 31,100 and 0.020-0.024 m at 31,200.
- So no launcher difference explains the split. Either the three changes each hold the stride (T_lim and T_anchor keep the std at 0.222;
  T_pace does not, std 0.2297 like L_gait, so it would be a second mechanism), or the run-to-run spread is about 0.02 m. T_ctrl decides:
  same seed 0 everywhere, so the spread comes from GPU non-determinism only.

**T_ctrl (acp2, `runs/T_ctrl_1gpu`, armed).** `dev/t_ctrl/launch_T_ctrl.sh T_ctrl` = `dev/c_ft1/launch_T_anchor.sh` + a T_ctrl case with an
empty block: M_gait2's flags, tree bcea253ca4f0014b, 31,000 baseline, multipliers carried and free, 12,000 envs, END 31,600, same export /
gait100 / gs100 watchers. DRY=1 passed 07:52:48 UTC. Waiter tmux `T_ctrl_wait` (`dev/t_ctrl/wait_launch.sh`, log
`dev/t_ctrl/wait_after_T_anchor_1gpu.log`) launches when T_anchor ends on its own (it 31,298 at 07:52:42, 8 s/it: about 08:33 UTC).
Readings due: 31,100 about 08:52, 31,200 about 09:06, 31,300 about 09:20, end about 10:00 UTC.
Verdict rule: T_ctrl at 0.22 m or more at 31,200 and 31,300 = the three "holds" are not evidence for their changes (L_gait's drop was
spread, or the freeze switch); T_ctrl at about 0.21 / 0.19 = the changes are real and L_gait stands as the control.

## 10. Speed band alone (T_band) and the slope-stand test on the single-change pairs (2026-12-04 09:20-10:20 UTC; diagnosis only)

**T_ctrl, complete (acp2, DONE 10:14 UTC).** stride_mean 0.225 / 0.202 / 0.194 / 0.187 / 0.187 / 0.193 m at 31,100 ... 31,600 (short share
0.457 -> 0.60). The no-change control loses the stride like M_gait2 and L_gait; the holds of T_lim, T_pace and T_anchor are real.

**T_band (acp, `runs/T_band_1gpu`, launched 09:25:05 UTC).** `dev/t_band/launch_T_band.sh T_band` = `dev/t_ctrl/launch_T_ctrl.sh` + one case:
M_gait2's flags + `ACP_SPEED_BAND=1 ACP_VMAX_CAP=0.5` (as s3_ft1), nothing else. Tree bcea253ca4f0014b, 31,000 baseline sha d43e079a0fca,
12,000 envs, END 31,600, multipliers carried and free, gs100 / gait100 / export watchers (numeric checkpoint names). Realism gate: run.sh's
default `SIM_REALISM_OVERRIDE=v_max_cap_mps=0` is removed for this run (set empty), because the cap now equals `config/sim_realism.yaml`'s
0.5; gate ok 09:25:27 with no override. `flags_used.txt` differs from M_gait2's in exactly those two lines. First iteration 31,001:
12,000 envs, KL 0.0138, LR 4.4e-5, std 0.2214, anchor KL 0, 0 tracebacks. The speed-band code lines are identical in this tree and s3_ft1's.

| run | 31,100 | 31,200 | 31,300 | 31,400 | 31,500 | 31,600 |
|---|---|---|---|---|---|---|
| T_ctrl (no change) | 0.225 / 0.457 | 0.202 / 0.539 | 0.194 / 0.571 | 0.187 / 0.601 | 0.187 / 0.597 | 0.193 / 0.581 |
| **T_band** (band + 0.5 cap) | 0.236 / 0.412 | 0.224 / 0.445 | 0.216 / 0.473 | due 10:28 | 10:42 | 10:56 UTC |
| T_lim / T_pace / T_anchor (section 9) | 0.237 / 0.234 / 0.233 | 0.233 / 0.230 / 0.229 | 0.233 / 0.230 / - | 0.227 / 0.234 | 0.230 / 0.242 | 0.231 / 0.239 |

Reading so far (three readings; the verdict rule of section 7 is 0.22 m or more at 31,200 and 31,300): **the speed band alone does not hold
the stride, it slows the loss to about half** (-0.020 m by 31,300 against -0.031 m for T_ctrl from the same 31,100 footing; it is 0.011 /
0.022 / 0.022 m above T_ctrl). Pace near faces falls with it too (0.375 -> 0.359 m/s; T_ctrl 0.367 -> 0.334). Face contacts and strikes per
crossing are the same as T_ctrl's (0.069-0.073 and 0.007-0.008). The last three readings decide whether it levels off near 0.21 m or follows T_ctrl.

**Slope-stand test on the 31,500 pairs** (desktop deploy sim exactly as `STRIDE_ROBOT_AND_RAMP_20261204.md` question 2: gamepad stack,
perfect maps, stick released for 7 s on the ramp, drift over the last 6 s; then a standing-start climb). Detail, per-drive numbers and the
figure are in that file ("Slope stand on the single-change pairs"). T_pace's pair was missing (its export watcher never exported; exported by
hand at 09:36 with the watcher's own command). 49 drives, three at a time; 2 dropped for a clock slip.

| pair (31,500 unless said) | training level stride at 31,500 | 6 deg: drift in 6 s (m) | 12 deg: drift, median (drives stepping back more than 0.10 m) | planned first step from standing (robot stall inputs) |
|---|---|---|---|---|
| 31,000 baseline, same session | 0.255 probe | -0.02, -0.02, -0.03, -0.02 | -0.01 (2 of 7: -0.31, -0.41) | 0.139 m |
| C_ft1 (exact s3_ft1 recipe) | 0.254 probe | -0.03, -0.03 | -0.42 (5 of 6; worst -0.80) | 0.126 |
| T_anchor (anchor only) | 0.229 gs100 | -0.02, -0.02 | -0.03 (1 of 6: -0.98) | 0.134 |
| T_lim (s3_ft1 limits + anchor) | 0.230 | -0.02, -0.02 | -0.02 (2 of 5: -1.19, -1.30) | 0.133 |
| T_pace (pace term off) | 0.242 | -0.18, -0.69 | -1.11 (6 of 6; -1.05 to -1.26) | 0.148 |
| T_ctrl (no change, stride lost) | 0.187 | -0.10, -0.10 | -0.43 (6 of 6; -0.14 to -0.92) | 0.131 |
| study: fix31 / C / C + band on (E7) | lost | -0.14 / -0.74 / -0.70 | -1.40 / -1.30 / -1.18 (one drive each) | - / 0.118 / - |

**Answer to Q3: no, the slope-stand breakage does not follow the stride drift.**
- T_pace keeps the longest stride of the T runs and has the worst stand (12 deg: 6 of 6 drives step back more than 1 m; 6 deg: 2 of 2).
- C_ft1, the exact recipe that holds the stride completely, steps back on 12 deg in 5 of 6 drives (median -0.42 m), the same as T_ctrl
  (6 of 6, median -0.43 m). On 6 deg it holds (-0.03 m) where T_ctrl moves -0.10 m.
- The stand on 12 deg is already marginal at 31,000: 2 of 7 drives step back 0.3-0.4 m (the study's single drive read 0.00 m). So "23,000-31,000
  hold" is true for 6 deg (8 of 8 drives within 0.03 m) and only mostly true for 12 deg.
- What goes with a good stand is the anchor to 23,000: T_anchor and T_lim hold 6 deg (4 of 4) and most 12 deg drives (8 of 11 within 0.07 m;
  the 3 that go, go far: -0.98 to -1.30 m). What goes with a bad stand: no anchor (T_ctrl, T_pace, fix31, C, E7), worst with the pace term off.
  C_ft1 has the anchor and still slips on 12 deg, so the anchor is not sufficient there; C_ft1 differs from T_anchor in the whole recipe
  (16 families, tight limits, older reward code), not tested apart.
- The planned first step from standing does not separate the runs: 0.126-0.148 m for all five against 0.139 m at 31,000 (C 31,500 0.118,
  C 32,500 0.093). The shrink of that step is not a 500-iteration effect of any of these recipes.
- Standing-start climb: every pair starts on both ramps (2 m in 5.3-5.8 s on 6 deg). T_ctrl climbs with 0.11-0.13 m steps (others
  0.17 m on 6 deg, 0.18-0.33 m on 12 deg), so the short step does show in the climb. T_anchor is slow off the mark on 12 deg (2 m in
  6.5-12.0 s; 2 of 6 drives under 0.5 m in the first 5 s).

**So there are two separate defects after a restart**, not one: (1) the stride loss, stopped by the anchor, the tight limits or the pace term
off, and halved by the speed band; (2) stepping back at zero goal on a slope, present in every un-anchored run and worst without the pace
term, and at 12 deg present even in the exact recipe. Not determined: why (2) happens (whether training has zero-goal stands on slopes at
all was not checked); whether C_ft1's 12 deg slips are its recipe or run-to-run spread of the stand at that slope (6 drives against 7).

**What went wrong in this step.** The first wave unit died at once (relative script path under systemd-run) and the analysis and replay
inside the units failed on the unit's python (no numpy / mujoco); relaunched with absolute paths and the user's PATH, analysis re-run after the
DONE markers. Two T_lim 12 deg drives slipped the clock (walk segments at negative time) and are dropped. Nothing committed; no fix made.

Files: `eval/out/ramp_start_20261204/` (s10_wave.sh, s10_finish.sh, s10_sum.py, fig_s10.py, s10_table.json, s10_summary.txt, runs/*_s10?),
`eval/out/stride_robot_20261204/planner_replay_s10.py`, `planner_replay_s10a.json`, `planner_replay_s10b.json`; figure
`docs/findings/RAMP_SLOPE_STAND_S10_20261204.png`.
