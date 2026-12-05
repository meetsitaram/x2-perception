# Arms and flat-floor baby steps (fix31_1gpu), 2026-12-03

Analysis only: nothing on the node was stopped, patched or restarted. User request (2026-12-03): (1) the arms are not rewarded to
move like the Pico reference motions, especially on flat ground; (2) on the flat floor the robot takes "baby mini steps instead of
normal casual walk". Tools and raw table: `docs/findings/arms_flat_steps_20261203/` (flat_gait.py, flat_gait_summary.py,
flat_gait_table.txt, arm_style_table.py, pico_swing_fit.py, probe_stride.py).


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

## Answer in short

- **Baby steps are new in the loosened-limit runs, not in the 31,000 base and not from the padded ring.** Flat-floor stride (one
  foot, lift-off to touchdown) at 31,000 is 0.315 m at 2.6 steps/s; fix31 31,500 0.166 m at 4.2/s; 32,000 0.145 m at 5.0/s;
  32,500 0.138 m at 5.6/s. The smpf run (no padded ring, same 7 families) did the same thing after the same change: 34,500
  0.314 m at 2.5/s -> 35,000 0.153 m at 4.2/s -> 36,000 0.119 m at 5.6/s. Common to both and only to them: the fine-tune limits
  were loosened (r9 / fix31: LR cap 1e-4, KL 0.02, entropy 0.003-0.006, no anchor, action std allowed above the start), and the
  action std rose at once (fix31 0.22 -> 0.35, pinned at the 1.6x ceiling; smpf 0.22 -> 0.47). The reward has no term that
  prefers a normal stride over a shuffle at the same speed, so once the policy was free to move, the noisier policy settled on
  short, fast steps. The planner followed (planned stride 0.30 -> 0.17-0.20 m), so its targets now ask for short steps too.
- **Arms: the style term cannot ask for an arm swing, and all three arm terms are under 1 % of the walking reward.** With the
  run's settings (shoulder-pitch weight 0.1, sigma 0.5 rad, best match over 32 library steps per gait phase), arms held still at
  the Pico mean pose score 0.887, while real Pico swinging arms score 0.743. Taking the swing out of the Pico arms changes
  nothing (0.744). The tracker never sees an arm target: the actor has no reference input, and the planner gives no arm targets
  on flat ground. Over fix31 the arms went 46 deg backward (shoulder pitch 0.22 -> 0.81 rad, Pico 0.05) and rolled out
  (0.085 -> 0.16 rad). arm_pose went from 0.027 to 0.203 and arm_style from 0.231 to 0.068. Weighted, that is -0.002 and
  +0.0014 per step against move2goal's 0.39.
- **The reference data does not show a normal walk either.** Half of the reference-set weight is the harvested release walks.
  On the flat they have 0.28-0.30 m strides at 2.3-2.6 steps/s and almost no arm swing (0.04-0.05 rad per step, because the
  release's shoulder pitch was kept as recorded). Our Pico flat walks have 0.80 m strides at 1.37 steps/s and 0.28 rad of
  swing. And in stage 3 the reference environments also take the PLANNER's contacts (eta_obs = 1), so the Pico footholds never
  reach the actor.
- **There is no flat family in fix31's goal mix.** `ACP_GOAL_FAM_W` has flat_turns:0, corridor:0, blocks:0 and so on: 7
  families, 2 of 4x4s and 5 of stairs. The only flat walking is the run-up between obstacles.

## A. Arms

### A1. Arm terms that exist and their state in fix31

| term | code | fix31 flag | weight (/s) | what it measures |
|---|---|---|---|---|
| arm_style | next_terms.py (8), env.py:117-119, 1117-1129 | ACP_ARM_STYLE=1 | +1.0 (`ACP_ARM_STYLE_W=1.0`) | exp(-d2/0.5^2), d2 = min over 32 Pico library steps (speed bin, lead foot, gait phase) of sum_j w_j (q_j - q_lib)^2, w = 0.1 for shoulder pitch, 1 otherwise; paid x g_v (speed band), outside waypoint discs |
| arm_pose | next_terms.py (9), env.py:120-121 | ACP_ARM_POSE=1 | -0.5 | roll / yaw / wrists outside the Pico 5-95 % band + margins; pitch behind the Pico p99 + 0.35 rad; forearm pointing back; arm pressed on the body |
| arm_wall | next_terms.py (10), env.py:122-123 | ACP_ARM_WALL=1 | -0.5 | forearm / hand terrain contact > 5 N |
| track_arm | arms.py (ACP_ARM_CMD) | off | (3.0) | arm-command input + tracking reward (swing = shoulder pitch 0.7 x opposite hip pitch, tucked, carry); adds 28 actor inputs (broke export tools on 2026-11-27) |

The weights are still the old 1 / 0.5 / 0.5. The user's "Raise the arm weights -- keep this for the next restart" (2026-12-01,
rough start 3 / 3 / 2) was not carried into fix31 (flags_fix31_ring.env line `ACP_ARM_STYLE_W=1.0 ACP_ARM_POSE_W=0.5 ACP_ARM_WALL_W=0.5`).

### A2. Logged values over fix31 (metrics.jsonl, mean of the first, middle and last 100 records, it 31,001 -> 32,984)

| key | start | middle | end |
|---|---|---|---|
| raw/goal/arm_style (higher = closer to Pico) | 0.231 | 0.119 | 0.068 |
| raw/goal/arm_pose (bad-pose share) | 0.027 | 0.183 | 0.203 |
| raw/goal/arm_wall | 0.0030 | 0.0036 | 0.0038 |
| weighted arm_style + arm_pose + arm_wall per step | +0.0043 | +0.0005 | -0.0007 |
| weighted/goal/move2goal per step | 0.300 | 0.358 | 0.391 |
| ppo/action_std | 0.22 | 0.35 | 0.35 |
| raw/goal/action_rate | 5.2 (it 31,001) | 7.6 | 8.9 |

At their largest, the arm terms are 1.4 % of move2goal at the start and 0.9 % at the end. The bad-pose share went up 7.5 times and
cost the policy almost nothing. In smpf the same thing happened after r9: arm_pose 0.03 -> 0.14 -> 0.49 while std went 0.22 -> 0.47.

### A3. Is the tracker asked to follow Pico arms? No, not in any path that reaches the actor

- The actor sees no reference (env.py docstring): 5-step proprioception, the height scan, nine contact targets and the goal.
  The planner's nine bodies include the hands and elbows, but they are contact targets gated by occupancy. On the flat they are
  masked, and the probe dumps hold only the two feet (`plan_w (16, 2, 3)`).
- Goal environments (50 %, `--goal-share 0.5`): stage-3 G terms only (move2goal 40, standatgoal 20, track_planned_contact 1.5,
  regularisers, our terms). There is no joint tracking.
- Reference environments (the other 50 %): track_joint_pos = exp(-sum over all 31 joints (q - q_ref)^2 / 2.0^2), weight 2.5.
  That is a loose, whole-body pull (raw 0.79 -> 0.75 over fix31, weighted 0.0375 per step). Half of this reference weight is
  the harvested release walks, whose arms have no swing. In stage 3 the contacts the actor sees come from the planner (eta_obs 1),
  not from the reference.
- There is no e_joint or contact_match weighting of the arm joints in stage 3. Table 3's contact terms are weighted 0, and
  track_planned_contact covers the planned bodies, which are the feet on flat ground.

### A4. The style term rewards still arms more than swinging arms (arm_style_table.py: Pico library, steps near 0.4 m/s held out of the table, 0.4 m/s bin)

| arm motion scored | run settings (W_PITCH 0.1, sigma 0.5) | W_PITCH 1.0, sigma 0.5 | W_PITCH 1.0, sigma 0.25 |
|---|---|---|---|
| real Pico step (with swing) | 0.743 | 0.688 | 0.450 |
| Pico step, shoulder-pitch swing removed | 0.744 | 0.686 | 0.369 |
| arms still at the Pico mean pose | **0.887** | **0.849** | **0.535** |
| 31,000 median arm pose, still | 0.745 | 0.689 | 0.248 |
| 32,500 median arm pose, still | 0.022 | 0.001 | 0.000 |

Cause: the term takes the nearest of 32 library steps at each phase sample. An arm held at the mean is never far from some
step, while a real swing is matched against steps whose phase timing differs. With the pitch weight at 0.1, the swing has no
influence. The term was built as "style, not exact", and it does catch the bad 32,500 pose (0.02), but at weight 1 / s that
costs at most 1 / s against 40 / s of move2goal.

Pico swing (pico_swing_fit.py, pico1128 cross_flat): shoulder pitch sd 0.14 rad. It follows the opposite hip pitch with
corr 0.64 and gain K = 0.31 (arms.py's swing mode uses 0.7). The original loco flat set gives K = 0.48, corr 0.38.

### A5. Arm root cause

(1) No arm-swing objective exists in any active term: style prefers still arms, pose only bounds the pose, and the actor has no
arm target. (2) The arm terms are ~1 % of the walking reward (user decision 2026-12-01 to raise them not applied). (3) With the
loosened limits (std 1.6x, no anchor) the arms drift where the dominant terms do not care: backward (0.81 rad) and out.

## B. Flat-floor baby steps

### B1. Measurement (flat_gait.py; desktop CPU; existing eval trajectories, perfect maps, real foot, perturbation off)

Flat step = an alternating touchdown (load > 40 N, harness stance rule) where the lift-off, landing and other-foot ankles are
more than 0.35 m from every box footprint, the raster under them is within 1 cm of the floor, heading change < 0.2 rad and
pelvis speed > 0.1 m/s. Reference clips use kinematic contacts (ankle within 2 cm of its floor, speed < 0.25 m/s). Values are
medians. Stride = one foot's lift-off-to-touchdown travel. Cadence = 1 / time between alternating touchdowns.

| source | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | shoulder pitch mean (rad, + = back) | roll out (rad) |
|---|---|---|---|---|---|---|---|
| Pico cross_flat (pico1128) | 72 | 0.819 | 1.37 | 0.549 | 0.282 | 0.035 | -0.050 |
| Pico loco flat (x2_loco_flat_train_hold) | 1,668 | 0.650 | 1.72 | 0.547 | 0.296 | -0.020 | -0.028 |
| harvested release, flat_turns | 1,382 | 0.282 | 2.63 | 0.368 | 0.047 | 0.002 | 0.063 |
| harvested release, corridor | 6,134 | 0.305 | 2.27 | 0.364 | 0.040 | 0.021 | 0.099 |
| ft1 24,500 | 1,809 | 0.285 | 2.63 | 0.339 | 0.052 | 0.204 | 0.082 |
| ft1 28,000 | 1,788 | 0.329 | 2.63 | 0.378 | 0.048 | 0.189 | 0.074 |
| **ft1 31,000 (fix31 base)** | 1,842 | **0.315** | **2.63** | 0.345 | 0.050 | 0.222 | 0.085 |
| fix31 31,500 | 2,134 | 0.166 | 4.17 | 0.362 | 0.041 | 0.749 | 0.132 |
| fix31 32,000 | 2,546 | 0.145 | 5.00 | 0.382 | 0.042 | 0.858 | 0.183 |
| **fix31 32,500** | 2,682 | **0.138** | **5.56** | 0.402 | 0.046 | 0.814 | 0.160 |
| smpf 34,500 (r9 start) | 1,851 | 0.314 | 2.50 | 0.341 | 0.047 | 0.200 | 0.099 |
| smpf 35,000 | 3,704 | 0.153 | 4.17 | 0.348 | 0.049 | 0.752 | 0.162 |
| smpf 36,000 | 2,435 | 0.119 | 5.56 | 0.354 | 0.047 | 1.167 | 0.541 |

Share of flat steps with stride < 0.20 m: 31,000 20 %, fix31 32,500 99 %. In the 0.3-0.5 m/s speed bin alone: 31,000 stride 0.305 m
at 2.5/s; 32,500 0.138 m at 5.6/s; Pico 0.75 m at 1.35/s. Speed is in the band (0.3-0.5 m/s; the cap is 0.5) in every case.
The robot covers the same ground with steps half as long and twice as frequent.

Planner targets follow (probe_stride.py on fix31's training probes, 16 goal envs, all terrain):

| it | planned stride (target - foot at lift-off) | executed stride | swing time |
|---|---|---|---|
| 31,000-31,041 | 0.28-0.33 m | 0.27-0.30 m | 0.22-0.26 s |
| 31,979-32,000 | 0.19-0.21 m | 0.15-0.18 m | 0.14-0.16 s |
| 32,916-32,958 | 0.17-0.20 m | 0.14-0.18 m | 0.14 s |

### B2. Candidates checked

| candidate | verdict | evidence |
|---|---|---|
| loosened learning limits / action std | **trigger** | smpf ran 31,500 -> 34,500 on the same 7 families under the tight limits (std 0.2215 fixed, LR 2.5e-5, KL 0.004, anchor 0.1) and kept 0.31 m strides. Within 500 its of r9 (std cap off, entropy 0.006, no anchor) the stride was 0.15 m and std 0.47. fix31: std 0.22 -> 0.31 (31,500) -> 0.35 (pinned at 1.6x); cadence 2.6 -> 4.2 -> 5.6. Action rate 5.2 -> 8.9 (smpf 4.1 -> 11.6). |
| no term pays step length | **root cause (why the drift goes this way)** | move2goal's g_v is the speed band (env.py:1023, next_terms.speed_band): 1 for 0.3-0.5 m/s whatever the stride. stall / in_place (approach_terms.py:134) fire only when progress is < 0.05-0.10 m in 2 s, and a shuffle at 0.4 m/s makes 0.8 m. action_rate (-0.1) is ~0.02 / step. Nothing else sees cadence. |
| 7 training families, no flat family | contributing | ACP_GOAL_FAM_W: flat_turns / corridor / blocks / ... 0. Every goal episode is a 4x4 or stair approach, where short steps lower the fall and face-touch risk (training success 0.533 -> 0.623, falls 0.378 -> 0.299 while the stride halved). |
| planner hindsight loop | amplifier | planned stride 0.30 -> 0.17-0.20 m. The planner learns from the tracker's successful walks, the tracker follows the plan (executed / planned ~0.9). The 61 % harvested-release live replay (0.3 m strides) did not hold it. |
| reference speed / data | sets the ceiling, not the drop | harvested release walks (half the reference weight) already shuffle-ish at 0.28-0.30 m, 2.3-2.6 /s, and the 31,000 base inherited that. The Pico 0.65-0.82 m strides never reach the actor (planner contacts, eta_obs 1). |
| padded ring / face penalty on flat | ruled out as trigger | ring is obstacles-only (sim_realism foot_ring_pad); smpf had no padded ring and collapsed the same way. |
| pace_near_obstacle | no | penalises pelvis speed > 0.40 m/s within 1 m before a face; it is speed-based, does not see stride; fix31 flat speed rose to 0.40. |
| stair_land (up-only, 8 per new tread) | no | per tread event, stairs only (raw 0.0005 / step). |
| giant-step rule (zones.py:982, pool.py:225-241) | no (only an upper bound) | planner weight 0 / walk-score part 0.25 for ankles > 0.55 m apart at a crossing landing; nothing for short steps. |
| speed commands | no | speed in the band at every checkpoint (0.34 -> 0.40 m/s). |

### B3. Root cause

> **Correction 2026-12-03 (A/B at 31,500, section G):** the action-std growth named below as the trigger is ruled out. Run B held its
> leg std at about 0.22 (1.2x ceiling) and still shuffled (0.152 m, 4.55 /s at 31,500). The remaining suspect is the loosened update
> size itself: fix31 / A / B use target KL 0.02, twice the from-scratch stage 3 (0.01), with entropy 0.003 / 0.001 vs stage 3's 0.002.
> Run C (node acp3) tests the stage-3 settings. Read the paragraph below with that in mind.

The gait is held by nothing in the objective. At 31,000 the 0.3 m stride was what the release learned from its own harvested
walks (themselves short), and the tight fine-tune limits plus the anchor held it. Once the limits were loosened and the action
std rose 1.6-2.1x, the policy, trained only on 4x4 and stair approaches, moved to a high-cadence shuffle: short swings with a
foot always near the floor are more robust under the larger action noise and near faces, and they pay the same move2goal. The
planner then learned the short steps from the tracker's own walks. The arms drifted backward in the same window, for the same
reason (std up, nothing holding them).

## C. Fixes (all as default-off flags in the house style), tests, reward-hacking risk

### C1. Steps

1. **Learning limits (no code).** `ACP_FT_STD_MULT=1.0` (std ceiling = the 31,000 std, mean 0.22) with `ACP_FT_ENT=0.001`. Keep
   LR 1e-4 / KL 0.02 / no anchor, which let the obstacle skills improve. Optionally (small patch) `ACP_FT_STD_MULT_ARM=1.0` and
   keep legs at 1.2x. Risk: less exploration, so slower obstacle gains. That is the trade-off r10 already took, with a larger base std.
2. **Level-ground stride term `ACP_GAIT_STRIDE=1` (new, goal envs).** Per second: W_S x g_v x s(stride_ema) x level, where
   s = smoothstep(0.15, 0.40, stride), stride_ema = the mean of the last two touchdown strides of either foot, and level = no
   face / stair zone within 1.0 m of the pelvis (R_PACE) and both feet on the same floor height. W_S = 8 (20 % of
   move2goal), `ACP_GAIT_STRIDE_W`, `_LO`, `_HI`. Capped at 0.40 m, so it gives no push toward giant steps (0.55 m rule).
   Per-second pay times g_v means more steps do not earn more, and standing earns nothing.
3. **Planner: short-step clause in the walk quality (`ACP_PQ_SHORT=1`).** +0.25 x the share of level steps with stride < 0.20 m
   in Q2 (the mirror of the giant-step clause, pool.py:225-241). This stops the hindsight loop from ranking shuffles as good walks.
4. **Flat families back in the goal mix** for the coming all-families run (flat_turns, corridor, homes / street_front at
   their usual weight). This is already planned for the big run. Without (1)-(2) it will not by itself bring back the stride.
5. **Start point.** Every fix31 checkpoint after 31,000 already shuffles (31,500 at 4.2 /s). A run that starts at >= 32,500 (the
   overlift restart) inherits the 0.14 m / 5.6 /s gait and the arms 46 deg back, and the stride term would have to unlearn it.
   Starting from 31,000 is cleaner.

Reward-hacking check (per second, W_S = 8, gait numbers from B1):

| situation | stride term | move2goal | note |
|---|---|---|---|
| (a) standing / stepping in place at an obstacle foot under a walk command | 0 (g_v = 0 and level = 0) | ~0 | stall / in_place still -50 |
| (b) approaching / climbing the obstacle | 0 (level = 0 within 1 m of a face) | up to 40 | (a) never pays more than (b) |
| shuffle on the flat (0.138 m, 32,500) | 0 | 40 | |
| 31,000 gait on the flat (0.315 m) | 5.8 | 40 | |
| Pico-like stride on the flat (>= 0.40 m) | 8 | 40 | |

Remaining risks: (i) the obstacle zone pays up to 8 / s less than the flat. The route still has to go through it (progress and
waypoints), so the only lever is approaching faster, which pace_near_obstacle charges. Watch pace_mean and stall share.
(ii) Long sliding strides: slippage (-10 per foot) and the 0.40 m cap. (iii) Lateral wandering on the flat: g_v needs
v_to > 0.3 for full pay.

Cheap tests:
- Offline: `flat_gait.py` on every new checkpoint's eval trajectories (about 1 min CPU per checkpoint). Add stride, cadence and
  arm pitch to the fix31_watch table line.
- Online: `probe_stride.py` on the training probes every 250 its (planned / executed stride, swing time).
- GPU: a 500-it 1-GPU A/B from 31,000 on the 7 families: (i) STD_MULT 1.0 + ENT 0.001; (ii) (i) + GAIT_STRIDE. Gate: flat
  stride >= 0.28 m and cadence <= 3 /s at 31,500, training success not below the fix31 31,500 window (0.575).
- Unit tests: stride term zero for in-place / standing / near-face, monotone in stride, capped; flags-off rollout hash identical.

### C2. Arms

1. **Raise the weights as the user decided on 2026-12-01** (style 3, pose 3, wall 2). Then the arm terms are at most ~8 / s
   against 40 / s (pose 3 x 0.20 = 0.6 / s now).
2. **Swing term `ACP_ARM_SWING=1` (new, reward only, no actor input).** Per arm, exp(-((q_sp - (mu_sp + K x (q_hip_opp -
   mean_hip_opp)))^2) / 0.15^2), with mu_sp = the Pico mean pitch (0.05 rad), K = 0.31 from Pico (`ACP_ARM_SWING_K`), the hip
   mean an EMA of the robot's own hip pitch over about 1 s, and x g_v x level as the stride term. W 4 / s (`ACP_ARM_SWING_W`).
   The actor sees its own hips, so it can learn this without new inputs (no export or input-layer change). Reuses arms.py's
   swing target formula (SWING_K 0.7 there, which is too strong for Pico).
3. **Fix the style term (`ACP_ARM_STYLE_PW`, `ACP_ARM_STYLE_SIG`).** At least make W_PITCH and sigma flags. With W_PITCH 1, sigma
   0.25, still arms still beat swing (0.535 vs 0.450), so the swing term (2) is needed. The style term stays for roll, yaw and wrists.
4. **Arm std ceiling** (see C1.1): arm action std back to the start std.
5. **Harvested-clip arms (data, optional).** Replace the harvested walks' shoulder pitch with the phase-matched Pico swing. The
   user said on 2026-11-30 "Forward and backward swing leave it untouched", so this needs their word. Its effect is small,
   because the actor never sees reference arms.

Reward-hacking check for the arm swing term: (a) in place at an obstacle: g_v = 0, so 0. (b) Climbing: level = 0, so 0, and
walking on the flat pays. (a) is never above (b). The target follows the robot's own hip, so the term pays for matching, not for
larger hip motion. Risk: arm swing used for balance on a narrow stance. It is off near obstacles.

Cheap tests: unit (swing target from the hip, zero when standing / near a face). arm_style_table.py extended with the new terms:
library swing > still > 32,500 pose. Same 500-it A/B, gate: flat shoulder-pitch swing per step >= 0.15 rad, mean pitch
< 0.25 rad, roll out < 0.10 rad, arm_pose raw < 0.05.

## D. Decisions needed

1. **Restart point for the overlift restart (another agent's task):** it plans to start from >= 32,500, which shuffles (0.138 m,
   5.6 /s) and has the arms 46 deg back. Recommend: start from 31,000 with the fixes below, or at least add (C1.1) and (C1.2)
   before restarting.
2. **Std ceiling**: recommend 1.0x for the arms and 1.0-1.2x for the legs (now 1.6x, pinned).
3. **Target stride for a "casual walk" on the X2**: Pico retargets give 0.65-0.82 m. The release / 31,000 gives 0.30 m.
   Proposed band: full pay from 0.40 m, nothing below 0.15 m.
4. **Arms**: apply the 3 / 3 / 2 weights plus the new swing term. Whether to rewrite the harvested clips' pitch with the Pico
   swing (it reverses the 2026-11-30 "leave the swing untouched" rule).

## E. Reference sets in v5z: gait and arm swing (2026-12-03)

Data: the 52 sets of the live fine-tune config (`ft_s3_df.json`, data v5z): 33 original sets plus `harvest_release` taken as 19 family
sets. Every pkl checked identical (md5) to the desktop copy; measured there on CPU with `flat_gait.py clips` (same rule as B1:
kinematic contacts, alternating touchdowns, heading change < 0.2 rad, pelvis speed > 0.1 m/s). B1's corridor (6,134) and
flat_turns (1,382) and Pico rows reproduce exactly. Medians. Kinematic contact needs the ankle within 2 cm of its lowest level in
the clip, so in crossing sets the counted steps are the floor steps: run-up, run-out and between obstacles; steps onto a box,
beam or tread are not counted. Set exclusions in the config (names, clip lists, leg flips) are not applied.

Share = share of the planner's live training samples (`agentic/state/acp.md`: harvest_release 32 %, other reference sets 54 %,
goal tiles the rest). Split inside each part derived from the config weights (19 equal harvest sets: 1.7 % each); not measured
per set.

**E1. Harvested release (`harvest_release`), flat families**

| set | clips | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | pitch mean (rad) | share of planner samples |
|---|---|---|---|---|---|---|---|---|
| corridor | 347 | 6,134 | 0.30 | 2.27 | 0.36 | 0.040 | 0.021 | 1.7 % |
| flat_turns | 87 | 1,382 | 0.28 | 2.63 | 0.37 | 0.047 | 0.002 | 1.7 % |

**E2. Harvested release, obstacle-crossing families (flat steps = run-up / floor steps)**

| set | clips | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | pitch mean (rad) | share of planner samples |
|---|---|---|---|---|---|---|---|---|
| blocks | 63 | 1,051 | 0.30 | 2.50 | 0.37 | 0.063 | 0.014 | 1.7 % |
| ext_blocks | 81 | 1,345 | 0.35 | 2.38 | 0.39 | 0.050 | 0.057 | 1.7 % |
| logs | 88 | 1,228 | 0.32 | 2.38 | 0.38 | 0.049 | 0.050 | 1.7 % |
| ext_single_beams | 132 | 2,125 | 0.39 | 2.38 | 0.47 | 0.056 | 0.087 | 1.7 % |
| ext_beam_fields | 77 | 1,117 | 0.36 | 2.38 | 0.41 | 0.051 | 0.068 | 1.7 % |
| ext_log_corridors | 26 | 576 | 0.37 | 2.38 | 0.46 | 0.052 | 0.072 | 1.7 % |
| stairs_up | 156 | 589 | 0.28 | 2.38 | 0.32 | 0.060 | 0.059 | 1.7 % |
| stairs_down | 223 | 1,312 | 0.32 | 2.50 | 0.40 | 0.045 | 0.009 | 1.7 % |
| ext_stairs | 974 | 11,999 | 0.30 | 2.27 | 0.35 | 0.042 | 0.019 | 1.7 % |
| ext_real_stairs | 800 | 7,660 | 0.30 | 2.38 | 0.35 | 0.045 | 0.021 | 1.7 % |
| ext_nosed_stairs | 196 | 2,072 | 0.31 | 2.38 | 0.36 | 0.047 | 0.021 | 1.7 % |
| ext_slopes | 1040 | 4,346 | 0.26 | 2.50 | 0.32 | 0.054 | 0.000 | 1.7 % |
| ext_wedges | 201 | 2,333 | 0.31 | 2.38 | 0.36 | 0.050 | 0.023 | 1.7 % |
| ext_wedge_field | 92 | 949 | 0.31 | 2.50 | 0.36 | 0.059 | 0.035 | 1.7 % |
| ext_homes | 80 | 1,550 | 0.33 | 2.38 | 0.38 | 0.052 | 0.032 | 1.7 % |
| ext_street_front | 323 | 1,173 | 0.30 | 2.38 | 0.33 | 0.049 | 0.031 | 1.7 % |
| ext_tight_spots | 82 | 1,145 | 0.31 | 2.38 | 0.38 | 0.056 | 0.068 | 1.7 % |
| all 17 crossing families pooled | 4,634 | 42,570 | 0.30 | 2.38 | 0.36 | 0.047 | 0.022 | 28.6 % |

**E3. Pico captures**

| set | clips | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | pitch mean (rad) | share of planner samples |
|---|---|---|---|---|---|---|---|---|
| pico1128_cross_flat | 50 | 72 | 0.82 | 1.37 | 0.55 | 0.282 | 0.035 | 1.7 % |
| pico1128c_cross_flat | 52 | 82 | 0.80 | 1.39 | 0.54 | 0.291 | 0.026 | 0.8 % |
| pico1128_stones | 36 | 72 | 0.80 | 1.37 | 0.52 | 0.206 | 0.039 | 3.3 % |
| pico1128_stones_wide | 36 | 72 | 0.80 | 1.37 | 0.52 | 0.206 | 0.039 | 3.3 % |
| pico1128s_stones | 36 | 72 | 0.80 | 1.37 | 0.52 | 0.206 | 0.039 | 1.7 % |
| pico1128c_stones | 32 | 56 | 0.81 | 1.35 | 0.54 | 0.223 | 0.040 | 1.7 % |
| pico1128c_stones_wide | 32 | 56 | 0.81 | 1.35 | 0.54 | 0.223 | 0.040 | 1.7 % |
| pico1128cs_stones | 32 | 56 | 0.81 | 1.35 | 0.54 | 0.223 | 0.040 | 0.8 % |
| pico1128_turns_flat | 40 | 2 | 0.03 | 1.85 | 0.17 | 0.064 | 0.018 | 1.7 % |
| pico1128c_turns_flat | 58 | 2 | 0.04 | 1.85 | 0.15 | 0.054 | -0.020 | 0.8 % |
| pico1128_turns_2x2 | 48 | 2 | 0.09 | 1.35 | 0.18 | 0.141 | 0.026 | 2.5 % |
| pico1128c_turns_2x2 | 36 | 0 | - | - | - | - | - | 1.2 % |
| pico1128_turns_4x4 | 24 | 0 | - | - | - | - | - | 2.5 % |
| pico1128c_turns_4x4 | 14 | 0 | - | - | - | - | - | 1.2 % |
| pico_2026-10-29_2x2_train_hold | 10 | 15 | 0.44 | 1.25 | 0.29 | 0.106 | 0.040 | 0.0 % |
| pico_2026-10-29_2x2_train_v1_1_hold | 9 | 15 | 0.44 | 1.25 | 0.29 | 0.106 | 0.040 | 0.6 % |
| pico_2026-10-29_2x2_train_v1_1_mir_hold | 9 | 15 | 0.44 | 1.25 | 0.29 | 0.106 | 0.040 | 0.3 % |

**E4. Other original sets (third-party-derived, generated, ours)**

| set | clips | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | pitch mean (rad) | share of planner samples |
|---|---|---|---|---|---|---|---|---|
| x2_loco_flat_train_hold | 351 | 1,668 | 0.65 | 1.72 | 0.55 | 0.296 | -0.020 | 3.0 % |
| x2_loco_blocks_train_hold | 351 | 1,668 | 0.65 | 1.72 | 0.55 | 0.296 | -0.020 | 5.5 % |
| x2_chains_far_hs | 96 | 703 | 0.71 | 1.56 | 0.49 | 0.175 | 0.027 | 4.1 % |
| tp_t4x4u_y20_hs | 56 | 67 | 0.55 | 1.32 | 0.35 | 0.116 | 0.104 | 2.2 % |
| tp_t4x4u_y20_mir_hs | 56 | 67 | 0.55 | 1.32 | 0.35 | 0.116 | 0.104 | 1.1 % |
| tp_ramp_sh2_hs | 264 | 517 | 0.49 | 1.43 | 0.34 | 0.095 | 0.081 | 1.0 % |
| tp_ramp_base_x30_mir_hs | 15 | 26 | 0.54 | 1.47 | 0.36 | 0.097 | 0.082 | 0.4 % |
| tp_stairs_x10_sh2_hs | 88 | 11 | 0.43 | 2.08 | 0.25 | 0.107 | 0.011 | 0.8 % |
| tp_stairs_all_v1_1_hs | 44 | 22 | 0.58 | 1.41 | 0.39 | 0.183 | -0.008 | 0.8 % |
| tp_stairs_all_v1_1_mir_hs | 44 | 22 | 0.58 | 1.41 | 0.39 | 0.183 | -0.008 | 0.6 % |
| tp_stairs_turn_v1_1_hs | 12 | 8 | 0.58 | 1.72 | 0.40 | 0.180 | -0.019 | 0.3 % |
| gst_v1_hs | 113 | 0 | - | - | - | - | - | 1.9 % |
| gs2lo_v1_hs | 82 | 0 | - | - | - | - | - | 1.4 % |
| gs2dn_v2_hs | 57 | 0 | - | - | - | - | - | 1.4 % |
| stand_edge_v1 | 78 | 0 | - | - | - | - | - | 1.4 % |
| turn_place_v1 | 4 | 0 | - | - | - | - | - | 2.5 % |

Pairs with identical numbers share their motions (loco flat / loco blocks; stones / stones_wide; 2x2 hold / v1_1). 0 flat
steps: the stair fits (gst_v1_hs, gs2lo_v1_hs, gs2dn_v2_hs) and stand_edge_v1 have no alternating floor steps under the rule; turn
sets (turn_place_v1, pico1128 turns) step while turning (heading change > 0.2 rad per step).

Result:
- **Every harvested family walks the same gait: stride 0.26-0.39 m, cadence 2.3-2.6 /s, arm swing 0.040-0.063 rad per step**
  (flat 0.30 m / 2.27 /s / 0.041 rad; crossing pooled 0.30 m / 2.38 /s / 0.047 rad). The originals walk 0.43-0.82 m at
  1.25-1.72 /s (one 11-step stair set 2.08 /s) with 0.10-0.30 rad of swing: Pico cross_flat 0.82 m / 1.37 /s / 0.28 rad, loco flat 0.65 m / 1.72 /s / 0.30 rad,
  chains 0.71 m / 1.56 /s / 0.18 rad, terrain-park 4x4 0.55 m / 1.32 /s / 0.12 rad, ramps 0.49-0.54 m / 0.10 rad.
- Share: harvested clips (32 % of planner samples) carry the short stride and a quarter to a sixth of the arm swing; the
  originals with a measurable flat gait (>= 8 flat steps) hold about 36 % (the rest of the 54 % is stair fits, edge stands and turns).
- **Goal families with no non-harvested crossing reference** (judged by obstacle type of each original set, not by tile
  geometry): ext_wedges, ext_wedge_field (no wedge set), ext_homes, ext_street_front, ext_tight_spots (mixed layouts, no
  dedicated set). ext_nosed_stairs has only stair sets without nosing. Covered by originals: blocks / ext_blocks (loco blocks,
  chains, Pico 2x2, pico1128 turns_2x2), logs / ext_single_beams / ext_beam_fields / ext_log_corridors (terrain-park 4x4,
  pico1128 turns_4x4), stairs_up / ext_stairs / ext_real_stairs (terrain-park stairs, gst, gs2lo, chains), stairs_down
  (gs2dn_v2), ext_slopes (terrain-park ramps).

**E5. Policies around the harvest (existing apparatus eval trajectories, perfect maps; desktop CPU)**

The harvest_release sets entered the fine-tune data when s3_ft1 started: 2026-12-01 04:57 UTC, from release s3_v2 23,000.
The data was v5u (`ft_s3_mix`: v5u reference sets x 0.50 + harvest reference_all 19 families x 0.50). It became v5z at the
datafix restart (config of 2026-12-01 14:57 UTC). No s3_ft1 checkpoint was trained without them. 23,250 is the first one and
already had 250 iterations with the harvest. Release 23,000 and 23,250 have no ladder/tp route evals (those start at 24,500), so
these rows use the apparatus runs. The flat rule there: every ankle point is within 1 cm of the start floor height. There is
no box-distance check. Heading and speed limits are the same as B1. As a cross-check, 24,500 and 31,000 measured this way
are close to their B1 route rows.

| policy | trajectories | flat steps | stride m | cadence /s | speed m/s | shoulder-pitch swing per step (rad) | pitch mean (rad) | roll out (rad) |
|---|---|---|---|---|---|---|---|---|
| release s3_v2 23,000 (the policy the harvest was recorded from) | 20 | 86 | 0.351 | 2.56 | 0.364 | 0.063 | 0.239 | 0.064 |
| s3_ft1 23,250 (first fine-tune checkpoint) | 36 | 341 | 0.281 | 2.50 | 0.321 | 0.055 | 0.178 | 0.084 |
| s3_ft1 24,500 (B1 routes: 0.285 / 2.63) | 27 | 223 | 0.309 | 2.50 | 0.376 | 0.047 | 0.147 | 0.083 |
| s3_ft1 31,000 (B1 routes: 0.315 / 2.63) | 26 | 269 | 0.313 | 2.50 | 0.392 | 0.052 | 0.124 | 0.088 |

The release already walks with a short stride and fast cadence (0.35 m, 2.6 /s, swing 0.06 rad). The harvested clips copy
that gait (0.30 m, 2.3-2.6 /s). So the fine-tune did not create the short gait; the harvest passed it on. The release's arm
pitch mean (0.24 rad back) is not in the harvested clips (0.02 rad); they were stored with the arm fix (`arms_release`).

**E6. No-harvest data variant for the second node (gait2_1gpu, 2026-12-03)**

Tag **v5z_nh**: `$T/runs/gait2_1gpu/cfg/ft_s3_df_v5z_nh.json` = `ft_s3_df.json` (v5z) minus the 19 harvest_release family sets; the 33
original sets keep their weights (data.py normalises, so each doubles its share of the reference clips); every other key identical. No
set deleted or edited. Coverage of the run's 7 goal families by non-harvested references (E4 rule): ext_single_beams, ext_beam_fields
(terrain-park 4x4 + mirror, pico1128 / pico1128c turns_4x4), stairs_up, ext_stairs, ext_real_stairs (terrain-park stairs, gst, chains),
stairs_down (gs2dn_v2); **ext_nosed_stairs has no nosed-stair reference** (only plain-stair sets), as with the harvest it was the only
nosed set. None of the 7 families loses every crossing reference, so nothing was invented. The families without any non-harvested
crossing reference (ext_wedges, ext_wedge_field, ext_homes, ext_street_front, ext_tight_spots) are weight 0 in this run; they matter for
the all-families run (options: keep their harvest sets only, or record Pico / teleop crossings for them).


## G. A/B results at 31,500 and the learning settings (2026-12-03, coordinator)

Runs, all from ckpt_031000 on the same 7 goal families (2 x 4x4, 5 stairs):
- fix31_1gpu: padded ring, no overlift penalty. The control for A.
- A fix31ol_1gpu (node acp): fix31 + overlift W 3 (margin 10 cm).
- B gait2_1gpu (node acp2): A + stride reward (ramp-aware) + planner short-step + arm swing + arm weights 3/3/2 + std ceiling 1.0x arms /
  1.2x legs + entropy 0.001, no harvested motions.
Measurement: desktop route eval (161 routes, perfect maps, real foot, perturbation off), strict_clean.py v2 columns, flat_gait.py.

### G1. Gait: B shuffles like A; action std is not the trigger

| checkpoint | flat stride (median) | cadence | shoulder-pitch swing | pitch mean | roll out | leg / arm std |
|---|---|---|---|---|---|---|
| 31,000 baseline | 0.315 m | 2.63 /s | 0.050 rad | 0.22 | 0.085 | 0.22 |
| fix31 31,500 | 0.166 m | 4.17 /s | 0.041 rad | 0.75 | 0.132 | rising to 0.31 |
| A 31,500 | 0.155 m | 4.17 /s | 0.035 rad | 0.64 | 0.085 | 0.30 at 31,490 |
| B 31,500 | 0.152 m | 4.55 /s | 0.054 rad | 0.53 | 0.018 | legs 0.245 / arms 0.189 (held) |

- B failed every gait gate (stride >= 0.28 m, cadence <= 3 /s, arm swing >= 0.15 rad) although its std stayed near the start.
  So std growth (B3 above) is ruled out as the trigger.
- B's stride reward applies on level / walkable ground away from faces only, about 4.5 % of goal-env steps on the 7 families
  (gait/level_walk_share). That is too rare to counter the shuffle. Arms: less outward roll (0.018 vs 0.085), but no swing.
- B's logged mean stride (about 1.9-2.2 m) is wrong: mid-episode robot jumps of about 150 m without a reset are counted as strides
  (FINDINGS 2026-12-03). The p50 stride and the eval's flat_gait.py are correct. Fix queued: ACP_GAIT_SMAX = 1.0 m.

### G2. Learning settings: fix31 / A / B are looser than the from-scratch stage 3

Source: acp/train.py lines 11-12 and 178 (Table S6); training logs of s2_v5 / s3_v2 (node acp, runs/<run>/train.out).

| setting | stage 1 | stage 2 | stage 3 (release; good walk) | s3_ft1 fine-tune | fix31 / A | B | C (acp3, planned) |
|---|---|---|---|---|---|---|---|
| target KL | 0.02 | 0.01 | 0.01 | 0.004 | 0.02 | 0.02 | 0.01 |
| actor LR | adaptive from 1e-4, bounds 1e-5..1e-2 | same | same | cap 2.5e-5 | cap 1e-4 | cap 1e-4 | adaptive, no cap |
| entropy | 0.006 | 0.005 | 0.002 | 0.001 | 0.003 | 0.001 | 0.002 |
| PPO clip | 0.2 | 0.2 | 0.2 | 0.1 | 0.2 | 0.2 | 0.2 |
| std ceiling | none (init 1.0) | none | none | 1.0x | 1.6x | 1.0x arms / 1.2x legs | none |
| anchor | none | none | none | 0.1 to the release | none | none | none |

Logged during stage 3 (s3_v2 19,220-23,600): LR 3.4e-5 to 7.6e-5 (mostly 5-7.6e-5), KL 0.012-0.015, std 0.21-0.23 steady with no
ceiling. Stage 2 (s2_v5 15,000-19,000): LR 5e-5 to 1.1e-4, KL 0.011-0.015, std 0.27-0.28. fix31: LR pinned at its 1e-4 cap,
KL 0.017-0.019, std 0.22 -> 0.35. So fix31's "loosened" limits allow twice stage 3's policy change per update.
User decision 2026-12-03: run C learns with stage 3's settings and the adaptive LR. C also adds all families, so C vs B mixes two changes.
Open: whether the gait held through stage 3 itself (gait history agent, section B4).

### G3. Overlift penalty at 31,500 (route eval, crossings only)

The old "12 % at 31,000" counted graded swings (crossings + level); the crossings-only baseline is 22.0 %.

| | 31,000 | fix31 31,500 (no penalty) | A 31,500 (W 3) | B 31,500 |
|---|---|---|---|---|
| share of crossings > 10 cm | 22.0 % | 39.3 % | 39.7 % | 34.2 % |
| > 15 cm / > 20 cm | 7.4 / 1.7 % | 18.9 / 7.0 % | 14.6 / 4.5 % | 14.6 / 5.3 % |
| peak clearance p50 / p90 / p99 | 5.6 / 12.8 / 20.6 cm | 7.3 / 17.3 / 31.9 | 7.9 / 16.5 / 26.4 | 6.7 / 16.8 / 28.1 |
| excess per crossing (0 under 10 cm) | 0.91 cm | 2.39 | 2.04 | 1.83 |

The penalty has not changed how often a crossing exceeds 10 cm. It trims the tail: a third fewer swings over 15 cm, 35 % fewer over
20 cm, p99 5.5 cm lower. The test is 32,000, where fix31 jumped to 51 % (p99 40 cm).

### G4. Face contacts (training, per 250 iterations, real foot unless noted)

| window | fix31 | A | B |
|---|---|---|---|
| real strikes per crossing 31,000-31,250 | 0.0065 | 0.0071 | 0.0072 |
| real strikes per crossing 31,500-31,750 | 0.0038 | 0.0046 | 0.0049 |
| padded-ring strikes per iteration 31,500-31,750 | 311 | 329 | 356 |
| foot on the face before lift-off 31,500-31,750 | 24.0 % | 25.0 % | 26.8 % |
| nosed stairs, strikes per crossing 31,500-31,750 | 0.0090 | 0.0127 | 0.0142 |

All three fall from the same start. A is about 20 % above fix31 in the latest window (watch item); nosed stairs stand out.
User rule 2026-12-03: face contacts matter more than overlift. The overlift penalty must not raise them, and the padded ring
is never weakened to reduce overlift. Candidate for the next run if A stays above fix31: start the overlift charge at 15 cm instead of 10.

### G5. Clean steps per family (route eval at 31,500, rates instead of counts)

| family | success A / B | measure | A | B |
|---|---|---|---|---|
| stairs | 28 / 28 | tread overhang per landing | 0.24 | 0.25 |
| nosed stairs | 19 / 23 | tread overhang per landing | 0.27 | 0.28 |
| real stairs | 20 / 23 | tread overhang per landing | 0.23 | 0.25 |
| beam fields | 29 / 28 | on-top landings per crossing | 0.68 | 0.77 |
| single beams | 29 / 28 | on-top landings per crossing | 0.90 | 1.04 |
| beam pile (not trained) | 14 / 13 | on-top landings per crossing | 1.04 | 1.33 |

B's higher totals on stairs (404 vs 309 overhangs) came from finishing more stair routes. Per landing, stairs are equal.
B lands on beam tops 13-28 % more per crossing. The coordinator's hypothesis, NOT measured: without the harvested beam
crossings, the remaining beam-like references (Pico stones / turns_4x4, tp_t4x4u) teach stepping onto obstacles. Measurement:
section F, in progress. B differs from A in five ways, so these rates cannot attribute the effect to the harvest.

### G6. Caveat (user, 2026-12-03): latent reward changes from 21k-31k
"between 21k and 31k we have done ton of reward and penalty tweaking whose effects didn't show up until we loosen the learning
settings. so some of these bad behaviours could also stem from them as well."
Under the tight fine-tune limits (s3_ft1: KL 0.004, LR cap 2.5e-5, anchor 0.1) the policy stayed close to the release, so the reward /
penalty / planner changes made after the release had little room to act. Loosening the limits (r9, 2026-12-02) let all of them act at
once. A, B and C all start from the 31,000 reward stack, so none of them separates the learning settings from those accumulated changes.
Reading: if C (stage 3's learning settings, current rewards) still shuffles, the accumulated reward changes are the main suspect. The
clean control would be the release's own reward stack under stage 3's settings. Open: an inventory of every reward / penalty / flag
difference between the release (s3_v2 23,000) and fix31 / A, with what each touches (stride, swing height, arms, top landings).

## F. Do the references B keeps teach landing ON obstacles? (2026-12-03, A/B at 31,500)

Question: B (v5z_nh, no harvest) lands on 4x4 tops more per crossing than A (beam_fields 0.77 vs 0.68, single_beams 1.04 vs 0.90,
beam_pile 1.33 vs 1.04). Hypothesis (coordinator): the beam-like references B keeps teach stepping onto obstacles.

Method (measured, desktop CPU): `ref_ontop.py` on all 6,195 obstacle clips of the 52 v5z sets (config filters applied: family split,
exclude_name, exclude_clips, leg flip; exclude_step_over not applied). Geometry: `eval/strict_clean.py` Geo (exact boxes, full
rotation, floor z = 0) and its true-sole model (15 x 5 points). The references have no load, so contacts are kinematic: >= 3 frames with
the lowest sole point within 3 cm of the surface under it and ankle speed < 0.25 m/s (strict_clean uses 2 cm with load; fitted feet
float 1-2 cm). Graded 0.1 s after the touchdown. on_top = >= 10 % of the sole supported on one raised box (top 3 cm - 1 m) that
is not a stair tread (stair sets and stair families: every raised box is a tread). The strict_clean overlap-edge rule is not
applied. Cleared crossing = a swing whose sole passes over a raised non-stair box's footprint without landing on it or starting on it.
Peak clearance = max over that swing of (lowest sole point over the footprint - box top). 4x4 = horizontal width <= 0.12 m and
top <= 0.12 m. Top share = on_top / (on_top + cleared). Raw: `ref_ontop_v5z.json`, table `ref_ontop_table.txt`.

Planner shares (inferred, not measured on a run): A as section E (harvest 32 % in 19 equal sets, originals 54 % by config weight); B =
originals x 86/54 (harvest removed, renormalised; assumes the reference / goal-tile split stays at 86 / 14).

| set | clips | touchdowns | on_top (all obstacles) | cleared | top share | on_top 4x4 | cleared 4x4 | 4x4 top share | 4x4 peak clearance median / p90 (m) | planner share A | B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tp_t4x4u_y20_hs (+ _mir same) | 54 | 243 | 0 | 97 | 0.00 | 0 | 97 | **0.00** | 0.181 / 0.239 | 2.2 % (+1.1) | 3.5 % (+1.8) |
| pico1128_turns_4x4 | 24 | 96 | 0 | 34 | 0.00 | 0 | 34 | **0.00** | 0.156 / 0.214 | 2.5 % | 3.9 % |
| pico1128c_turns_4x4 | 14 | 50 | 0 | 10 | 0.00 | 0 | 10 | **0.00** | 0.240 / 0.242 | 1.2 % | 2.0 % |
| pico1128_turns_2x2 | 48 | 190 | 0 | 130 | 0.00 | 0 | 130 | 0.00 | 0.148 / 0.218 | 2.5 % | 3.9 % |
| pico1128c_turns_2x2 | 36 | 116 | 0 | 70 | 0.00 | 0 | 70 | 0.00 | 0.175 / 0.249 | 1.2 % | 2.0 % |
| pico 2x2 hold v1_1 (+ mir) | 9 | 37 | 2 | 14 | 0.12 | 2 | 14 | 0.12 | 0.138 / 0.192 | 0.9 % | 1.5 % |
| pico1128 / s / c / cs stones, stones_wide (6 sets) | 32-36 each | 170-200 each | 170-200 each | 26-84 each | **0.67-0.88** | 0 | 0 | - | (blocks: 0.08-0.10 / 0.18) | 12.5 % total | 19.7 % total |
| x2_chains_far_hs | 96 | 1,916 | 560 | 1,074 | 0.34 | 0 | 0 | - | (blocks: 0.13 / 0.47) | 4.1 % | 6.6 % |
| x2_loco_blocks_train_hold | 143 | 1,145 | 0 | 0 | - | 0 | 0 | - | - | 5.5 % | 8.8 % |
| gst / gs2lo / gs2dn, tp stairs | - | - | treads only | 0 | - | 0 | 0 | - | - | 7.2 % | 11.5 % |
| harvest ext_single_beams | 132 | 3,005 | 171 | 309 | 0.36 | 106 | 194 | **0.35** | 0.050 / 0.131 | 1.7 % | 0 |
| harvest ext_beam_fields | 77 | 1,553 | 102 | 185 | 0.36 | 98 | 179 | **0.35** | 0.056 / 0.139 | 1.7 % | 0 |
| harvest logs | 88 | 1,670 | 113 | 132 | 0.46 | 113 | 132 | **0.46** | 0.036 / 0.076 | 1.7 % | 0 |
| harvest ext_log_corridors | 26 | 712 | 20 | 84 | 0.19 | 14 | 72 | 0.16 | 0.098 / 0.172 | 1.7 % | 0 |
| harvest blocks | 63 | 1,218 | 17 | 42 | 0.29 | 11 | 21 | 0.34 | 0.021 / 0.067 | 1.7 % | 0 |
| harvest ext_blocks | 81 | 1,878 | 103 | 137 | 0.43 | 4 | 19 | 0.17 | 0.055 / 0.136 | 1.7 % | 0 |
| harvest corridor | 347 | 6,847 | 32 | 97 | 0.25 | 32 | 97 | 0.25 | 0.045 / 0.078 | 1.7 % | 0 |
| harvest ext_wedges / wedge_field / street_front | 201 / 92 / 323 | - | 2,648 / 2,085 / 2,955 | 9,478 / 4,589 / 3,343 | 0.22-0.47 | 0-1 | 2,575 / 1,520 / 199 | 0.00 | 0.05-0.08 / 0.14-0.19 | 1.7 % each | 0 |

Every set's full row: `ref_ontop_table.txt`. Share-weighted over the planner's reference mix (events per clip-second x share):
- 4x4 obstacles: A top share **0.081**; B **0.009**. Rate of 4x4 events per sample-second: A 0.097, B 0.054.
- All raised non-stair obstacles: A 0.469; B **0.626**. B is dominated by the stones sets (12.5 % -> 19.7 % of samples) and chains (4.1 -> 6.6 %).

Goal families (code, measured): reference clips feed no goal family. In `train.py`, the stage-3 replay type is the reference set
(`clip_set`) for non-goal clips; `goal_family` is set only for goal tiles (`data.py _goals`). So stones and turns_4x4 samples are
their own replay types.
- Geometry: turns_4x4 boxes are 1.0 x 0.089 x 0.089 m resting on the floor, and tp_t4x4u boxes are 2.44 x 0.089 x 0.089 m. Both are the
  4x4 of the beam tiles and the harvest beam props (0.089-0.095 sections, 1.7-2.6 m long).
- The stones are 0.22-0.8 m blocks with tops at 0.2 m (s / cs) or 0.6 m. That is not 4x4 geometry, and stepping onto them is the task.
- x2_loco_blocks shows 0 obstacle events in 1,145 touchdowns: its props never lie under the feet. This may be a props alignment problem, the
  same check as the tp_t4x4 props; it was not investigated.

Verdict: **not supported for the 4x4, mixed overall.**
- Measured: the 4x4 / 2x2 references B keeps (tp_t4x4u, pico turns_4x4 / 2x2, pico 2x2) almost never land on top: 2 of 452
  crossings, peak clearance 14-24 cm.
- Measured: the harvested beam crossings that A has and B lacks land on the 4x4 top in 35-46 % of crossings (single_beams,
  beam_fields, logs), with 4-6 cm median clearance.
- So by the references, B's 4x4 teaching is cleaner (share-weighted 4x4 top share 0.9 % vs 8.1 %), and the extra on-top landings in B do
  not come from the 4x4 references.
- What B does shift toward is stepping-stone landing on wide blocks: stones sets 12.5 % -> 19.7 % of planner samples, each landing on top
  67-88 % of the time.
- Inferred, not measured: if the planner carries that "land on the raised thing" pattern to 4x4 beams, or if B's halved 4x4 crossing rate
  (0.054 vs 0.097 events per sample-second) leaves beams under-taught, B could land on tops more. Neither is tested here.
- A direct test: per-set planner/tracker contact targets on beam routes for A vs B, or an A/B with the stones sets at their A share.

### G7. Trends to 34,000 (route eval + training; 2026-12-03 ~04:30 PT)
Clean steps improve in all runs; the gait and the arm swing do not.

| measure | baseline 31k | A (to 34k) | B (to 34k) | C (to 33k) |
|---|---|---|---|---|
| tread overhang per stair landing | 0.32 | 0.25 -> 0.16 | 0.26 -> 0.14 | 0.32 -> 0.23 |
| face strikes per crossing (training) | 0.0062-0.0076 | -> 0.0033 | -> 0.0041 | -> 0.0053 |
| foot on face before lift-off | ~0.30 | -> 0.18 | -> 0.20 | -> 0.27 |
| crossings > 10 cm / > 20 cm | 22 % / 1.7 % | 39 % / 4.4 % | 30 % / 3.3 % | 22 % / 0.9 % (at 33k) |
| flat stride / cadence | 0.315 m / 2.6 | 0.12 m / 5.6 | 0.13-0.14 m / 5.0 | 0.14-0.16 m / 4.2-4.6 |
| shoulder swing / pitch mean (rad) | 0.05 / 0.22 | 0.03 / 0.57 | 0.06 / 0.53 -> 0.33 | 0.04 / 0.53 -> 0.30 |
| routes (A/B set) | 133/156 | 134 at 33.5k | 142 at 33.5k | 135 at 33k (C combined 270/300 = 90 %) |

Run A was stopped at 34,000 by the stop rule (success and level fell three windows in a row). In B and C the arm pose
improves (pitch forward, roll near 0 in B), but there is no swing in any run. The arm-swing reward pays for mirroring the hip
swing, and the shuffle's hip swing is tiny, so the reward cannot ask for more than the gait already gives.
Culprit search under way: docs/findings/REWARD_REVIEW_20261203.md (51 differences since 21k; top suspects STABLE_MULT, the planner
walk score / giant-step rule, update size and env count, face contact, ARM_STYLE). Experiments E0-E5 on node acp: agentic/state/exp_culprit.md.

### B4. Before the fine-tune (measured 2026-12-03 from eval/out/hist_*_routes.flat_gait.json; medians, flat straight steps)
| checkpoint | stride m | cadence /s | speed m/s | shoulder swing rad |
|---|---|---|---|---|
| s2_v3 10,000 | 0.643 | 1.18 | 0.40 | 0.102 |
| s2_v4 12,500 | 0.558 | 1.28 | 0.39 | 0.068 |
| s2_v5 15,000 | 0.571 | 1.52 | 0.48 | 0.054 |
| s2_v5 17,000 | 0.486 | 1.79 | 0.46 | 0.037 |
| s2_v5 19,218 (end of stage 2) | 0.445 | 2.17 | 0.47 | 0.051 |
| s3_v2 21,000 | 0.366 | 2.27 | 0.41 | 0.050 |
| s3_v2 23,000 (release) | 0.388 | 2.63 | 0.44 | 0.062 |
| ft1 31,000 | 0.315 | 2.63 | 0.35 | 0.050 |
| C 34,000 | 0.142 | 5.00 | 0.36 | 0.049 |
Reading: the gait shortened gradually during stage 2 (12,604-19,218, the eta schedule handing footholds from the reference to the planner),
continued in stage 3, and collapsed to the shuffle only after the fine-tune limits were loosened. Speed was 0.45-0.50 m/s before the
fine-tune's speed band + 0.5 m/s cap (FT1) and 0.35-0.36 m/s after. Two layers: (1) planner-takeover drift (planner learns from its own
walks), (2) the FT reward stack (STABLE_MULT, speed band / cap, pace penalty) once the limits were loosened. E1 (STABLE_MULT off) slowed
but did not stop the drift. Next tests: E7 (speed band / cap back to release) and E2 (planner hindsight back to the release rule).

### G8. Culprit experiments (one change each from 31,000 on run C's setup; flat gait from the route eval at 31,500; 2026-12-03)
| run | change | flat stride | cadence /s | speed m/s | shoulder swing | routes /156 |
|---|---|---|---|---|---|---|
| C (control) | - | 0.157 | 4.17 | 0.33 | 0.042 | 140 |
| E1 | STABLE_MULT off | **0.227** | **3.33** | 0.39 | 0.076 | 141 |
| E7 | STABLE_MULT off + release speed rule (SPEED_BAND 0, VMAX_CAP 0) | 0.145 | 3.57 | **0.28** | 0.066 | 142 |
| E3 | face-contact penalties 0 (diagnostic only) | 0.166 | 4.17 | 0.35 | 0.043 | 136 |
| E2 | planner hindsight back to the release rule (QV2 0, FHW 0) | pending | | | | |
| E6, E5, E4 | ARM_STYLE off / 36,000 envs / DR2 off | queued | | | | |
Reading:
- STABLE_MULT is the only clear lever so far (stride +45 %, cadence -20 %). It stays OFF (user, 2026-12-03).
- Removing the speed band (E7, and the resumed C_tg: flat stride 0.086 m at 0.22 m/s at 34,500) makes the robot SLOWER, not longer-stepped: the band's 0.3 m/s floor is what keeps it moving. The band goes back ON (floor 0.3), without the 0.5 m/s cap.
- The face penalty is not the shuffle driver (E3 equal to the control).
- No single reward change restores the 21k gait (0.37 m at 2.3/s). Hence the style reward (AMP, BONES-SEED relaxed walk: steady 0.60 m/s, step about 0.39 m, 1.55 steps/s) plus the planner's gait ranking (short 0.5 / style 0.3 / strike 1.0) for the next restart.

### G9. Tight time limits on flat routes (run ST_time, 2026-12-03/04; user's idea: "cut down the timeouts for flat terrain walks without obstacles and it will figure out a way to walk fast")
Setup: from C_tg 35,250, C_tg code and flags, single tiles (corridor 2, flat_turns 1, ext_single_beams 1), 12,000 envs, flag
ACP_GOAL_FLAT_T=1: per leg distance / 0.45 m/s + 1.5 s, per station |heading change| / 0.6 rad/s + 1.0 s, no 15 s floor, min(old, new).
Corridor budgets 15.8 -> 10.9 s (240 of 240 routes), flat_turns 15.6 -> 15.4 s (34 of 120). Stopped by the user at 36,050 (800 iterations).

| iterations | flat-budget timeouts | corridor success | corridor level | flat_turns success | stride p50 m | stride p90 m |
|---|---|---|---|---|---|---|
| 35,250-35,350 | 0.46 | 0.28 | 8.7 | 0.57 | 0.122 | 0.259 |
| 35,450-35,550 | 0.47 | 0.37 | 7.3 | 0.97 | 0.123 | 0.261 |
| 35,650-35,750 | 0.46 | 0.36 | 6.1 | 0.97 | 0.120 | 0.262 |
| 35,850-35,950 | 0.48 | 0.34 | 5.2 | 0.98 | 0.118 | 0.258 |
| 35,950-36,050 | 0.47 | 0.36 | 4.9 | 0.98 | 0.118 | 0.261 |

Observed: no change in stride or cadence (3.7-3.8 /s) in 800 iterations; timeouts stayed at about 47 %; the curriculum lowered the
corridor level 8.7 -> 4.9; corridor falls under 1 %.

What this does and does not show (user, 2026-12-03: "I wouldn't completely buy that argument" about "timing out costs no reward"):
- It shows that THIS budget, for 800 iterations, did not move the gait. It does not show that time pressure cannot work.
- Coordinator's hypothesis, not proven: a timeout is a truncation with no reward cost (it lowers success, the curriculum level and the
  planner's recorded successes only), so the tracker gets no direct push for pace. Not tested against a variant where time costs reward.
- Other explanations that the run cannot separate:
  1. The budget was mild: after the slack, corridor routes need about 0.34 m/s on average; the shuffle walks 0.33-0.39 m/s, so about half
     the routes still pass without any change of gait.
  2. The curriculum gave an escape: failing routes were answered with easier corridor levels, which relieves the pressure.
  3. 800 iterations may be too short for a signal that acts only through success / level and the planner's pool (the pool turns over slowly).
  4. Single tiles only; flat_turns budgets hardly changed.
  5. The same checkpoint did lengthen its stride within 700 iterations under a direct reward (stride weight x5: 0.13 -> 0.27 m), so the
     policy can change; the time limit just did not make it.
- If retried: budget from 0.6 m/s (the relaxed / Pico pace), curriculum level frozen on the flat families, 1,500+ iterations, and one arm
  where time costs reward (early-finish bonus or a per-step time cost on flat legs) beside one where it does not.
Code: /mnt/filesystem-g4/tracks/acp/dev/st_time/ (acp/flat_time.py, flag off = hash identical to C_tg); run runs/ST_time_1gpu (ckpt 35,750, 36,000 kept).
