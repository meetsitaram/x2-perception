# Reward / penalty / planner review: s3_v2 21,000 vs today's runs A, B, C (2026-12-03)

Read-only inventory (CPU, no runs started). Question (user, 2026-12-03): every run started from 31,000 grows the same four habits
within 500-1,000 iterations once the learning limits are loosened: flat-floor shuffle (about 0.13 m strides at 5 steps/s), high
swings (30-55 % of crossings over 10 cm), more beam-top landings, and arms held back. Which of the changes made since the good walk
could push toward each habit? A list cannot prove a culprit; section 4 gives the cheapest experiments to test the top suspects.

## Sources and what the baseline is

- **Baseline = s3_v2 at 21,000** (user, 2026-12-03, "all the ones we added since that 21k checkpoint").
  - Code: the run's `code_snapshot/` on the node was overwritten by the backup loop on 2026-11-27..29 (file times after the
    23,000 checkpoint of 2026-11-15 02:20), so it is **not** the release code. Used instead: git `7a1bdbc` (2026-11-15 08:48)
    `models/acp/code/acp/`. It is the tree with `--s3-paper` and only 5 ACP flags (DECODE_K, NO_ARMFIX, PAPER_DR, PLANT, SMOKE_PREFILL).
  - Flags: `X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1`, data `cfg/stage3v2i_sets.json`, 36,000 envs,
    `--stage 3 --s3-paper 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720`.
  - Reward in goal envs: the paper's terms only: move2goal 40, standatgoal 20, track_planned_contact 1.5, flat_orientation -10,
    stumbling -10, slippage -10, ang_vel_xy -0.1, plus the regularisers (action_rate -0.1, action_rate_2nd -0.05, torque, limits,
    contact_acc). move2goal's speed gate: 1 for v_to > 0.1 m/s and speed <= the tile's vmax.
- **21,000 to 23,000: no change.** The only change inside s3_v2 after stage 3 began is the goal-tile spawn fix (tiles v2 -> v2c,
  cfg stage3v2h -> stage3v2i, data only; LEDGER row 20), live from the resume at **20,332** (2026-11-14 16:17, `train.out`). One
  trainer process ran from there past 23,000 with no restart (`supervisor.log`). So the 21,000 setup and the release (23,000)
  setup are the same; every difference below came after 23,000.
- **Lineage of the 31,000 start of A, B, C:** release 23,000 -> s3_ft1 (fine-tune, 23,000 -> 31,000, tight limits, anchor to the
  release; LR-only restart at 27,000, LEDGER 46; planner-feedback "pqv2" restart at 29,500, LEDGER 48) -> `backups/s3_ft1_20261201/ckpt/ckpt_031000.pt`.
  smpf r1-r10 (31,000 -> 36,000) is a sibling branch: its weights are **not** in A/B/C; only the flags it introduced that stayed
  in the flag files matter.
- Runs: A = `fix31ol_1gpu` (node acp, `flags_fix31_ring_ol.env`, data `ft_s3_df.json` = v5z with harvested release walks),
  B = `gait2_1gpu` (node acp2, `flags_gait2.env`, data `ft_s3_df_v5z_nh.json`, no harvest), C = `gaitall_1gpu` (node acp3,
  `flags_gaitall.env`, data `ft_s3_df_v5zb_nh_ns.json`, all 20 families). The flag files are layered (later lines override); the
  values below are the effective ones. Repo snapshots: `models/acp/runs_code/{fix31_1gpu,fix31ol_1gpu,gait2_1gpu,smpf_1gpu}`; C's
  code read from the node (`runs/gaitall_1gpu/code/acp`).
- Code size: release acp/ 2,299 lines in 5 modules and 5 flags; C acp/ about 9,000 non-test lines, 233 ACP_* names.
- Existing measurements used for the ranking: `docs/findings/ARMS_FLAT_STEPS_20261203.md` (flat gait per checkpoint, A/B at 31,500,
  arm-style table, overlift, top landings), FINDINGS 2026-12-03 entries.

Origin codes: **FT1** = in s3_ft1 (shaped the 31,000 weights, but under KL 0.004 / LR cap 2.5e-5 / anchor 0.1, so with little room
to act); **PQV2** = s3_ft1 from 29,500; **SMPF** = introduced in smpf r1-r10 (2026-12-02); **FIX31** = fix31 build (2026-12-02);
**OL / G2 / GA** = added for A / B / C (2026-12-03). "In release" = before 23,000: only row 0.

## 1. Differences (51 rows)

### 1a. Tracker reward and penalty terms (goal environments)

| # | change | what it does | weight / gating (effective) | when, why (source) | origin | A | B | C |
|---|---|---|---|---|---|---|---|---|
| 0 | goal tiles v2 -> v2c | 82 faulting spawns moved / swapped; data only | - | LEDGER 20, live at 20,332 | **in release, before 21,000** | (v5z) | (v5z) | (v5zb) |
| 1 | ACP_STABLE_MULT | move2goal and standatgoal x (0.5 + 0.5 s); s = exp(-k/2), k from torso roll / pitch (6 deg, pitch around P0 = ACP_SW_P0 -0.074 rad), torso tilt rate (60 deg/s) and **pelvis sideways speed (0.12 m/s)** | multiplier in [0.5, 1] on the 40 / s progress term | LEDGER 38 (next3, user 2026-11-30 late "stability ... only compete with speed and stand") | FT1 | on | on | on |
| 2 | ACP_SPEED_BAND + ACP_VMAX_CAP 0.5 | move2goal's gate becomes a smooth band: 0 at v_to 0.1, 1 from 0.3 m/s, fading to 0 between vmax and vmax + 0.2; tile vmax capped at 0.5 m/s | on move2goal (40 / s) | LEDGER 28 / 36 (user 2026-11-30 "cap 0.5, can go slow") | FT1 | on | on | on |
| 3 | ACP_GOAL_STAND_CAP | at the final waypoint, at-goal pay ends after 2 s stable or 6 s inside | on move2goal g_xy part and standatgoal | LEDGER 36 | FT1 | on | on | on |
| 4 | ACP_PSI_TOL 0.5 -> 0.17 rad | standatgoal heading tolerance | standatgoal | next-run setting 2026-11-30 | FT1 | on | on | on |
| 5 | ACP_TURN_LOOK | turn_lead +5 / s (waist leads), turn_inner +-50 per first lift, turn_drift -10 per m/s, turn_alt +25 **per alternating lift-off** | only while turning at a station (heading error > 0.3 rad) | user 2026-11-28 | FT1 | on | on | on |
| 6 | ACP_TURN_ALT_PROG | turn_alt pays only if the heading error shrank 0.02 rad since that foot's last lift | gate on #5 | 2026-11-30 | FT1 | on | on | on |
| 7 | ACP_TURN_HEAD | heading along the path while walking, exp(-(e/0.35)^2) | +15 / s, only while g_v > 0.5 | LEDGER 35 (next1) | FT1 | on | on | on |
| 8 | ACP_TURN_PROG | heading-error reduction at stations | +25 / rad | LEDGER 35 | FT1 | on | on | on |
| 9 | ACP_ARM_STYLE | nearest of 32 Pico library arm poses at the same gait phase / speed; shoulder pitch weight 0.1, sigma 0.5 rad. **Still arms score 0.887, swinging Pico arms 0.743** (ARMS_FLAT_STEPS A4) | A +1 / s; B, C +3 / s; x g_v, outside discs | user 2026-11-30 late | FT1 (B/C weight: G2) | 1 | 3 | 3 |
| 10 | ACP_ARM_POSE | arm outside the Pico 5-95 % band (roll, yaw, wrists), pitch only beyond Pico p99 + 0.35 rad back, forearm pointing back, arm pressed on body | A -0.5 / s; B, C -3 | same | FT1 | -0.5 | -3 | -3 |
| 11 | ACP_ARM_WALL | forearm / hand terrain contact > 5 N | A -0.5; B, C -2 | same | FT1 | -0.5 | -2 | -2 |
| 12 | ACP_ZONE=1, ACP_ZONE_STAGE=0 | buffer-zone field and strike term built, stage 0 = weight 0 and strike cost 0 (inert; runs the approach machinery) | W 0, S 0 | LEDGER 21-23 (2026-11-29) | FT1 | inert | inert | inert |
| 13 | face_contact_any_phase (ACP_APPROACH) with ACP_TOE_ONLY | any toe-sphere contact with a rising face, any phase, min(F / 200 N, 1) per foot | **88 / s x lambda (0.5-2.0)**; lambda rises while "face before lift-off" > 10 % per crossing (measured 24-27 % in A/B, so pinned high) | LEDGER 28-31 (2026-11-29/30) | FT1 | on | on | on |
| 14 | stance_near_face | foot on the floor within D of a face, (1 - d/D)^2 | FT1: 44 / s, D 0.15 m; fix31: D 0.02; A/B/C: **weight 0** (ACP_APPROACH_W) | LEDGER 28; fix31b | FT1, removed FIX31 | 0 | 0 | 0 |
| 15 | planned_near_face | planner landing within D of a face | FT1: 25 / s; A/B/C 0 | same | FT1, removed | 0 | 0 | 0 |
| 16 | liftoff_distance | event reward for lift-off 15-30 cm before the face | FT1: +6; A/B/C 0 | same | FT1, removed | 0 | 0 | 0 |
| 17 | clearance (ACP_APP_CAP) | per crossing, sole clearance over the top, full at 5 cm, paid at a landing past the face | +2 per crossing | LEDGER 28 / 35 | FT1 | on | on | on |
| 18 | pace_near_obstacle | pelvis speed above 0.40 m/s (full at 0.60) within 1 m before a face | **-35 / s** | LEDGER 32 (2026-11-30) | FT1 | on | on | on |
| 19 | stall / in_place | 2 s window without forward progress (in_place: with many touchdowns), facing the waypoint, not at a station | **-50 / s** each | LEDGER 28 | FT1 | on | on | on |
| 20 | ACP_DESCENT | stairs down: desc_land +8 per landing (lambda 0.5-1.5), desc_support -8, desc_nosing -80 / s | stairs-down families | LEDGER 35 | FT1 | on | on | on |
| 21 | ACP_STRIKE_PERT + ACP_STRIKE_RELEASE | a foot that strikes a beam / log / block face is held and pushed (P 0.4, 0.05-0.30 s, 150-300 N) | physics perturbation | LEDGER 25 / 41 / 43 | FT1, **off since FIX31** | off | off | off |
| 22 | swing_brush | -200 / s for swing contact with a beam | s4x4 / s3_all8 only | LEDGER 31 / 34 | never in this lineage | off | off | off |
| 23 | stair_land (ACP_PQ3_STAIR_LAND, UP_ONLY, FIX_STAIR_LAND_FWD) | event per settled landing on a new tread, up only | +8 per landing | LEDGER 55 (smpf r7) | SMPF | on | on | on |
| 24 | top_edge (ACP_FIX_TOP_EDGE_W) | penalty per edge landing on a 4x4 / log / block top | fix31: 4; A/B/C 0 | fix31 A | FIX31, removed | 0 | 0 | 0 |
| 25 | step_over (ACP_FIX_STEP_OVER_W) | bonus per clean step-over | fix31b: 12; A/B/C 0 | fix31b | FIX31, removed | 0 | 0 | 0 |
| 26 | swing_clear (ACP_PQ3_CLEAR) | +10 per crossing landing with >= 4 cm clearance | smpf only; A/B/C off | pqv3 (3) | SMPF, removed | off | off | off |
| 27 | overlift (ACP_OVERLIFT) | per swing, W x Huber(true-sole peak over the reference surface - 10 cm) at touchdown | -3 per 10 cm excess | user 2026-12-03 (LEDGER 59) | OL | on | on | on |
| 28 | gait_stride (ACP_GAIT_STRIDE, _SLOPE, _SMAX) | W x g_v x smoothstep(0.15, 0.40 m, mean of last two strides) x level (walkable ground away from faces) | +8 / s; level share about 4.5 % of goal steps | user 2026-12-03 (fix31g) | G2 / GA | off | on | on (+SMAX 1.0) |
| 29 | arm_swing (ACP_ARM_SWING) | shoulder pitch tracks 0.05 + 0.31 x (opposite hip - its 1 s mean) | +4 / s, level walking only | same | G2 / GA | off | on | on |

### 1b. Planner and hindsight (what the planner learns from)

| # | change | what it does | weight / gating | when, why | origin | A | B | C |
|---|---|---|---|---|---|---|---|---|
| 30 | ACP_POOL_Q / BATCH / ARCHIVE / RING / ROTATE | route batches (15 envs per route, 250 it), walks per route ranked; replay from the best walks plus an archive (share 0.2) | planner loss sample choice | 2026-11-30 / 12-01 | FT1 | on | on | on |
| 31 | ACP_POOL_QV2, WMODE adv, ADMIT age, NEWEST, REBAL | walk score v2: contact 1, strike 0.5, trip 1, desc 0.5, cross 0.5, **giant 0.25**, **stab (instability) 0.2**, stand 0.5, retry 0.25; advantage weighting (beta 2) | planner sample weights | LEDGER 48 (pqv2, 2026-12-01, 29,500) | PQV2 | on | on | on |
| 32 | ACP_PQ3_FHW, W_BAD 0, W_GOOD 1, W0_CLAUSES=stance | per crossing, the footholds around it get **planner weight 0** if: toe on the face before lift-off, strike / graze / trip in the swing, or a **giant step (> 0.55 m)**; low clearance, brush and **top landing are only logged** (weight 1) | planner loss | LEDGER 50 (smpf r1-r2) | SMPF | on | on | on |
| 33 | ACP_PQ_GIANT_M 0.40 -> 0.55 | giant-step threshold of #31 / #32 | | pqv3 | SMPF | on | on | on |
| 34 | ACP_PQ3_BAND / CLOSE_W0 | toe-to-face < 2-5 cm at lift-off -> weight 0 | smpf r3-r4; A/B/C 0 | LEDGER 50-51 | SMPF, removed | 0 | 0 | 0 |
| 35 | ACP_PQ3_TOP_OK / TOP_W | graded weights of top landings (0.5 / 0.25) | fix31b; A/B/C off | fix31b | FIX31, removed | off | off | off |
| 36 | ACP_PQ3_REF_MARKS, ACP_PQ3_ALT | reference walks graded; remembered alternative footholds substituted | smpf r4-r6 only | LEDGER 51-53 | SMPF, removed | off | off | off |
| 37 | ACP_PQ_SHORT | walk-score part 0.25 x share of level touchdowns under 0.20 m | planner score | 2026-12-03 | G2 / GA | off | on | on |
| 38 | ACP_REC_MAXT=auto, ACP_GOAL_T_FAMS=all | episode time from route length; recorder keeps whole long goal episodes | | user 2026-11-28 | FT1 | on | on | on |

### 1c. Commands, routes, curriculum

| # | change | what it does | when | origin | A | B | C |
|---|---|---|---|---|---|---|---|
| 39 | ACP_GOAL_FAM_W | goal family mix | smpf 2026-12-02 | SMPF | 7 fams (5 stairs, 2 beams), **no flat** | same | all 20 equal |
| 40 | ACP_GOAL_TURN_REPEAT 4 | routes with a turn in place x4 in the pool | 2026-11-28 | FT1 | on | on | on |
| 41 | ACP_ROUTE_ADAPT 0.3 | 30 % of route picks by failure rate | 2026-11-30 | FT1 | on | on | on |
| 42 | ACP_PAD_ROUTES + PAD_SIDEBACK | 25 % of eligible goal envs follow a gamepad-like target 1 m ahead with stop / turn / side / back phases; pad_turn +15 / s | LEDGER 42-44 | FT1 | flat fams only -> inactive | inactive | **active** |
| 43 | ACP_GOAL_RESET_Q 0.2 -> 0.05 | smaller reset joint noise in goal envs | user 2026-11-27 | FT1 | on | on | on |
| 44 | ACP_SET_W_MULT | pico1128 x3, turn_place x3 in FT1; cleared later | 2026-11-28 | FT1, removed | off | off | off |

### 1d. Physics, randomisation, data

| # | change | what it does | when | origin | A | B | C |
|---|---|---|---|---|---|---|---|
| 45 | ACP_DR2 | IMU / gyro noise, 2.5 deg tilt bias, kp x0.75-1.15, kd x0.6-1.4, 5 % repeated targets, **0.2-0.6 m/s velocity kick every 5-10 s** | 2026-11-27/30 (real-X2 findings) | FT1 | on | on | on |
| 46 | ACP_FOOT_RING + ACP_BOX_SOLREF 0.01 | foot box replaced by a ring of spheres; box contacts as the floor | LEDGER 42 | FT1 | on | on | on |
| 47 | ACP_RING_PAD + ACP_RING_FACE_ALL | padded ring on obstacles; any ring geom counts as face contact (feeds #13, #32) | fix31 (2026-12-02) | FIX31 | on | on | on |
| 48 | data v5t-v5zb (solid obstacles, riser boxes, goal tiles v5z / v5zb) | every obstacle a solid; new route tiles | LEDGER 37-40, 47 | FT1 | v5z | v5z | v5zb |
| 49 | reference sets | harvested release walks added (about half the reference weight; 0.28-0.30 m strides, no arm swing, 35-46 % beam-top landings at 4-6 cm clearance); Pico 4x4 references cross at 14-24 cm peak clearance | 2026-11-30 | FT1 | harvest in | no harvest | no harvest, "ns" set |

### 1e. Learning settings

| # | change | release (stage 3) | s3_ft1 (FT1) | A (fix31 / r9 style) | B | C |
|---|---|---|---|---|---|---|
| 50 | target KL / LR / entropy / clip / std ceiling / anchor | 0.01 / adaptive / 0.002 / 0.2 / none / none | 0.004 / cap 2.5e-5 / 0.001 / 0.1 / 1.0x / 0.1 | 0.02 / cap 1e-4 / 0.003 / 0.2 / 1.6x / none | 0.02 / cap 1e-4 / 0.001 / 0.2 / 1.0x arms, 1.2x legs / none | 0.01 / adaptive from 1e-4 / 0.002 / 0.2 / none / none |
| 51 | envs per update | **36,000** (probe 720) | 8-GPU node (per-GPU count not checked) | **12,000** (1 GPU, probe 90) | 12,000 | 12,000 |

Row 51 is new here: the release's single-GPU stage 3 updated on 36,000 environments; A, B and C update on 12,000 with stage-3's
KL target, so each update rests on a third of the samples (noisier steps for the same allowed change). Not yet tested as a cause.

Count: 51 differences (rows 1-51; row 0 is inside the release). Active: 34 in A, 37 in B, 38 in C (C adds active pad routes);
row 12 is inert. 12 rows (14-16, 21, 22, 24-26, 34-36, 44) were on at some point after 23,000 and are off in A/B/C; those that
were on in s3_ft1 (14-16, 21, 44) shaped the 31,000 weights.

## 2. Plausibility per habit

Mechanism in one line; ranking by (a) whether the term is active in all of A, B, C (all three show all four habits, so a cause
must be common to them; B/C-only gait terms and A-only harvest cannot be the cause), (b) how much reward it moves per second
compared with move2goal (about 35-40 / s), (c) whether the measurements already point at it.

### 2a. Flat-floor shuffle (0.13 m at 5 steps/s, same speed)

| rank | suspect | mechanism |
|---|---|---|
| **high** | #1 ACP_STABLE_MULT | pays up to half of move2goal for low pelvis sideways speed (sigma 0.12 m/s) and torso tilt rate; sideways sway per step shrinks with step time, so short fast steps raise s at the same forward speed. No term pays stride length back (findings B2). |
| **high** | #31 / #32 planner hindsight (QV2 stab 0.2, giant 0.25, FHW weight 0 for strike / giant) | the planner imitates the most stable, contact-free walks; short steps are both, and the tracker follows planned contacts (planned stride 0.30 -> 0.17-0.20 m measured). Amplifier at least. |
| **high** | #50 / #51 update size and sample count | the trigger in every run (same stack held 0.31 m under tight limits); A/B use twice stage 3's KL, all three use a third of the release's envs per update. C (stage-3 KL) still shuffles, which leaves #51 untested. |
| medium | #45 ACP_DR2 | velocity kicks every 5-10 s, weaker gains and repeated targets reward a gait that can re-place a foot at once: high cadence, feet near the floor. |
| medium | #39 family mix (A/B: no flat family) | every goal episode is a 4x4 or stair approach where short steps lower falls and face touches; flat walking is only run-up. C has flat families and still shuffles, so not the trigger. |
| medium | #13 face_contact 88 / s x lambda (with #18 pace, #19 stall) | near faces the cheapest policy keeps feet close to the floor and makes many small adjustments; the habit can spread to flat ground. |
| low | #5 / #6 turn_alt +25, turn_inner +50 per lift-off | pays per step while turning at stations; more lift-offs per turn. Stations only. |
| low | #2 speed band / VMAX cap 0.5 | speed stayed 0.34-0.40 m/s in band; band does not see stride. |
| ruled out | #28 gait_stride, #37 PQ_SHORT (B/C only, too rare, 4.5 % of steps); padded ring (smpf shuffled without it) | |

### 2b. High swings (30-55 % of crossings over 10 cm)

| rank | suspect | mechanism |
|---|---|---|
| **high** | #13 face_contact_any_phase 88 / s x lambda up to 2, toe-only, with #47 padded ring counting as face contact | any toe-sphere touch of a (padded) face costs up to 176 / s; lifting higher is the sure way to never touch. Overlift (-3 per 10 cm excess) is about 2 % of that. Padded-ring strikes 311-356 per iteration and "face before lift-off" 24-27 % keep lambda pinned high. |
| **high** | #32 PQ3_FHW weight 0 for strike / graze / trip in the swing | the planner learns only from crossings with no swing contact; high swings never touch, so the hindsight set is biased to high swings. Clearance itself is not graded (logged only). |
| medium | #21 strike perturbation (FT1, off now) | in s3_ft1 a striking foot was held and pushed; the 31,000 weights carry a latent "lift high" preference that loosened limits let grow. |
| medium | #49 Pico 4x4 references (B, C) | they cross at 14-24 cm peak clearance; the tracker imitates the joint motion of references. A has the low-clearance harvest and still swings high, so not the trigger. |
| medium | #50 / #51 update size | lets #13 act; same as 2a. |
| low | #17 clearance +2 per crossing | pays clearance only up to 5 cm; small. |
| low | #45 DR2 | tilt bias and gain spread make the swing foot height less certain; a margin follows. |
| counter | #27 overlift | trims the tail only (A vs fix31 at 31,500: > 15 cm 18.9 -> 14.6 %, > 10 cm unchanged). |

### 2c. More beam-top landings

| rank | suspect | mechanism |
|---|---|---|
| **high** | shuffle itself (2a) + #32 / #33 giant-step rule | a step over a 4x4 needs about 0.5 m between feet; the planner gives weight 0 to giant-step crossings (> 0.55 m) and short strides cannot span the beam, so the foot lands on top. |
| **high** | #24 / #25 / #35 removed (top_edge, step_over, TOP_W) and #32 W0_CLAUSES=stance | a top landing costs nothing anywhere in A/B/C: graded "bad" but weight 1 for the planner, no tracker penalty. The only signals that told a step-over from a top landing were switched off in the fix31ol stack. |
| medium | #13 face contact + #14 stance_near_face removed | landing on the top avoids the far-side face and the next approach; stepping over risks a heel or toe touch that costs 88 / s x lambda. |
| medium | #19 stall / #18 pace | a quick on-top step is the fastest way past a face without a stall window; pace limits the run-up speed that a long step-over uses. |
| low | #49 references | A's harvest teaches top landings (35-46 %), but B (no harvest) has more top landings (FINDINGS 2026-12-03): not the reference. |

### 2d. Arms held back (shoulder pitch 0.22 -> 0.6-1.2 rad back)

| rank | suspect | mechanism |
|---|---|---|
| **high** | #9 ARM_STYLE scoring | still arms near the Pico mean score higher than swinging Pico arms (0.887 vs 0.743); nothing pays a swing in A; B/C's arm_swing covers only level walking (4.5 % of steps). |
| **high** | #10 ARM_POSE gating | shoulder pitch is free up to the Pico p99 + 0.35 rad back; arms can go far back before it charges. |
| medium | #1 STABLE_MULT | arms held still (and back) reduce the torso tilt rate and sideways sway that s measures; drift went with the shuffle in every run. |
| medium | #45 DR2 kicks | arms used as a fixed counterweight for push recovery. |
| low | #11 ARM_WALL | keeps hands off walls; tucked or back is the safe pose in corridors and on stairs. |
| low | #49 harvested walks (A) | no swing in them, but B/C have no harvest and still hold arms back. |

## 3. Top suspects (summary)

- Shuffle: STABLE_MULT (#1); planner hindsight score (#31, #32); update size and env count (#50, #51).
- High swings: face contact 88 / s x lambda with the padded ring (#13, #47); planner weight 0 for swing contacts (#32); latent strike perturbation from s3_ft1 (#21).
- Top landings: giant-step rule plus short strides (#32, #33); no top-landing cost anywhere since the fix31ol stack (#24, #25, #35, W0_CLAUSES); face contact (#13).
- Arms back: ARM_STYLE favours still arms (#9); ARM_POSE free far back (#10); STABLE_MULT (#1).

## 4. Proposed experiments (not started)

All on the local 5090, one at a time (one GPU job; evals share it), from `backups/s3_ft1_20261201/ckpt/ckpt_031000.pt`, C's flags and
stage-3 learning settings (KL 0.01, entropy 0.002, adaptive LR from 1e-4, no LR cap, no std ceiling, no anchor), C's data and
families, **one change each**, 500 iterations (every run showed the habits by 31,500), same env count in all runs. The control is
the same recipe with no change at the same env count (C itself runs 12,000 envs on the node and is not a like-for-like control).
Measures at 31,250 and 31,500 on the desktop route eval (perfect maps, real foot, perturbation off): flat stride median and
cadence (`flat_gait.py`), share of crossings over 10 / 15 cm (`strict_clean.py` v2), on-top landings per crossing, shoulder-pitch
mean and swing, and success / falls so a "fix" that only stops walking is caught.

| # | experiment | tests | confirms if (vs the control at 31,500) |
|---|---|---|---|
| E0 | CPU, no GPU: score the existing route-eval trajectories of 31,000 and a shuffling checkpoint (C 32,000 or fix31 32,500) with the training term functions (next_terms.stab_score / stab_mult, approach_terms face contact, pool.walk_quality_v2, pq3 grades) and tabulate reward per second per term for the normal gait vs the shuffle, and for low vs high crossings | which terms pay the shuffle / high swing more; the reward-hacking table of the brief | a term pays the habit more than the normal gait (expected: STABLE_MULT, walk-score stab / giant) |
| E1 | ACP_STABLE_MULT=0 | #1 for shuffle and arms | flat stride >= 0.25 m and cadence <= 3.5 / s while the control is <= 0.17 m / >= 4 / s; shoulder pitch mean stays < 0.4 rad |
| E2 | planner hindsight back to the release rule: ACP_POOL_QV2=0 and ACP_PQ3_FHW=0 (one switch: "planner learns from successes only", as the paper) | #31 / #32 for shuffle, high swings, top landings | planned stride stays >= 0.25 m; crossings > 10 cm and on-top landings at least a third below the control |
| E3 | face_contact_any_phase weight 0 (ACP_APPROACH_W adds "face_contact_any_phase":0) | #13 / #47 for high swings and top landings | crossings > 10 cm back near 22 % (the 31,000 value); report the strike rate beside it (user rule: face contacts matter more than overlift) |
| E4 | ACP_DR2=0 | #45 for shuffle and arms | stride and arm pitch hold as in E1 |
| (E5) | envs 36,000 equivalent: same recipe with 3x the envs, or 3 accumulated rollouts per update, if the 5090 cannot fit it | #51 | the habits appear later or not at all at equal iterations |

Order: E0 first (CPU, about an hour, no GPU), then E1 and E2 (the two high-ranked shuffle suspects; the shuffle also drives the top
landings), then E3, then E4. A habit that E1-E4 all leave in place points at #50 / #51 (learning settings and batch size), which
E5 tests.

## 5. E0 result (CPU term rates, 2026-12-03)

**Verdict.** Shuffle: STABLE_MULT pays it. On flat walking s rises 0.23 -> 0.58 (C 31,500) / 0.67 (A 32,500), the multiplier 0.62 -> 0.79 / 0.83, and move2goal pays +9.4 / s more (19.3 -> 28.7 / s; about +5.5 to +6.8 / s of that is the multiplier, the rest higher progress), plus turn_head +2.6 / s; everything that pays the long stride (gait_stride, arm_style, arm_swing) together pays only 1.1-2.1 / s more for the normal gait, so the shuffle nets +8.8 to +10.8 / s. The planner score does not pay it (flat Q2 2.29 base vs 2.50 / 2.33, stab part 0.76 vs 0.75 / 0.78, giant 0). High swings (> 10 cm over the obstacle, overlift reference): pooled they pay less per second than low ones (swing window +4.6 vs +12.2 / s), but the terms that pay them more are face_contact_any_phase (swing window -9.0 vs -12.4 / s; in A -8.4 vs -17.2 / s, i.e. +8.8 / s for lifting high), app_clearance (+0.8 / s) and in_place (+0.4 / s); overlift (-2.2 / s) and lost move2goal (-6.7 / s) push back. In A, the checkpoint with most high swings, high swings net +3.8 / s over low ones in the swing window.

Setup: run C's code copy (`$T/runs/exp_e0_cpu/code`, script `acp/e0_terms.py`), C's flags and data cfg, approach multipliers from C's
`approach_state.json` (lambda face_before_lift 2.0, FT_R 1), training env on CPU (MuJoCo Warp CPU), 64 envs (32 goal envs), 1,500
steps (30 s) per run, one run per checkpoint and family set: flat = flat_turns + corridor; crossings = ext_single_beams, logs, blocks,
ext_beam_fields. Pay per term = DT x G[k] x ft_w(k) x tg[k] on goal envs (env.py's training sum). Raw JSON, tables and scripts:
`$T/runs/exp_e0_cpu/out_big/`, `table_big.md` (a 500-step, 48-env repeat in `out_main/`, `table_main.md`, gives the same signs).

(a) Flat walking (goal envs walking, g_xy < 0.5 and dist > 0.3), reward per second:

| | 31,000 | C 31,500 | A 32,500 | shuffle - base (C, A) |
|---|---|---|---|---|
| walk env-seconds | 509 | 559 | 567 | |
| stride p50 (m) / level touchdowns per s | 0.247 / 2.75 | 0.182 / 3.28 | 0.127 / 3.75 | |
| STABLE_MULT s mean / mult mean | 0.230 / 0.615 | 0.579 / 0.790 | 0.665 / 0.832 | |
| move2goal | +19.26 | +28.65 | +28.66 | +9.39, +9.40 |
| turn_head | +8.01 | +10.66 | +10.64 | +2.65, +2.63 |
| track_planned_contact | +1.40 | +1.45 | +1.46 | +0.05, +0.06 |
| gait_stride | +1.06 | +0.47 | +0.21 | -0.59, -0.84 |
| arm_style | +1.14 | +0.90 | +0.46 | -0.24, -0.68 |
| arm_swing | +0.68 | +0.44 | +0.11 | -0.25, -0.57 |
| arm_pose | -0.11 | -0.04 | -0.69 | +0.07, -0.59 |
| app_in_place / app_stall | -1.20 / -0.06 | -1.32 / -0.23 | -1.23 / -0.19 | -0.28, -0.17 |
| face_contact / overlift / pace | -0.03 / -0.04 / -0.01 | -0.05 / 0 / 0 | 0 / 0 / -0.01 | ~0 |
| regularisers (action_rate, 2nd, contact_acc, flat_orientation, ang_vel, slippage, torque, limits) | -0.68 | -0.72 | -1.16 | -0.04, -0.48 |
| standatgoal, turn_prog/alt/inner/drift, pad_turn | 0 | +0.03 | +0.02 | ~0 |
| **total** | +29.42 | +40.25 | +38.27 | +10.83, +8.84 |

(b) Crossings: graded non-flat touchdowns by swing peak over the obstacle (overlift machinery). Counts: 31,000 487 (6 % > 10 cm),
C 516 (2 %), A 703 (8 %); far fewer high swings than the route eval (30-55 %), so the training-env peak and the eval's strict_clean
peak are not the same measure. Rate = pay summed over the window / window seconds; swing = that foot's swing; cycle = since its last
touchdown.

| term (per s) | pooled <=10 swing (n 1614, 299 s) | pooled >10 swing (n 92, 37 s) | pooled <=10 cycle (737 s) | pooled >10 cycle (58 s) | A <=10 swing (n 650) | A >10 swing (n 53) |
|---|---|---|---|---|---|---|
| move2goal | +20.07 | +13.34 | +20.64 | +14.96 | +20.84 | +16.77 |
| standatgoal | +0.19 | +0.02 | +0.44 | +0.02 | +0.30 | +0.03 |
| app_face_contact_any_phase | -12.37 | -9.04 | -10.52 | -12.62 | -17.15 | -8.39 |
| app_overlift | -0.06 | -2.27 | -0.05 | -1.59 | -0.14 | -2.56 |
| app_clearance | +0.28 | +1.08 | +0.17 | +0.86 | +0.30 | +1.40 |
| app_pace_near_obstacle | -1.47 | -1.63 | -1.42 | -1.77 | -1.25 | -0.93 |
| app_in_place / app_stall | -0.79 / -0.17 | -0.41 / 0 | -0.84 / -0.14 | -0.31 / 0 | -1.01 / -0.16 | -0.71 / 0 |
| stumbling | -0.95 | -0.55 | -0.74 | -0.93 | -1.39 | -0.60 |
| turn_head / turn_prog | +6.16 / +0.50 | +5.48 / -0.13 | +6.00 / +0.60 | +6.03 / +0.13 | +6.92 / +0.54 | +7.88 / -0.22 |
| track_planned_contact | +1.38 | +1.30 | +1.40 | +1.30 | +1.40 | +1.30 |
| arm_style / arm_pose / arm_swing | +0.87 / -0.18 / +0.01 | +0.52 / -0.24 / 0 | +0.82 / -0.18 / +0.01 | +0.58 / -0.24 / 0 | +0.52 / -0.42 / 0 | +0.49 / -0.27 / 0 |
| gait_stride | +0.02 | +0.01 | +0.01 | +0.01 | +0.01 | +0.03 |
| regularisers (sum) | -1.28 | -2.84 | -1.15 | -2.61 | -1.76 | -2.74 |
| **total** | +12.21 | +4.63 | +15.08 | +3.81 | +7.51 | +11.29 |

Per checkpoint (swing window, <=10 vs >10 total): 31,000 +9.96 vs -1.83 (n 459 / 28); C +19.54 vs -6.68 (n 505 / 11, too few high);
A +7.51 vs +11.29 (n 650 / 53). Face contact <=10 vs >10: 31,000 -9.1 vs -7.3, C -11.1 vs -17.7, A -17.2 vs -8.4.

(c) Planner walk score (walk_quality_v2 weighted parts, lower = better, mean per successful recorded walk; Q2 / contact / strike /
trip / cross / giant / stab / stand / short):

| | flat | crossings |
|---|---|---|
| 31,000 (n 99 / 90) | 2.29 / 1.45 / 0.00 / 0.01 / 0.01 / 0 / 0.76 / 0.02 / 0.03 | 3.94 / 2.30 / 0.09 / 0.26 / 0.45 / 0.01 / 0.78 / 0.03 / 0.02 |
| C 31,500 (n 95 / 92) | 2.50 / 1.69 / 0 / 0 / 0.01 / 0 / 0.75 / 0.01 / 0.04 | 3.81 / 2.24 / 0.12 / 0.20 / 0.47 / 0 / 0.76 / 0 / 0.03 |
| A 32,500 (n 95 / 94) | 2.33 / 1.48 / 0 / 0 / 0 / 0.01 / 0.78 / 0 / 0.07 | 4.58 / 2.51 / 0.18 / 0.41 / 0.59 / 0.01 / 0.82 / 0.01 / 0.04 |

The planner score does not favour the shufflers' walks (stab part flat, short part slightly against them, giant ~0), so #31 / #32 are
not paying the shuffle in this measurement; whether hindsight amplifies it (which walks enter the pool) is still E2's question.
Limits: CPU training env, not the route eval; 30 s per run; C has only 11 high swings; per-second rates, not values (a high swing's
benefit may be the face contact it avoids later, which the cycle window only partly catches).
