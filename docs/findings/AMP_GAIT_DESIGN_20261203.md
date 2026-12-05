# AMP style reward for ACP (design, build and test, 2026-12-03)

User decisions (agentic/docs/USER_RULES.md, last entries of 2026-12-03): "It's time to have amp rewards"; a STYLE reward ("style
points"), not motion imitation: a discriminator scores how much the robot's walking looks like the reference walk, and that score is
a small, gated reward term. Reference: the BONES-SEED relaxed walk the user used in other repos (one motion + its mirror). First
launch with a deliberately large weight ("Initially have a bigger reward to see if it responds well. Once proven we can reduce it
back"), then step down.

Status: built and tested on CPU (node acp), default off, not launched, nothing committed. Package: `$T/dev/amp_gait/`
(T = /mnt/filesystem-g4/tracks/acp). HOW TO RESUME: `agentic/state/amp_gait.md`.

## 1. Reference clip

| | value |
|---|---|
| motion | BONES-SEED `Relaxed_walk_forward_001__A057`, X2 retarget (31 dof, MuJoCo order, 50 fps) |
| file used | `x2_relaxed_walk.pkl` from the user's `sonic-x2/motions/` (sha256 53b1339d...97bda35ca); identical arrays to `GR00T-WBC-supermimic/x2_upgraded_demo/pkl_motions/Relaxed_walk_forward_001__A057.pkl` |
| on the nodes | `$T/data/amp_ref/x2_relaxed_walk.pkl` (shared FS only, never in the repo) |
| length | 14.8 s; moving (> 0.2 m/s) 11.7 s; 6.5 m travelled |
| pace | 0.58 m/s mean while moving, steady 0.59-0.72 m/s (seconds 2-11) |
| stride (one foot, lift-off to touchdown, as acp/gait.py) | p50 0.785 m (p10 0.41, p90 0.83) = step length about 0.39 m |
| cadence | 1.55 touchdowns / s (step period 0.65 s) |
| arm swing | shoulder pitch sd 0.18 / 0.14 rad (L / R), 5-95 % range 0.55 / 0.43 rad; elbows -0.15 / -0.28 rad |
| AMP windows | clip + mirror: 1,128 window starts (22.6 s) with window mean speed >= 0.3 m/s, median 0.61 m/s |

The other copy the coordinator named, `GR00T-WholeBodyControl/gear_sonic/data/motions/x2_ultra_relaxed_walk_forward_v1.pkl`
(13.3 s, 30 fps), is the same walk cut with rests: its 0.27 m/s average includes 7.3 s of standing. Measured: moving 5.9 s, pace
0.60 m/s (steady 0.6-0.69), stride p50 0.83 m, cadence 1.46 / s, shoulder pitch sd 0.14 / 0.16 rad. So its steady pace is 0.6 m/s,
not 0.27 (see section 6 on ACP_SPEED_BAND_VHI). It is available as `ACP_AMP_SET=v1`; the default is the 50 fps file (twice the moving
data). Pico flat walks are an optional second set (`ACP_AMP_SET=relaxed,pico`: pico1128 / pico1128c cross_flat, 102 clips, 415 s,
stride p50 about 0.82 m at 0.56-0.58 m/s).

## 2. What was reused from SSR and every deviation

Reused from `models/ssr/code/ssr` (networks.py Discriminators / RunningNorm / mlp; train.py style_reward and the discriminator
update): MLP 512-256-128 ReLU on a running-normalised input; least-squares GAN targets (+1 reference, -1 policy); gradient penalty
20 on reference samples; Adam lr 5e-4, weight decay 1e-4; grad-norm clip 10 with non-finite skip; style = max(0, 1 - 0.25 (D - 1)^2);
mirrored reference copy; reference windows only where the body travels (SSR prior_min_speed); the norm follows the policy samples;
style weight 0 at first then a linear ramp (SSR style_from / gate_ramp).

| # | SSR | ours | reason |
|---|---|---|---|
| 1 | features: gravity, base lin / ang vel, 21 joints (legs, 1 waist, 4 per arm) q and qd, hand and foot points; `--disc_mask_arms` hid the arms | same groups with the X2's 3 waist joints: 9 + 23 q + 23 qd + 2 wrist + 2 ankle link origins in the pelvis frame = 67 per frame; arms NOT masked; wrists and head left out | user: legs + waist + arms, arms judged; wrist / head joints carry no gait information |
| 2 | 5 consecutive 50 Hz frames (0.08 s) | 13 frames 0.1 s apart = 1.2 s (`ACP_AMP_WIN`, `ACP_AMP_HOP`) | 0.08 s cannot see cadence; the reference step period is 0.65 s, so 1.2 s holds about two steps |
| 3 | one discriminator per terrain type (5) | one | one gait |
| 4 | reference = SSR's amp npz | `ACP_AMP_SET` (BONES-SEED relaxed walk + mirror; optional Pico), loaded through the env's own MotionLib and kinematics | same feature code for reference and robot |
| 5 | style paid on every step of every robot | paid only in goal envs on continuous walkable ground (acp/gait.py `ACP_GAIT_SLOPE` walkable test over 1 m + the zones pelvis ray, so no step, beam, block or stair face within 1 m; ramps up to 20 deg pass), while walking (outside the arrival disc, > 0.3 m to the waypoint), moving (g_v > 0), and only once the window lies inside the episode; pay x g_v | user gate; obstacles must never be refused for style (reward-hacking rule 2026-11-14) |
| 6 | discriminator sees every policy step | only gated windows | it should judge walking, not separate standing or climbing from the reference |
| 7 | current rollout, one step per discriminator per iteration | replay buffer of 65,536 gated windows (512 pushes / step), `ACP_AMP_DSTEPS` = 4 steps of 4,096 per PPO iteration | standard AMP replay; one D gets the compute SSR spread over five |
| 8 | weights saved in the run checkpoint | `ck["amp"]` (D, optimiser, AMP start); a checkpoint without it starts a fresh D | C's checkpoints have none |
| 9 | multi-GPU: n/a | single process only (D is not all-reduced) | C runs on one GPU |

## 3. Flags (all default off / unchanged)

`ACP_AMP` (0/1), `ACP_AMP_W` (per second, default 15), `ACP_AMP_WIN` (1.2 s), `ACP_AMP_HOP` (5 control steps), `ACP_AMP_SET`
(relaxed | v1 | pico | comma list | pkl paths), `ACP_AMP_REF_DIR`, `ACP_AMP_MIN_SPEED` (0.3), `ACP_AMP_GV` (1: pay x g_v),
`ACP_AMP_FROM` (50 iterations of D training at weight 0), `ACP_AMP_RAMP` (200 iterations to full weight), `ACP_AMP_DSTEPS`,
`ACP_AMP_BUF`, `ACP_AMP_PUSH`; `ACP_SPEED_BAND_VHI` (acp/next_terms.py speed-band full-pay floor, default 0.3).
Term: `amp_style` = W x g_v x style x gate per second; diagnostics `dbg_amp_score`, `dbg_amp_gate` (weight 0); log `amp/*`
(w_now, d_ref, d_policy, loss, grad_pen, grad_share/<part>, style_mean_gated, gate_share_goal, pay_per_s_goal, buffer).

## 4. Smoke: discriminator scores and the per-second table

Running unattended on node acp (tmux `amp_smoke`, starts when the test pass ends; CPU, cores 12-23): `$T/dev/amp_gait/run_smoke_amp.sh`.
Policy windows come from real `env.step` rollouts of each checkpoint in the training env on the flat families (flat_turns + corridor,
64 envs x 1,000 steps, C's flags + ACP_AMP=1, the gated windows = walkable ground while walking), not from the eval route trajectories
the coordinator named: `eval/out/hist_s3_v2_021000_routes` and `gaitall_tg_034500_routes` are not on this desktop or the node. Sets:
reference (held-out 20 % of the clip and of the mirror), C 34,000 (the shuffle D trains against; held-out 20 %), C 31,000, s3_v2
21,000 (the user's good walk), release s3_v2 23,000, the newest resumed-C checkpoint, and four modified reference walks (stepping in
place with 1.6x hip / knee swing, arm flailing, the walk at half speed, arms held still). D = acp/amp.py Disc with the training update
(Amp.train_d), 1,500 steps of 1,024 vs 1,024. Outputs: `smoke/disc.json` (mean D and style per set, gradient share per body part),
`smoke/table.md` (mean D, style, g_v, pay per step and per second at W and 2W, the sweet-spot weight), `smoke/pq_rank.md` (planner
walk costs). Collect summaries (level stride, cadence, short share, gate share, Amp.step time vs env.step time) in `tlog/amp_collect_*.log`.

Per-second pay (by construction, any D): standing or stepping in place at an obstacle = 0 (g_v = 0); crossing or within 1 m of a face
= 0 (gate); walking on walkable ground = W x g_v x style <= W. So the term can never pay more for refusing an obstacle than for
crossing it (reward-hacking rule 2026-11-14). The style gap between a reference-like walk and the shuffle is W x (s_good - s_shuffle).

## 5. Weight, launch value and step-down

Sizing rule (coordinator): the style gap must beat the shuffle's measured advantage (E0: +9.4 / s move2goal from STABLE_MULT, +10.8 /
s total for C 31,500; note C now runs with ACP_STABLE_MULT=0, so the advantage in the resumed run is smaller), and the full pay stays
well below move2goal (40 / s). With s_good - s_shuffle = Δ, the smallest weight is W* = 10 / Δ; `smoke/table.md` prints it.
Planned values: W = 13 / s (one third of move2goal; W* for Δ >= 0.77) and the launch value 2W = 26 / s (user: start large, about
two thirds of move2goal), in `flags_next_amp.env` as ACP_AMP_W=26. If the smoke gives Δ < 0.5, 2W does not beat 10 / s either and
the weight question goes back to the coordinator with the table.

Step-down rule (amp100_watch.py prints STEP_DOWN_READY; the track agent acts): over the last 500 iterations mean level stride
>= 0.28 m, cadence <= 3.0 / s, arm-swing proxy (dbg_arm_dev) above the reference window, goal success not lower by more than 0.02 and
falls not higher by more than 0.01 than the 500 iterations before the start. Then ACP_AMP_W 26 -> 13 at the next restart (the D is in
the checkpoint, so the step-down is a flag change only). W vs 2W test: two 500-iteration arms from the same checkpoint (W = 13 and
26), compared by the watcher's style share, stride, cadence and arm swing at +500.

### 5b. Planner walk cost (ACP_PQ_STYLE, coordinator 2026-12-03)

Built: pool.py walk_quality_v2 part `style` = ACP_PQ_STYLE_W x (1 - mean style over the walk's gated windows), 0 for a walk with
none; amp.py adds the style sum and count to the last two zones.pq_step columns; default off (`acp/pq_style_test.py`). Conflict
found: with strike 0.5 and BUCKET 0.25, "a shuffled walk at least 2 buckets worse than a 21k-like walk with the same contacts" needs
dQ >= 0.5, while "a clean short-step walk ranks above a long-step walk with one strike" needs dQ < 0.5 (one strike = 0.5 = 2
buckets). They cannot both hold. Placeholder numbers (style 0.6 vs 0.05, short share 0.1 vs 0.95): short 1.0 + style 0.5 gives the
shuffle 4 buckets worse, but the clean shuffle (bucket 5) ranks below the long walk with a strike (bucket 3); PQ_SHORT_W 1.0 alone
already does that. Options measured in `smoke/pq_rank.md` with the smoke's numbers: (a) short 0.5 + style 0.3 (gap about 2 buckets,
breaks safety by one bucket), (b) the same + strike 1.0 (both hold; changes a safety weight), (c) short 1.0 + style 0.3 + strike
1.25. Recommendation: (b), because the gait part stays below one strike and one bad contact. Not built: the learning proof (share of
planner samples from high-D walks, planned and executed level stride per window, early check at +500).

## 6. Next C restart package

Patch on C's resumed code (`$T/runs/gaitall_tg_1gpu/code`): `$T/dev/amp_gait/patch_amp.py` (5 hooks in acp/env.py, 4 in acp/train.py,
1 in acp/next_terms.py; idempotent, refuses a patched tree) + `acp/amp.py`, `acp/amp_test.py`, `acp/amp_sim_smoke.py`. Built tree:
`$T/dev/amp_gait/code` (= C code + patch). Flags: `$T/dev/amp_gait/flags_next_amp.env` = C's `flags_gaitall_tg.env` + `ACP_SPEED_BAND=1
ACP_VMAX_CAP=0 SIM_REALISM_OVERRIDE=v_max_cap_mps=0 ACP_PQ_SHORT_W=1.0 ACP_PQ_SHORT_M=0.25 ACP_GAIT_STRIDE_W=40 ACP_SPEED_BAND_VHI=0.25
ACP_AMP=1 ACP_AMP_W=<launch>`. Watcher: `$T/dev/amp_gait/amp100_watch.py RUN REF_RUN START_IT` (style share of the goal reward, D
values, cadence, stride, arm swing, success / falls, STEP_DOWN_READY), beside C's gait100_watch.py.

ACP_SPEED_BAND_VHI = 0.25 is set as the user decided. Note for the user: the decision was taken on the 0.27 m/s average of the v1
file, which includes 7 s of standing; both copies walk at about 0.6 m/s steady. With VHI 0.25 a command of 0.25-0.3 m/s gets full
band pay a little earlier; it does not change the style reference's pace, and the reference windows (>= 0.3 m/s, median 0.61) do not
contain slow walking, so slow commands get lower style scores whatever VHI is (section 4, half-speed row).

## 7. Tests

Passed on node acp (CPU): acp.amp_test ALL PASS (windows oldest..newest 0.1 s apart; no pay until the window lies inside the
episode; gate off outside walkable ground, standing, non-goal; style range 0..1; weight ramp; walkable gate: flat and 10 deg ramp pay,
25 deg ramp, 15 cm step face at 0.6 m, 9 cm beam, stairs do not, a face 1.2 m away pays; pelvis ray blocks a 12 cm face; mirror of
wrist / ankle points < 3 mm; reference 1,128 windows, median 0.61 m/s). C's suites all pass on the patched tree (turn_gate, fix31,
stairland, pq3, smpf, pad_routes, pq3_alt, overlift, gait, gait2_extra, gait2_slope, stride_smax, metrics_v2, realism_gate_test,
ontop, ring). acp.pq_style_test passes (flags off: no part; on: W x (1 - style), 0 without windows).
Running (tmux `amp_tests`, then `amp_smoke`): flags-off hashes (parity flags; C flags with AMP / VHI unset; ACP_SPEED_BAND=1 with VHI
unset and 0.3) new code vs C code, next flags runs, collect smokes, family smoke with the next flags, realism gate with the next
flags -> `$T/dev/amp_gait/tests_summary_amp.txt`, DONE_tests / FAILED_tests. The hashes of this pass ran on the tree before the
PQ_STYLE hooks (`code_old_*`); re-run `run_tests_amp.sh` once on the final tree before launch.

## 8. README disclaimer (draft, not committed)

> **Motion data.** Part of the training used BONES-SEED motions (Bones Studio, bones.studio/info/seed-license) retargeted to the
> AgiBot X2: as reference motions that the tracker learns from (the flat-walking sets `x2_loco_flat_train` and `x2_loco_blocks_train`,
> the stair sets `gst_v1`, `gs2_v1`, `gs2dn_v1`, `gs2dn_v2`, `gs2lo_v1`, and the BONES-SEED part of the chained sets `x2_chains` /
> `x2_chains_far`), and one relaxed forward walk (`Relaxed_walk_forward_001__A057`) as the style reference of a style reward, where
> a discriminator's score of how walk-like the robot's gait looks is a small reward term. No BONES-SEED motion data is in this
> repository; only file names and hashes are (models/acp/code/MOTIONS.md, docs/DATA.md).
