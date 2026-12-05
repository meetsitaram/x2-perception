# Gait style score without a discriminator (2026-12-03): sources compared, targets, formula, tests

Scope: offline comparison and a build behind flags. Nothing launched, no running run touched, nothing committed. CPU only (nice 19).
Work folder `D=/mnt/filesystem-g4/tracks/acp/dev/gait_style` (scripts, `A/` = Phase A outputs, `code/` = the built tree, `tlog/`,
`tests_gs.txt`). Motion data (Pico, BONES-SEED) stays on the shared filesystem; `A/windows_compact.npz` and `A/pico67.npz` are
derived windows of it and also stay there.

## Verdict

- No candidate reference is "the balanced one" on every count. The Pico flat walks have the lowest roll sway of the references
  (0.034 rad against 0.116 for the relaxed walk) but lean 0.13 rad in pitch and stand 0.27-0.34 m wide (the robot: 0.17-0.19 m).
  The relaxed walk is upright in pitch but rolls 3.4 times more than Pico or our own walks. Our 23,000 / 21,000 walks are the most
  upright and steady, with a short, fast step.
- So the targets are split by measurement: step size, cadence, knee / hip range and arm swing from the Pico flat walks (the
  BONES-SEED walks give the same step-size-against-speed line); the upper limit on step size from the relaxed walk (user rule);
  torso roll / pitch against upright; stance width against the robot's own band. No tilt or arm pose of any reference is matched.
- AMP against each candidate reference (section 2): with raw windows Pico as the reference removes the arm-posture problem but not
  the saturation (gap good minus shuffle +0.16, AUC 0.72; relaxed +0.09, 0.50). With gait-summary inputs every reference gives
  about +0.27 (AUC 0.85-0.96): the inputs matter, the reference hardly does. The fixed score built here gives +0.31, AUC 0.89, and
  cannot drift.
- Built: `ACP_GAIT_STYLE` (reward) and `ACP_PQ_GSTYLE` (planner pool ranking) on C_tg's code. Tests in section 5.

## 1. Phase A: gait measurements per source (flat, steady walking)

Instrument: the diagnosis' window (13 frames 0.1 s apart = 1.2 s), reduced to the measurements below by `acp/gait_feats.py`. Steady
window = forward speed > 0.15 m/s, |yaw rate| < 0.25 rad/s, |sideways speed| < 0.12 m/s. Cells: mean over steady windows (spread
across clips for clip sets, across windows for a single recorded walk). `phase_a.py`, `A/phase_a.json`, `A/table.md`.

Sources:
- Pico flat walks: `pico1128_cross_flat.pkl` (25 captures, 21 with steady windows, 177 windows) and `pico1128c_cross_flat.pkl` (26
  captures, 21 used, 176 windows); mirrors left out. About 3 s and 3 steps per capture. Names `..._cross_<capture>_t<start>`.
- BONES-SEED relaxed walk: `amp_ref/x2_relaxed_walk.pkl` (one clip, 14.8 s, 113 steady windows).
- BONES-SEED flat library: the forward-walk clips of `x2_loco_flat_train_hold.pkl` (47 clips, 863 steady windows, 0.18-0.95 m/s).
  Note: `ARMS_FLAT_STEPS_20261203.md` calls this set "Pico loco flat"; its clip names are BONES-SEED names, it is not a Pico capture.
- Our walks: recorded corridor walks in `dev/amp_gait/sc/smoke` (64 envs x 1,000 steps each): 21,000, 23,000 (release), 31,000,
  C 34,000, C_tg 34,500.

| measurement | Pico flat | Pico flat (c) | relaxed | BONES library | 21,000 | 23,000 | 31,000 | 34,000 | tg 34,500 |
|---|---|---|---|---|---|---|---|---|---|
| steady windows | 177 | 176 | 113 | 863 | 84 | 98 | 102 | 210 | 312 |
| forward speed (m/s) | 0.49 (0.10) | 0.49 (0.12) | 0.54 | 0.61 (0.23) | 0.51 | 0.48 | 0.44 | 0.37 | 0.26 |
| fore-aft foot spread, peak to peak (m) = two step lengths | 0.74 (0.13) | 0.74 (0.12) | 0.74 | 0.73 (0.18) | 0.46 | 0.45 | 0.37 | 0.26 | 0.20 |
| cadence (steps / s) | 1.38 (0.09) | 1.37 (0.11) | 1.45 | 1.59 (0.24) | 2.46 | 2.46 | 2.56 | 3.54 | 3.12 |
| knee range (rad) | 1.13 (0.19) | 1.12 (0.15) | 1.14 | 1.00 (0.19) | 0.46 | 0.43 | 0.32 | 0.31 | 0.24 |
| hip pitch range (rad) | 0.83 (0.13) | 0.84 (0.14) | 0.72 | 0.66 (0.15) | 0.46 | 0.46 | 0.37 | 0.32 | 0.24 |
| feet lateral gap (m) | 0.34 (0.03) | 0.27 (0.03) | 0.20 | 0.19 (0.04) | 0.17 | 0.18 | 0.17 | 0.16 | 0.16 |
| swing ankle above stance ankle, window max (m) | 0.17 (0.05) | 0.17 (0.05) | 0.13 | 0.15 (0.03) | 0.059 | 0.057 | 0.042 | 0.038 | 0.029 |
| shoulder pitch swing, peak to peak (rad) | 0.31 (0.17) | 0.32 (0.19) | 0.45 | 0.50 (0.28) | 0.14 | 0.17 | 0.14 | 0.17 | 0.15 |
| torso roll, window mean (rad) | -0.052 | -0.048 | 0.010 | -0.004 | -0.011 | -0.041 | -0.041 | -0.033 | -0.036 |
| torso roll sway, sd in the window (rad) | 0.034 (0.015) | 0.036 (0.013) | 0.116 | 0.061 (0.018) | 0.035 | 0.033 | 0.032 | 0.025 | 0.018 |
| roll, p95 of abs window mean (rad) | 0.088 | 0.087 | 0.059 | 0.052 | 0.060 | 0.103 | 0.097 | 0.058 | 0.058 |
| torso pitch, window mean (rad) | -0.133 (0.08) | -0.136 (0.07) | 0.029 | 0.041 (0.07) | 0.007 | 0.034 | 0.028 | 0.104 | 0.097 |
| torso pitch sway, sd (rad) | 0.057 | 0.057 | 0.033 | 0.036 | 0.025 | 0.025 | 0.025 | 0.027 | 0.020 |
| pitch, p95 of abs window mean (rad) | 0.248 | 0.246 | 0.061 | 0.155 | 0.105 | 0.122 | 0.144 | 0.181 | 0.133 |
| double support, proxy (share of frames with both ankles within 2 cm in height) | 0.11 | 0.12 | 0.42 | 0.34 | 0.62 | 0.68 | 0.72 | 0.77 | 0.81 |
| left / right lead asymmetry (0 = symmetric) | 0.21 | 0.19 | 0.09 | 0.17 | 0.39 | 0.35 | 0.45 | 0.25 | 0.28 |

Limits: the windows are 10 Hz, so cadence comes from a sinusoid fit of the foot spread, clearance and double support are proxies,
and the asymmetry number is noisy (a 1.2 s window holds less than one Pico stride cycle). One recorded walk per checkpoint.

Reading:
- Step size at speed is the same in Pico and BONES-SEED: spread = 0.25 + 0.98 v (Pico, r 0.81-0.84), 0.27 + 0.88 v (relaxed),
  0.31 + 0.69 v (library). Pico cadence is flat at 1.35-1.43 steps/s from 0.2 to 0.8 m/s; the library's rises 1.28 -> 1.79.
- Our best walks reach 0.65 of the Pico step at the same speed (spread 0.45 at 0.48 m/s against 0.72), 0.40 of the knee range,
  0.56 of the hip range, 0.35-0.45 of the clearance. The shuffle is at 0.41-0.44 of the step.
- Balance: roll sway Pico 0.034 = our walks 0.033, relaxed 0.116 (what the user saw as the tilted walk). Pitch: Pico leans
  0.13 rad on average (p95 0.25; opposite in sign to the shuffle's 0.10 lean) and sways 0.057; relaxed and our good walks are
  within 0.03 of upright. Stance: Pico 0.27-0.34 m wide. Symmetry: the relaxed walk is the most symmetric, Pico next, ours worst.
- Reachable: 23,000 has produced spread 0.45 / cadence 2.46 at 0.48 m/s. The Pico step is 1.6 times that, so it is a direction,
  not the first rung.

### Targets (the recommendation, as built)

All targets depend on the window's own forward speed v (m/s), so a slow walk is not punished for a short step.

| measurement | target at speed v | full marks from | tolerance | upper limit | from |
|---|---|---|---|---|---|
| foot spread (m) | clip(0.25 + 0.98 v, 0.30, 0.77) | 0.65 x target (the 21,000 / 23,000 level) | 0.15 x target below the edge | min(1.25 x target, 0.85 m), tolerance 0.08 m | Pico line; limit = relaxed walk (user rule) |
| cadence (steps/s) | not above 1.80 + 0.90 v | - | 0.60 | - | Pico 1.4, library 1.3-1.8 |
| knee range (rad) | clip(0.55 + 1.20 v, 0.60, 1.13) | 0.42 x target | 0.10 x target | - | Pico plateau, library slope |
| hip pitch range (rad) | clip(0.34 + 0.90 v, 0.40, 0.83) | 0.58 x target | 0.15 x target | - | Pico / library |
| swing clearance (m) | clip(0.07 + 0.12 v, 0.08, 0.13) | 0.45 x target | 0.12 x target | 0.20 m, tolerance 0.04 | relaxed / library (the Pico clips are step-over captures) |
| arm swing (rad) | clip(-0.12 + 0.87 v, 0.08, 0.32) | 0.45 x target | 0.20 x target | - | Pico line (amplitude only, no arm pose) |
| torso roll mean (rad) | 0 (upright) | band +-0.04 | 0.04 | - | upright, not a reference |
| torso roll sway (rad) | not above 0.05 | - | 0.03 | - | Pico / our walks (relaxed 0.116 is not matched) |
| torso pitch mean (rad) | 0.02 | band +-0.06 | 0.05 | - | upright, not Pico's lean |
| torso pitch sway (rad) | not above 0.045 | - | 0.025 | - | upright |
| feet lateral gap (m) | 0.20 | band +-0.06 | 0.05 | - | the robot's own stance, not Pico's |
| double support proxy | not above 0.70 | - | 0.20 | - | weak weight |

## 2. AMP scores against each candidate reference

`amp_matrix.py` (trainer of `$X/why/why_amp3.py`: the training-time network, loss and gradient penalty). Reference = the row; negatives =
all recorded policy walks except the one used as the reference; 80 % of each set trains, cells are held-out windows; 2 seeds.
Cells = mean style reward. Gap = good (21,000 / 23,000, without the one used as the reference) minus shuffle (34,000, tg 34,500).
`A/amp_matrix.md`, `A/amp_matrix.json`.

Raw windows (871 inputs, as trained):

| reference used | Pico | 23,000 | 21,000 | relaxed | 31,000 | 34,000 | tg 34,500 | gap (seed sd) | AUC good vs shuffle |
|---|---|---|---|---|---|---|---|---|---|
| Pico flat walks | 1.00 | 0.26 | 0.16 | 0.91 | 0.09 | 0.08 | 0.03 | +0.16 (0.00) | 0.72 |
| 23,000 walk | 0.59 | 0.73 | 0.48 | 0.64 | 0.77 | 0.15 | 0.07 | +0.38 (0.04) | 0.95 |
| 21,000 walk | 0.21 | 0.35 | 0.80 | 0.25 | 0.21 | 0.10 | 0.01 | +0.30 (0.02) | 0.94 |
| relaxed walk | 0.46 | 0.20 | 0.10 | 1.00 | 0.08 | 0.10 | 0.04 | +0.09 (0.00) | 0.50 |

The diagnosis' 12 gait summaries (net 64-64, input noise 0.3):

| reference used | Pico | 23,000 | 21,000 | relaxed | 31,000 | 34,000 | tg 34,500 | gap (seed sd) | AUC good vs shuffle |
|---|---|---|---|---|---|---|---|---|---|
| Pico flat walks | 0.97 | 0.36 | 0.44 | 0.87 | 0.34 | 0.21 | 0.07 | +0.27 (0.00) | 0.87 |
| 23,000 walk | 0.66 | 0.78 | 0.79 | 0.73 | 0.77 | 0.59 | 0.45 | +0.28 (0.05) | 0.96 |
| 21,000 walk | 0.82 | 0.74 | 0.81 | 0.88 | 0.75 | 0.54 | 0.42 | +0.27 (0.00) | 0.96 |
| relaxed walk | 0.91 | 0.41 | 0.48 | 0.96 | 0.39 | 0.29 | 0.10 | +0.26 (0.04) | 0.85 |

Discriminators saved in training (relaxed reference) on the Pico walks:

| checkpoint | Pico | 23,000 | 21,000 | relaxed | 31,000 | 34,000 | tg 34,500 |
|---|---|---|---|---|---|---|---|
| C_amp 35,500 | 0.57 | 0.24 | 0.31 | 1.00 | 0.20 | 0.12 | 0.11 |
| C_amp 35,750 | 0.47 | 0.09 | 0.08 | 1.00 | 0.06 | 0.19 | 0.16 |
| C_amp2 35,500 | 0.66 | 0.25 | 0.28 | 1.00 | 0.28 | 0.09 | 0.09 |
| ST_amp 35,500 | 0.63 | 0.22 | 0.31 | 1.00 | 0.24 | 0.26 | 0.27 |
| ST_pq 35,500 | 0.67 | 0.13 | 0.19 | 1.00 | 0.14 | 0.23 | 0.29 |

Does Pico as the reference remove the posture problem? Partly. Mean offsets from the default pose (rad), gap to the nearest
policy walk in pooled sd, and how well the one feature separates the reference from all policy windows (AUC):

| feature | relaxed | Pico | 21,000 | 23,000 | 34,000 | gap relaxed | gap Pico | AUC relaxed | AUC Pico |
|---|---|---|---|---|---|---|---|---|---|
| right shoulder yaw | +0.83 | +0.30 | +0.27 | +0.32 | +0.26 | 4.6 sd | 0.1 sd | 1.00 | 0.55 |
| left shoulder yaw | -0.83 | -0.30 | -0.41 | -0.34 | -0.40 | 4.4 | 0.1 | 1.00 | 0.63 |
| left elbow | +0.37 | +0.06 | +0.19 | +0.18 | +0.09 | 1.7 | 0.2 | 0.99 | 0.58 |
| left hip yaw | +0.30 | +0.16 | +0.08 | +0.03 | +0.04 | 1.8 | 0.5 | 0.99 | 0.62 |
| right ankle pitch | +0.28 | +0.08 | +0.09 | +0.08 | +0.10 | 1.3 | 0.0 | 0.98 | 0.53 |
| left knee mean | -0.27 | +0.03 | -0.14 | -0.25 | -0.42 | 0.0 | 0.6 | 0.65 | 0.94 |
| gravity x (torso pitch) | -0.03 | +0.14 | 0.00 | -0.02 | -0.10 | 0.1 | 1.8 | 0.65 | 0.98 |

Reading:
- Pico removes the shoulder-yaw, elbow, hip-yaw and ankle offsets (it was retargeted to this robot with the arm fix), but brings
  its own: the pitch lean (AUC 0.98 alone), a straighter knee and the wide stance, and its knee / hip ranges are still 2.5 times
  ours. With raw windows the discriminator still tells every policy walk from Pico: policy scores 0.03-0.26, gap +0.16, AUC 0.72.
  Better than relaxed (+0.09, 0.50), not enough.
- Largest raw gap: a policy walk as the reference (23,000: +0.38, AUC 0.95; 21,000: +0.30, 0.94). But 23,000 as the reference
  scores 31,000 as high as itself (0.77), and it can never ask for more than 23,000 already does.
- Most stable: gait-summary inputs. Gap +0.26 to +0.28 for all four references, seed sd 0.00-0.05, AUC 0.85-0.96. The choice of
  inputs decides, the choice of reference does not.
- The fixed score (section 3) on the same walks: gap +0.31 (21,000 0.47, 23,000 0.36, 31,000 0.23, 34,000 0.13, tg 0.07), AUC 0.89,
  with no network to saturate. That is what Phase B builds, with Pico supplying the gait targets and upright the torso target.

## 3. The score (`acp/gait_style.py`, `acp/gait_feats.py`)

Per env a ring of 61 compact frames (19 numbers: gravity direction, base velocity, yaw rate, knee / hip pitch / shoulder pitch
angles, ankle positions in the pelvis frame). On a level-walking step the 13 frames 0.1 s apart give the measurements m_i, and

    z_i   = max(0, edge_i T_i(v) - m_i) / (tol_i T_i(v))          "at least" measurements (spread, knee, hip, clearance, arm swing)
    z_i   = max(0, m_i - limit_i(v)) / tol_i                      "at most" (spread and clearance upper limits, cadence, roll / pitch sway, double support)
    z_i   = max(0, |m_i - mid_i| - half_i) / tol_i                bands (roll mean, pitch mean, feet gap)
    base  = exp(-0.5 x 4 x sum_i w_i z_i^2 / sum_i w_i)
    prog  = weighted mean over the "at least" measurements of clip((m_i - edge_i T_i) / ((1 - edge_i) T_i), 0, 1)
    score = gate(v) x base x (0.8 + 0.2 prog),   gate = smoothstep(v; 0.05, 0.15 m/s)

Weights w: spread 3, knee 2, roll mean 1.5, roll sway 1.5, pitch mean 1.5, hip 1, clearance 1, cadence 1, arm swing 0.5, pitch sway
0.5, feet gap 0.5, double support 0.5. Targets, edges and tolerances: the table in section 1.

- Reward term `gait_style` = g_v x score on every level-walking step of goal envs (level mask and walking condition of
  `acp/gait.py`, the same as gait_stride), weight `ACP_GAIT_STYLE_W` per second. A window is scored only if all of its 1.2 s was
  level walking (the diagnosis' open item 5: an obstacle crossing inside the window); a level step whose window is not yet clean
  pays the env's last clean score (0 after a reset).
- It cannot be earned by giant or tilted steps: the spread has an upper limit (1.25 x target, at most 0.85 m), progress stops at
  the Pico line, roll / pitch mean and sway are costs against upright. Standing and stepping in place pay 0 (speed gate).
- Log (per iteration, `metrics.jsonl`): `gait_style/level_share_goal`, `fresh_share_level`, `score_level`, `pay_per_s_goal`,
  `pay_per_s_level`. `pay_per_s_goal` = W x mean pay over goal env steps; the AMP log's extra x 50 (`amp/pay_per_s_goal` in
  `acp/amp.py`) is not repeated here. The AMP file itself was not touched (not part of this tree).

Scores on the recorded walks (steady windows; `A/score_eval.json`, `tlog/gait_style_test.log`):

| walk | score | pay per second on level steps at W 30 | share of the goal reward on those steps (40 / s) |
|---|---|---|---|
| tg 34,500 (shuffle) | 0.07 | 2.1 | 5 % |
| C 34,000 (shuffle) | 0.13 | 3.9 | 10 % |
| 31,000 | 0.23 | 6.8 | 17 % |
| 23,000 | 0.36 (best tenth of windows 0.77) | 10.7 | 27 % |
| 21,000 | 0.47 | 14.1 | 35 % |
| Pico gait with an upright torso and the robot's stance | 0.86 | 25.8 | 65 % |
| Pico as captured (0.13 rad lean, wide stance) | 0.38 | - | by design |
| relaxed walk (roll sway 0.116) | 0.37 | - | by design |
| BONES library, torso upright, 0.15-0.30 / 0.45-0.60 m/s | 0.84 / 0.80 | - | slow walks not punished |
| standing; stepping in place with high steps | 0.00; 0.00 | 0 | |
| synthetic on 23,000: giant steps (spread 1.0 m); tilted 0.30 rad; roll sway +0.10; giant + tilted | 0.13; 0.02; 0.07; 0.002 | | all below 23,000 |
| ST_amp 36,000 (recorded, corridor: spread 0.39 at 0.40 m/s, pitch lean 0.107, roll sway 0.047) | 0.23 | | below 23,000 (0.36) |

Weight: `ACP_GAIT_STYLE_W=30`. On a level-walking step the shuffle then earns 5-10 % of the goal reward and a 21,000-like walk 35 %.
Measured in the simulator (C_tg ckpt_035250 = the shuffle, single-tile mix, 64 envs x 400 steps, `tlog/gs_smoke_ST.log`): level
walking is 27 % of goal steps; 53 % of level steps have a clean 1.2 s window (the rest pay the held score, 0 early in an episode);
mean score on level steps 0.040; pay 1.17 / s on level steps = 2.1 % of the positive goal reward there (57 / s, not the 40 / s
assumed above) and 0.6 % of the whole goal reward. So the 5-10 % share at the shuffle is NOT reached at W 30: it needs W about 73
on level steps, and cannot be reached over all goal steps while level walking is 27 % of them. W was left at 30 (the value the
tests ran with): a 21,000-like walk then earns about 12 / s more than the shuffle on level steps, the AMP design's own sizing rule
(10 / s), and the 5 x stride weight of the AMP-tree runs showed what a hot gait weight does. Raising W is one flag.

Reward-hacking check (per second, this term only, W 30):

| behaviour under a walking command | gait_style |
|---|---|
| standing at an obstacle foot | 0 (speed gate; the window refills with standing frames in about 1 s) |
| stepping in place at an obstacle foot | 0 (speed gate; high steps also hit the clearance limit) |
| attempting / climbing the obstacle | 0 while not on level ground; every other term unchanged |
| shuffling slowly on the run-up | 2-4 |
| walking the run-up with the 21,000 gait | 14 |

Standing or stepping in place never pays more than climbing: both are 0 for this term. Pacing on level ground instead of crossing
would earn at most 30 / s x score against a measured move2goal of 27 / s that it gives up; with scores of 0.1-0.5 that is 3-15 / s.
To watch in the first 250 iterations: goal success on ext_single_beams must not fall while `gait_style/score_level` rises.

## 4. Planner pool ranking (`ACP_PQ_GSTYLE`, `acp/pool.py`)

The AMP package's style part (a flat +0.28, 0 for walks without level walking) is not in this tree. In its place: two more
`pq_step` columns (sum of the gait score, level-walking steps; filled by `acp/gait_style.py`), and in `walk_quality_v2`

    gstyle = W_g x (1 - mean gait score over the walk's level-walking steps)
    a walk without level walking gets W_g x (1 - running mean of the others)      (no tax on level walking versus none)

`ACP_PQ_GSTYLE_W=1.5`, `ACP_PQ_STRIKE_W=1.0` (new flag, default 0.5 = C_tg), short-step part unchanged (0.25, 0.20 m).
Ranking on the recorded corridor walks (`pq_gstyle_rank_test`, bucket 0.25, lower = better):

| walk | gait score (all level windows) | short share | Q | bucket |
|---|---|---|---|---|
| 21,000 | 0.495 | 0.495 | 0.881 | 3 |
| 23,000 | 0.380 | 0.449 | 1.042 | 4 |
| 31,000 | 0.257 | 0.562 | 1.255 | 5 |
| C 34,000 | 0.136 | 0.958 | 1.535 | 6 |
| tg 34,500 | 0.077 | 0.986 | 1.631 | 6 |
| 21,000 gait + 1 strike | 0.495 | 0.495 | 1.881 | 7 |

21k-like is 3 buckets above each shuffle (needed: 2); a clean short-step walk (bucket 6) ranks above a long step with a strike
(bucket 7), so face-contact priority stays.

## 5. Tests

`run_tests_gs.sh` -> `tests_gs.txt`, logs in `tlog/`. Tree `dev/gait_style/code` f759b816e989fa13 (C_tg's code e3769af2854273ea + the
patch), flags block 770cf6938d3193ed. `TESTS_GREEN` written 2026-12-04 00:17 UTC.

| test | result |
|---|---|
| gait_style_test (30 checks on the recorded walks, class mechanics, log, flags off, pool part) | ALL PASS |
| - good above shuffle | 21,000 0.47, 23,000 0.36 against 34,000 0.13, tg 0.07; AUC 0.89 |
| - Pico gait upright / as captured | 0.86 / 0.38 (the lean and the wide stance cost, by design) |
| - 23,000 "near 1" | NOT as a mean (0.36); its best tenth of windows 0.77. The mean is held down by knee range, clearance and cadence |
| - standing, stepping in place | 0.00, 0.00 |
| - giant / tilted synthetic cases, ST_amp 36,000 recording | 0.002-0.13 and 0.23, all below 23,000 |
| - slow walks | library at 0.15-0.30 m/s 0.84 against 0.80 at 0.45-0.60 m/s |
| pq_gstyle_rank_test (ST_gait flags) | ALL PASS: 21k-like bucket 3, shuffles 6, long step + strike 7 |
| C suites (gait, gait2_extra, gait2_slope, stride_smax, pq3, pq3_alt, smpf, pool_feedback, metrics_v2, realism_gate_test) | all rc 0 |
| flags-off hash (C_tg flags and cfg, 60 steps from 31,000) | new 4d4f1b87726a = C_tg 4d4f1b87726a, identical |
| the same hash with the ST_gait flags | also 4d4f1b87726a: this hash covers the simulated states, not the reward, so it proves the hooks do not disturb the rollout, not more |
| family smoke, ST_gait flags, corridor + single beams, 400 steps x 64 envs, ckpt_035250 | rc 0; gait_style in the summary |
| sim smoke on the single-tile mix (`gs_smoke.py`) | PASS: pay 0.317 / s over goal steps, 0 outside goal envs, planner columns filled; tilt95 9.0 deg, roll95 4.0 deg, giant windows 0 per 100, big-step windows 0.16 per 100 (= this start checkpoint's baseline for the new metrics) |
| realism gate, dry run with the ST_gait flags and C_app's override | exit 0 on a rerun alone. In the runner it was ended by my own kill (exit 143): I took it for a hung smoke process |
| launcher `DRY=1` on acp2 | all checks passed |

What went wrong in the tests: (1) a `pkill -f` pattern matched my own remote shell and ended the first test pass; (2) the first
ring test passed on an all-zero window (fixed: the window is now read back and must be the recorded one); (3) the gate kill above.
No training process was touched.

## 6. Not done, open

- No training started. The coordinator relayed the user's "Start it" (stop ST_amp on acp2, launch ST_gait there); all launch gates
  passed, but the permission system refused the stop-and-launch command, so ST_amp still runs and ST_gait is NOT launched.
  Launcher: `$D/launch_ST_gait.sh` (single tiles, from C_tg ckpt_035250 to 36,750; refuses on a busy GPU). Flags that differ from
  C_tg: ACP_GOAL_FAM_W (single tiles), ACP_POOL_WALKLOG / ACP_POOL_PROBE_DIR (own folder), ACP_GAIT_STYLE=1, ACP_GAIT_STYLE_W=30,
  ACP_PQ_GSTYLE=1, ACP_PQ_GSTYLE_W=1.5, ACP_PQ_STRIKE_W=1.0. ACP_GAIT_STRIDE_W stays 8.0 and ACP_SPEED_BAND 0.
- tilt95 / roll95 / giant steps: the AMP guard does not exist in C_tg's tree, so `gait_style.py` logs its own (level-walking steps;
  giant = foot spread over 0.85 m per 100 scored windows). Baseline = the smoke numbers above or the run's first window, not
  amp100's C_tg numbers (14.5 deg, 0.19 per 100), which are a different measure.
- Double support and clearance are 10 Hz proxies; the score uses them with small weights.
- The edges (0.65 of the Pico step and so on) make the 21,000 / 23,000 level the first rung. Once a run sits there, raise the
  edges towards 1 (one number per measurement in `LOW` of `acp/gait_style.py`).
- One recorded walk per checkpoint; the scores of single walks are rough (window p10-p90 of 23,000: 0.09-0.77).
