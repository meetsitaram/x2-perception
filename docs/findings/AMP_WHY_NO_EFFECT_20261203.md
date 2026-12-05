# Why the AMP style reward did nothing (2026-12-03, diagnosis only, offline)

Scope: C_amp (W 26), C_amp2 (W 6.5), ST_amp (W 6.5), ST_pq (W 0). No run was touched. All work on CPU at nice 19.
Scripts and outputs: `$X/why/` (`X=/mnt/filesystem-g4/tracks/acp/dev/amp_gait`): `why_amp.py`, `why_amp2.py` (previous agent),
`why_amp3.py`, `why_amp4.py`, `m.py` (this agent); `out/` (derived.md, raw_sep.md, ckpt_scores.json, log2.txt), `out3/` (log3.txt,
cand.json, part4.md).

## Verdict

The reward path is correct; the signal is empty. The discriminator gives every policy walk the same score (about 0.1), whether it
is the good 21,000 gait or the 34,000 shuffle, so no weight can move the gait. Measured gap good minus shuffle with the five
discriminators saved in training: +0.03 on average (range -0.10 to +0.18). The design sized the weight for a gap of 0.52.

Three causes, in order of importance:

1. **The discriminator separates on things that are not gait and that the policy cannot or may not change**, so it saturates at
   -1 for every policy window. Section 3.
2. **The 0.52 gap in the design smoke was an artefact**: that discriminator was trained against 238 windows of one recorded walk
   (pol34000); the other walks scored 0.7 only because it had never seen them. Trained against a mix of walks (as the replay
   buffer is), the gap is 0.09 and the ranking is at chance (AUC 0.48). Section 2.
3. **The gate fires on 4 % (C) to 10 % (ST) of goal steps**, so even a perfect walk (style 1.0 on every gated step) would earn
   2.2 % of the goal reward at W 26 and 0.6-1.3 % at W 6.5. "Share of the goal reward" of 5-20 % is not reachable with this gate.
   Section 1.

Also found: one logging bug (`amp/pay_per_s_goal` is 50 times too large) and a planner-pool term that taxes level walking
(section 5).

## 1. Reward path, factor by factor

Code: `acp/amp.py` (`Amp.step`, `Amp.update`), `acp/env.py` line 1258, `acp/train.py` line 796.

- style = max(0, 1 - 0.25 (D - 1)^2). At D = -0.9 this is 0.0975; at D = -1 it is 0.
- pay (per step, before the weight) = g_v x style x gate. gate = goal env AND level ground AND g_v > 0 AND window filled (61 steps).
- reward per step = DT x G["amp_style"] x pay, with DT 0.02 and G set once per iteration by the ramp (0 for 50 its, linear to W
  over 200). One DT, no division by step count, no clipping, no normalisation. The weight is applied (weight/goal/amp_style = W).
- log: weighted/goal/amp_style = DT x W x mean pay over goal env steps. Consistent with the term.

Numbers from the last metrics rows:

| run, iteration | W | gate share | style in the gate | g_v in the gate | expected DT x W x gate x style x g_v | logged weighted | positive goal terms | share |
|---|---|---|---|---|---|---|---|---|
| C_amp 35,810 | 26 | 0.038 | 0.009 | 0.82 | 0.00015 | 0.00009 | 0.774 | 0.01-0.02 % |
| C_amp 35,531 | 26 | 0.035 | 0.059 | - | 0.0009 | 0.00136 | 0.77 | 0.18 % |
| C_amp2 35,675 | 6.5 | 0.041 | 0.067 | - | 0.0003 | 0.00027 | 0.814 | 0.03 % |
| ST_amp 35,695 | 6.5 | 0.095 | 0.057 | 0.91 | 0.00065 | 0.00084 | 0.820 | 0.10 % |

Expected and logged agree within the iteration-to-iteration noise (the amp/* values are one iteration older than the row).
No bug in the path: no double dt, the weight is applied, the gate fires where designed.

Ceiling with style = 1.0 on every gated step: C_amp 0.02 x 26 x 0.038 x 0.85 = 0.017 per step = 2.2 % of the goal reward;
C_amp2 0.6 %; ST_amp 1.3 %. On a gated step alone the scale is fine: at W 26 a perfect style pays 65 % of move2goal (40 / s),
at W 6.5 16 %; the measured style of 0.07 pays 4.5 % and 1.1 %.

Level-walking share itself (raw/goal/dbg_gait_walk) is 5.4 % of goal steps on C and 15 % on ST; the AMP gate is 3.7 % and 10 %.

**Logging bug:** `Amp.update` writes `amp/pay_per_s_goal = 50.0 * w * a[3] / a[2]`. The term is W per second, so the per-second
pay is `w * a[3] / a[2]`. Check: pay_per_s_goal / weighted = 2,577 (ST_amp 35,581); the correct ratio is 50. The log shows
1.6-2.8 / s where the real pay is 0.03-0.06 / s (move2goal: 27 / s).

## 2. Saturation: does a better walk score higher?

Recorded walks scored with the discriminators in the training checkpoints (style; `out/ckpt_scores.json`):

| discriminator | reference | good 21,000 | good 23,000 | 31,000 | 34,000 | tg 34,500 | good minus (34,000, tg) | reference in place | reference at half speed |
|---|---|---|---|---|---|---|---|---|---|
| C_amp 35,500 | 1.00 | 0.31 | 0.23 | 0.20 | 0.12 | 0.10 | +0.16 | 1.00 | 0.75 |
| C_amp 35,750 | 1.00 | 0.08 | 0.09 | 0.06 | 0.19 | 0.16 | -0.09 | 1.00 | 0.75 |
| C_amp2 35,500 | 1.00 | 0.28 | 0.25 | 0.28 | 0.09 | 0.09 | +0.18 | 0.99 | 0.76 |
| ST_amp 35,500 | 0.99 | 0.31 | 0.22 | 0.24 | 0.26 | 0.27 | 0.00 | 0.99 | 0.69 |
| ST_pq 35,500 | 0.99 | 0.19 | 0.13 | 0.14 | 0.23 | 0.29 | -0.10 | 1.00 | 0.64 |

- Every policy walk sits at D -0.65 to -0.95. The ranking flips between checkpoints. Mean gap +0.03.
- The reference stepping in place scores 1.00 and at half speed 0.64-0.76: the discriminator scores the reference's posture,
  not its stride or speed.
- At W 6.5 a gap of 0.03 is 0.2 / s on gated steps. The sizing rule asked for 10 / s.

Offline reproduction (`out3/log3.txt`, same network and loss as training, 2 seeds, 80 % train / 20 % held out):

| negatives the discriminator sees | style good 21,000 / 23,000 | 34,000 / tg held out | gap | AUC good vs shuffle | rank correlation style vs stride |
|---|---|---|---|---|---|
| A: 34,000 + tg only (the design smoke's setup) | 0.73 / 0.57 | 0.11 / 0.04 | 0.57 | 0.95 | 0.63 |
| B: all five walks (a mixed buffer, as in training) | 0.10 / 0.19 | 0.09 / 0.04 | 0.09 | 0.48 | -0.01 |

Setup B reproduces training: once good and bad policy windows are both labelled "policy", the discriminator finds what all of
them share against the reference and scores them all the same.

## 3. What separates the reference from every policy walk

Input: 13 frames 0.1 s apart x 67 = 871 numbers. Per frame: gravity, base linear and angular velocity in the pelvis frame (9);
12 leg, 3 waist, 8 arm joint angles minus the default pose (23) and their rates (23); wrist and ankle positions in the pelvis
frame (12). Reference: BONES-SEED relaxed walk, 0.61 m/s, plus its mirror, 1,128 windows.

Constant posture offsets (mean over frames, rad from the default pose; gap in pooled standard deviations; `out3/log3.txt` A):

| feature | reference | good 21,000 | 34,000 | gap |
|---|---|---|---|---|
| right shoulder yaw | +0.83 (sd 0.07) | +0.27 | +0.27 | 5.1 sd |
| left shoulder yaw | -0.83 | -0.41 | -0.40 | 4.6 sd |
| left elbow | +0.37 | +0.19 | +0.10 | 1.9 sd |
| left hip yaw (toe-out) | +0.30 | +0.09 | +0.04 | 1.8 sd |
| right ankle pitch | +0.28 | +0.09 | +0.10 | 1.4 sd |

Shoulder yaw alone separates the reference from every walk with AUC 1.00. The policy is not free to follow it: the arm command
(`acp/arms.py`, swing mode: "the rest at the default pose") and the arm_style reward pay for the commanded arm pose, not the
reference's. In the recorded walks shoulder yaw sits 0.4-0.6 rad from the reference in every checkpoint, good or shuffle, so
the discriminator can always tell policy from reference by the arms alone.

Gait itself (medians per 1.2 s window; `out3/part4.md`):

| | reference | good 21,000 | good 23,000 | 31,000 | 34,000 | tg 34,500 |
|---|---|---|---|---|---|---|
| forward speed (m/s) | 0.57 | 0.55 | 0.54 | 0.51 | 0.37 | 0.25 |
| fore-aft foot spread (m) | 0.77 | 0.50 | 0.46 | 0.43 | 0.24 | 0.20 |
| foot crossings per s | 1.67 | 2.50 | 2.50 | 2.50 | 3.75 | 2.92 |
| knee range (rad) | 1.20 | 0.45 | 0.41 | 0.26 | 0.30 | 0.22 |
| hip pitch range (rad) | 0.74 | 0.42 | 0.44 | 0.38 | 0.30 | 0.24 |
| arm swing sd (rad) | 0.15 | 0.03 | 0.05 | 0.04 | 0.04 | 0.03 |

The reference is far from the best gait the robot has ever shown (knee range 2.7 times, foot spread 1.5 times). Even the good
walk is separated from it with AUC 0.95-1.00 on knee range, hip range, foot spread and elbow.

A linear classifier on any one feature group separates reference from shuffle almost perfectly (`out3/log3.txt` B; held-out AUC):
base 0.996, leg angles 1.000, waist angles 1.000, arm angles 1.000, hand positions 1.000, foot positions 0.999. Only the joint
rates do not (0.64-0.68). So dropping one group cannot stop saturation. Which groups still place the good walks between
shuffle and reference: foot positions (good at 0.56-0.72 of the way, rank correlation with stride 0.81), base (0.79), the 12 gait
summaries (0.79). Leg joint angles do not (good at 0.04-0.19 of the way): in joint-angle space the good walk looks like the
shuffle.

Speed is not the blocker: the good walks move at 0.55 m/s against the reference's 0.57.

## 4. Fixes, ranked by offline evidence

Test B (negatives = all five walks, the faithful one). Wanted: good above shuffle with a margin, policy not at 0.

| candidate | style reference | good 21,000 / 23,000 | 31,000 | 34,000 / tg | gap | AUC good vs shuffle | rank corr. with stride |
|---|---|---|---|---|---|---|---|
| as trained (871 inputs, LSGAN, GP 20) | 1.00 | 0.10 / 0.19 | 0.07 | 0.09 / 0.04 | 0.09 | 0.48 | -0.01 |
| gait inputs only (leg angles, feet, gravity, base velocity) | 0.97 | 0.10 / 0.18 | 0.06 | 0.08 / 0.02 | 0.10 | 0.59 | 0.06 |
| no arms, no waist | 0.98 | 0.15 / 0.16 | 0.06 | 0.07 / 0.03 | 0.10 | 0.55 | 0.04 |
| input noise 0.5 sd / 1.0 sd | 1.00 | 0.10 / 0.21, 0.16 / 0.25 | 0.05, 0.12 | - | 0.07, 0.02 | 0.51, 0.34 | -0.04, -0.23 |
| gradient penalty on interpolates | 0.99 | 0.08 / 0.16 | 0.06 | 0.08 / 0.05 | 0.06 | 0.57 | 0.15 |
| small net 64-64, LR 1e-4, gait inputs | 0.99 | 0.12 / 0.24 | 0.07 | 0.09 / 0.02 | 0.13 | 0.69 | 0.25 |
| WGAN-GP critic (gait inputs / all) | 0.99 | 0.09 / 0.12 | 0.04 | 0.06 / 0.05 | 0.05 | 0.64 / 0.49 | 0.07 / 0.21 |
| **12 gait summaries per window, net 64-64, noise 0.3 sd** | 0.94 | **0.48 / 0.42** | 0.37 | **0.30 / 0.10** | **0.26** | **0.85** | **0.58** |
| **fixed distance to the reference on 9 gait summaries (no discriminator)** | 0.90 | **0.43 / 0.39** | 0.40 | **0.19 / 0.15** | **0.24** | **0.85** | **0.73** |
| fixed distance on foot spread + cadence + knee range | 0.96 | 0.54 / 0.50 | 0.44 | 0.23 / 0.26 | 0.27 | 0.94 | 0.77 |

The previous agent's variants (`out/log2.txt`) agree: with the good 21,000 walk as the reference, good 23,000 scores 0.92 and
34,000 0.44-0.50, but 31,000 scores 0.93, and more gradient penalty or small noise changes little.

Reading: with raw windows nothing tried gives a ranking; feature choice, noise, penalty and network size are second order.
The two that work replace the 871 raw inputs by a dozen gait statistics of the window (foot spread, cadence, knee and hip pitch
range, forward speed, tilt, foot gap, arm swing), where the good walk really is between shuffle and reference.

Recommended, in this order:

1. **Discriminator on gait summaries of the window** (12 inputs, 64-64, input noise 0.3 sd) in place of the raw window. Offline:
   gap 0.26, AUC 0.85, policy mean style 0.31 instead of 0.09. Fallback with no training risk: the fixed-distance score (same gap,
   cannot saturate or drift, but is a hand-written gait reward, close to gait_stride).
2. **Take the posture offsets out of the reference** before any raw-joint input is used again: shoulder yaw, elbow, hip yaw,
   ankle pitch means (subtract the clip mean, or leave arm angles out while the arm command holds them at the default).
3. **Weight by gated step, not by share of the goal reward.** With a gap of 0.25 the sizing rule (10 / s) gives W about 40, equal
   to move2goal; W 26 gives a gap of 6.5 / s on gated steps. The share of the whole goal reward stays at 1-2 % unless the gate
   share rises; that is by construction, not a fault.
4. **Fix the log:** `amp/pay_per_s_goal = w * a[3] / a[2]` (drop the 50).
5. Not tested, to check before the next launch: the gate looks only at the current step, so a 1.2 s window can contain the
   obstacle crossing that ended a second earlier. Require level ground for the whole window.
6. More reference clips (Pico walks) and speed-matched references: not tested; speed is not what separates (0.55 vs 0.57 m/s).

Limits of the evidence: one recorded walk per checkpoint (205-336 overlapping windows each), flat ground, two seeds. The ranking
of candidates is clear (0.48 vs 0.85); the absolute gaps are rough. Before a launch, re-run `why_amp3.py` on more recorded
walks, and run the reward-hacking table (standing / stepping in place vs crossing) for the new term.

## 5. Planner hindsight pool (pool_style)

`acp/pool.py` line 285: style cost = W_style x (1 - mean style over the walk's gated windows), and 0 for walks with no gated
window. With style at 0.07 for everything this is a flat +0.28 (at W_style 0.3) on every walk that has any level walking and 0
on walks that have none; `amp/pool_style_known` is 7-16 %. So it does not rank walks by gait, and it prefers walks without
level walking. It cannot work as intended until the score ranks; then unknown walks should get the pool mean, not 0. (ST_amp
runs with W_style 0; C_amp, C_amp2 and ST_pq had 0.3.)

## 6. The separate degradation (tilt, giant steps)

Not diagnosed. It occurs with AMP weight 0 (ST_pq) and with pool style weight 0 (ST_amp), so neither the style reward nor the
pool style term is its cause; what the two share is the new code path, the guard and the restart from 35,250.
