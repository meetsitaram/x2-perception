# The small-step walk: closed as UNSOLVED (2026-12-04)

User, 2026-12-04 ~7:20 am PT: "We don't have too much compute budget anymore. Take a loss and note down the weird small step walk is
unsolved after repeated attempts and having so many tweaks in place all at once."

## What the problem is
After every training restart from the 31,000 baseline, the walk shortens: level stride (training probe) 0.255 m at 31,000 falls to about
0.23 m within 100 iterations in every recipe except an exact replay of the original, and keeps falling to about 0.19 m (eval: 0.14-0.16 m
at 4-5 steps/s) unless something holds it. On the real robot (C 32,500 + student c_a, 2026-12-03) it showed as a slow walk: median step
0.13 m at 2.6 steps/s, shortest near obstacles, on ramps, after turns and at the start of a walk. At gamepad stick speed on open flat
ground in the sim the same set strides 0.39-0.40 m.

## What was tried (2026-12-02 to 12-04), all from 31,000 unless noted

| attempt | result |
|---|---|
| culprit tests E1-E7 (one change each) | E1 STABLE_MULT off partial (0.227 vs 0.157 m); others small or none |
| AMP style reward (relaxed walk), C_amp / C_amp2 | routes fell to 93 / 96 of 156; the discriminator could not tell good gait from the shuffle |
| 5x stride reward (inside the AMP runs) | stride 0.27 m but giant, tilted steps |
| tight time limits on flat routes (ST_time) | no change in 800 iterations |
| gait score (fixed, W 100-200), single tiles | held on flat tiles (ST_gait31), unlearned slowly from the shuffle (ST_gait 0.135 -> 0.22) |
| gait score on all terrain (M_gait, M_gait2 on 8 GPUs) | fell 0.221 -> 0.190 m |
| from the shuffle, all terrain (U_gait) | 0.132 -> 0.138 m in 400 iterations: no unlearning |
| approach multipliers held (L_gait) | fell 0.225 -> 0.209 |
| learning limits of the original run (T_lim) | held ~0.23 m, but barely learns (KL 0.003) |
| pace_near_obstacle off (T_pace) | held ~0.23-0.24 m |
| anchor to 23,000 alone (T_anchor, now the main run) | held ~0.23 m in training; route eval 0.218 m vs 0.330 m for the exact replay |
| speed band alone (T_band) | halved the loss |
| no-change control (T_ctrl) | fell 0.225 -> 0.193 m |
| exact replay of the original recipe (C_ft1) | held fully (0.255 -> 0.254; eval 0.318 -> 0.330) - but it barely learns |
| pace term limited to the approach + normal-pace reward, no anchor (Z_pace) | held ~0.23 m to 31,400; stopped for budget |

## What is known
- The slide over hundreds of iterations is driven by the slow-near-obstacles term (charging on ~27-37 % of goal steps, not 90 % as first
  stated) with nothing paying a normal pace; the anchor, the speed band, the term off, or the term limited to the approach each stop or
  slow it (FINDINGS 2026-12-04 "ROOT CAUSE" and its correction).
- An immediate 2-3 cm drop in the first 100 iterations happens in every recipe that differs from the original; not explained. Not the
  learning rate (the tight-limits run dropped too).
- The planner learns from the robot's own walks and sizes steps from the body's recent speed, so a slow walk reinforces itself; losing a
  good walk takes ~100 iterations, regaining it takes thousands or does not happen on the full terrain mix.
- The original recipe only "kept" its stride because its tight limits (KL 0.004, LR cap 2.5e-5, std ceiling, anchor) stopped learning;
  with those limits the model did not improve (user).
- Even under the paper's own recipe the stride shortened through stage 2 and 3 (0.64 m at 10,000 -> 0.37-0.39 m at 21,000-23,000).

## Why it stays unsolved
- 118 custom changes were stacked on the paper's recipe (agentic/dashboard/night_ledger/tweaks.json) and mostly switched on together;
  many only took effect once the limits were loosened, so their individual effects were never measured.
- No clean ablation from the paper's recipe with loose learning exists. The planned one (P_paper: the 23,000 release, paper stage-3
  recipe, our terrain) was prepared but not run (compute budget).

## If it is picked up again
1. Run P_paper first (partly prepared: flags_P_paper.env passed the realism gate in dev/p_paper/; the launcher was not written and the smoke did not finish; agentic/state/amp_gait.md). If the paper's recipe with loose learning holds the stride on our terrain,
   add our changes back one group at a time with loose learning; if it shrinks too, the fix is structural (fixed reference footsteps for
   the planner, or decoupling planned step length from recent speed).
2. Add one change at a time, measured on stride, routes and the robot-relevant gates before the next.
3. Keep the measures that were built: gs100 / gait100 stride lines, the route-eval flat_gait, the slope-stand and stairs-lean drives.

## State at closing
- Main run: T_anchor_1gpu on acp2 continues (anchor recipe), being switched to M_main_1gpu with the apparatus tiles and ramp-stand routes.
- Stopped: Z_pace (at ~31,460), the pace-zone queue, P_paper (not started), the 8-GPU retry loop. acp is idle.
- Built and kept for later: ACP_PACE_ZONE / ACP_PACE_OPEN (PACE_ZONE_20261204.md), ACP_ORIENT_TERRAIN / ACP_WAIST_NEUTRAL (H_lean;
  comparison still computing on the desktop), the ramp-stand routes, the gait score fixes.
