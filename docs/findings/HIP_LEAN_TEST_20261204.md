# Hip-led lean test: does a terrain-following pelvis target move the lean and the load from the waist to the hips? (2026-12-04)

User (2026-12-04): "Leaning should come from waist right? Or pelvis tilt is also good? ... making it also tilt along with waist can help
give us more strength, as hip joints are stronger than waist for the robot", then: "Can we use the other GPU to test the tilting theory
and see if we can improve the load share and pass onto the hips?"

Status at 11:45 UTC: built, tested, one test run launched (H_lean_1gpu, acp, 11:26:41 UTC). Results at 31,500 / 32,000 are filled in by
the scripts listed under "How to read the results"; the after columns below are open until then. Nothing committed.

## Why

From `SLOPE_STAND_LEAN_20261204.md` ("Stairs"): going up stairs the policies lean the torso +11 to +13 deg almost only through the waist
pitch joint (0.17-0.20 rad; limit 24 N m, range 0.349 rad) with the pelvis +1 to +2 deg; the user's captured stair walks lean the pelvis
+6 to +10 deg. On slopes every pair stands gravity-vertical with the CoM 6-8 cm behind the sole centre. The cause on the reward side:
`flat_orientation` (-10 per second x sin^2 of the pelvis tilt from gravity) charges a pelvis lean everywhere and does not see the waist, so
a waist lean is free and a hip lean is charged. On the robot the waist pitch reached 47 N m against its 24 N m limit (hips: 120 N m).

## The two terms (default off; costs only, never inputs; `acp/hip_lean.py`)

**ACP_ORIENT_TERRAIN=1** replaces the value of `flat_orientation` on goal envs (weight unchanged, -10 per second):

- g = atan of the least-squares slope of the terrain height along the pelvis heading, sampled at x = -0.30 ... +0.60 m (10 points, mean
  of three rows y = -0.10 / 0 / +0.10 m) around the pelvis: the slope angle, or the mean rise of a stair run. Low-passed, 0.3 s.
- ge = sign(g) x min(relu(|g| - 1.5 deg), 12 deg)   (`ACP_ORIENT_TERRAIN_DB`, `ACP_ORIENT_TERRAIN_CAP`)
- target pelvis pitch th = K x ge uphill (`ACP_ORIENT_TERRAIN_K` = 0.6), KDN x |ge| downhill (`ACP_ORIENT_TERRAIN_KDN` = 0.2, i.e.
  vertical to +2.4 deg forward, never back), 0 on flat.
- cost = (sin(pitch) - sin(th))^2 + R21^2 = (-R20 - sin th)^2 + R21^2. With th = 0 this is R20^2 + R21^2, today's term bit for bit.
- Targets: 6 deg ramp 2.7 deg, 12 deg ramp 6.3 deg, stairs (17 cm / 28 cm) 7.2 deg; facing downhill on 6 / 12 deg +0.9 / +2.1 deg;
  heading across the fall line 0; a 9 cm beam ahead on flat ground 0.4 deg (0.0005 per second).

**ACP_WAIST_NEUTRAL=1** adds the term `waist_neutral`, weight -15 per second (`ACP_WAIST_NEUTRAL_W`): relu(|q_waist_pitch| - 0.06 rad)^2
(`ACP_WAIST_NEUTRAL_DB`). 0.25 per second at the 0.19 rad stair lean of 31,000, 0.94 per second at the 0.31 rad stop.

**Log** (`hip_lean/*` in metrics.jsonl, per iteration, goal env steps split uphill / downhill / level at |g| = 3 deg): pelvis and torso
pitch, waist pitch angle, |waist pitch torque| / 24 N m, share of steps with the commanded waist torque at or over 90 % of the limit,
|hip pitch torque| / 120 N m, the two costs per second, the target.

Not changed (stated limits of the test): `standatgoal` still pays the flat stand pose at stations (its tilt part is 1 - R22^2 inside
exp(-(...)/3), about 0.2 per second at 10 deg); reference episodes (half the envs) still track the fitted climbs with the waist at 0.31 rad
(loosely: 1 % of one term); the height comes from `terrain.height` (nearest raster point), as the actor's scan.

## Tests (`dev/h_lean/tests_hl.txt`, acp, CPU; tree 3fd32b2bc0db9a0b = T_anchor's bcea253ca4f0014b + hip_lean.py, its test, 5 hook edits in env.py, 1 in train.py)

| check | result |
|---|---|
| unit, recorded lean states (`acp/hip_lean_test.py`, 22 checks) | all pass |
| flat stand / flat walk / flat with the pelvis 5.5 deg back | cost identical to today's to the last bit; waist cost 0 |
| stairs up at the same torso angle (+13 deg): waist-led (31,000: pelvis +1.9 deg, waist 0.20) against hip-led (captured: pelvis +9.9, waist 0.06) | new 0.379 against 0.022 per second (today: 0.011 against 0.296, the other way round) |
| downhill, pelvis 4.6 deg back (the policies' descents) | stairs down 0.149 per second (today 0.064); vertical 0.018; +2.5 deg 0.000: leaning back is charged more than today, never paid |
| the 10 C suites, gait_style_vref, turn_arm, gait_style, pq_gstyle_rank (new flags on) | all pass |
| flags-off rollout hash, the main run's flags, 60 steps from 31,000 | new tree 3d4aef101b9c = the main run's tree 3d4aef101b9c |
| flags-on rollout | runs; hash 57173b5c1c7a differs because the hash includes the reward (states were not hashed separately) |
| family smoke, new flags on, 400 steps | no failures |
| realism gate dry run, new flags on, the main run's override | settings ok |

Scale and reward-hacking table (31,000 policy, 400 steps x 64 envs, `dev/h_lean/hl_smoke.py`; per second on goal env steps):

| ground | goal steps | positive goal reward | flat_orientation today | flat_orientation new | waist_neutral | new terms / goal reward |
|---|---|---|---|---|---|---|
| flat tiles only (flat_turns) | 12,800 | 64.8 | 0.0572 | 0.0572 | 0.212 | 0.33 % |
| mix, level steps | 9,080 | 57.8 | 0.0745 | 0.0744 | 0.178 | 0.31 % |
| mix, uphill steps (stairs, slopes) | 2,187 | 45.4 | 0.132 | 0.157 | 0.390 | 0.92 % |
| mix, downhill steps | 1,533 | 54.1 | 0.165 | 0.200 | 0.339 | 0.69 % |

- Flat bound (under 0.5 % of the goal reward): 0.33 %, all of it the waist term (the orientation term is unchanged on flat).
- Standing against climbing (unit test, per second): (a) upright stand at a stair foot 0.157; (b) hip-led climb 0.000; (b') waist-led
  climb 0.379. Neither term has a positive part, so standing or stepping in place cannot be paid by them; the dearest case (b') is 0.9 %
  of move2goal's 40 per second, which only moving earns.
- Stride on flat: the terms are not inputs and the flags-off rollout is identical; the stride effect is read in training (gs100, below).

Training-env readings of the 31,000 policy in the same smoke (the "before" of the log): uphill pelvis +2.1 deg, torso +7.8 deg, waist
0.10 rad, waist torque 40 % of 24 N m on average and at or over 90 % of it on 8.3 % of steps, hip pitch torque 15 % of 120 N m; level
waist torque 34 %, hips 13 %. So the hips have about six times the waist's headroom while the waist is the joint that saturates.

## The run

H_lean_1gpu on acp, launched 2026-12-04 11:26:41 UTC (gate ok 11:27:02), from ckpt_031000 (sha d43e079a0fca), 12,000 envs, END 32,000,
pairs every 250. Flags = the main run's (T_anchor: M_gait2 flags + anchor 0.1 to init_ckpt_023000) + the block
`ACP_ORIENT_TERRAIN=1 _K=0.6 _KDN=0.2 _DB=1.5 _CAP=12 ACP_WAIST_NEUTRAL=1 _W=15 _DB=0.06`; `flags_used.txt` differs from T_anchor's in
those eight lines and the walk log / probe paths only. Same cfg, train line, seed 0 and approach multipliers seed as T_anchor.

## Before / after (open until the pairs exist)

Before, T_anchor 31,500 (deploy path, 30 stair routes, 28 scored): up torso +11.2 / pelvis +1.3 deg / waist 0.170 rad (p90 0.345), the
waist at or over 0.31 rad on 21.7 % of ascent frames and over 0.15 rad on 57 %; down torso -1.8 / pelvis -5.5 / waist 0.067; flat torso
-0.2 / pelvis -0.8 / waist 0.012. Slope stand: 6 deg drift -0.02 m (pelvis -0.2 deg, CoM 5.8 cm behind the sole centre); 12 deg drift
-0.02 to -0.98 m (CoM 6.1 to 9.2 cm behind). Routes 135 / 156. gs100 0.233 / 0.229 / 0.229 / 0.225 / 0.227 m at 31,100-31,500.

| measure | T_anchor 31,500 | H_lean 31,500 | T_anchor 32,000 | H_lean 32,000 |
|---|---|---|---|---|
| stairs up: torso / pelvis deg, waist rad | +11.2 / +1.3 / 0.170 | open | open | open |
| stairs up: waist at or over 0.31 rad, share of frames | 21.7 % | open | open | open |
| stairs down: torso / pelvis deg, waist rad | -1.8 / -5.5 / 0.067 | open | open | open |
| training-env probe, uphill: waist torque / 24, near-limit share, hip torque / 120 | open | open | open | open |
| slope stand 6 deg: drift m, CoM - sole centre cm | -0.02, -5.8 | open | open | open |
| slope stand 12 deg: drift m, CoM - sole centre cm | -0.02 to -0.98, -6.1 to -9.2 | open | open | open |
| flat stride gs100, m | 0.227 | open | open | open |
| routes 161 set / 144 extra | 135 / 156; see T_anchor_watch | open | open | open |

## How to read the results

- Training: `grep gs100: B/runs/H_lean_1gpu/progress.log`; the lean log: `hip_lean/*` keys in `B/runs/H_lean_1gpu/metrics.jsonl`.
- Node probe (same 96 envs, 600 steps, stairs + slopes, 31,000 / T_anchor / H_lean checkpoints): `B/dev/h_lean/probe/<label>.log`
  (SUMMARY line; tmux `H_lean_probe`; `probe/DONE` at the end).
- Desktop (user unit `hip-lean-measure`, MemoryMax 24G): `eval/out/hip_lean_20261204/measure.log`, `table.txt`, and at the end
  `summary.txt` (= `python3 eval/out/hip_lean_20261204/table.py`, which can be run at any time for what exists so far).

## First readings (11:45 UTC, 100 iterations in; not a result yet)

- Flat stride, gs100 at 31,100: H_lean 0.233 m (p50 0.227, cadence 2.86, short share 0.44) against T_anchor 0.233 m (p50 0.228, cadence
  2.87, short share 0.438): unchanged.
- Training log, uphill goal steps, mean of iterations 31,006-31,025 -> 31,082-31,101: pelvis +0.9 -> +0.4 deg, torso +5.0 -> +3.3 deg,
  waist 0.074 -> 0.053 rad, waist torque share 0.435 -> 0.440, near-limit share 0.120 -> 0.119, hip torque share 0.162 -> 0.158. So in the
  first 100 iterations the policy is taking lean out of the waist (less torso lean) and has not yet moved it to the pelvis; the torque
  shares have not moved. PPO KL 0.015, anchor KL 0.10, 7.1-8.3 s per iteration, 0 tracebacks.
- Node probe, before (31,000 policy, 96 envs x 600 steps, stairs + slopes; 9,356 uphill goal steps): pelvis +1.2 deg, torso +5.6 deg,
  waist 0.079 rad, waist torque 43 % of 24 N m, at or over 90 % of it on 11.0 % of steps, hip pitch torque 15.6 % of 120 N m; downhill
  pelvis -1.9 deg, waist torque 34 %, hips 12.9 %.

## Result at 32,000 (2026-12-04 10:36 am PT): no load moved to the hips
- Stairs up: H_lean waist 0.204 rad (T_anchor 0.177), torso +12.7 vs +11.2 deg, pelvis +1.0 both, hip pitch -0.46 both; waist near its limit 24 % of climb frames vs 16 %. The lean stayed at the waist (slightly more).
- Slope stand: CoM still 5.6-9.2 cm behind the sole centre (T_anchor 5.8-9.2); no improvement.
- Routes 137/156 both; extra 135/144 vs 138/144.
- Verdict: the hip-lean terms do not shift the load in 500 iterations; not added to the main run. Test stopped with perception-acp (user, 2026-12-04).
- Idea for later (user declined a test "Not now", 2026-12-04): the Pico stair captures lean from the pelvis (+6 to +10 deg, waist 0.06 rad); the fitted climbs lean at the waist stop (0.31 rad). Re-weight the stair reference mix toward the captures rather than a bigger style reward.
- User, 2026-12-04: "if the pelvis leans, the depth student might find it hard to get the height map the teacher expects." Valid: the ACP camera sits on the waist-yaw link, below the waist pitch joint, so it pitches with the pelvis. A pelvis lean of 6-10 deg on stairs tilts the view that much (the floor-plane check tolerance is ~2 deg). Today's waist lean leaves the camera near its trained pose. Any hip-lean change needs the student retrained on the new posture, and the camera trade-off weighed against the waist torque.
