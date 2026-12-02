# Clean steps over low obstacles: closing the sim-to-real gap (experiment notebook)

Running notebook, updated at every stage report, copy of the best run and robot test. Numbers are
copied from logs on the day; the source of each is named. Background and the full investigation: `docs/SIM_TO_REAL_OBSTACLE_GAP.md`,
`docs/FINDINGS.md` (entries 2026-11-29 / 30). The user's decisions: `agentic/docs/USER_RULES.md`.

## 1. Problem

The AgiBot X2 walks with a contact planner + tracker pair (ACP) on height maps estimated from a waist-mounted depth camera by a
student network. In simulation the pair steps over an 8.9 cm 4x4 beam. On the real robot (2026-11-29, three sessions, chest and
waist camera) it bumps the beam first and lifts afterwards; one large trip per session. The target is the IEEE humanoid
challenge apparatus (4x4s, ramps, stairs, narrow passages) with clean, perception-based walking.

## 2. What the gap is (evidence)

| Observation | Real robot | Simulation | Source |
|---|---|---|---|
| Lift starts with the beam this far ahead of the pelvis | 0.2 m or later, never >= 0.3 m (10 approaches) | 0.3 m | black boxes 2026-11-29; eval `acp_log_L2` |
| Peak body tilt per crossing, median (max) | 8.5 deg (18.4), 6 of 15 >= 10 deg | 4.1 deg (5.5), none >= 10 deg | strike-realism study, 15 real crossings |
| Map age when used by the policy | ~90-120 ms (camera 60-80 +-30 ms + 30-40 ms) | 0 ms in training | hand-wave test, 1 kHz joint log vs depth frames |
| Clean 4x4 crossings in sim vs map delay (6 walks each) | - | 0 ms 3/6, 60 ms 1/6, 100 ms 0/6 | eval, `ACPD_DELAY_STEPS` |
| Students as map makers (sim, identical walks) | waist map flickers 3-4x more than in sim | chest / waist students equal within 0.1-0.3 cm | `ACPD_MODE=shadow` |

Ruled out on the robot: wrong model files, camera position (a block was mapped within one 0.1 m cell), missing obstacle in the
map, planner faults (replay reproduces it exactly), a software change since the better 2026-11-20 session (which was on grass,
at about half the walking pace).

## 3. Hypotheses

- H1 **Thin approach margins.** In sim the leading foot clears the beam by ~10 cm (0.2 s at 0.5 m/s); half of all lift-offs
  start within 5 cm of a rising face. Any delay or error eats the margin.
- H2 **Perception delay never trained.** Maps 60-120 ms old turn clean sim crossings into strikes.
- H3 **Strikes are free in simulation.** The sim robot absorbs every strike (tilt <= 5.5 deg, no time lost), so nothing in
  training discourages them; on the robot a strike is a stumble.

## 4. Methods (all privileged: used in the reward, the critic or the eval, never as a model input)

- **M1 Approach-side buffer zone** (user's idea). A Gaussian penalty field on the approach side of every rising face (4-45 cm),
  highest at the face, falling off with distance in front of it and height above its top. Charged only on a swing foot, and only
  while it is rising (lift-off until the vertical speed first drops below -0.1 m/s); a planted foot and a landing on top cost
  nothing; over the top surface only points > 1 cm below the top count; on stairs the width is capped at half the room a centred
  foot has on its tread. The field's width grows in stages (SX:SZ cm 1:0.5, 2:1, 3:1.5, 4:2, 6:3, 8:4) at a fixed weight.
  Code: `models/acp/code/acp/zones.py`.
- **M2 Strike and trip penalty.** Per event, bounded: a severity-1 strike costs S, a trip S more, a graze S/2; S = 1, 2, 3, 4, 4, 4
  over stages 1-6, so a struck crossing stays clearly positive (worst ~8 against ~40 earned) and standing still never pays more.
  Strike = front of a swing foot meeting a mostly horizontal force below the top; trip = pelvis velocity change >= 0.3 m/s or
  tilt change >= 5 deg within 0.3 s. Detector validated on the eval's own side-hit events (47 of 55 matched, 1 false, 0 of 25 edge
  landings counted).
- **M3 Staged schedule with guards.** Stage 0 = no penalty (baseline); a stage advances after >= 250 iterations only if goal
  success, stairs success and level, and the share of time standing still under a forward goal stay within bounds; a failed
  reading holds, two step back. Motivated by an earlier per-step side-hit penalty (2026-11-27) that froze the robots.
- **M4 Strike perturbation** (user's idea: "if the feet bump into it, create abnormal physics forces that can cause real world
  like stumbles"). When a swing foot moves into a face (> 0.15 m/s, not descending, >= 1.2 cm below the top), a braking force
  -c v (capped) holds the foot for a random time. Fitted in the eval sim to the real tilt distribution (c 600 N s/m, 300 N,
  0.08-0.44 s: median 8.4 vs 8.5 deg real, max 18.8 vs 18.4). In training randomised (c 400-800, fmax 200-400 N, T 0.05-0.45 s),
  on 40 % of qualifying strikes, beams / logs / blocks only. Code: `eval/strike_phys.py`, training port in `acp/zones.py`.
- **M5 Late maps.** Both height maps delivered 60-120 ms late per environment (range from Humanoid Parkour Learning's depth
  latency randomisation). Code: `acp/latency.py`.
- **M6 Depth student with delay and small camera randomisation.** The student outputs the current map from 60-120 ms old depth;
  camera position / angles / FOV randomised at SSR's small scale; the earlier wide tilt spread (+-8 / +-4 deg) dropped
  (user: it may teach the student to distrust good obstacle data). In progress on the desktop.
- **M7 Population-style search on 8 GPUs.** Eight variants of the 4x4 task in parallel (one per GPU); at every stage boundary
  the best by 4x4 clean share (guards holding) is copied over the worst two, one copy keeping its settings, one varying one.

## 5. Metrics

Per obstacle family: toe-to-face distance at lift-off (median, 10th percentile), toe height over the face top at the face line
(mean, 10th percentile), strikes and trips per crossing, share of crossings landing on top, and three grades (user's terms):
**clean**; **low quality** (struck or tripped but got over: "still allowed but not the best"); **failed** (fell or did not get
over). Walks finished alone is not the measure. On the robot: how far ahead of the pelvis the beam is when the knee command
first rises (target >= 0.3 m, as in sim).

## 6. Negative results (worth reporting)

| Tried | Result | Why it failed |
|---|---|---|
| Nose on the 4x4 (2 cm plate; then a 3.5 cm board, 3 cm overhang) | worst tilt 4.4 -> 6.1 deg; no falls; all walks finish | most sim strikes are grazes of a foot already rising; a lip does not stop it |
| Higher friction / stiffer contact / condim 6 on the faces | worst tilt 5.3-5.5 deg | stiffer contact doubles the peak force, not the consequence |
| Box toe cap instead of sphere toes | strikes more frequent (5 -> 11 of 12 walks), consequence unchanged | same |
| Slower walking by shortening the goal vector | 0.7: creeps at 0.11 m/s and strikes every walk; <= 0.5: does not walk | the policy has no speed input |
| A one-frame "erase the beam" test of the tracker | wrongly suggested the tracker ignores its map | it kept the recorded action history; whole-walk tests show both maps matter |
| Strike perturbation on stair risers | stair success 8 / 12, tilt to 68 deg | the pair scuffs risers ~4 times per climb with the foot rising |

## 7. Related work (from a limited search, 2026-11-29; to be checked against the full texts)

- Depth / perception latency: Humanoid Parkour Learning randomises depth latency 60-120 ms; Extreme Parkour enforces a constant
  0.08 s; Robot Parkour Learning runs depth at 10 Hz asynchronously; Hiking in the Wild uses a one-frame delay; CReF pins latency
  to ~20 ms with camera hardware timestamps.
- Foothold shaping: BeamDojo penalises unsupported sole samples at contact; CReF rewards touchdown near planar foothold
  candidates (fit by mean / covariance of foot-sized patches); RPL penalises contacts on dilated edge masks (too conservative on
  stairs); a stair-climbing work penalises foot collisions and edge contacts densely.
- Sources of the choices here: the delay range from Humanoid Parkour Learning; foothold shaping from the works above; the
  approach-side field, the per-event strike penalty and the strike perturbation from observations of the real robot.

## 8. Experiment log

Times are node time (UTC on the node clock) unless stated.

### 2026-11-29 / 30, run s3_v6z4 (4x4 test; from s3_v6f 34,500; 68 % 4x4 families, 17 % stairs canary, 15 % rest)

Stage 0 summary, iterations 34,501-34,650 (506,348 crossings), goal success 0.585. Source: `runs/s3_v6z4/stage_reports.txt`.

| Family | lift-off toe-face p50 (p10) cm | toe over top mean (p10) cm | strikes / crossing | trips / crossing | clean | low quality | land on top |
|---|---|---|---|---|---|---|---|
| single beams | 6.5 (1.5) | +4.0 (-7.5) | 0.32 | 0.21 | 66 % | 33 % | 48 % |
| beam fields | 8.5 (1.5) | +3.0 (-4.5) | 0.25 | 0.16 | 68 % | 32 % | 48 % |
| beam pile | 7.5 (1.5) | +3.9 (-9.5) | 0.29 | 0.21 | 52 % | 46 % | 39 % |
| log corridors | 6.5 (1.5) | +1.1 (-9.5) | 0.60 | 0.32 | 47 % | 53 % | 28 % |
| logs | 6.5 (1.5) | +3.5 (-4.0) | 0.39 | 0.19 | 56 % | 44 % | 19 % |
| stairs up (canary) | 6.5 (2.5) | +3.5 (-9.5) | 0.16 | 0.12 | 64 % | 36 % | 76 % |
| all families | 7.5 (1.5) | +3.5 (-8.5) | 0.26 | 0.17 | 62 % | 38 % | 47 % |

Touchdowns near a face: 14 % within 2 cm, 30 % within 5 cm. Controller baseline: goal success 0.629, stairs 0.750, stairs level
8.58, still share 0.51 %. Stage 1 (1 cm field, S = 1) began at 34,650.

Stage 4 summary, iterations 35,401-35,650 (810,298 crossings; zone 4 cm wide, strike cost 4, strike perturbation on since
stage 2; no late maps), goal success 0.676 (stage 0: 0.585). Training numbers, perfect maps.

| Family | lift-off toe-face p50 (p10) cm | toe over top mean (p10) cm | strikes / crossing | clean | stage 0 clean | stage 0 lift p50 |
|---|---|---|---|---|---|---|
| single beams | 9.5 (1.5) | +5.6 (-7.5) | 0.16 | 83 % | 66 % | 6.5 |
| beam fields | 10.5 (2.5) | +5.0 (-4.5) | 0.12 | 83 % | 68 % | 8.5 |
| beam pile | 8.5 (1.5) | +4.9 (-9.5) | 0.22 | 63 % | 52 % | 7.5 |
| log corridors | 8.5 (1.5) | +4.0 (-8.5) | 0.38 | 64 % | 47 % | 6.5 |
| logs | 11.5 (4.5) | +9.4 (+1.5) | 0.09 | 89 % | 56 % | 6.5 |
| stairs up (canary) | 6.5 (2.5) | +4.8 (-9.5) | 0.10 | 74 % | 64 % | 6.5 |
| all families | 7.5 (1.5) | +5.1 (-8.5) | 0.16 | 75 % | 62 % | 7.5 |

Still share 0.5 % (unchanged); failed under 1.3 % in every family. The lift moves back from the face (single-beam median 6.5 ->
9.5 cm, logs 6.5 -> 11.5 cm) and strikes halve; the worst tenth of lift-offs still starts 1.5 cm from the face on most families.

Stage 5 summary, iterations 35,651-35,900 (zone 6 cm wide), goal success 0.684: clean single beams 85 %, beam fields 85 %,
logs 92 %, log corridors 66 %, beam pile 66 %, stairs up 78 %, ext stairs 79 %, all 77 %; strikes per crossing 0.14 overall;
logs' worst-tenth lift-off now 5.5 cm from the face and the toe 3.5 cm over the top even in the worst tenth; single beams /
beam fields worst tenth still 2.5 cm. Still share 0.5 %, failed <= 1.2 %. Entered stage 6 (the widest, 8 cm).

### 8-GPU population (started 2026-11-30 ~07:20 node time; all seven new variants restarted at 07:30 on a launcher that runs each from its own
frozen code copy)

Variants: G0 s3_v6z4 (moved at a checkpoint) | G1 + late maps | G2 G1 + perturbation from stage 1 | G3 G1 + strike cost x2 |
G4 G1 + zone weight x2 | G5 G1 + zone growth x2 | G6 G1 + 85 % 4x4 | G7 G1 second seed. Each pinned to its GPU's socket
(16 CPUs, NUMA memory, 160 GB cap); each runs its own frozen code copy with a recorded hash. Copies of the best: `runs/pbt_log.md`.

First selection, 09:47 node time, after one penalty stage (iteration 35,001), 4x4 clean share in the last window (training,
late maps on): zone weight x2 0.662 | 85 % 4x4 0.655 | perturbation from stage 1 0.653 | second seed 0.642 | zone growth x2
0.630 | base 0.618 (stage 0 window: 0.54-0.60). Copies: base <- zone weight x2 (same settings); zone growth x2 <- zone weight x2
with the perturbation from stage 1. Reference G0 (no late maps) 0.687 in stage 2.

Second selection, 10:58 node time, after stage 2 (~35,270): strike cost x2 0.717 | 85 % 4x4 0.713 | zone growth x2 (then
copy of zone weight x2 with early perturbation) 0.710 | zone weight x2 0.703 | perturbation from stage 1 0.700 | base (copy of
zone weight x2) 0.694 | second seed 0.676. Copies: second seed <- strike cost x2. New: the base run's GPU restarted from the
robot's older pair (release s3_v2 23,000) with the strike-cost-x2 settings; its stage-0 reading 0.636 against 0.54-0.60 for the
34,500-based variants at their stage 0. Reference without late maps: 0.748 in stage 4. The variants are close together
(0.70-0.72): no setting stands out yet in training.

(stage tables per variant appended here as they come in)

### Depth student with delay (M6): fine_y1 (2026-11-30, desktop)

Robot's planner + tracker (release), 4x4 log course at 20 deg, 12 walks, D435 noise, robot-like camera errors:

| Student | clean walks at camera delay 0 / 80 / 120 ms | walks with a 4x4 strike | obstacle-map error ahead, cm |
|---|---|---|---|
| fine_x2 (no delay training, wide tilt spread) | 5 / 1 / 1 | 7 / 11 / 11 | 1.5 / 3.2 / 4.2 |
| fine_y1 (60-120 ms delay, small camera randomisation) | 10 / 8 / 11 | 2 / 4 / 1 | 2.3 / 1.3 / 1.5 |

Absorbing the delay in the student recovers clean crossings under realistic delay in sim. Not yet tested on the robot.
Caveat (01:25): on the full apparatus with the robot's pair and 60-120 ms delay, fine_y1 falls more often than the robot's
current student fine_w3 (43 vs 48 of 50; 7 seeds only w3 succeeds, 2 only y1). Its DAgger data came only from the newer pair
34,500; a round with the robot's pair (fine_y3) and 100 more seeds are running.
Round 3 (fine_y3_last: fine_y1 plus DAgger data driven by the robot's pair): apparatus with the robot's pair under delay 47 of 50
(fine_w3 48); 4x4 log course clean 9 / 8 / 6 of 12 at 0 / 80 / 120 ms (fine_w3 2 / 1 / 0). Training the student on walks of the
pair it will run with removed most of the apparatus gap.
Also observed: the s3_v6f 34,500 pair strikes this course in 12 of 12 walks even with true maps; the older release pair does not.

### Baseline scorecard, s3_v6f 34,500 (node, 2026-11-30)

Apparatus 50: perfect maps 47; waist student fine_y1 in the loop 50; fine_w3 in the loop 50. Angled 4x4 courses (eval ladder,
true maps) L1 / L2 / L3: 12 / 12 / 11 of 12 get over, **0 clean** in every case; L2 with either student: 12 of 12 over, 0 clean.
Strike-perturbation test at 0 / 100 ms map delay: 0 clean, 1.4 strikes and 0.5-0.6 trips per crossing. So this pair always gets
over the beam and never cleanly: every crossing is low quality.

Route eval (126 routes: 4x4 families + stairs), clean / low quality / failed, perfect maps | fine_y1 | fine_w3:

| family | perfect maps | fine_y1 in the loop | fine_w3 in the loop |
|---|---|---|---|
| all | 42 / 57 / 1 % | 45 / 55 / 0 % | 41 / 58 / 1 % |
| single beams | 40 / 60 / 0 % | 42 / 58 / 0 % | 33 / 67 / 0 % |
| beam fields | 26 / 74 / 0 % | 27 / 73 / 0 % | 24 / 76 / 0 % |
| beam pile | 41 / 58 / 1 % | 51 / 48 / 1 % | 34 / 65 / 1 % |
| log corridors | 23 / 77 / 0 % | 20 / 80 / 0 % | 22 / 78 / 0 % |
| stairs | 57 / 43 / 0 % | 52 / 48 / 0 % | 56 / 44 / 0 % |
| nosed stairs | 60 / 38 / 2 % | 62 / 37 / 1 % | 60 / 38 / 2 % |
| real stairs | 45 / 54 / 1 % | 53 / 46 / 1 % | 51 / 48 / 1 % |

Worst-tenth lift-off is 1.5-2.5 cm from the face in every family; strikes per crossing 0.5-1.0 on the 4x4 families. Clean shares
on the eval routes are lower than the training windows (training mixes all levels; eval routes are fixed and include the hard
ones), so variants are compared on the eval, not on training numbers.

### Baseline scorecard, release s3_v2 23,000 (the pair on the robot)

Apparatus 50: perfect maps 43; fine_y1 40; fine_w3 47. Angled 4x4 courses, true maps L1 / L2 / L3: 12 / 12 / 12 over, clean
0 / 7 / 0; L2 with fine_y1 11 / 12 clean, with fine_w3 4 / 12; strike-perturbation test at 0 / 100 ms: 7 / 1 clean of 12.
Route eval with fine_w3 in the loop, clean / low quality / failed: all 58 / 42 / 0 %; single beams 55 / 45 / 0; beam fields
65 / 35 / 0; beam pile 37 / 62 / 1; log corridors 62 / 38 / 0; stairs 50 / 50 / 0; nosed stairs 76 / 24 / 0; real stairs
56 / 43 / 1.

So the older pair crosses the 4x4 families far more cleanly than the newer 34,500 (beam fields 65 vs 24 %, log corridors 62 vs
22 %), while 34,500 finishes the apparatus more often (47-50 vs 40-47). The later training (extended terrain, s3_v5 / v6) traded
clean beam crossings for course success. A variant started from the older pair was added to the population (s3_z4_r23).

### Eval scorecard, s3_v6z4 at 35,000 (after zone stages 1-2, perturbation just switched on)

Apparatus 50: perfect 49, fine_y1 48, fine_w3 50. Route eval clean share, perfect / fine_y1 / fine_w3 (baseline 34,500 in
brackets): all 55 / 50 / 48 % (42 / 45 / 41); single beams 53 / 43 / 54 (40 / 42 / 33); beam fields 43 / 35 / 28 (26 / 27 / 24);
beam pile 58 / 48 / 51 (41 / 51 / 34); log corridors 37 / 38 / 37 (23 / 20 / 22); stairs 64 / 60 / 58 (57 / 52 / 56); nosed
stairs 69 / 68 / 63 (60 / 62 / 60); failed 0-3 %. The angled-4x4 course L2 is still 0 clean of 12 (stumble penalty 2.25 ->
1.82). On the eval routes the gain is 10-17 points on the 4x4 families with perfect maps, smaller with the students in the loop.

### Morning candidates (2026-11-30)

| Combination | Apparatus | 4x4 route families clean (avg) | real stairs clean | angled 4x4 L2 clean of 12 |
|---|---|---|---|---|
| release 23,000 + fine_w3 (on the robot) | 47/50; 134-136/150 | 0.55 | 0.56 | 4 |
| release 23,000 + fine_y3_last | 126-132/150 | - | - | 8 (9 / 8 / 6 at 0 / 80 / 120 ms delay) |
| s3_v6z4 35,500 + fine_w3 | 49/50 | 0.54 | 0.86 | 0-2 |

The training gains of the 4x4 run (85-92 % on beams in training) show on the eval as a tie with the older pair on the 4x4
families and a large gain on stairs, but not on the angled 4x4 course, which matches the real failure.

### Why the eval reads lower than training (same checkpoint 34,500)

| family | training | eval as scored | eval graded from contact events | eval, level 9 only | eval + training foot box |
|---|---|---|---|---|---|
| single beams | 66 % | 40 % | 58 % | 79 % (n 19) | 42 % |
| beam fields | 68 % | 26 % | 48 % | 30 % (n 13) | 34 % |
| beam pile | 52 % | 41 % | 52 % | 52 % (n 32) | - |
| log corridors | 47 % | 23 % | 42 % | 41 % (n 24) | - |

The eval's strike counting from reconstructed forces finds about twice the strikes of its own contact events (+11 to +22
points when graded from events); the level mix (training near the top level, eval all levels equally) explains part of the
rest; the training foot box matters little. Answered: it does for most of them. Single-beam tiles of levels 3-9 (215 of 278) and beam-field levels 7-9 (84 of 243) had
their beams only in the 40 mm physics heightfield, i.e. a one-cell ramp of triangles, because an import consistency check
skipped their solid boxes. Training sits near the top levels, so single beams were learned almost only on ramp beams. A toe that
slides up a ramp in training stubs a vertical face in the eval and on the real course. Corrected data is being built; half the
population switches to it, half stays as control.

## 9. Robot tests

(to be filled: protocol, model checksums, results per test)

## 10. Open questions

- The exact real delay (+-30 ms) and the real IMU's filtering.
- Whether the real robot scuffs stair risers the way the sim pair does.
- Whether a larger approach margin costs the narrow apparatus sections.
- Struck vs clean real crossings cannot be told apart without a foot contact signal.

## 2026-11-30 Late maps vs no late maps (ACP, 8-GPU node, eval only, old data v5)
No clean twin existed (s3_z4_d, the late-map twin of s3_v6z4, had been overwritten by a selection copy); the late-map pairs below also differ in other settings (dp1: zone weight x2 after a copy from ds8; ds1: strike cost x2), so this is indicative, not an A/B. The clean A/B is s3_v6z4 vs s3_v6z4_lm on data v5s (late maps the only difference), scored every 250 iterations.

Late maps vs no late maps (perfect maps delivered late, 24 walks per course point; routes: 72 4x4-family routes, strikes from the eval contact events):

| pair (late maps in training?) | map delay | acp_log_L1 (square 5 cm) | acp_log_L2 (8.9 cm, 20 deg) | 4x4 routes clean / strikes per crossing |
|---|---|---|---|---|
| s3_v6z4 35,500 (no) | 0 ms | 0/24 clean, pen 1.73 | 6/24 clean, pen 0.67 | 0.66 / 0.29 |
| s3_v6z4 35,500 (no) | 60 ms | 0/24 clean, pen 1.74 | 1/24 clean, pen 0.97 | 0.62 / 0.37 |
| s3_v6z4 35,500 (no) | 100 ms | 0/24 clean, pen 1.66 | 0/24 clean, pen 1.21 | 0.60 / 0.36 |
| s3_v6z4 35,500 (no) | 160 ms | 0/24 clean, pen 1.67 | 0/24 clean, pen 1.20 | 0.61 / 0.35 |
| s3_z4_dp1 35,500 (yes) | 0 ms | 0/24 clean, pen 2.91 | 0/24 clean, pen 2.31 | 0.64 / 0.30 |
| s3_z4_dp1 35,500 (yes) | 60 ms | 0/24 clean, pen 3.03 | 0/24 clean, pen 2.15 | 0.55 / 0.43 |
| s3_z4_dp1 35,500 (yes) | 100 ms | 0/24 clean, pen 2.92 | 0/24 clean, pen 2.19 | 0.58 / 0.39 |
| s3_z4_dp1 35,500 (yes) | 160 ms | 0/24 clean, pen 2.97 | 0/24 clean, pen 2.24 | 0.60 / 0.37 |
| s3_z4_ds1 35,000 (yes) | 0 ms | 0/24 clean, pen 2.42 | 0/24 clean, pen 2.36 | 0.61 / 0.37 |
| s3_z4_ds1 35,000 (yes) | 60 ms | 0/24 clean, pen 2.44 | 0/24 clean, pen 2.28 | 0.59 / 0.37 |
| s3_z4_ds1 35,000 (yes) | 100 ms | 0/24 clean, pen 2.47 | 0/24 clean, pen 2.18 | 0.59 / 0.35 |
| s3_z4_ds1 35,000 (yes) | 160 ms | 0/24 clean, pen 2.29 | 0/24 clean, pen 2.07 | 0.56 / 0.38 |

Reading: the late-map pairs do not lose less as the map delay grows; on the 4x4 log courses they are worse at every delay (stumble penalty 2.1-3.0 vs 0.7-1.2), and on the 72 4x4 routes they are within the noise of the no-late-map pair (0.55-0.64 vs 0.60-0.66 clean). No evidence yet that late maps help; the twin A/B decides. The fine_w3-in-the-loop rows are being completed.

## 2026-11-30 Both feet walk into the 4x4 and rest against it before the first real swing (release, deploy sim, 10 solid beams)
- Evidence: models/acp/sim_drive_beams10_20261130/run2 (1 ms recording), user's visual review of the same run. Beam 5: left toe hits the face head-on at 25.85 s (toe ~2 cm up, heel ~6 cm, propped on the face, 2 cm behind the face line) and stays 0.3 s; right foot hits at 26.05 s; only at 26.15 s does the left foot lift over (peak 16 cm); right lifts at 26.57 s. Both feet hit on 7 of 10 beams, one foot on 2, clean on 1.
- Meaning (user): "there is no point reviewing how good the swing is... in the real world we cannot let the feet bump into the block first, because then they are too close and will cause trips when trying to rise the swing".
- Why training allowed it: the zone charges only a rising swing foot and the strike penalty only a swinging foot; a foot that walks into the face and rests against it counts as stance and was never penalised.
- Next (before any training): eval measures, both feet: (1) any face contact before the crossing swing, (2) toe-to-face distance of the last stance before crossing; scored at the deploy sim pace (0.6 m/s, the eval walks 0.35). Training then: penalty on face contact in stance / low swing, reward for the last stance 15-25 cm back, then clearance.

## 2026-11-30 The approach/swing charts of today are inaccurate (user review against the side renders)
- What was wrong: every chart (swing_plots_20261130, beams10_swings, beams10_approach v1) tracked ONE point per foot - the bottom of the front-most sole collision sphere - not the real toe tip or the whole foot, on axes that were not equal-scale. A foot landing slanted on the beam edge (beam 1) showed as landing clear; the beam and foot sizes did not match the render (beam 4).
- Status: redrawing with the true sole outline at equal scale, front tip + heel paths, beam-top contacts, window to both feet flat beyond the beam, checked frame-by-frame against side renders before use. The v1 numbers (lift-off and toe-to-face distances, over-top heights) are approximate until then; contact counts come from the physics and stand.
- Also open: the visual foot sinks into the beam; suspected: only small sole spheres collide (no collision on the toe cap / sides). Being measured.

## 2026-11-30 MISMATCH: the eval sim does not reproduce the deploy sim (the robot's own pipeline) on 4x4s
- Same pair (release), same solid 8.9 cm beam, perfect maps, same goal length 1.0 and the same 0.63 m/s approach: eval 9/10 walks clean (one trail hit); deploy sim both feet hit on 8/10 (run 2) and 9/10 (run 3) beams, toes standing within 0.7 cm of the face before lifting (models/acp/sim_drive_beams10_20261130/run2, run3, true-scale charts).
- Consequence: every eval 4x4 number used to rank pairs this week is optimistic; training rewards and the eval share the eval's physics/pipeline, so training is optimised against the same optimistic setup.
- Rule (user, 2026-11-30): "make sure the evals use the same approach to match closer to reality". The eval must reproduce the deploy sim before it ranks anything again. Suspects being tested one at a time: map rate/staleness (deploy true scans ~16 Hz, up to ~60 ms old), command path delay and control loop timing (ROS bridge), PD / actuator model, foot collision geometry, start (gantry/assist), run-up (eval course only 1.1 m).

## 2026-11-30 Confirmed in the deploy sim: the pair reacts only after a foot meets the 4x4 (as the user observed on the real robot on 2026-11-29)
- User's real-robot observation, 2026-11-29: the lift happens only reactively, after the foot meets the beam - "blind perception but using proprioception".
- Deploy sim (robot's own pipeline, perfect maps, release pair, 10 solid 4x4s, runs 2 and 3): the pair keeps its 25-30 cm stride regardless of the beam; on 8-9 of 10 beams a foot walks into the face and rests against it, the other foot follows, and only then the first foot lifts. The single clean beam is where the stride happened to end 33 cm back. The perception is not the cause (perfect maps here).
- How it was missed: the eval sim did not reproduce it and was trusted over the user's report for a day. Rule: robot observations are reproduced first in the deploy sim.
- Next (understanding before any training): per step, the planner's planned landing vs where the foot went, and what the planner saw - planner or tracker.

## 2026-11-30 Approach metrics (numbers from the true-scale charts)
models/acp/sim_drive_beams10_20261130/approach_metrics.py (after plot_approach.py) -> REC_DIR/approach_metrics.json. Per beam and foot (lead/trail): face hit, face hit BEFORE its own lift, lowest contact height, last-stance toe-to-face gap, lift-off gap, lowest foot point over the beam top (negative = below the top while over the footprint, i.e. scraping/pressed into the face), top touch, landing distance, penetration; per beam approach speed, clean, both stances >= 15 cm back.
Release, deploy sim, perfect maps (run 3 / run 2): clean 1/10 / 1/10; lead face hits 9 (7 / 6 before its lift); trail 9 (8 / 8 before its lift); both stances >= 15 cm: 0/10 both runs; median stance gap lead 0.0 / 0.1 cm, trail 1.8 / 1.7 cm; median lead clearance -1.2 / -2.2 cm, trail 12.2 cm. Target for any candidate: clean 10/10, no face contact before lift, both stances >= 15 cm.

## 2026-11-30 Why the pair walks into the beam: the planner places the approach step at the face, and the maps it uses are ~90 ms old
- Deploy sim run4 with the black box (models/acp/sim_drive_beams10_20261130/run4, planner_vs_feet.png, swings_vs_plan.py): on beams 4-10 the planner plans the approach step 1-20 cm PAST the face at floor height; it never plans a stance 10-30 cm back before the first hit. The tracker follows the plan; the beam stops the foot at the face; then the next plan steps over. The eval's planner places the same step only 1-13 cm SHORT of the face.
- The difference is map age: the deploy sim's perfect maps reach the planner 80-100 ms old (the scan publisher's tick, rendering, ROS transport; not the added camera delay, which applies only to depth), so the beam appears 5-8 cm further away than it is. Eval with maps delivered late: 0/40/60 ms 9/9/10 clean of 10, 100 ms 8, 120 ms 6, 140 ms 0 = the deploy sim. The robot's maps are 90-120 ms old (measured 2026-11-29).
- So: the planner's margin in front of a 4x4 is 1-13 cm, and ~100 ms of map age at 0.6 m/s (6 cm) erases it. This is the robot's failure mode, reproduced. Eval card now matches the deploy sim by default (CARD_MATCH_DEPLOY=1: 140 ms map delay, 3.1 m run-up): release 0/10 clean, s3_v6z4 1/10.

## 2026-11-30 All overnight pairs in the deploy sim (10 solid 8 m 4x4s, perfect maps, scripted pad): none taught a clean approach
| Pair | Features | Clean | Lead hits (before lift) | Trail hits (before lift) | Top touches | Median stance gap lead / trail (cm) | Approach m/s |
|---|---|---|---|---|---|---|---|
| release (run 3) | no bump penalties | 1/10 | 9 (7) | 9 (8) | 3 | 0.0 / 1.8 | 0.64 |
| s3_v6z4 | zone + strike, no late maps | 0/10 | 10 (7) | 10 (9) | 6 | 4.1 / 1.6 | 0.70 |
| s3_z4_dw8 | + late maps, zone weight x2 | 0/10 | 10 (6) | 10 (9) | 6 | 2.5 / 1.6 | 0.70 |
| s3_z4_ds1 | + late maps, strike x2 copy | 0/10 | 10 (3) | 10 (9) | 4 | 9.5 / 1.6 | 0.71 |
| s3_z4_dp1 | + late maps, early strike bump | 0/10 | 10 (4) | 8 (8) | 4 | 8.4 / 1.5 | 0.66 |
| s3_z4_ds8 | + late maps, strike penalty x2 | 0/10 | 5 (2) | 10 (9) | 4 | 4.1 / 1.9 | 0.67 |
| s3_z4_d85 | + late maps, 85 % 4x4 tiles | 0/10 | 9 (5) | 10 (10) | 2 | 4.1 / 1.5 | 0.65 |
| s3_z4_dsz2 | + late maps, zone growth x2 | 0/10 | 10 (6) | 10 (10) | 6 | 1.8 / 1.4 | 0.74 |
User's conclusion: "we taught the model nothing in any of these variations - because we didn't know what to look for as success or failure". Charts: models/acp/sim_drive_beams10_20261130/pairs/<pair>/beams10_approach.png.

## 2026-11-30 Slower on a 6 deg uphill ramp (user's test): the lead foot changes strategy, the trail foot does not
- Release pair, deploy sim, perfect maps, 10 solid 4x4s lying on a 6 deg ramp (scene beams10_up:6), approach 0.39-0.46 m/s (flat: 0.62-0.67). models/acp/sim_drive_beams10_20261130/ramp6_release.
- Lead foot: last stance 10-40 cm back (median 22.6 cm, flat: 0.0), never hits the face before its lift (flat: 7 of 10), and steps ONTO the beam top on all 10 (its toe catches the top edge on 8). Trail foot: still walks into the face before its own lift on 7 of 10 (stance gap median 0.4 cm). Clean 0/10.
- Reading: at lower speed the planner/tracker leaves room for the first foot and treats the beam as a step; the second foot's placement still ends at the face.

## 2026-11-30 Conclusion on the overnight 8-GPU training (user and coordinator agree)
By the measures that matter, the overnight runs produced nothing usable: every pair walks into the 4x4 face with both feet and none keeps a foot back (deploy sim, perfect maps, 10 solid 4x4s; table above: clean 0/10 for all seven overnight pairs, 1/10 for the release; median trail-foot stance gap 1.4-1.9 cm for every pair). Cause: the features were not tied to the quantity that fails (the last stance at the face): the zone charged only a rising swing foot, the strike penalty only a swinging foot, the planner had no term for its landings near a face, and most training beams were not solid.
Slower walking (6 deg uphill ramp, 0.39-0.46 m/s) changes the first foot (stops 10-40 cm back and steps onto the beam) but not the second (still at the face on 7 of 10).
Plots (true scale, both feet, approach included):
- release, flat: models/acp/sim_drive_beams10_20261130/run3/beams10_approach.png (run2 likewise)
- overnight pairs, flat: models/acp/sim_drive_beams10_20261130/pairs/<s3_v6z4|s3_z4_dw8|s3_z4_ds1|s3_z4_dp1|s3_z4_ds8|s3_z4_d85|s3_z4_dsz2>/beams10_approach.png
- release, 6 deg ramp: models/acp/sim_drive_beams10_20261130/ramp6_release/beams10_approach.png
- planner landings vs feet: models/acp/sim_drive_beams10_20261130/run4/planner_vs_feet.png
- render check of the chart: models/acp/sim_drive_beams10_20261130/run2/check_beam1_beam4.png
Numbers per run: <run>/approach_metrics.json (approach_metrics.py).

## 2026-11-30 Speed: the user saw the slow-walk behaviour on the real robot too
- User: on the real robot a few days ago, walking uphill in the front yard towards the house at ~0.3 m/s, the robot slowed as it approached the beam, took smaller steps and then stepped over. Same as the 6 deg ramp in the deploy sim (0.39-0.46 m/s): the first foot stops 10-40 cm back and steps on/over; on flat ground at 0.6-0.67 m/s both feet walk into the face. Hypothesis: approach speed decides whether the pair adjusts its steps before a 4x4. Test next: the release pair on flat ground at lower goal length (0.95 / 0.9 / 0.85; training saw ~0.8-1.2 through its noise), deploy sim, same approach metrics.

## 2026-11-30 Goal length (stick forward) changes the approach more than speed does (release, flat, deploy sim, perfect maps)
| Goal length | Approach m/s | Clean | Lead hits (before lift) | Trail hits (before lift) | Median stance gap lead / trail |
|---|---|---|---|---|---|
| 1.0 (run 3) | 0.64 | 1/10 | 9 (7) | 9 (8) | 0.0 / 1.8 cm |
| 0.95 | 0.62 | 0/10 | 7 (3) | 10 (9) | 4.2 / 1.1 cm |
| 0.9 | 0.60 | 6/10 | 4 (0) | 4 (3) | 19.6 / 4.8 cm |
| 0.85 | 0.47 | 4/10 | 5 (4) | 6 (5) | 20.9 / 3.7 cm |
At 0.9 the pace barely drops but beams 2-7 are clean: both feet lift from 4-33 cm back. User's visual review: "almost perfect walk with a few bumps". Reading: a goal shorter than 1.0 (as near a training waypoint) puts the pair in a more careful approach; not monotonic (0.85 worse than 0.9). Charts: models/acp/sim_drive_beams10_20261130/goal_len/g<len>/. Deploy option --goal-len (default 1.0; sim only until a sim run and a dry run). Repeats needed: one run per length.

## 2026-11-30 TARGET BEHAVIOUR (user: "this is the kind of activity we need our models to get good at")
Reference: release pair, flat, goal length 0.9, deploy sim, perfect maps, 4x4s #2-#7 (models/acp/sim_drive_beams10_20261130/goal_len/g0.9/beams10_approach.png, approach_metrics.json). Approach 0.56-0.60 m/s. No contact by either foot. Both feet lift well before the face in one smooth arc and land clear beyond.
| | lead foot | trail foot |
|---|---|---|
| last stance toe-to-face | 18.0-33.0 cm (median 20.6) | 4.3-11.7 cm (median 6.2) |
| lift-off toe-to-face | 17.9-33.0 cm | 4.4-11.7 cm |
| lowest sole point over the top | 0.3-9.8 cm (median 5.5) | 1.0-6.0 cm (median 4.0) |
| lands beyond the far face | 29-37 cm | 54-64 cm |
Every candidate is judged against this with approach_metrics.py in the deploy sim at robot-like map age. Margins to grow beyond the reference: trail stance >= 10 cm, sole clearance >= 3 cm.

## 2026-11-30 Why goal length 0.9 helps (release pair) - investigation (models/acp/goal_len_investigation/)
- Training goal length: stage-3 goal = vector to the current waypoint / max(dist, 0.2 m) + U(-0.2, 0.2) per-step noise per component. Pass-through waypoints advance on entering the 0.2 m disc, stations after 1 s inside it. So a sustained goal under ~0.95 occurs only in the last 0.2 m before a station (stopping); the noise averages to 1.0. Stations right before a 4x4: beam fields 8 of 347 stations and log corridors 2 of 154 lie within 0.5 m before a face (routes_vs_faces.py; single beams / beam pile not measurable in the local raster copy, their beams are wall boxes there). On the robot the goal is a constant 1.0 (or 0.9) and never "arrives".
- Planner counterfactual (plan_counterfactual.py): the same recorded inputs (proprio history, scans) re-planned with goal 1.0 / 0.9 / 0.8 give the same landings near the face within ~1 cm (closest planned toe 9-15 cm past the face line in both runs); the tracker's actions change by only 0.02-0.04 on average. Goal length is not a "caution switch" in either network.
- Closed loop it changes the gait: goal 1.0 -> step time 0.263 s, pelvis advance 0.169 m per step, 0.61 m/s; goal 0.9 -> 0.246 s, 0.137 m, 0.55 m/s (beams10 runs, 3-14 m). Shorter, quicker steps put the stance before each beam at a different place in the stride; with the planner placing landings by stride rather than by distance to the face, that decides whether a foot ends at the face. The 0.9 run's clean streak (beams 2-7) followed by hits on 8-10 fits a stride phase drifting against the 1.5 m beam spacing; one run per length, so repeats are needed.
- Conclusion: the pair has no learned caution near 4x4s; 0.9 helps through shorter steps, not through a different decision. With a constant goal on the robot, caution must be trained explicitly: penalise any face contact before the crossing swing and a planned or actual last stance within ~15 cm of a face (approach metrics: stance gap, lift-off gap, hit before lift), with routes that cross 4x4s at full goal length 1.0, and let short steps near obstacles pay off.

## 2026-11-30 Deploy-side tricks to make the pair cautious near 4x4s: none works (release, flat, deploy sim, perfect maps)
| Trick | Clean | Trail foot into the face before its lift | Median stance gap lead / trail |
|---|---|---|---|
| constant goal 1.0 (run 3) | 1/10 | 8 | 0.0 / 1.8 cm |
| constant goal 0.9 | 6/10 | 3 | 19.6 / 4.8 cm (stride phase, not caution: investigation above) |
| goal 0.9 within 0.8 m of a step up (planner map) | 0/10 | 9 | 8.1 / 0.7 cm |
| goal 0 for 1 s at 0.8 m (stop) | 0/9 | 6 | 16.2 / 0.2 cm |
| gamepad stick released 1 s at 0.8 m (slow-down burst) | 0/10 | 9 | 4.5 / 1.8 cm |
Conclusion: slowing or pausing before the beam does not change where the trail foot ends up; the pair has no learned caution near 4x4s (planner counterfactual: landings move <= 1 cm with the goal). The cautious approach must be trained at a constant goal of 1.0, judged by the approach metrics. New sim-only options: node --goal-len, --goal-near, --goal-pause; pad --source burst.

## 2026-11-30 Real robot, goal length 0.9 (release pair + fine_y3_last, waist): not a single good step (user)
- Live session 14:15-14:21 robot time, ~20 short walks at a 4x4, ended with the operator e-stop. User: "not a single good step". Consistent with the investigation: 0.9 gives no learned caution, only a shorter stride, and its sim benefit depended on where the stride fell against 1.5 m beam spacing; the robot adds student maps and real dynamics. Recording and black box on the robot (log/video/run_20261130_141518, log/blackbox) for the approach chart.

## 2026-11-30 First scored checkpoint after the restart (s4x4 23,750): the approach is fixed, the landing is now short
- Deploy sim, 3 walks: 0 good / 27 mixed / 2 bad of 29 (23,250: 3/1/26). Face contact before the lift 0.03 per beam for both feet (was 0.00 / 0.83); last stance lead 15.9 cm, trail 21.3 cm (was 11.8 / -1.1); approach 0.31 m/s; approach score +4.2 per beam (was -8.7).
- Chart (scores/023750/walk1/approach.png): both feet lift from 10-25 cm back in high arcs (up to 30 cm). The remaining contacts are on the FAR side: the descending foot scrapes the beam's back face or lands on its far edge (top touch), so crossings grade MIXED. The grader counts a back-face contact as a face hit: to separate near-face (approach) from far-face (landing short).
- s4x4 24,000 (deploy sim): 0 good / 30 mixed / 0 bad; near-face contact 0 / 0; stance 20.8 / 21.4 cm; clearance 7.7 cm; 0.35 m/s; score +13.1; land-short 0.97 / 0.97 per beam = the heel of the swinging foot brushing the beam's far top edge on the way down (chart scores/024000/walk1).

## 2026-11-30 s4x4 25,250 (first checkpoint with swing_brush): 30 of 30 crossings GOOD in the deploy sim
- 3 fixed walks, 10 straight solid 4x4s, perfect maps, strike perturbation on: 30 good / 0 mixed / 0 bad (25,000: 0/30/0; release 4/4/22). No near-face contact, no land-short / heel brush, last stance lead 20.5 / trail 24.6 cm, sole clearance 13.5 cm, approach 0.35 m/s, approach score +14.9 per beam. Chart ~/acp_local_runs/s4x4/scores/025250/walk1/approach.png: every crossing the same high arc (toe up to ~30 cm), both feet clear.
- What it took (all 2026-11-30): solid straight-4x4 training data; approach terms on any foot phase (stance near face, face contact, planned landing, lift-off, clearance); trail-foot fix; adaptive weights to 2x; 0.5 m/s cap; stall / in-place penalties; swing_brush. Not yet tested: the depth student in the loop, the real robot's map age, other obstacle families.
- s4x4 25,250 with the waist student in the loop (deploy sim, 80 ms): fine_y3_last 30/30 GOOD, fine_w3 30/30; release with the same students 3/3/19 of 25 (fell once) and 2/4/24 (models/acp/straight4x4_student_check.md). Candidate copied to ~/acp_robot_candidates/s4x4_025250 (not installed).

## 2026-11-30 Regression check of s4x4 25,250 (straight-4x4-only training): specialised, not a replacement
- ~/acp_robot_candidates/s4x4_025250/regression_check.md. Apparatus /50 (perfect maps) 24 vs release 46 (falls: ramps 11, landing 6, 4x4s 4, stairs 2; 3 stalls); with fine_y3_last 28 vs 42. Turn in place: ~40 deg per 8 s vs 177. Stairs2: 0/7/13 vs 3/4/13. 126-route card clean share: single beams 0.59 vs 0.68, beam fields 0.47 vs 0.75, stairs 0.38 vs 0.60.
- Better: square-on and 20-deg 4x4 card 12/12 clean vs 0/12; angled 4x4s in the deploy sim 16/10/0 vs 3/7/20.
- Reading: the approach terms work (straight 4x4s solved), but training on straight 4x4s alone loses turning, stairs and the apparatus. The usable model has to come from all-routes training with the same terms (node run, now with the straight-4x4 family and swing_brush added).

## 2026-11-30 The straight-4x4 training shuffles low on the flat and throws one huge step at each 4x4
- User (2026-11-30, deploy-sim screenshot of s4x4 with the fine_y3_last student): "we have seen the robot learn to avoid bumping the block - learning in the right direction -- but that is one gigantic step for such a small 4x4".
- Measured (deploy sim, perfect maps, 10 solid 8.9 cm 4x4s, walk 1 of the per-checkpoint score; lowest sole point of each foot):

  | checkpoint | step over the 4x4 peaks at (median) | steps between 4x4s peak at | 4x4 score |
  |---|---|---|---|
  | release s3_v2 23,000 (s4x4 start, ckpt 23,250) | 27 cm | 15.4 cm (normal stepping) | both feet into the face on most beams |
  | s4x4 26,750 | 31 cm | 1.7 cm (shuffle) | 30/30 GOOD |
  | s4x4 28,000 | 28 cm | 1.6 cm (shuffle) | 30/30 GOOD |

  On the true-scale chart the toe front rises to ~33 cm at 28,000 vs ~23 cm on the user's GOOD reference (g0.9 beam 7). The 4x4 is 8.9 cm: 18-22 cm of air under the sole, ~24 cm under the toe.
- Reading: the release already lifted high at the 4x4, but walked into the face first. s4x4 learned to stop 20-25 cm back and lift from there, but it now shuffles with the feet ~1.5 cm off the floor everywhere else, and it still swings as high as before.
- Why (code): approach_terms.clearance = min(c / 5 cm, 1) saturates at 5 cm above the top; face contact costs 88/s and the stance penalty 44/s; nothing charges a too-high swing, so over-lifting is free insurance. The low shuffle between 4x4s is likely a cheap way to keep the stance-near-face and pace terms quiet (not checked yet).
- Proposed (needs the user's yes, new term): a soft penalty on clearance above ~12 cm over the obstacle top, full at ~25 cm (5 cm target kept), tested on the idle 5090 from s4x4 27,000 for 2-3 h; to the node only if 30/30 GOOD holds with < 15 cm over the top. The flat shuffle needs its own check (a minimum swing height on the flat is in the base rewards; look at why it lost).
- Figures: docs/findings/high_step_20261130/
  - user_screenshot_fine_y3_last_deploy_sim.png (the user's frame)
  - shuffle_vs_step.png (foot height along the whole course, release vs 26,750 vs 28,000; script plot_shuffle_vs_step.py)
  - s4x4_28000_approach_true_scale.png (true-scale side chart, 10 beams + GOOD/BAD references)
  - s4x4_25250_beam4_strip.png (side render strip of 25,250, beam 4)

## 2026-11-30 Turn rewards and route curvature (review for the next run; user: "is there any reward to follow requested turns along a curved route other than whether we correctly reach the final destination")
- Routes (goal_tiles_v5s.json, waypoint polylines): most families bend 10-45 deg at most waypoints every 1-2 m (curved enough); logs / stairs_up / stairs_down are 3-waypoint "straight, then a turn at the station" (>45 deg heading change at 82-85 % of waypoints); flat_turns has 30 % bends > 100 deg. s3_all8 gave flat_turns, corridor, blocks 1 % each and 4x4 families 72 %.
- Walking (env.py 782): move2goal (weight 40) is binary: 1 when the velocity toward the CURRENT waypoint is > 0.1 m/s and speed <= v_max. No reward for body heading or yaw rate along a curve; only reaching each waypoint's 0.2 m disc.
- Turning at a station (env.py 783, 99-100): standatgoal (20) needs heading within PSI_TOL = 0.5 rad (29 deg), binary: a turn is "done" 29 deg short. ACP_TURN_LOOK terms (env.py 793-808) reward style only: turn_lead (waist leads, 5), turn_inner (first step inner, 50), turn_alt (each alternating lift-off while heading error > 0.3 rad, 25 per event), turn_drift (-10 x pelvis speed). Nothing pays for heading progress, and turn_alt keeps paying for alternating steps as long as the error stays above 0.3 rad: a slow turn earns more of it (possible reward hack; robot 27,000 turned 0.42 rad/s vs 0.58 for s4x4, not yet checked against this).

## 2026-11-30 Plan for the next run (from release, after the real-robot tests) - PROPOSED, nothing coded or launched yet
Why: real robot, same evening: s4x4 25,250 (straight-4x4 training, giant step in sim) did not step over on the robot; s3_all8 27,000 (all routes, heel-brush penalty) stayed reactive at 4x4s, walked 27 % slower, turned 20-33 % slower with twice the torso tilt, stumbled up stairs and overstepped to the tread edge coming down (docs/SIM_TO_REAL_OBSTACLE_GAP.md). Offline replay of the robot's inputs: the networks barely react to the map (erasing the 4x4 moves the planned landings 1-2 cm).
User decisions recorded in agentic/docs/USER_RULES.md (2026-11-30 late).

Base: release s3_v2 23,000 (node: runs/s3_all8/forked_from_ckpt_023000.pt). None of the s3_all8 / s4x4 / s3_v6* checkpoints.

Kept (evidence behind them):
- solid obstacles in the training data (no height-field ridges)
- strike perturbation (ACP_STRIKE_PERT), strength checked against the real stumbles in the 2026-11-30 black boxes first (user: big enough to recreate real stumbles, not so big it blocks learning to recover)
- approach terms (ACP_APPROACH: stance near face, face contact, planned landing near face, pace near obstacles; lift-off distance, clearance), changed as below; they produced the stop-short in s4x4
- stall / in-place penalties; speed cap 0.5 m/s and the pace term near obstacles
- 8-GPU data-parallel training (ACP_DIST)

Removed:
- swing_brush (heel brush; whole-foot contact > 5 N during swing): goal falls 0.16 -> 0.35-0.49, worse turns and stairs, on the node and the robot
- logs_sq (straight square-on 4x4 routes) and the 4x4 priority in the route mix (s3_all8: 4x4 families 72 %, stairs 15 %, 13 other families 1 % each)
- late maps (ACP_MAP_DELAY): never shown to help (indicative comparison worse; the clean twin result was never recorded)
- buffer zone (ACP_ZONE): pending the user's answer; recommended off (the approach terms cover the same faces; the user suspects it)

New code:
1. Toe-only contact penalties: face / swing obstacle contacts count only the toe-tip collision spheres, never the heel (user: the heel is already past the spot and cannot cause the strike).
2. Obstacle reward capped: lift-off distance and clearance stop paying once the foot is past the obstacle without a toe contact; no penalty for a high step (user: "not a penalty, but dont get extra reward once we are past the obstacle radius without bumping into it").
3. Equal share for every route family; the existing terrain-map routes (extended_v5, all 4x4 angles and setups) are used, no new route family (user).
4. Turns (env.py review above): (a) a continuous reward for the body heading along the path to the next waypoint while walking; (b) at stations a continuous reward for reducing the heading error, done-tolerance PSI_TOL 0.5 -> ~0.17 rad (29 -> ~10 deg); (c) turn_alt pays only when the heading error shrank since the last lift-off (no farming by slow alternating steps).
5. Stairs-down landing term (user: avoid the edge being left, land close to the riser of the step below for full cover), stairs families first, privileged terrain truth in the reward only:
   - landing depth (event at touchdown on a lower tread): heel_gap = heel back point to the riser behind it; reward exp(-(max(0, heel_gap - 3 cm) / 6 cm)^2). Revised 2026-11-30 (user: "we dont need full feet - but we need atleast the heel part on the tread ... stairs have very low space"): the heel / rear sole must be on the tread, the toe MAY overhang the nosing on short treads.
   - rear-foot support (event at touchdown): heel_support = nosing x - heel back x (length of the rear foot on the tread); penalty clip((S_MIN - heel_support) / S_MIN, 0, 1) with S_MIN ~ 10 cm (heel part on the tread; tunable); no penalty for toe overhang by itself
   - heel too far under the nosing above (heel_gap < ~1 cm): counted by the nosing-contact penalty below
   - nosing contact by the swing foot on the tread being left: penalty, HEEL / rear sole included (user, 2026-11-30: the back end of the foot is the concern going down; toe-only stays for approaching faces)
   - adaptive multipliers as the approach terms (0.5x-2x); base weight so a clean descent step earns about what a well-spaced approach step does
6. Scoring per checkpoint (deploy sim, strike perturbation, camera delay): map-use check (erase the obstacle, measure the change in planned landings), angled 4x4s, stairs DOWN (heel gap, toe overhang, nosing contacts; same numbers from robot black boxes), turn in place (rate and tilt), flat speed.

Order: write the code -> 2-3 h local test on the RTX 5090 from release -> 8-GPU run from release only if turning and flat speed stay at the release level, angled 4x4s improve and stair descents land correctly -> robot tests on the user's word.
Open: the zone (recommended off); user's yes on items 1, 2, 4, 5; nosing contact toe-only or heel; the stairs-down placement measurement (agent running) may change item 5.
Interim: s3_all8 continues from ckpt_024750 with swing_brush off (RESTART_BOFF_DONE 2026-11-30 16:08 UTC node) as a placeholder until the from-release run replaces it.

## 2026-11-30 Stairs down: feet land near the edge (s3_all8 27,000 on the real robot; user: "taking too big step that feet almost ends close to the edge instead of in the middle")
User's suspicion: the zone penalty. Wanted going down: keep the foot back from the edge it leaves, land close to the riser of the step below. Scripts, data and figure: `docs/findings/stairs_down_20261130/` (`desc_sim.py`/`d2.py` sim landings, `real_odo.py`/`odo2.py`/`tab.py`/`land.py` black box, `fig.py` -> `descent_landing.png`).
- **What acts on a foot in a descent (code read 2026-11-30).** Not the zone field: `zones.py` `_face` (l.229-241) needs a rise of 4-45 cm ahead along the travel direction; a descent has none, so field, strike (l.345-356, also needs a rising face), strike perturbation and every face-gated approach term (stance_near_face l.425, face_contact l.427-431, planned_near_face l.432-439, pace l.444-446, swing_brush l.490 - also 4x4 families only, LEDGER row 34) read 0. What does act: `track_planned_contact` (env.py l.748, weight 1.5; the foot is pulled to the planner's target, and the planner learned its footholds from the run's own successful episodes - nothing tells it where on a tread to land); `move2goal` (env.py l.49 weight 40, l.782: pays forward speed, favours long steps); `stall` / `in_place` (zones.py l.448-460, approach_terms.py l.127, weight 50 / s, ACP_APPROACH runs only (LEDGER rows 28 / 32); progress over 2 s, not face-gated: penalises short, slow steps anywhere); `stumbling` (env.py l.777, -10) and `side_hit` (env.py l.813, -10, only if ACP_SIDEHIT=1 - not checked on the node): horizontal force on a foot, knee contact - a heel or shin scraping the upper nosing / riser when landing tight to the riser is charged, landing far out is not. There is **no** foothold / tread-centre / edge-margin term for descents and the stairs metric (`stairs_metrics.py`) grades ascending risers only.
- **Deploy sim, stairs2 (true geometry, treads 30 / 28 cm, 24.4 cm foot), first landing on each lower tread** (heel from that tread's riser / toe to its nosing, median; negative = toe overhangs): 23,250 (earliest export) 14.7 / -8.8 cm (n 20); 24,750 14.1 / -8.6 (n 24); 26,500 15.7 / -10.5 (n 25); 26,750 12.2 / -5.9 (n 6, one walk; walk 2 has no recording). Toe at lift-off 11-15 cm past the edge being left (normal heel-off roll). 7-12 of ~30 landings per checkpoint skip a step. No 27,000 or release 23,000 stairs recording exists. So the "land far out" pattern is the same from 23,250 (earliest export) to 26,750; it does not grow over the run.
- **Real robot (black box run_20261130_234515, after the 23:56 re-engage).** Climb ~831-846 s, descent ~859-862.5 s (robot clock). Only estimates: from the 10 cm planner map, risers ~13-14 cm (last ~20 cm), edge spacing ~0.39-0.40 m. Landing position on the tread could not be measured: leg odometry loses the drops (z) and the map's edge estimate moves 2-10 cm between frames and disagrees with the FK foot by up to ~17 cm. Unknown from logs; the video is the better source.
- **Verdict:** the zone penalty is not the cause (proven from the code: the field, strike and approach terms need a rising face ahead, a descent has none; the sim landings are unchanged 23,250 -> 26,750). Likely drivers (not proven): no descent foothold term at all, plus move2goal / stall rewarding long steps and stumbling / side_hit charging riser-side contacts. Fix proposal (not started): a descent landing term in the goal reward (heel within ~3-5 cm of the lower riser, toe not past the nosing; privileged geometry like zones.py) and a descent row in `stairs_metrics.py`.

## 2026-11-30 Next steps decided (user)
1. Local test of the planned reward changes ("Plan for the next run" above) on the RTX 5090 from release 23,000; the 8-GPU node only if they show gains.
2. Proposed by the user: a fresh ACP training from stage 1 with reference motions harvested from the release pair's successful sim walks over every obstacle family (strike perturbation off), filtered for stable contacts, plus the Pico and existing reference sets ("hard to teach the model to unlearn what it already learned over several days"). Design to follow.

## 2026-11-30 (late) What next3 contains vs what the Nebius fresh run will contain (for later reference)
next3 = local RTX 5090 test, stage 3 only, from release s3_v2 23,000 weights, data v5u (~/acp_local_runs/next3; code models/acp/code/acp/next_terms.py, ops/next3_flags.env, LEDGER row 38). It tests the stage-3 reward changes quickly.

In next3 AND planned for the Nebius fresh run:
- Solid map v5u: every tile object (obstacles, walls, rails, posts, bushes, door headers, wedges / ramps / sloped paving) solid with full rotation; 0 dropped objects; wall_slots 373; the realism gate (config/sim_realism.yaml, acp/realism_gate.py) refuses anything else.
- Toe-only contact penalties (ACP_TOE_ONLY).
- Capped obstacle reward: lift-off / clearance paid once, only if no toe contact, nothing extra for height (ACP_APP_CAP).
- Turns: heading along the path while walking (ACP_TURN_HEAD), heading-error reduction at stations with PSI_TOL ~0.17 rad (ACP_TURN_PROG), turn_alt only when the turn progressed (ACP_TURN_ALT_PROG).
- Stairs-down landing term, stairs families only (ACP_DESCENT): heel near the riser, rear-foot (heel part) support on the tread, heel / rear-sole nosing contact penalised; toe overhang allowed.
- Speed band (ACP_SPEED_BAND): full 0.3-0.5 m/s, ~0.5 at 0.6, 0 at 0.7; stability as a multiplier (0.5 + 0.5 s) on progress and goal stand/stop (ACP_STABLE_MULT); 2 s goal-stand cap (ACP_GOAL_STAND_CAP).
- Equal family shares; stepping stones, loose debris, beam pile, gauntlet skipped.
- Strike perturbation on (P 0.4); late maps, buffer zone (stage 0) and swing_brush off.
- Per-checkpoint scoring: straight and angled 4x4s, short blocks (blocks12), stairs up and down (descent section), flat speed / 0.3-0.5 band share / turn rate / tilt, map-use check.

Also for the Nebius run (added 2026-11-30 late, user: "Add it"): route-adaptive sampling ACP_ROUTE_ADAPT=0.3 (env.py 79-81, 498): 30 % of goal-route picks favour routes the robot keeps failing, within its family (weight cap 3x the family mean, back to the floor after 20 failures in a row), on top of equal family shares and the per-family difficulty curriculum. Written into ops/next3_flags.env for the next start; the running next3 was launched without it (kept as is so its reward test stays clean).

NOT in next3, part of the Nebius plan:
1. Fresh start: stage 1 from random weights (no release weights), then stages 2 and 3.
2. Reference set: harvested-motions/reference_all (release walks on all kept-family routes, phase-1 filter, arms fixed) + our Pico sets; finishing: re-harvest of wedges / wedge field / homes / street front on v5u, full-rotation clip props, 0-glitch clip checks.
3. Arm terms (approved 2026-11-30 "go for it, but don't overdo"; being coded behind ACP_ARM_STYLE / ACP_ARM_POSE / ACP_ARM_WALL, together <= ~5 % of the walking reward): AMP-style arm-style reward vs our Pico arm motion; small penalty for arms spread wide or pressed to the body; minor penalty for forearm contact with side walls.
   Coded 2026-11-30 (late), acp/next_terms.py 8-10 + env.py, default off, on in ops/nebius_flags.env; CPU unit tests acp/arm_terms_test.py 28/28 (not run in a simulator yet).
   - ACP_ARM_STYLE (+1 /s): exp(-d^2 / 0.5^2), d^2 = nearest of the 32 Pico steps (arm_style_reference.npz, 708 steps, mirrors included) closest in speed (bins 0.2-0.7 m/s) with the same touchdown foot, at the gait phase from foot contacts (time since touchdown / previous step duration), sum of squared joint errors with shoulder pitch at weight 0.1 (fore-aft swing nearly free: +-0.3 rad keeps 0.93). Paid x move2goal's speed gate, outside waypoint discs. A lookup-table nearest neighbour, not a learned discriminator: no extra network, no extra training loop. A small AMP discriminator would also judge timing over several frames, but is not clearly better here: the library is only 708 steps of one style, and a discriminator brings its own instability (not built).
   - ACP_ARM_POSE (-0.5 /s, per arm min(1, ...), mean of both arms): rad outside the Pico 5-95 % range (arm_pico_ranges.json) + margin, on shoulder roll both ways (spread 0.1, inward; the left / right inward bound is the joint limit), shoulder yaw (0.2) and wrists (0.3), / 0.3 rad; shoulder pitch only behind 0.75 rad (Pico 99th percentile 0.40 + 0.35); forearm (elbow to wrist pitch link) pointing back in the torso frame (from 20 deg, full at 44 deg); forearm / hand touching the torso or pelvis (self-contact > 1 N; the 3 cm test is replaced by contact, no distance query). Pico median and default pose: 0; pitch -0.8 / +0.6 swing: 0; MuJoCo check: no arm-trunk self-contact at the Pico median pose.
   - ACP_ARM_WALL (-0.5 /s): mean over arms of terrain force > 5 N on the elbow link (forearm) or the wrist links (hand).
   - Budget: 1 + 0.5 + 0.5 = 2 /s = 5 % of move2goal (40 /s). Reward-hacking table (per second): (a) standing / stepping in place at an obstacle foot under a walking command: style 0 (speed gate 0), pose 0..-0.5, wall 0..-0.5; (b) climbing it: style 0..+1, same penalties, move2goal up to +40. (a) never pays more than (b).
4. Route-adaptive sampling ACP_ROUTE_ADAPT=0.3: 30 % of goal-route picks favour routes the robot keeps failing, within its family (cap 3x the family mean, back to the floor after 20 failures in a row); on top of equal family shares and the difficulty curriculum. Flags: ops/nebius_flags.env.
5. Pending decision: stiffer contact for solid boxes (solref 0.01, as the height field) in training, eval and config/sim_realism.yaml, so feet do not sink 1 cm into boxes.

6. Gamepad-style training routes (APPROVED 2026-11-30, ACP_PAD_ROUTES, ~25 % of goal envs): pad-like goal ~1 m ahead refreshed every 0.1 s, walk / stop / pad-style turn phases; see docs/SIM_TO_REAL_OBSTACLE_GAP.md "Gamepad command mismatch".

## 2026-12-01 What changed during the fine-tune s3_ft1 (8-GPU), and what the next switch carries (for later reference)
s3_ft1 = stage-3 fine-tune from release s3_v2 23,000 on the Nebius 8x RTX 6000 node, 96,000 envs, launched 2026-12-01 ~04:57 UTC (sections
"2026-12-01 Fine-tune launch" and "8-GPU training" below). It carries everything listed above for the Nebius run except the fresh start,
ramped in over 1,000 iterations (ACP_FT_RAMP, ACP_FT_IT0 23000), with fine-tune limits added for this run only: LR cap, target KL 0.004,
clip 0.1, entropy 0.001, action std capped at the release's, anchor KL 0.1 to the release on reference envs. Changes made while it ran:

**Training (live switches, each from a checkpoint; fallback to the previous code / flags kept each time)**
1. 23,250 - per-route seen maps (route_seen_maps: the planner's map = what the physics stands on, walls at real height; user: "make sure such
   discrepancies don't creep up into training or evals") and the pool contact count over all 10 foot-ring spheres (ACP_POOL_RING=all; user:
   "anything the upper foot spheres touches"). Harvested reference clips take their route's goal-tile storage (props_as_walls; the 40 s/it
   slowdown fix).
2. 27,000 - LR cap 1.25e-5 -> 2.5e-5 (ACP_FT_LR_MAX; the LR had sat at the cap since 23,000 with KL ~0.001 of the 0.004 target; user:
   "increase that learning rate to cut down those bumps").
3. 27,750 - phantom riser fix (data v5z): solid_prims.raster_risers boxes clipped to their source cells + 3 cm (the 72 deg slab at apparatus
   button 3; 59 phantoms within 0.25 m of real-stairs routes, worst 1.6 m); new permanent riser_reach gate in training and eval; two crash
   fixes (planner Recorder slot count ceil(MAXT/2); label cache written atomically). Section "Phantom obstacle boxes from the riser fit".
4. 28,750 - planner archive share 0.5 -> 0.2 (ACP_POOL_ARCH_SHARE; the planner trained mostly on stale archive walks; user: "6 hrs of fine
   tune on 8 gpus without any progress").
Result over ~6 h: success ~0.70, falls ~0.23, contacts per handed walk ~3.0-3.1; approach (stance gap ~0.83, toe on the face before lift
~0.24, swing brush ~0.78) and descent (landing too far ~0.85, heel gap ~0.21, support ~0.22) flat; arms drifted (arm_style 0.28 -> 0.19,
arm_pose 0.014 -> 0.032; the arm terms are ~1.5 % of the walking reward). Official apparatus 40-48 / 50 full runs, 0 bump-free runs in 300,
~26 side hits per run.

**Diagnosis that drives the next switch** (docs/FINDINGS.md "Planner pool admission: strict best-ever ..."): the planner learns only by
imitating successful tracker walks from the pool; admission is strict best-ever (live replay drops ~42 % of new walks; the archive replaces
2-5 % of candidates per rotation, falling 141 -> 42), the archive is full (2.5M samples per rank) so routes keep 1 walk, ~70 % of archived
walks predate 26,000, and the quality score (contacts + 0.2 x instability) ties most walks (65 % have 0 contacts) and ignores how hard a tap
was, landing margins and clearance. So the planner keeps the footholds near the faces and the tracker, which is paid ~0.03 / step for the
plan against ~-0.21 / step for standing near a face, executes them.

**Next switch (user go, 2026-12-01: "that warrants adding our new features and starting training with those"; then narrowed: "lets save time and focus on the planner feedback. because if that doesn't work, all the other changes are useless" -> planner feedback ONLY; the thin-obstacle map, arm weights and beam pile below wait for a later restart)** - every item a flag:
- Planner feedback: (a) admission: a new walk within the noise band of a route's worst kept walk replaces the OLDEST, one newest-walk slot
  per route, archive cap rebalanced, episode age kept through restarts (ACP_POOL_NEWEST and admission flags); (b) quality score v2
  (ACP_POOL_QV2), reward-aligned and measured live: obstacle contacts weighted by severity (light brush ~0.1, cap 1), trips / stumbles,
  stair landings (heel off the tread or margin < 5 cm, descent heel support < 80 %; 0.5 each), crossings with little clearance / stance gap /
  toe on the face / swing brush (0.5 each), giant steps (> 0.40 m and > 1.3 x the walk's median step; 0.25 each), stability, stand at goal,
  work per metre as tie-break; (c) planner targets weighted by how much better a walk scored than its route's mean.
- Thin-obstacle seen height: max over each map cell's footprint (ACP_SEEN_FOOTMAX).
- Arm weights raised so arm_style / arm_pose / arm_wall reach ~5 % of the walking reward.
- Wall-station routes: LEFT OUT of this switch (user 2026-12-01: "not important right now"; official-course failures are not about stopping next to tall structure). Built and switchable (~5 % of goal routes, station 0.25-0.35 m from tall structure, squared up to it, leaving by an in-place turn toward the
  open side).
- Beam pile back in training if its import with the clipped risers passes the gates (user: "i like the beam pile").
Added before the start (user, 2026-12-01): quality v2 parts for stairs going UP (landing on the edge = sole support < 80 %, toe too far
from or < 3 cm from the next riser; +0.5) and for retries (steps with no forward progress or backward near an obstacle / stair, +0.25;
station turns and commanded pad steps excluded), each only if built and tested in time; family pause (homes, street front, tight spots,
corridor at weight 0; 15 families equal; temporary). Metrics (logged, verified from raw sim state): planned vs executed toe-to-face on the
same foot point (the first version compared the planned ANKLE point with the executed TOE: verified against raw sim state: the plan is accurate (median error 1.2 cm) and the tracker lands 0-5 cm closer than planned
(median -0.3 cm); toe to face at touchdown planned 9.7 cm, executed 7.5 cm on the live run, user: "thats what i see in renders"); stair landings, planned and executed: going
down heel tip and toe tip to the landing tread's front edge, going up heel tip to the back edge and toe tip to the next riser, foot yaw and
tread depth (narrow vs long treads give different heel / toe meanings, user), safety shares per direction.
Evidence run in parallel: the same planner change on 4x4 families only, single RTX 6000 node (runs/pqv2_4x4_on), with the metrics checked
against ground truth first (user: "if metrics are not accurate, our results will fall apart"). What should move if it works: side hits and
stumble penalty per official-course run (~26 / ~18), bump-free runs (0 so far), the approach and descent rates above, pool admission per
rotation.

**Started 2026-12-01 19:35 UTC from ckpt 29,500 (code_pqv2, flags_pqv2.env = flags_df.env + planner feedback incl. retries + family pause;
ascent landing part left for the next restart).** First numbers: live replay dropped 1 of 2,043 walks (old run 40-50 %), median walk age 28 its,
8.2 s/it (old 7.6-8.0). New (to raw-check): stairs up, planned toe 0.4 cm from the next riser, 75 % of up-landings unsafe.

**Eval changes made during the run (scores before and after are not directly comparable)**
- Eval perfect map = what the physics stands on (eval/seen_map.py, seen gate); release re-baselined.
- Strike perturbation in the eval read from config/sim_realism.yaml (STRIKE_PERT=config); every checkpoint scored plain and with it.
- Official apparatus built from the organisers' CAD (ours_v2: 4x4 V, 5 x 20.3 cm stairs, landing 1.02 m, floor target regions); the stairs
  scored as a separate number until 99 % on training routes (user). The old 'ours' differed (valve post, 4x4 layout, stairs, landing).
- Solid code frozen per course (riser-clip copy) after a half-edited solid_prims leaked into a score; scorer v4 with a stall guard.
- Route eval without the skipped types (gauntlet, stepping stones, loose debris; only ever in the eval) and +53 held-out 4x4 / stair routes
  (routes_plan_20261201.json).

## 2026-11-30 Planner hindsight quality score (proposal) - nothing coded or launched

User: "When the tracker gives success paths to the planner - is there any way to provide some metric that can help the planner choose
one result vs the other - total contacts with obstacles. The one with the least number of contacts takes precedence over others while
still having better stability?" Clarified the same day: the comparison is **per route only** ("applicable at each route to compare
different walks on the exact same route"; "a minimum score to get into the pool - that will be hard to determine as each route has its
specific obstacle challenges"; "per-family and per-level floor - whatever metric - it has to be per-route only"). So: no absolute
admission threshold, no per-family or per-level floor or quota. Which routes are trained stays with the existing family shares,
curriculum and route-adaptive sampling; the score only decides **which walks of a route** the planner learns from.

### How the planner learns from the tracker today (models/acp/code/acp/)
- Recorder envs: the first `rec_envs` environments record (`train.py:237`); their episodes start in the first 10 % of a clip
  (`env.py:556-557`). `rec.start` stores the source clip (= goal tile = route in stage 3) and the initial goal distance d0
  (`env.py:621-628`, `planner.py:304`). Per control step `rec.observe` stores contacts, body points, root, history, scan, goal
  (`env.py:734-736`, `planner.py:322-337`); stage 3 cuts the goal segment at the first step within 0.2 m of the goal (`env.py:999-1001`,
  `planner.py:318`) and accumulates positive mechanical work sum(relu(tau*qd))*DT (`env.py:1020-1021`, `planner.py:314`).
- Admission (`env.py:1082-1089`): done, not terminated, goal reached (stage 3) or >= 90 % of the clip (stage 2), and no simulator
  fault (`& ~bad`). With `ACP_CLEAN_HINDSIGHT=1` (`env.py:87-91`) also `ep_hits == 0`, where a hit is a foot pushed sideways
  beyond 0.5 x vertical + 20 N or a **knee** contact > 5 N (`env.py:808-810`); hands, elbows and pelvis (bodies 4-8 of
  `data.py:52`) are not tested, so an arm or hip brushing a wall does not stop admission. Logged as `hs_adm` / `hs_clean`
  (`train.py:440`); recorded episodes / successes per family (`planner.py:339-353`, `train.py:599`, `train.py:658`).
- Targets (`planner.py:355-384` -> `label_core`, `planner.py:78-108`): for every recorded step, per body, the position of the next
  contact onset (a contact run of >= MIN_SEG = 10 steps, taken SETTLE = 5 steps after onset) within HORIZON = 75 steps and the foot
  box, in the body-yaw frame; occupancy = such an onset exists. Every contact of an admitted walk becomes a target, good or bad.
- Buffer (stage 3, `TileReplay`, `planner.py:176-268`): partitioned **by tile = route**; capacity shared evenly by the tiles
  present. Quality key q = work / max(0.5, d0) (`planner.py:376`, lower = better, Table S5). `_alloc` (`planner.py:204-223`): a
  tile at its share replaces **its own worst** episode if the new one is better, else the new one is dropped; a tile under its share
  evicts the worst episode of the largest tile.
- Sampling (`planner.py:250-262`, `train.py:532-546`): one draw of 10 x 4,096 per iteration, probability 1 / (types x tiles of the
  type x samples of the tile): uniform over families, over routes of a family, over samples of a route. Within a route every kept
  walk weighs the same (by its sample count). `planner/replay_share/*`, `update_share/*` log it (`train.py:680-688`).
So the per-route structure the user asks for already exists; only the key (work per metre) and the flat within-route weight change.

### The score (per walk, lower = better; compared only with walks of the same route)
Q = C + 0.2 S, ties (|dQ| < 0.25) broken by the paper's work per metre.
- C, contacts (event counts; an event = >= 2 consecutive steps): toe face contacts + heel face contacts (toe-only rules: a face
  contact, a top tap or near-edge scrape, a stair-nosing contact on descent, as the eval and zones grade them) + 2 x strikes / trips
  (zones `strike_pen`, `zones.py:507-534`) + 2 x stumbles not explained by a face contact + **2 x wall / side contacts of any non-foot
  body** (knees, hands, elbows, pelvis: `Fz + Fxy > 5 N` on bodies 2-8; arms already measured for `arm_wall`, `next_terms.py:331`).
- S, stability: p95 |torso roll| / 6 deg + p95 |torso pitch - walk median| / 6 deg + p95 roll/pitch rate / 60 deg/s + worst 1 s
  lateral sway / 4 cm + 4 x share of footholds with poor support (< 3 sole corners within 1.5 cm, straddle > 2 cm) or edge drop
  > 2 cm in the 3 cm ring. Same inputs as `stable_walk` (`next_terms.py:197`) and the harvest foothold rules.
- Not in Q: speed. The 0.3-0.5 m/s band is a reward and command matter; putting it in Q would prefer slow walks per route. Logged
  beside Q only.
Weights: one event = 5 stability units, so contacts dominate, as the user asked ("least number of contacts ... while still having
better stability"). Measured on the harvest (below), the fewest-contact walk of a route is also the more stable one on only 56 % of
routes, so stability is a real second criterion, not a duplicate.

### How to use it (per route only)
- (a) Admission: no absolute threshold. Every successful, fault-free walk is a candidate. Relative guard only: when the route is at
  its share, the walk enters only if Q is lower than the route's current worst kept walk (= today's `_alloc` rule with Q as key).
- (b) Eviction: the route's worst Q first (`_alloc`, unchanged logic). The "route under its share evicts from the largest route"
  branch stays as is (it is about space, not quality).
- (c) Sampling: route totals unchanged (family -> route stays uniform as today, so no family or level is starved or favoured);
  inside a route, episode weight by **rank** r = 0 (best) .. K-1: w = 2^-r normalised per route, then spread over the episode's
  samples. Never weight by absolute Q across routes.
- (d) Per-contact weighting: store a per-step hit flag in the recorder (any C event); `label_core` already knows the onset step of
  each target (`nxt_t`), so a target whose contact had an event within +-0.2 s of its onset gets weight 0.25 in the affordance loss,
  a clean contact 1.0. This keeps a walk's good footholds when one foothold was scuffy.
- `ACP_CLEAN_HINDSIGHT` becomes redundant (it is the absolute "C = 0 only" version; it starves routes where no walk is clean, which
  the user's per-route rule rejects). Keep it off when the score is on.

### Measured on walks we already have (2026-11-30, CPU only, read-only)
Harvest `release_20261130/walk_metrics.pkl` (release pair s3_v2 23,000, training simulator, every route at goal length 0.85 / 0.9 /
(0.95) / 1.0): 18,427 successful walks on 6,844 routes; 6,082 routes have >= 2 walks. Script and per-walk table: scratch only
(`wq_extract.py`, `wq_rank.py`; derived data stays off git).
- Walks on the same route differ: the contact count C differs on 4,295 of 6,082 routes (71 %), Q by >= 1 on 4,073 (67 %); median
  difference best vs worst 4 events. Exceptions: flat_turns 0 / 98 and ext_slopes 23 / 667 (no contacts to tell them apart; S
  alone decides, small spreads), corridor 98 / 240.
- No fixed goal length is "the clean one": the best walk of a route is at 0.85 on 1,881 routes, 0.9 on 1,961, 1.0 on 1,857, 0.95 on
  383. A per-route ranking is needed; a global rule (e.g. always use 0.9) would not do it.
- Wall / side contacts: 10.8 % of walks have a non-foot body contact; on 755 routes one walk has none and another has some.
  Example corridor L9 s2: goal length 1.0 C 0 (no hits), 0.9 C 2 (1 body hit), 0.85 C 32 (16 body hits = brushing the wall); the
  ranking keeps 1.0. Stairs down L9 s5: 1.0 has 4 body hits, 0.85 has 22 body hits + 4 stumbles; ranking keeps 1.0 despite its
  higher torso pitch. Beam pile L7 v1 r2: 0.85 Q 15.7 ... 1.0 Q 69.4 (66 contact events, roll 24 deg p95); ranking keeps 0.85.
- Per family, median Q [p10, p90]: flat_turns 0.88 [0.66, 1.23], corridor 0.90 [0.76, 5.1], ext_slopes 1.98 [1.3, 2.7], stairs
  3.1-5.4, single beams 5.6 [2.3, 13.4], beam fields 8.6 [3.1, 18.7], beam pile 11.8 [4.5, 25.1]. These differ by family because the
  routes differ: exactly why there is no absolute threshold. Top / bottom walks per family are in the scratch table; the bottoms
  are dominated by stumbles + heel face contacts (blocks L7-L8: 12-14 stumbles) or body hits (corridor L9: 9-16).
- Deploy sim, 4x4 crossings (beams10 scene, `models/acp/sim_drive_beams10_20261130/*/approach_metrics.json`), contact part only
  (face hits, hit before lift, top touches, land short; plus 0.2 x stance-gap and clearance shortfall): the user's GOOD reference,
  release g0.9 beam 7, scores 0.36 (no contact, stance 6.5 cm, clearance 4.8 cm) = best of its run and of all 11 runs; the user's BAD
  reference, s3_v6z4 beam 3, scores 7.13 (both feet hit the face before lifting, both touch the top) = worst of its run. Run means:
  release g0.9 2.31 (6 / 10 contact-free) vs s3_v6z4 5.97 (0 / 10). next3 checkpoints 23,250 / 23,500 / 23,750 score 6.1-7.2 /
  6.7-7.1 / 5.8-6.2 per walk (0 contact-free crossings), i.e. closer to the BAD reference than to release g0.9.
So the ranking matches the user's clean vs scuffy judgement on the two reference crossings and separates walks of one route on
two-thirds of the routes.

### Risks and how they are handled
- A route where every walk is scuffy: with relative ranking it still keeps its best walks (no starving; the reason not to use an
  absolute threshold or CLEAN_HINDSIGHT). Per-contact weighting (d) then down-weights its bad footholds only.
- Bias against hard families / levels: none from the score, since it never compares across routes; route and family shares are
  unchanged by construction (check: `replay_share/*` and `update_share/*` must not move when the score is switched on).
- Reward hacking: the score touches only the planner's training data, not the tracker's reward, so the tracker cannot be paid for
  avoiding obstacles. The planner could learn to route footholds around obstacles when the clean walks of a route took a detour; on
  goal routes the goal fixes the path, so the risk is footholds that avoid stepping onto tops where the route needs it (stairs,
  stones). Check: per-family share of on-top / up-step targets in the buffer before vs after; goal success per family must not drop.
- Rank weighting narrows the data per route (best walk 2x the next): with K <= 4 walks per route the effective count stays >= ~1.9.
- Score noise: contact events at 2 steps can flicker; ties within 0.25 fall back to work per metre (the paper's key).

### How to measure that it helps
1. Buffer: per family, mean Q of kept walks relative to the mean Q of all admitted walks of the same routes (should fall), and
   `replay_share` unchanged.
2. Planner targets: edge margin (3 cm ring) and stance gap before a face of the targets the planner outputs on the eval routes
   (`approach_metrics`, harvest foothold metrics on planner targets), before vs after.
3. Deploy sim: face contacts per crossing and contact-free crossings on beams10 / stairs (`approach_metrics.json`, the scores above
   as the baseline: release g0.9 2.31, next3 5.8-7.2), plus apparatus success under `docs/EVAL.md` (must not drop).
4. A/B: same checkpoint, planner-only fine-tune (tracker frozen) with key work/m vs key Q, same iterations.

### Code size and where it plugs in (estimate, ~120 lines + a test)
- `planner.py` Recorder: per-env accumulators next to `work` (contact events, body hits, stability sums / maxima, foothold counts;
  ~35 lines) and a per-step hit flag (n x MAXT bool, ~0.1 MB per 1,000 envs per 1,000 steps); `flush` passes Q instead of
  work / d0 (1 line) and a per-sample clean weight (~10 lines). `label_core` returns the onset step (`nxt_t`) per target (~5 lines).
- `TileReplay`: key Q with work tie-break (no logic change in `_alloc`), store per-episode rank / weight and per-sample clean weight;
  `weights()` multiplies by the within-route rank weight renormalised per route (~30 lines); `planner_loss` takes a sample weight
  (~5 lines).
- `env.py`: feed the recorder from signals already computed each step (zones strike / face events, `Fz` / `Fxy` of bodies 2-8,
  torso roll / pitch / rate and lateral speed used by `stable_walk`; ~20 lines next to `add_work`, `env.py:1020`), switch
  `ACP_HINDSIGHT_Q=1`. Logs: per family mean Q kept vs admitted (~10 lines in `train.py` near `train.py:688`).
- Test: CPU unit test of the within-route ordering and rank weights with synthetic episodes (`s3_rules_test.py` style).
Recommendation: implement as a planner-only switch for the next run (no tracker reward change, so no reward-hacking table is
needed); first A/B it as a planner-only fine-tune from release or next3 and judge on items 1-3.

## 2026-11-30 (late) Planner pool design (route batches + per-route ranking + archive)
Full design in docs/PLANNER_POOL_DESIGN.md: per-route quality score (fewest obstacle / wall contacts, then stability), route batches
with ~10-20 environments per route rotated every 250 iterations, the best 3 walks per route saved to a persistent archive before each
rotation, planner samples from the archive. Proposal; A/B before the Nebius run.

## Gamepad-style training routes (design, 2026-11-30 late, ACP track; for the Nebius run)

**Why.** The deploy-sim flat walk and turn tests drive ACP the way the pad does (deploy/acp/acp_deploy/node.py PadGoal): walking = a unit goal 1 m
ahead, refreshed every step, so the goal never gets closer; turning = goal 0 with a constant bearing b = u x 1.0 rad, re-anchored to the current
yaw every step, so the heading error never shrinks. Training never shows either: route waypoints get closer and stop at stations, and station
turns end when the error reaches 0. Evidence from next3 (data v5u): training flat-family walking speed holds at 0.36-0.38 m/s (share 0.3-0.5 m/s
0.62-0.64 from 23,200 to 24,300) while the deploy-sim flat walk swings from checkpoint to checkpoint, 0.375 / 0.359 / 0.816 m/s at 23,250 / 23,500 /
23,750. next1 and next2 swing the same way (0.88 / 0.89; 0.40 / 0.89 / 0.83). Training turn signals do not get worse: flat_turns success
0.16 -> 0.55, turn_alt raw 0.0014 -> 0.0022, turn_prog flat at ~0.045. Deploy-sim turn L at 23,750: 15 deg in 7 s with no steps, so the robot
refuses to step (release: 412 deg).

**What.** In a share of the goal environments (start at 25 %, flag drawn at reset; families flat_turns, corridor, ext_slopes, plus obstacle
families at levels 0-4), the command is a carrot, not the waypoint:
- Walk phase: the target is the point on the route polyline (goal_wp of the tile, already loaded) at arc length s_proj + L, where s_proj is the
  robot's projection on the polyline and L ~ U(0.8, 1.2) m is held per episode. The target is refreshed every 5 control steps (0.1 s, as the pad),
  its heading is the path tangent, and it is clipped at the route end, where the normal final-goal rules apply (arrival, 2 s stand cap, success).
- Stop phases: with probability 0.3 per episode, 1-3 s of goal 0 mid-route ("stick released"); a stand reward of standatgoal type, capped at 2 s.
- Turn phases: with probability 0.3, 2-6 s of goal 0 with a constant bearing b ~ +-U(0.3, 1.0) rad, re-anchored to the current yaw every step
  (the PadGoal rule), then the heading is held at release as the pad does. Reward: a turn-rate band on the commanded side (1 on 0.4-0.8 rad/s,
  0 at 0 and above 1.2 rad/s; an error that never shrinks has no potential to reward), plus turn_alt (alternating steps); turn_drift stays.
- Same speed band (ACP_SPEED_BAND) on v_to toward the carrot, the same stability multiplier and the same approach / descent / contact terms.

**Where it plugs in.** acp/env.py `_waypoint()` returns (wpt, dist, gxy) for every consumer (observation `goal`, rewards, curriculum), so a
`self.carrot` mask and a `_carrot(p)` helper that overrides wpt / gxy for those envs covers the observation and move2goal with no other change.
Plus: the phase state per env (phase, timer, held bearing) in reset(); the turn-rate term next to TURN_PROG; turning off the replay recorder's
S3_CUT for carrot envs (the carrot is never reached) or recording until the route end; the critic's dist / time features become the remaining
route length / time; in the curriculum, carrot episodes are judged on reaching the route end. A switch ACP_CARROT=share. Pure helpers (projection
on a polyline, arc-length lookup, turn-rate band) in acp/next_terms.py with unit tests.

**Size.** About 150 lines in env.py, 60 in next_terms.py, 80 of tests, a preflight on the release (where each phase fires, reward per second per
phase), and the reward-hacking table. About a day including the preflight. GPU memory: a few (N,)-sized tensors.

**Risks.** (1) The carrot cutting corners at sharp route turns into an obstacle: it stays on the polyline by arc length, but L = 1 m skips a corner
shorter than 1 m; clamp L to the distance to the next station / sharp vertex. (2) A turn-rate reward invites spinning or hopping: band capped at
1.2 rad/s, turn_drift and the stability multiplier stay, and the phase ends on time, not on angle. (3) Fewer ordinary station episodes: keep the
share at 25 % and watch station / flat_turns success. (4) The planner's replay buffer (paper rule: segments cut within 0.2 m of the goal) must
not fill with carrot segments that have no goal; record them only up to the route end. (5) It is ours, not the paper's: log it in the LEDGER and
judge it on the deploy-sim flat and turn tests (speed 0.3-0.5, turn rate >= 0.6 rad/s on both sides, 3 checkpoints in a row) and on the apparatus.
(6) The deploy-sim tests are one walk each, and the checkpoint-to-checkpoint swing is large, so score three walks per test before deciding.

**Coded 2026-11-30 (late), CPU only, not yet trained (ACP_PAD_ROUTES=1, in ops/nebius_flags.env; next3 untouched).** acp/pad_routes.py
(state machine + polyline helpers), env.py blocks between `# PAD>` / `# <PAD` (reset draw, observation = PadGoal's (cos b, sin b, b) /
(0, 0, held error) / (0, 0, b), `_waypoint` override, stop cap, turn terms, no disc advance, time limit + stop / turn time, critic
remaining-route length), planner.py (pad episodes flagged; TileReplay admits them only while pad samples <= 25 %, logged
`planner/replay_pad_*`), next_terms.turn_rate_band (1 on 0.4-0.8 rad/s, 0 at 0 / >= 1.2 / wrong way), weight ACP_PAD_TURN_W 15 /s.
Changes from the design: the bearing is clamped to +-1 rad as PadGoal (the goal is always a unit vector, as the pad's); on bends the look-ahead
shortens (>= 0.3 m) until the straight line to the target stays within 4 cm of the route; stations / > 30 deg vertices clamp it until 0.2 m before.
Tests acp/pad_routes_test.py 24/24 (target on the route and 0.78-1.11 m ahead on an R 3 m bend, robot <= 0.14 m off the route;
R 1.5 m bend <= 0.12 m; 90 deg corner <= 0.10 m; stop: standing 40 /s vs stepping in place 33 /s, walking off 0, nothing after 2 s;
band; replay share 0.24 with 75 % pad offered; with the switch off env.py / planner.py minus the PAD blocks are byte-identical to before).
CPU MuJoCo-Warp smoke, release 23,000, v5u, 19 envs all pad, 600 steps: runs end to end; release under pad driving walks 0.45 m/s,
turns at 0.77 rad/s on the asked side in turn phases (pad_turn 7.8 /s of 15), stop phases pay 23 /s, walk 18 /s; standing still in a
walk phase pays 0 move2goal (target never reached), so no stand-in-place incentive. Scoring: desk_score_next1.sh now runs the flat +
turn test 3 walks (spawn yaw 0 / +10 / -10 deg) and next1/flat_agg.py reports means + sd / min / max (summary keys *_sd, *_min).
Follow-up the same night (coordinator: stepping in place 33 /s vs standing 40 /s was too close): a stop phase pays only with both feet planted
for 0.8 s since the last lift-off (pad_routes.STILL_HOLD; any lift-off zeroes move2goal's at-goal part and standatgoal). Tests 25/25: standing
40 /s, stepping in place 0, slow shuffle 0, walking off 0; CPU smoke: the release's stop phases drop 23 -> 5.7 /s (it keeps stepping at 0.18 m/s).

## 2026-12-01 Fine-tune launch: 40 s/it slowdown from the harvested walks' object storage (fixed), and seen vs physical height

The user chose a stage-3 fine-tune of the release s3_v2 23,000 on the 8-GPU node with all the new features ("last mile fine tuning ...
delicate and minute alterations"). Run s3_ft1, 23,000 -> 31,000, data ft_s3_mix (v5u routes + harvested walks of all 19 families).

### The slowdown
- First 8-rank smoke: about 40 s per iteration (desktop smoke 5 s; the earlier 8-GPU run s3_all8 about 7 s); 8,000 iterations would
  have taken about 90 hours. GPUs were busy (96-99 %), so it was not a stall.
- Node bench, 1 GPU, 12,000 envs: v5u data alone 49,944 env-steps/s (4.3 s per rollout); v5u + harvested walks 7,427 (29.1 s).
- Cause: the same objects were stored two different ways.
  - v5u routes: each route's solids are tile_walls, loaded into the per-world wall slots (373, physics only); heights come from the scan
    raster plus the route's own small box list (at most 27). One cheap grid lookup per point.
  - Harvested walks (export of 2026-11-30): the same objects copied into each clip's own box list, loaded through the per-robot prop
    slots added the same day. The ground-height lookup (`Terrain.height` / `penetration`, used by the height scans, foothold labels,
    planner and stability terms) tests every point against every box slot, and the slot count is set by the busiest clip: 365
    (ref_ext5c_street_front_L9_v0_r8_p1_g90, a raised front yard with debris blocks, a gravel patch of small stones, shrubs and front
    steps; median clip 17, 237 clips over 100). Desktop RTX 5090: 38 ms per height call at 40 slots, 354 ms at 365, several calls per step.
  - Not the cause: the physics step (365 extra parked slots cost MuJoCo Warp only +25 %), the 8 GPUs, or the new reward / pool features.
    Cropping clip boxes to 2-3 m of the path does not help (the boxes really are dense near the path: K stays 312-349).
- Fix (acp/data.py set key `props_as_walls`, set on the harvest sets by ops_g8/fresh/make_cfgs.py): each harvested clip takes its
  manifest route's storage exactly - the route's tile boxes as props (at most 26), its tile_walls in the wall slots. Checked: the
  harvested boxes equal the route's solids (0 cm median difference along routes). A first version that read heights from the raster
  only was wrong: the separate stair tiles (goal_stairs_up / down) keep their steps only in the tile box list.
- Result: node bench 48,856 env-steps/s with the harvested walks (4.4 s per rollout); 8-rank smoke 6.94 s/it. Fine-tune started
  2026-12-01 04:57 UTC (units acp-s3_ft1, acp-export-s3_ft1, acp-ftscore-ft1). Gentle settings: lr 1.25e-5, target_kl 0.004, clip 0.1,
  anchor to the release 0.1, new terms ramped over 30 iterations, planner lr 2.5e-5.
- Lesson: any new data path must store objects the way the routes do, and a 1-GPU bench against the plain v5u cfg belongs in every
  smoke so a 7x step cost is caught before a launch, not after.

### Seen vs physical ground height (found while checking the fix; user: "make sure such discrepancies don't creep up into training or
evals and result in sim to real gap")
- What the policy sees as ground (scan raster + tile boxes) and what the feet stand on (physics raster + tile boxes + tile walls) were
  built separately (tools/import_extended_v5.py). Audit tool models/acp/code/tools/audit_seen_phys.py (a point counts as off when seen
  is more than 3 cm outside the physical heights within one 4 cm cell): current v5u maps 0.33 % of 1.24 M route points off, on 556 of
  5,683 routes; 388 routes have a point over 10 cm, worst 3.6 m (ext5c_stairs_L8_v0_r23). Pre-existing: the release model trained on it.
- One scan raster rebuilt from all physics objects (tools/seen_raster.py) halves it (0.06 %, 194 routes over 10 cm) but cannot be exact,
  because neighbouring routes' solid sets differ where they overlap.
- Decision (user, 2026-12-01: "start now, switch later"): the fine-tune runs on the current maps; exact per-route height maps (each
  route's own physics objects), a launch gate that refuses any route or reference clip over tolerance, and the same check for the eval
  courses are being built in parallel; the run switches to them at a checkpoint once every route passes.
- Open question for the stairs: the stair edges are among the off points, which may play into the real robot landing near the tread
  edge on the way down (a guess until the per-route maps are in and compared).

## 8-GPU training (Nebius 8x RTX 6000 node; fine-tune s3_ft1, 2026-12-01)

### Size and speed
| run | GPUs | envs total | envs per GPU | env-steps per iteration | s per iteration | env-steps/s |
|---|---|---|---|---|---|---|
| s2_v2 / s3_v2 (release, single RTX 6000) | 1 | 36,000 | 36,000 | 864,000 | 12.6 / 14.1 | ~61,000 |
| s3_all8 (first 8-GPU run, 2026-11-29) | 8 | 96,000 | 12,000 | 2,304,000 | ~7-8.4 | ~300,000 |
| s3_ft1 (this fine-tune) | 8 | 96,000 | 12,000 | 2,304,000 | ~7.0 | ~330,000 |

- Why 12,000 per GPU and not 36,000: the GPU's simulation throughput is close to saturated at 12,000 (desktop 5090 ~50,000 env-steps/s
  at 12,000; the RTX 6000 ~61,000 at 36,000 - three times the robots for ~1.5x the throughput). 36,000 per GPU would make each iteration
  ~15-20 s for little more experience per hour; policy updates per hour matter for learning, and a gentle fine-tune wants frequent small
  updates on a large batch (2.3 M steps per iteration, ~2.7x the release's). Memory is not the limit (~28 GB of 96 GB per GPU).
- Half of each GPU's robots walk goal routes (6,000 per GPU), the rest track reference clips. Route batches rotate every 250 iterations
  at ~15 robots per route (planner pool design). 8,000 iterations (23,000 -> 31,000) take ~15-16 h.

### Launch timeline (2026-12-01, UTC)
- 02:45 first smoke: 40 s/it (harvest storage, see the section above). 04:21 prepare with the fix; 04:38 smoke 6.94 s/it.
- 04:57 start (units acp-s3_ft1, acp-export-s3_ft1, acp-ftscore-ft1). First 250 its: goal success 27 % -> 73 %, falls 59 % -> 21 %,
  gamepad-style walks entering the planner pool (37), reward per step 0.39 -> 0.34 (the new penalty terms ramping in over 1,000 iterations: ramp 0.22 at 23,250).
- The smoke's export failed: the closed-loop check (tools/pair_eval.py, 4 episodes per set on the 52-set cfg on the CPU) ran past its
  25 min timeout. Fixed by the agent: 1 episode per set, and a failed check publishes the pair with OBS_CHECK_PAIR_MISSING instead of
  failing the export.
- 05:35 switch at checkpoint 23,250 to exact per-route height maps (cfg route_seen_maps, 5,683 route patches, 736 MB, ~75 s build at
  load) and the user's contact rule for the pool (ACP_POOL_RING=all: any touch of the 10 foot-ring spheres counts). Gate: solid audit 0,
  seen-vs-physics routes off 0, clips off 0. Resumed from latest.pt at 23,250 (lr 1.25e-5), 7.1 s/it. Not waited for the 23,250 export:
  the export has its own copy of the checkpoint, and every step past the last checkpoint is lost at a restart.

### Settings (gentle fine-tune)
lr 1.25e-5 (floor 1e-5; the release ended at 5.06e-5), target KL 0.004, clip 0.1, entropy 0.001, action std capped at the release's
0.222, KL anchor to the release actor on the reference envs (weight 0.1); new terms, pad-route share and strike probability ramp 0 -> 1
over 1,000 iterations (to 24,000; the smoke used a 30-iteration ramp), planner lr 2.5e-5 -> 1e-4 with the ramp; data ft_s3_mix (v5u routes + harvested walks of 19 families, equal family shares) with
route_seen_maps after 23,250.

### Reviewing it in TensorBoard (desktop, http://192.168.1.222:6006; node run synced every 2 min)
| what | filter (tag regex), run | what to look for |
|---|---|---|
| the user's key metric | `KEY`, run ft1_KEY_contacts | contacts per walk handed to the planner (per 25 its) going down within each 250-it route batch (`KEY/route_batch_index`); not comparable across the 23,250 switch (heel / side ring touches count since) |
| run health | `^(iter_s|env_steps_per_s|envs)$` | ~7 s/it, steady; a jump means a slowdown or restart |
| goal routes overall | `^goal/(success|fall|level_mean|waypoint_index_mean)$` | success up, falls down, level up |
| per family | `^goal/success_rate/`, `^goal/fall_rate/`, `^goal/level/` | no family losing ground; weak families named |
| gentleness | `^ft/|^ppo/(kl|lr|action_std)$` | anchor KL small and not climbing, KL near 0.004 or below |
| learning health | `^ppo/` | value loss settling, no spikes |
| planner pool | `^pool/|^planner/(replay_pad|recorded_pad|recorded_successes$|replay_size)` | walks and archive growing, pad walks admitted |
| obstacle approach | `^approach/(rate_|stall_rate|inplace_rate|crossings)` | face-before-lift, stalls, brushes going down |
| stairs down | `^descent/` | heel gap and nosing contacts down, support up |
| speed band | `^speed/` | walking speed in 0.3-0.5 m/s |
| reward terms | `^weighted/goal/`, `^weighted/(track|action|joint|torque|dof)` | which term moves when the reward moves |
| reference clips | `^probe/finish/` | tracking of reference sets not degrading |

### Eval fixed the same way (2026-12-01) and the new baseline
- The apparatus eval's perfect-map scan now comes from its physics objects (eval/seen_map.py) and the harness refuses to score on a
  mismatch. Before: course "ours" had 52 of 1,007 checked points off (worst 1.12 m), stairs_up_L3 / stairs_down_L3 22-24 (worst 2.12 m).
- Release s3_v2 23,000, same 50 seeds: perfect maps 42 -> 26/50; student 42 -> 42; student + noise 46 -> 45. The student (depth camera)
  always saw the real objects, so its score is unchanged; the perfect-map planner now sees a 1.5 m post and a 0.9-1.0 m wall 0.3 m from
  button 3 (waypoint 12) that the old scan left out, and stalls (6) or falls (6) there. These are the numbers the fine-tune is compared to.

## 2026-12-01 Phantom obstacle boxes from the riser fit (eval apparatus and training stairs)
**How it showed up.** The fine-tune's commonest apparatus failure was at button 3: stalls in the corner and falls. Renders of checkpoint
26,500 (seeds 2001, 2007, 2010; eval/out/ft1_026500_button3_renders/) showed the right knee hitting a thin board, 2 cm thick and 0.37 m
high, lying diagonally beside the station: 1,405 N in seed 2007, after which the robot fell back. The board was in the robot's map only
some of the time (planner about 70 % of frames, tracker 25-50 %), because it is thinner than a map cell.

**What it is.** No such part exists. The source CAD (loco-manip-apparatus, model.build()) has open ramp surface at x 5.92-6.06 m. The
box was made by models/acp/code/tools/solid_prims.py raster_risers, which turns step edges in a height raster into solid riser boxes:
- it fitted an edge to the step cells of our valve board's cleat and lever (x 6.13-6.19 m);
- the edge's two ends were 0.04 m and 0.34 m high over 10 cm, and the box was tilted to follow that "slope": atan2(zq - zp, L) = 72 deg;
- the tilt laid the box's height axis nearly flat, so the box swept 0.24 m past its source cells onto the open ramp: a phantom slab.
On our eval apparatus 47 of 287 riser boxes reach more than 5 cm past their source cells and 30 more than 10 cm (worst 0.52 m).

**Training was hit too.** The training-data import (tools/import_extended_v5.py, SOLID_ALL, the 2026-11-29/30 "solid obstacles
everywhere" work) uses the same function for raster-only steps. Audit of the data s3_ft1 trains on
(eval/out/ft1_026500_button3_renders/tools/train_risers_audit.py):

| family | riser boxes | tilt > 30 deg | reach > 10 cm | phantoms within 0.25 m of a route | within 0.5 m |
|---|---|---|---|---|---|
| ext_real_stairs | 6,471 | 267 | 844 | 59 (26 tiles, 160 routes) | 326 |
| ext_slopes | 1,200 | 61 | 60 | 0 | 1 |
| ext_homes | 17 | 0 | 0 | 0 | 0 |

The worst reach 1.0-1.6 m, some across the route itself, mostly at foot and shin height. The per-route seen maps include them, so the
planner saw them too. The other 16 trained families were not built by raster_risers and are clean.

**Why no check caught it.** The solid audit tests only that every raster step is covered by a box; an oversized box still covers its
step. The seen-vs-physical check (seen_phys) passes because the phantom is in both the map and the physics. Nothing tested that a box
stays within the part it was made from.

**What it costs.** Phantom contacts are counted as obstacle bumps and penalised, so the robot was punished for walking normally on
those stairs. It learned to plan around slabs the real stairs do not have (higher lifts, avoided footholds, hesitation), which is a
self-made sim-to-real gap. The pool stored walks shaped around phantoms. Part of the weak real-stairs training score (0.55 -> about 0.48)
may be phantoms rather than stair difficulty. About 2 % of goal routes, but concentrated on the stair skill closest to the official 20 cm
stairs.

**Fix (user, 2026-12-01: "get rid of that red slab artifact", "fix them").**
- Eval, done on the desktop: a top edge steeper than 30 deg gets an upright box on its own cells (MAX_TILT). The button-3 slab is gone
  (0 boxes over 30 deg, gates pass). The release is being re-scored on the fixed course; earlier 'ours' numbers are not directly
  comparable.
- The audit showed MAX_TILT is not enough: it removes only 24 of the 59 near-route phantoms. The rest are tall boxes along sloped
  stringer and spiral edges tilted 30 deg or less.
- Proper fix, in progress (ACP agent): clip every riser box to its source cells + 3 cm; re-import the training tiles into new files;
  rebuild route_seen; a new permanent gate check in training (realism_gate) and eval (solid gate) that refuses any box reaching more
  than 3 cm past its source cells. The current data must fail it and the fixed data pass. Switch as its own restart, on top of the
  learning-rate change, as soon as it is verified.
- The official-CAD apparatus (ours_v2) is built from CAD part boxes rather than raster-fitted risers, and has the same past-source check.

Details: docs/FINDINGS.md, "Phantom obstacle at button 3".

## 2026-12-02 Why the fine-tune did not learn to avoid 4x4 faces: the fine-tune limits (and what the night's planner changes showed)
- Overnight (smpf_1gpu, 31,000 -> 34,500, single RTX 6000) every change was planner-side: per-step marks with bad steps at planner weight 0 (stance clauses only, user: strikes / grazes / trips all count), band (walk-score stance fault < 5 cm), marks on reference and harvested walks (86 % of planner samples had been unmarked), close-stance rule (toe < 5 cm at lift-off zeroes that stance), Part C (planner's 2nd choice at remembered bad spots, then >= 10 cm away). None moved the clean-step numbers: 4x4 walks with no contact 4.7 -> 5.3 %, toe on face 20.5 % both, stairs down/up unsafe 30/38 -> 29/41 %, success 49 -> 51 %. Part C alternatives 50.5 % clean vs 51.1 % top choice.
- Side findings: low clearance (< 3 cm) does not predict bumps (84 vs 83 % contact); the swing-brush counter over-fires (~1/3 ordinary touchdowns, ~1/4 taps); every on-top landing seen (41) was an edge landing.
- Comparison with s4x4 (the local run that learned to stop back and step over, 4/30 -> 30/30 in ~2,000 iterations): same approach terms, but s4x4 trained with LR 1e-4, target KL 0.02, entropy 0.006, no anchor, no std cap; the fine-tune since 2026-12-01 ran LR <= 2.5e-5 (sat at the cap, KL ~0.001), KL 0.004, clip 0.1, entropy 0.001, std capped at the release's, KL anchor 0.1 to the release. The tracker was held at the release, which walks into the faces.
- 2026-12-02 12:04 UTC restart r9 from 34,500 with the limits loosened to s4x4's values (user go), all 4x4 + stair families kept, swing_brush off, Part C off. Detail and rollback rule: docs/FINDINGS.md entry of the same date.

## 2026-12-02 Confirmed: loosening the fine-tune limits made the tracker stop bumping (within ~400 iterations)
- r9 (12:04 UTC from 34,500; LR 1e-4, KL 0.02, entropy 0.006, clip 0.2, no std cap, no anchor): toe on the face before lift-off 0.19-0.21 (flat since 31,000) -> ~0.135; strikes per crossing ~0.32 -> ~0.19; trips ~0.18 -> ~0.155; foot stands where planned (exec minus plan toe gap -2.7 -> -0.8 cm); toe clearance mean 2.5 -> 4.5 cm; stairs-down far landings 0.85 -> 0.72. Running means at ~34,890.
- The behaviour s4x4 learned (stop back, lift over) was blocked in the fine-tune by its own limits, not missing from the reward. User: "this could probably be the biggest mistake so far in the past two days". Full entry: docs/FINDINGS.md (same date, CONFIRMED).

## 2026-12-02 Standing drift: the loosened tracker backs into the 4x4 it just crossed (official course, checkpoint 35,000)
- Official course ours_v2: 47/50 at 34,500 -> 24/50 at 35,000, 18 falls in the 4x4 section. User, from the render: "It stepped fine on the 4x4 but fell after taking back step into it."
- Cause (raw qpos + forward kinematics, seeds 2001 / 2013 / 2024; details in docs/FINDINGS.md, ALERT entry of the same date): at the A2 hold point, 0.227 m past the back 4x4 and facing away from it, the eval commands zero and the planner gives no targets; the 35,000 tracker's pelvis drifts back 0.12-0.22 m in 1-1.5 s with both feet planted, then a catch step lands on the 4x4 behind (0.02-0.09 m past its far face) and the robot tips (62-64 deg). No overshoot, no turn, nothing commands the back step. 34,500 holds still there (<= 0.03 m). Station holds drifting back faster than 0.05 m/s: 22 % at 35,000 vs 1 % at 34,500. 20 s flat stand, zero command: 34,500 -0.02 to -0.10 m; 35,000 up to -0.57 m; 35,500 (r10, entropy halved) -0.12 to +0.03 m. Swapping halves: the tracker is the main cause, the 35,000 planner adds to it. 300-route eval: the 3 falls on 4x4 routes are the same situation (turning in place / holding among 4x4s).
- Why training missed it: stop phases pay a planted stand of 0.8 s capped at 2 s; back-step pad phases target 0.8-1.2 m behind at random times; no episode holds right past a 4x4 facing away; training judges with sampling noise, the eval and the robot use the mean action.
- The tracker's scan reaches 0.2 m behind the pelvis (the planner's 0.8 m). User: a longer backward view "won't be available on real world so it has to learn blind on backward moves and avoid as much as possible."
- Options noted (not done; user: focus on clean 4x4 and stair steps first): a 20 s stand-still check before calling a checkpoint a candidate; penalise pelvis drift in stop phases and the final stand, longer holds, stops right after 4x4 / stair crossings; keep r10's lower action noise.

## 2026-12-02 Strict eval counts across checkpoints, and why the next run (fix31) changes the reward this way
Strict per-step check (eval/strict_clean.py; true foot size; 156 4x4 + stair routes of models/acp_depth/routes_plan_20261202_4x4_stairs.json, perfect maps):

| checkpoint | routes passed | stumble penalty | strictly clean | steps landing on a 4x4 top | steps half off a tread | giant |
|---|---|---|---|---|---|---|
| 31,000 (baseline, tight limits) | 133 | 4.88 | 14 | 297 | 343 | 4 |
| 34,500 (tight limits + planner-side changes) | 138 | 4.47 | 15 | 270 | 324 | 0 |
| 35,000 (r9, loosened) | 134 | 5.69 | 14 | 328 | 518 | 1 |
| 35,500 (r10) | 132 | 6.56 | 12 | 367 | 501 | 1 |
| 36,000 (r10) | 137 | 4.89 | 15 | 375 | 431 | 1 |
| 36,500 (r10) | 128 | 4.37 | 14 | 407 | 385 | 0 |

Reading: after the fine-tune limits were loosened (34,500) the training metrics improved (toe on face 0.205 -> 0.09, strikes per crossing 0.33 -> 0.14) but the strict eval shows the robot partly dodged the faces in bad ways: more steps landing ON 4x4 tops (297 -> 407 vs the baseline) and, on stairs up, the heel hanging off the back of the tread (nosed stairs median up-landing support 99 % -> 67 %; overhang steps 343 -> 385-518). Not one route that crosses a 4x4 is strictly clean at any checkpoint; the baseline itself already lands on tops and overhangs treads.
Why (docs/FINDINGS.md 2026-12-02 entries): the 15 cm near-face terms - stance_near_face (44/s x lambda 2 while a planted toe is within 15 cm of any rise of 4-45 cm, stair risers included), planned_near_face (15 cm) and the lift-off reward (full only for 15-30 cm) - push every foot to stay >= 15 cm from any face. A foot on a 4x4 top has no face ahead (no penalty, lift-off and clearance still paid); a fully supported foot on a 24-30 cm tread has its toe 2-3 cm from the next riser (-33.8 per landing) while a heel overhang pays +6. Under the tight limits the tracker could not follow this pull; loosened, it did. Also the walk score had marked every lift-off under 15 cm as a stance fault when the band rule was off.
What the next run (fix31, from the 31,000 baseline) changes and why (user decisions 2026-12-02, agentic/docs/USER_RULES.md):
- Remove the stand-back pull: stance_near_face, planned_near_face, liftoff_distance and the stance-gap constraint OFF; no step-over bonus (it only existed to counter the pull); planner distance rules (close-stance, band) OFF.
- One simple proximity rule: a training-only PADDED foot ring - toe / heel / side spheres r 2 cm centred on the foot outline, 3 cm above the sole (2 cm beyond the real foot, bottom 1 cm above the sole, obstacles only) - with the existing face-contact / strike / trip penalties and planner weight 0 for strikes and toe on face firing on the padded tips. The robot learns the 2 cm margin by physics; on the real robot the foot is 2 cm smaller, so the margin is conservative. Metrics and evals keep measuring the true foot.
- Stairs up: an up-only tread-support reward (stair_land, new higher tread only); descent terms unchanged.
- Strike perturbation OFF for this run (the padded ring already stops the foot early; a perturbation keyed to the real foot would rarely fire).
- Same balanced learning limits as r10 (LR 1e-4, KL 0.02, entropy 0.003, no anchor) with an action-std ceiling (1.6 x the start's, ~0.35).
- Judged by the strict counts above (top landings, overhang, giant, strictly clean routes) against the 31,000 baseline, not by training metrics alone.
