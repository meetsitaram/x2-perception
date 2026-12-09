# 19 cm slab: clean contacts before the robot goes out (investigation, started 2026-12-05)

**Scope (user, 2026-12-05):** "right now style of walking is of least important.. remove the anchor, let the model lose.. we need those
clean contact points for the slab - that which we can test in real world right away.. lets add a new investigation just for the 19cm
slab. forget about everything else right now."

The slab is the user's single concrete step, 19 cm high (the 3-step set has treads of 25 / 28 / 25 cm). One step up, one step down,
both feet, every time, with no face hit, no edge stance, no recovery step.

## 1. Where we are (all numbers measured 2026-12-05)

**Robot, C_c_a + 32,500 (the 4 Dec set), 21:35 PT session, 4 step-ups:**

| step-up | toe at the slab face (top 19-21 cm) | contact? |
|---|---|---|
| 13.7 s | 15.7 cm | probable: toe stopped dead at the face, 4-5 cm below the top |
| 54.5 s | 22.0 cm | can't tell (may have clipped the lip) |
| 83.1 s | 22.6 cm | no |
| 118.0 s | ~15 cm (map) | likely, user saw a scrape; not provable from the 50 Hz log |

- Both feet stand 16-34 cm from the face before the step-up (raw depth, no odometry); the stepping foot then swings 25-35 cm forward
  and 19+ cm up in one low, slanted arc.
- Step-downs: all 7 put the ankle pitch at its 36 N m limit for up to 0.12 s; foot speed at touchdown 1.3-1.6 m/s; force up to
  2.1 body weights. Step-ups land softly (at most 1.0 body weight, no joint at its limit).
- Not the cause: gains (kp/kd equal training), torque limits in swing, the depth map (student read the step at 19.3-21.0 cm, truth 19),
  sim-to-real (the sim from the same start does the same or worse).

**Sim, same set, block course, 5 runs per start (corrected tool, eval/out/block_step_20261205/face_*.md):**

| start | lead toe at the face | face hits |
|---|---|---|
| from rest 0.05 m | 17.6 cm | 5 / 5 |
| from rest 0.2 m | 14.1 cm | 4 / 5 |
| from rest 0.4 m | 14.5 cm | 5 / 5 |
| from rest 0.7 m | 27 cm | 0 |
| walking from 2 m | 28 cm | 0 |

The 36k / 39k trackers are worse: face hits 3-5 / 5 from 0.4 m, only 18 cm (the lip) from walking starts.

![Toe-tip arcs, side view](../media/toe_arc_side_20261205.png)

*Left: robot (solid real, dashed commanded). Middle: sim C_c_a; orange = from rest 0.4 m (hits the face, rolls up), blue / green =
0.7 m and walking (lifts almost straight up, clears by 8-13 cm). Right: C_or + 36,000 from 0.4 m. Dotted: the target arc.*

**The policy can make the right arc** (walking starts, and every trailing foot clears by 5-13 cm); it chooses the low slanted arc when
it starts slow and close.

## 2. Why training never fixed it

1. **Face hits cost almost nothing in sim.** The sim toe is a 2 cm sphere that rolls up a face (the real toe is a blunt cap that
   catches); the strike event (holds a foot that hits a face) was off in the main run and never covered stairs or blocks.
2. **The anchor froze the tracker.** Every anchored run (main run 33k-39k, the sigma test, s3_ft1, pqv2) kept the action std at
   0.222 for thousands of iterations and sat at a fixed distance (KL 0.19) from 23,000; runs without the anchor moved the std
   0.22 -> 0.29-0.34. The tracker never explored a steep lift from a close stance.
3. **The foothold reward was too lenient** (sigma 1 m: a 25 cm miss kept 94 % of it, weight 1.5 against 40 for reaching the goal).
4. **The planner copies any walk that reached the goal**, bumped ones included (clean-walk filter off); its loss sits flat at 3.1-3.2
   in every stage-3 run.
5. **Near, slow step-ups are rare in training.**

## 3. The swing we want (acceptance targets)

![Now vs target arc](../media/slab_arc_now_vs_ideal_20261205.png)

*Left: the lead foot now (sim, from rest 0.4 m; the robot does the same). Right: the swing to train.*

**Target as a gate, not one path (user, 2026-12-05, drawn over the BONES-SEED arcs):** "we need similar arc, but also depends on
where the toe starts from, the first half of the arc can vary, but they all have to end up above the step a few cm before the stair
starts." BONES-SEED stair climbs (22 clips, X2 retarget, 17 cm rise) do exactly this: the toe is +5 to +15 cm over the top at the face
(median +12 cm), lifting almost straight up. Our policy: -5 to +3 cm.

The user's sketch (orange target arcs from different lift-off distances over the blue BONES-SEED arcs) and the BONES-SEED / Pico arc
plot stay out of the repo (BONES-SEED rule): `~/acp_slab_refs/` on the desktop (slab_target_arcs_user_sketch_20261205.png,
ref_arcs_lead_foot.png, scripts ref_arcs.py / plot_ref.py). The Pico panel is not trusted yet: several fitted step positions put the
toe inside the step.

**The rule, simplest form (user, 2026-12-05):** "we dont care what arc it does, but the toe has to be at a height above the step even
before arriving at the step." Whenever a toe is within 10 cm in front of a step face and not yet over the top, it must be at least
top + 10 cm. No reference arc, no path imitation. Tonight's experiments are only this, so the robot can verify it.

**Step down, the same rule on the heel (user, 2026-12-05):** until the heel (back end of the sole) is 10 cm past the slab edge, it
stays at least top + 10 cm; a miss ends the episode as a failure. **Routes: only onto the slab and off it.**

Step up (lead and trail foot):
- **Gate:** from 10 cm before the face until the toe is over the top, the toe is at least **top + 10 cm** (peak +10 to +15 cm like
  BONES-SEED and the drawn arcs); the first half of the arc, from lift-off to the gate, is free.
- No part of the foot below the top within 10 cm of the face.
- **Landing on top:** whole sole on the slab, heel at least 3 cm past the edge; touchdown speed under 0.5 m/s.
- **Zero face or lip contacts** (sim: exact contact check; robot: no toe stop, no gyro or effort spike).
- From every start: from rest at 0.05 / 0.2 / 0.4 / 0.7 m and walking, square and up to 30 deg off square.

Step down:
- Heel clears the edge by at least 3 cm; touchdown speed under 0.8 m/s (now 1.3-1.6); ankle pitch below 90 % of its limit.

Pass mark before the robot: in sim, **100 / 100 step-ups and step-downs with zero face contacts and all targets above**, over all
starts; then on the robot, 10 / 10 with the same targets read from the log (and a side phone video at the slab).

## 3b. Quality, not success (user, 2026-12-05)

"learning just by a motion 'success' is terrible.. we need quality metrics on top of it if we ever want to go to real world."
Reaching the goal counts for nothing here unless the contacts were clean. The same quality measures are used three ways:

| measure (per step) | tracker reward | planner labels | pass mark |
|---|---|---|---|
| face / lip contact before landing | cost (strike event holds the foot + charge) | walk rejected | 0 |
| toe height in the gate (10 cm before the face until over the top) | cost on the deficit below top + 10 cm | - | >= top + 10 cm (29 cm on the slab) |
| sole support at landing (share of sole over the tread) | cost under 75 %, more under 50 % | walk rejected under 75 % | heel >= 3 cm past the edge |
| touchdown speed | cost over 0.5 m/s up / 0.8 m/s down | - | under 0.5 / 0.8 m/s |
| re-step / recovery step / step-back | cost per event | walk rejected | 0 |
| ankle at its torque limit at landing | logged | - | under 90 % |

Every score report gives these per step, next to success.

## 4. Plan (training test, needs the user's go to launch)

From pair 32,500 (the best near-start arc) unless the user picks 39,000:
1. **No anchor** (ACP_FT_ANCHOR_W 0); walking style is not a goal now.
2. **Realistic face contact:** blunt toe collider like the real cap; strike event on every riser (slab, stairs, 4x4) with release.
3. **Slab-heavy curriculum:** single 19 cm slabs (plus 17-21 cm, +-2 cm, so it keeps spare height), step-ups and step-downs from rest
   0.05-0.7 m and walking, square and angled; most of the episodes.
4. **Foothold reward unchanged** (sigma 1.0, weight 1.5) in the first run; sigma 0.25 is a later variant (user, 2026-12-05).
5. **Planner frozen** (user, 2026-12-05: "for the same contact points that the planner gives, tracker has to learn to make a better and cleaner step.. freeze the planner for the steps on the slab"): the footholds stay as 32,500 gives them; only the tracker learns. Clean / bumped walk counts are logged.
6. **Score** every 500 iterations on the block course (face_contacts tool, all starts) against the section 3 targets.

## 5. Sigma

Share of the foothold reward kept at a given miss:

| miss | 3 cm | 5 cm | 10 cm | 15 cm | 20 cm | 30 cm | 40 cm |
|---|---|---|---|---|---|---|---|
| sigma 1.0 (paper, main run) | 1.00 | 1.00 | 0.99 | 0.98 | 0.96 | 0.91 | 0.85 |
| sigma 0.25 | 0.99 | 0.96 | 0.85 | 0.70 | 0.53 | 0.24 | 0.08 |
| sigma 0.10 (tonight's test) | 0.91 | 0.78 | 0.37 | 0.11 | 0.02 | 0.00 | 0.00 |

Tonight's sigma 0.10 test (anchored, 39,000 -> 39,500): garage stairs 47 / 50 (from 50), re-steps 0.36 -> 0.14, clean walks 13 = 13;
training foothold miss 14.6 -> 14.1 cm (averaged), worst 10 % about 40 cm unchanged. With misses still at 15-40 cm, sigma 0.10 gives
almost no signal (a 20 cm miss pays 2 %, a 40 cm miss 0 %), so the tracker cannot tell "closer" from "far". Recommendation: **0.25** -
it still separates 5 / 10 / 20 cm clearly (0.96 / 0.85 / 0.53) and keeps a gradient out to 40 cm; tighten later once misses are
under 10 cm. The control run (sigma 1.0, same settings) finishes about 4:30 am PT.

## 6. Robot until then

Walk in square from at least 0.7 m, keep walking into the step, hold the stick until both feet are on top plus one step, stop on top
before stepping down. Never start a step-up from a standstill near the face.

Detail: docs/findings/ROBOT_LIVE_C39_20261205.md (Session 3), docs/FINDINGS.md X6-X10.

## Planner footholds (robot C_c_a + 32,500 and C_or + 36,000; sim C_c_a / C39 renders), 2026-12-05
Method (`eval/out/robot_20261205/cca/planfh.py`, output `planfh.csv` in `cca/` and `cor/`; no odometry):
- Planner foot targets come from policy.csv (body-yaw frame; slot 0 = left, 1 = right; valid at occupancy > 0.5). At quiet stand a
  target sits at the FK ankle origin + (5.8, -2.1, -7.6) cm (C_c_a; C_or 7.3 / -2.2 / -7.9), i.e. near the sole centre and bottom. Targets
  are converted to the ankle with that offset; heel = ankle - 7.45 cm, toe = ankle + 15.05 cm.
- The slab's front face comes from the raw depth frame at the same tick, in the same pelvis frame.
- Sim: the rendered runs (`eval/out/block_step_20261205/render_runs/maps`, target world positions, riser at x = 0), same conversion.
Error: about ±2-3 cm (target convention, riser per frame).

**Verdict: as given, the planner's step-up footholds do not support the whole sole.** The planned foot on top straddles the front
edge: its centre lands 0-8 cm past the edge and the heel 4-12 cm short of it (one case 30 cm). The sim shows the same habit (heel 14 cm
short to 4 cm past), so it is the planner, not the robot. Nothing is planned at the face itself on the floor side: the last floor
footholds have the toe 13-26 cm from the face.

| | robot C_c_a (4 step-ups) | robot C_or (2 measurable) | sim C_c_a r0.4 | sim C39 r0.4 / walking |
|---|---|---|---|---|
| (a) planned top foothold, heel past the edge, at lift-off | +3.9, -9.2, -4.5, -32 cm | +4.8, -5.1 | first +4.2 (lead), -0.1 (trail); min -10 | 0 / -14 ; -3 / -12 |
| (a) same, last plan before touchdown | -6.0, -11.8, -29.5, -3.9 | -78 (fall), +8.4 | | |
| planned height above the stance foot (last) | 16, 20, 2, 22 cm | 4, 0 | 20 | 20 |
| (b) last floor foothold (actual stance) toe to the face | 13, 26, 21, 22 cm | 2, 17 | 14 / 8 (planned) | 28 / 12 ; 21 / 3 |
| (d) planned step length at step-up (target - stance ankle) | 10, 10, -11, 22 cm | 9, 54 | | |
| (e) landing miss against the plan at touchdown | 9, 23, 18, 17 cm (x -9, +22, -17, -16) | 7, 45 | | |
| (c) step-down: planned landing, step length | 7, 32, 6 cm | 2-21 cm | | |
| (c) step-down: miss | 51, 36, 52 cm (all short of the plan) | 5-25 cm | | |

- (c) C_c_a step-downs: the planned landing sat 36-52 cm beyond where the foot came down. Either the planner was already aiming at the
  step after, or the foot dropped off the edge early. The far edge (25 cm tread tonight) could not be measured reliably from the raw
  depth (the top's end is mixed with things behind it), so "heel on top" for the trailing foot is not reported.
- On the C_or 0.8 m-deep top the stance foot stood 54-90 cm from the far edge before each step-down, so it was fully supported.

**What this means:** the planner aims the lead foot at the front 5-8 cm of the top. With the toe 22.5 cm ahead of the heel, the foot
can only land fully supported if the tracker overshoots the plan. The slanted swing then also meets the face (see Session 3 arcs in
`ROBOT_LIVE_C39_20261205.md`). Two fixes are testable in sim: the planner edge mask that is already on the card (reject cells with a
height step over 3 cm), and a foothold reward (sole fully on the tread). Both need the reward-hacking table first.

## Watch: step-down landing distance (user, 2026-12-06)

"the step down baseline had some good things that would help better on stairs - the heel comes back close to the stair when it comes
down once crossed the slab. trained one just goes past the slab straight - good for slab, but got to be careful it still has that
behavior when the landing place has limited tread." Heel rear past the edge at landing, p50 / p90: 32,500 12 / 36 cm; arm B 33,000
26 / 37 cm. Next run: add step-downs onto limited treads (3-step descents, the robot starting on the top landing) to the curriculum,
and score whole-sole-on-the-next-tread going down.

## What made arm B learn (open, 2026-12-06)

Arm B went from 97 % to 13 % toe-rule misses in 500 iterations (33,000). It changed several things at once: the toe cost, no
anchor, the blunt toe, the strike event on risers, slab-only near starts, the frozen planner, the foothold cleanup with scripted
footholds, and the 15 cm ceiling. The strike event alone was on in earlier runs (2026-11-30 to 12-02) without this effect (user,
2026-12-06), so it is likely the combination. Leading guess: the frozen planner plus the cleanup give the tracker footholds that a
clean step can reach (the planner aimed the heel 4-12 cm short of the edge), and the toe cost gives the direction. Before the next
main run: ablations with one switch off at a time.

## Step-down: feet half on the lip before stepping off (user, 2026-12-06)

The user's render stills show both feet ending halfway over the far edge before the step-down. Measured on the single step
(toe front past the far edge during the last stance on top, 60 feet each; script in the coordinator's scratchpad, overhang.py):
32,500 p50 +12.7 cm (80 % over the edge); arm B 33,000 p50 +11.1 cm, p90 +17.4 (98 % over the edge, 77 % by more than 5 cm).
Why: the cleanup plans the last top foothold correctly (render re-runs: target centre 16 cm before the edge, so the toe about 4 cm
before it), but the tracker lands about 15 cm past the target (toe +12 to +19 cm over the edge). The foothold reward at sigma 1.0
keeps 98 % of its value at a 15 cm miss, so nothing pulls it back. A foot already aimed at the floor landing can also touch down
on the lip on the way. Fix candidates (next run): sigma 0.25 (the deferred variant) and a sole-support cost on tops (share of the
sole over the top under 75 %).

### Existing sole-support terms (checked 2026-12-06 in M_main and in both live slab19 processes)

| term | what it does | on in M_main / slab19 | acts on the slab? |
|---|---|---|---|
| desc_land (ACP_DESCENT, reward 8 per landing) | step-down landing: rewards the heel landing within 3 cm of the riser behind (1/e at 9 cm) | on / on | no: DESC_FAMS = stairs families only |
| desc_support (ACP_DESCENT, cost 8 per landing) | step-down landing: cost when less than 10 cm of the rear foot is on the landing tread (heel to the nosing ahead) | on / on | no: stairs only; 10 cm of a 24 cm foot allows a 14 cm overhang anyway |
| desc_nosing (cost 80) | heel force on a nosing while stepping down | on / on | no: stairs only |
| stair_land (ACP_PQ3_STAIR_LAND, reward 8) | first settled landing on each new tread, value = sole support (0 at <= 80 %, full at >= 90 %) | on, up only / on, up only | no: stairs families only, step-ups only |
| top_edge (ACP_FIX_TOP_EDGE_W) | cost per edge landing on a 4x4 / log / block top | off (W 0) / off | - |
| ACP_PQ3_SUP_DOWN 0.75 | planner-label rule (bad foothold under 75 % support going down) | on / on | no effect: planner frozen |

So no support term acts on the slab or the 3-step blocks in this run, and none covers the last stance on a top before stepping off.
desc_land is the term behind the baseline's step-down landing close to the riser that the user liked.

## Arm B peaked at 34,000, then regressed (2026-12-06)

Lead / trail toe over the top at the face line (FK on the scorer's trajectories, 5 runs per start):
- 34,000: +9 to +13 cm from 0.02-0.05 m, +12 to +19 cm from 0.2-0.95 m. Toe rule 0/40 fails, 0 face / lip contacts, 30/30.
- 34,500: about 0 to -12 cm from 0.4 m, +1 to +4 from 0.7-0.95 m. Scored: toe fails 80 %, face 0.28 per step-up, 1 fall.
- 35,000: about -15 cm from 0.95 m, -10 from 0.4 m. Toe fails 82 %, face 0.25.

Best checkpoint: B 34,000. slab19C starts from it. Keep every pair and pick the best, not the last; the alarm fires on a drop of more than 5 cm.
Cause not known yet. Candidates: training noise with the deficit cost; the near-face floor-step bug in B's toe gate; the ceiling or overlift cost pulling the peak down.

### Why it "got worse" (first diagnosis, 2026-12-06 ~08:10 PT)

Training metrics of arm B were flat from 33,500 to 35,000: toe at the face p50 +9.9 to +10.7 cm, success 0.88-0.92, LR 3.3-3.7e-5,
KL about 0.014, std 0.272 -> 0.282, overlift cost about 0.05 per swing. There is no sign of a training collapse. With the corrected
planned-swing count (slab19C's first 20 iterations, the same weights as B 34,000), 55 % of step-up swings still miss the toe rule
in training, with the toe at the face p10 -8.6 cm. So B never learned the rule consistently. The narrow scorer (deterministic policy,
6 fixed square starts, 5 near-identical seeds) caught 34,000 in a good mode and 34,500 / 35,000 in a bad one: one mode per start
distance, flipping between checkpoints. Not a training regression, but a policy that is only half-way there, scored too narrowly.
Next: the broad eval (100 random starts x yaw x height, deterministic and noisy, CIs) becomes the primary score.

## Consistency (broad eval, 2026-12-06)

Eval (eval monitor; `models/acp/runs_code/slab19_1gpu/scorer/broad.py`, `broad_analyze.py`, `broad_one.sh`): the single step, 100
episodes per checkpoint, the same 100 starts for every checkpoint: placed toe distance uniform 0.02-0.95 m, yaw uniform +-30 deg
(heading line through the face centre; step 2.4 m wide so a 30 deg walk cannot leave by a side), step height uniform 17-21 cm
(5 mm steps). Planner + foothold_clean + tracker, deploy PadGoal stick (1.5 s centred, then full forward), CPU. Run twice:
deterministic (mean action) and noisy (mean + policy std x N(0,1) per policy step from goal-on, std from the pair's own checkpoint,
about 0.27). Toe point = collision front of the toe sphere. Planned step-up = an up swing whose cleaned planner target at lift-off
is on the top; lift-offs inside the 10 cm zone are judged at the face line. Every swing from t = 0 is judged (the narrow scorer
starts at goal-on and so never saw B 34,000 step up during the stand from 0.02 / 0.05 m: render agent, same day).
CIs: 95 % bootstrap over episodes (Wilson when there are no misses). Files: `eval/out/slab19_broad/compare_B.md`, `toe_rule_B.png`,
per checkpoint `<ckpt>_{det,noisy}.{md,json}` with the breakdowns by start distance, |yaw| and height.

| checkpoint | toe misses / planned step-ups, det (95 % CI) | noisy | face / lip per step-up (det) | heel misses / step-downs (det) | first stance on top, median | uncommanded motion (stick centred) | success, falls |
|---|---|---|---|---|---|---|---|
| 32,500 | 172/195 = 88 % (83-92) | 168/193 = 87 % (83-91) | 0.10 / 0.09 | 187/187 | 2.0 s | 0/100 | 100/100, 0 |
| B 33,500 | 115/201 = 57 % (48-66) | 130/207 = 63 % (54-71) | 0.26 / 0.17 | 186/189 | 2.5 s | 95/100 (lift-off 17) | 100/100, 0 |
| B 34,000 | 2/198 = 1 % (0-3) | 5/198 = 3 % (0-6) | 0.00 / 0.01 | 131/200 | 4.9 s | 100/100 (lift-off 89, pelvis p90 43 cm) | 100/100, 0 |
| B 34,500 | 140/205 = 68 % (60-75) | 146/207 = 71 % (63-78) | 0.38 / 0.17 | 149/180 | 2.0 s | 88/100 (lift-off 1) | 100/100, 0 |
| B 35,000 | 138/199 = 69 % (61-77) | 141/201 = 70 % (61-78) | 0.21 / 0.18 | 151/195 | 1.8 s | 74/100 (lift-off 2) | 100/100, 0 |

- **34,000 is not a lucky mode of the narrow course.** Over 100 random approaches it keeps the toe rule on 99 % of planned
  step-ups (97 % with training-level action noise), in every start bucket (worst: 2/32 under 0.2 m) and every yaw bucket; the
  toe at the face p10 is +12.8 cm against -0.6 to -0.8 cm for its neighbours. The neighbours miss 57-71 % everywhere but the
  nearest starts. With the raw planner (no cleanup) the split is the same (34,000 4/199, 34,500 142/201), so the cleanup is not why.
- **But 34,000 buys it with motion nobody asked for and half the speed.** With the stick centred for 1.5 s it lifted a foot in
  89 of 100 episodes and moved the pelvis up to 43 cm (p90), mostly backing away from the step, and from 0.02-0.05 m it stepped
  onto the slab before the stick moved (2 episodes here; every near start in the narrow course). Its first stance on top comes
  at 4.9 s median against about 2 s for every other checkpoint, the step-down at 9.2 s against 5.2-5.8 s. On the robot an
  uncommanded step onto the slab is a safety fault; 34,000 should not go to the robot as is. 33,500-35,000 also drift (74-95 %
  of episodes move the pelvis over 5 cm) but rarely lift a foot; 32,500 stands still (0/100).
- **Why training saw 55 % misses with these weights (open, hypothesis):** training commands a speed and penalises not tracking
  it, so the slow, back-off-and-retry approach that keeps the toe high in the eval is not what the policy does under training
  commands. Check: the broad eval with the deploy stick scaled to training's command speeds.
- **The heel rule is not learned by any checkpoint** (66-100 % of step-downs miss it).
- Narrow course faults found on the way: its starts are not what they say for B (34,000 r0.02 / r0.05 start on top, r0.7 / r0.95
  back off to 0.83 / 1.08 m during the stand), and swings before goal-on are never judged.

Primary score for slab19C from now on: `broad_C.sh` runs on every new pair in the slab19-scorer loop and writes
`eval/out/slab19C/primary_<it>.md` (broad det + noisy first, with B 34,000 and 32,500 reference rows, then the narrow table as
secondary) and `compare_C.md` / `toe_rule_C.png`.

## Plots so far (2026-12-06)

Single 19 cm slab, planner + cleanup, MuJoCo eval. Top row of each sheet: the leading toe on the step-up. Bottom row: the heel of the first foot down on the step-down. The shaded band is the 10 cm zone in front of the face; the dashed lines are the floor (top + 10 cm) and the ceiling (top + 15 cm); red X = face or lip contact. Narrow scorer: 6 fixed square starts, 5 runs each.

**Start, 32,500** (toe rule fails 97 %, face hits 0.21 per step-up, heel rule fails 100 %):

![32,500](../media/slab19/arc_32500_start.png)

**Arm B 33,000** (toe rule fails 13 %, face hits 0):

![B 33,000](../media/slab19/arc_B33000.png)

**Arm B 34,000**, the best step-ups: toe rule 0 / 40 and no contacts on the narrow scorer; 1 % misses on the broad eval. But it backs away for a run-up, leans back and walks with a zero goal (X13). Step-downs land the heel 29 cm out.

![B 34,000](../media/slab19/arc_B34000.png)

**slab19C 34,500** (support and step-down terms added; less backing away): near-start step-ups fail again (toe misses 30 % on the broad eval), the stance before stepping off is better, the step-down is still far out.

![C 34,500](../media/slab19/arc_C34500.png)

**Broad eval** (100 random approaches per checkpoint, 95 % CI): toe-rule misses by checkpoint. 34,000's dip is real, but it comes from the run-up trick.

![toe rule over checkpoints](../media/slab19/broad_toe_rule_B.png)

Side-view renders and the NIST spectator clips stay out of the repo (NIST geometry; eval/out is git-ignored). Baseline arcs per obstacle (4x4, slab, block stairs, garage stairs) and the slab19D checkpoints follow here as they come in.

## Baseline arcs per obstacle, before slab19D (2026-12-06)

Deterministic, planner + cleanup, perfect maps. Panels: 4x4, slab up / down, block stairs first step up / down, garage stairs (18 cm) first step up / last step down. Numbers under each panel. Table: eval/out/slab19D/arcs_baseline/baseline.md. The same sheet is made for every slab19D checkpoint (eval/out/slab19D/arcs/).

| obstacle | 32,500: toe at face p50, rule misses, contacts / step, unsafe | B 34,000: same |
|---|---|---|
| 4x4 | +5.6 cm, 26/33, 0.85, 4/33 | -0.4 cm, 25/25, 1.38, 13/26 |
| slab up | +7.4, 114/129, 0.22, 5/134 | +14.7, 1/134, 0.01, 0/136 |
| slab down (heel past edge p50) | +4.8 cm, 57/57 heel misses | +21.3 cm, 63/97 |
| block stairs first up | +9.8, 57/78, 0.05, 1/80 | +17.8, 1/80, 0.16, 0/80 |
| block stairs first down | heel +3.7 cm past, support p50 83 %, 4/54 unsafe | heel +20.8 cm past, support p50 25 %, **15/18 unsafe**; 24/40 fell off the back of the top landing |
| garage first up | +4.6, 32/37, 0.18, 0/38 | +19.6, 0/40, 0.28, 0/40 |
| garage last down | heel +12.0 cm past | heel +31.4 cm past |

![32,500 per obstacle](../media/slab19/baseline_obstacles_32500.png)

![B 34,000 per obstacle](../media/slab19/baseline_obstacles_B34000.png)

## Why C "degraded" on the broad eval while its training improved (eval monitor, 2026-12-06)

Verdict: not a training regression. The broad eval scores the policy in a situation slab training never contains, so its result there is
an untrained extrapolation that flips between neighbouring checkpoints (B 57 -> 1 -> 68 %, C 30 -> 92 %) while the trained behaviour moves
slowly and in the right direction. Not confirmed yet by a matched eval (below).
- The mismatch is the goal input, not the geometry. Start distance (training 60 % U(0.02, 0.95) + 40 % U(0.02, 0.30) m), yaw (+-30 deg at
  level 9; every slab episode is level 9) and height (17-21 cm) match the eval. But training slab episodes use a fixed station on the top,
  goal on from t = 0; the eval uses deploy PadGoal: 1.5 s goal (0, 0) next to the face, then a goal 1 m ahead that never arrives. Pad
  routes in B and C cover levels 0-4 only (`pad_routes.py` LEVEL_MAX 4), so no slab episode ever had a pad goal or a stand
  (`weighted/goal/dbg_pad*` 0 throughout). The eval's slice of training episodes is empty, so it cannot be checked in the training logs.
- Per lift-off bucket the eval is far from training at the same weights: C 35,000 lift-off 5-15 cm 89/91 misses in the eval against
  0.22 in training; B 34,000 7/63 against 0.38. Training per bucket (C, 34,000 -> 35,000): <5 cm 0.36 -> 0.18, 5-15 0.39 -> 0.22,
  15-30 0.41 -> 0.21, 30-45 0.67 -> 0.40; 35,250-35,500 flat (0.29-0.32 overall).
- (b) reward conflict: not seen. 34,000 -> 35,500 every cost the policy pays shrinks together (weighted slab_gate -0.013 -> -0.009,
  top_support -0.036 -> -0.010, in_place -0.0032 -> -0.0017), move2goal 0.58 -> 0.65, slab success 0.93 -> 0.97 (34,000 window 0.68 is
  the start transient). No term was traded for another.
- (c) mean vs noise: not it. Det and noisy rows agree within the CI at every checkpoint (C 35,000 92 vs 93 %, B 34,000 1 vs 3 %).
- (d) instability: not seen. LR 5.7e-5 -> 4.7e-5, KL 0.014 (at target), std 0.277 -> 0.285, no collapse; B the same (LR 3.5e-5).
- B 34,000's 1 % came from what it did during the eval's stand: it backed off (pelvis p90 43 cm, lift-off in 89/100) and lifted from
  15-30 cm with a run-up (140 of 207 judged step-ups, first lift-off 6.2 s median). C's zero-goal-motion and support costs removed the
  back-off (lift-off during the stand 89 -> 10 -> 2 / 100) and the run-up went with it; under a constant 1 m goal C 35,000 steps up
  from where it stands (lift-off 3.2 s) and misses.
- Training itself is only half-way: 27-32 % of planned step-ups still miss the toe rule at C 35,000-35,500 (toe at the face p10 +6-7 cm).
  A bimodal policy scored out of distribution is exactly what flips.

slab19D: its pad routes on every family and level (`ACP_PAD_SHARE` 0.35, `LEVEL_MAX` 9, 40 % start stops, 40 % stops next to a face)
put the eval's situation into training, which addresses the cause. Nothing in D catches a flip: no regression alarm in `scorer_D/`,
no best-checkpoint pick, pairs every 500 (B flipped inside 500), no anchor, no EMA. Add: (1) `slab/*` logged separately for pad-goal and
start-stop slab episodes, so the training curve covers the eval's slice; (2) the regression alarm and a best-pair pick on the broad det
toe-miss rate (CI-separated), scoring every 250; (3) next run: an EMA tracker exported beside the raw one. A lower LR is not indicated
(KL sits at target). Confirming test (CPU, eval lock): broad eval of B 34,000 / B 34,500 / C 35,000 with the training goal (station on
the top, goal on at t = 0, no stand); if the three land near training's 20-50 % the cause is confirmed.

### Confirmed: the 1.5 s centred-stick stand is the cause (eval monitor, 2026-12-06 ~19:40 UTC)

Same 100 approaches, same planner + cleanup, CPU, eval lock. Toe-rule misses / planned step-ups, det (noisy):

| checkpoint | deploy pad, 1.5 s stand (primary) | pad goal, no stand | training goal (station on top, goal on at t = 0, no stand) | training, slab19 gate_fail_share (window) |
|---|---|---|---|---|
| B 34,000 | 2/198 = 1 % (3 %) | - | 0/199 = 0 % (4/200 = 2 %) | 0.51 |
| B 34,500 | 140/205 = 68 % (71 %) | 1/200 = 0 % | 1/200 = 0 % (3/200 = 2 %) | 0.49 |
| C 35,000 | 169/183 = 92 % (93 %) | 0/199 = 0 % | 0/200 = 0 % (0/200 = 0 %) | 0.27 |

Taking the stand away alone removes every regression. The goal form (pad 1 m carrot or training station) makes no difference. The
policies never had a zero goal on the slab in training (slab tiles are level 9, pad routes are levels 0-4), and what each checkpoint
does after 1.5 s of standing next to the face is untrained and flips between checkpoints. The stand is also how the robot starts
(stick centred), so the primary score stays with the stand; the no-stand row is a diagnostic. C 35,000 with no stand: heel misses
85 % det, top toe -5.9 cm past the edge p50 (it steps off from further back than B). Eval code: opt-in `BST_GOAL=station`,
`BST_T_ON=0` in `eval/tools/block_step_test.py` (defaults unchanged); results `eval/out/slab19_station/`, `eval/out/slab19_padnostand/`.
slab19D's start stops (40 % of pad episodes, every level) train exactly this situation; its broad eval should be read with the stand.

## slab19D on 8 GPUs: stairs arcs at 35,250 (2026-12-06)
Run slab19D_8gpu (acp8, 96,000 envs, planner frozen, NIST r3 data), from C 34,500. Perfect maps, deterministic, planner + foothold_clean + tracker. Scores per checkpoint: eval/out/slab19D/primary_<it>.md.

![D 35,250 arcs, all obstacles](../media/slab19/arcs_D35250.png)

- Slab step-up is clean: 0.04 face / lip contacts per step, peak p50 +12 cm over the top. Toe rule misses fall each checkpoint: 86 % (34,750), 55 % (35,000), 36 % (35,250); B 34,000 was 1 %.
- Stairs: the "skipped a tread" count on this sheet is a mislabel (fixed in arcs_D.py after this sheet was drawn). It counted the second foot's floor-to-tread-2 swing of a normal step-over-step climb. Every tread gets a foot, up and down, on block and garage stairs (finding X20). Real descent skips existed only in B 34,000 (23/40) and C 34,500 (2/40); slab19D removed them.
- Garage stairs up and down rendered clean (user: "clean walk. amazing", "garage stairs down looks so clean"). Nose clearance, lowest / median: up +2.7 / +6.7 cm (toe), down +1.3 / +6.7 cm (heel).
- 4x4: still scrapes (1.16 contacts per step). Cause found: the toe gate exempts swings that start at the face, and contact is free. Fix in slab19E.

![D 35,250 descents, three steps, both feet](../media/slab19/arcs_D35250_descents_3steps.png)

- Descents are plain step-over-step (blue left, red right): one foot to the middle tread, the other from the top tread to the floor. No double-stair artifacts (user: "the stairs down arcs look clean").
- Heel over the middle tread's nose, p10 / p50: 8.2 / 9.3 cm (garage), 8.8 / 11.1 cm (block). Over the bottom nose: 4.1 / 4.8 cm (garage), 7.5 / 8.9 cm (block).
- Open item: the heel overshoots the bottom step by 9-18 cm, pulls back 10-17 cm, and lands against the bottom riser (garage 15/20, block 14/40). These are the descent face contacts: a scuff, not a fall risk.
- NIST open-riser stairs (the crucial ones): panels with open treads and the overhang drawn are being made. Sim stats at 35,250: the climb succeeds, but the toe goes up to 3.5 cm under the next tread's nose, which breaks the user's rule. slab19E adds the fix: support excludes the overhang, a toe-under-nose penalty, and footholds 2 cm behind the next nose.

### NIST open stairs at 35,250 (2026-12-06; plot kept local because it shows NIST geometry: eval/out/slab19D/arcs/arcs_35250_v2.png)
- 24/24 climbs and 21/21 descents on the flight reach the goal; 0 board-front or underside contacts (245 up, 235 down swings). Nose clearance up p10 / p50 5.0 / 9.7 cm, down 3.9 / 9.6 cm.
- Toe past the next nose at touchdown: 28 % of landings (27/96), nearly all on tread 2 (24/24, the floor-to-tread-2 swing, toe +1.3 cm p50).
- Geometry limit: foot 24.4 cm toe to heel vs 23.5 cm run (nose to nose), so a foot cannot sit fully on a tread without either the toe under the next nose or the heel ~1 cm over its own nose. Treads 1 / 3 / 4 already land heel-over (-1 to -3 cm), toe 1-2 cm short of the next nose.
- Descents: the heel hangs off the back of the board into the open riser on tread 3 (p50 1.8 cm) and tread 4 (p50 4.2 cm); in the CAD, tread 4 is only 2 boards (17.8 cm deep) with a 6 cm gap - to be checked against the real apparatus.

## Real-world issue never seen in sim: garage descent slip (robot, 2026-12-07)
Pair on the robot: S4 student + slab19D_8gpu 36,000, garage stairs, gamepad. Blackbox run_20261207_230049, synced to the phone clip within ±0.06 s. Detail: eval/out/robot_20261207/slip_analysis.md. The stitched video stays local because people are visible.

**What happened:** on the first step down, the stance (right) foot slid off the tread nose.
- **The late step:** the robot stood 7–8 s at the top of the flight with the stick forward. The planner kept its targets on the landing until the edge was about 0.2 m away, then pulled the first step-down target back mid-swing, from 0.45–0.50 m to 0.20 m.
- **The landing:** the right foot landed heel-at-nosing and rolled 21–23° onto its outer edge.
- **No support:** ankle pitch torque was about 0 on both legs for about 0.25 s (clip 1.49–1.77 s). In the same window the left ankle went from 20–38 N·m to about 0, and the right ankle took 17–38 N·m again only from 1.81 s. Pelvis roll went 4 → 20° at up to 2.8 rad/s; both feet are visibly in the air.
- **Recovery:** a wide catch step (right foot 0.23 m outboard) and the operator's hand.
- **The map was right:** the student read the edge within 2.6 cm of the raw depth.
- **Pattern:** all three descents that day stalled 7–8 s at the top and rolled 16–20° (climbs 7–15°).

**Why sim never showed it:** 568 sim trials (eval/out/slab19D/stepdown_stall.md) had 0 refusals at the top, 0 falls, no slide over 5 cm, and both feet slipping together in only 1/284 trials. Sim does show the precursor: with the student's maps, 8–15 % of garage-down landings have less than 75 % of the sole on the tread, against about 3.5 % with teacher maps.

**Measurement lessons:**
1. Foot heights from joint angles are relative to the other foot, so they cannot show both feet dropping together. Use ankle torque (or contact estimates) for support.
2. The blackbox IMU log has orientation, rates and the gravity direction, but no accelerometer. Log linear acceleration on the robot (needs the user's OK).
3. The scorer's toe_over_next judged landings against the wrong edge, so step-over-step floor landings read +20 cm. Fixed 2026-12-07 to judge the tread under the heel. P2 36,750 garage down: old p50 +19.9 cm / 56 % over; fixed p50 −5.9 cm, 12 % more than 8 cm over.

**Fix in progress** (user-approved 2026-12-07), for a later restart:
- a support cost on descents: most of the sole on the tread, with a margin back from the nose;
- a stall cost at the top of descents, with descent episodes started at the edge.

Both are built and tested on node acp before any run uses them.

## Newly found issue: walls never went fully into the planner height maps (2026-12-07)
The planner and its wall terms work from height maps. Walls, fences and furniture were never carried into those maps completely or consistently:

| Map | Walls |
|---|---|
| Training "perfect" map (ext_app_nist, 4 cm cells) | Only walls wide enough to fill a cell. Thin boards drop out, e.g. the 1.2 cm cardboard end panel at B1: training map 0.18 m where the truth is 0.79 m. |
| Eval teacher map (r3_scan_20mm) | None at all: it is the walk raster without walls (the B1 counter reads 0.49 m, the panel 0.19 m) |
| Raised boards (fence rails, frame boards; 338 of the 432 NIST r3 solids) | Left out of the wall set by the coordinator's own filter (bottom < 0.3 m) until 2026-12-07 |
| S4 depth student (robot) | Labels include walls, but its output shows most thin walls and fence rails as floor: 194 of 265 sampled wall boxes seen in less than half of the samples. Where walls do show, they sit 5–10 cm behind the true wall. |

**Consequences:**
- The wall-proximity term (ACP_SLAB_W_WALL) could not see the walls the robot hits.
- Train and eval disagreed.
- In sim, D 36,000 touches the B1 panel in 148 of 150 runs, and hands brush walls at A1 and C1.

**Why it matters:** on the real course the B1 panel is cardboard, and breaking it loses the run (organizers' rule). The user's rule since 2026-12-07 is zero contact with any wall or fence by any body part.

**Why it was missed:** the "solid obstacles" audit checked only that height-map obstacles have solid bodies, never the reverse. And the eval did not count wall contact as a failure unless the robot fell or stalled.

**Fix in progress, as its own experiment and not mixed into the main run until proven:**
- classify every solid as wall/fence/furniture or steppable (stairs, landing, 4x4s, wedges, blocks);
- a wall mask beside the heights;
- every wall drawn into the training and eval maps, thin ones widened to a cell;
- a launch check that every solid wall appears in the map;
- a wall margin for feet, pelvis, arms and hands;
- the arm-wall force term;
- the eval rule that any wall contact is a failure, with all tables rescored.

Pictures (local): eval/out/slab19D/fence_B1_maps/ (b1_maps.png, b1_panel_render.jpg, student_walls_v2.png). Details: docs/FINDINGS.md X24, X28.
