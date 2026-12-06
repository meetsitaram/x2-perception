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
4. **Foothold reward sharper and heavier:** sigma 0.25 m (see section 5), weight raised from 1.5.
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
