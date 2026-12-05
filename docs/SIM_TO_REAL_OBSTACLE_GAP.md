# Sim-to-real gap on low obstacles, and the options we are exploring

Written 2026-11-29 after a day of walks with the real X2 at a 4x4 beam (8.9 cm). Evidence and numbers: `docs/FINDINGS.md`,
entries dated 2026-11-29. The user's decisions: `agentic/docs/USER_RULES.md`, 2026-11-29 "next training work".

This is an exploration plan, not a settled fix. Each option below is a hypothesis with a test that can show it does not help.

## 1. The gap we observed

**In sim** the planner + tracker pair steps over a 4x4. With perfect, current height maps the leading foot starts its lift
with the toe 0.20 m before the beam (the beam 0.30 m ahead of the pelvis), is above beam height with the toe still 0.10 m
short, and passes at 15-17 cm. About half the walks still graze the top edge with the trailing foot, and the sim robot shrugs
it off: every walk finishes.

**On the real robot** the same files bump the beam first and lift afterwards. Across the waist-camera and chest-camera walks
of 2026-11-29 the lift never began with the beam 0.3 m or more ahead; it began at 0.2 m or later, with one big trip per
session. The user's description: "blind perception but using proprioception".

**Why it matters.** The apparatus has 4x4s and narrow passages, the competition is about 2026-12-04, and a kick that costs
nothing in sim is a trip on the robot.

## 2. What we ruled out

| Suspect | Evidence against |
|---|---|
| Wrong or stale model files on the robot | Checksums match the desktop; the relay was built from the current source. |
| Camera position or distance error | A block 1 ft in front of the toes was mapped within one 0.1 m cell, 1-2 cm high. |
| The maps not showing the obstacle | Recorded colour, depth and maps agree: the beam is a crisp line in the right place from 0.8 m in. |
| The planner misbehaving on the robot | Replaying the recorded inputs on the desktop reproduces its outputs exactly; newer planners plan the same. |
| Waist camera worse than chest camera | In sim the chest and waist students are equal map makers; on the robot the chest walk tripped the same way. |
| A software change since the good session of 20 November | Same files, gains, loop timing and map age on both days. |

Withdrawn along the way, so nobody repeats them: "the map smears the beam", "the planner lands on the beam", "the tracker
ignores its map". The last one came from a one-frame test that was not valid; in sim, hiding the beam from the maps makes the
robot walk into it every time.

## 3. What we think causes it

1. **Perception delay that training never had.** The policy's maps are about 90-120 ms behind the world on the robot (depth
   frames 60-80 ms +-30 from a hand-moved limb against the 1 kHz joint log, plus 30-40 ms to use). In training the planner's
   and tracker's maps are always current and the student sees no frame delay. In sim, true maps delivered late: 0 ms 3 of 6
   clean crossings, 60 ms 1 of 6, 100 ms 0 of 6.
2. **Margins on the approach side are thin.** About 10 cm, or 0.2 s at walking pace. Any delay or placement error eats it.
3. **Pace.** The 20 November session, which crossed better, was on grass at about 0.15 m/s; on the hard floor the robot
   closes at 0.30-0.35 m/s, the same as sim. The policy has no speed input, and shortening its goal vector makes it creep or
   stand still, so we cannot simply command a slower walk.
4. **Smaller contributors, real but not shown to cause trips:** the student's map flickers 3-4 x more on the robot than our
   noise model produces; the planner's landings jump more on the robot, mostly in response to the real body's motion.

Not known: the exact delay (the estimate is +-30 ms), and how much each cause contributes.

## 4. The options we are exploring

None of these is from the ACP paper. They are tried because the paper's recipe, as we trained it, does not survive the real
camera. Each has a way to be proven useless.

### A. Depth student: absorb the delay, and stop over-randomising the camera (desktop, in progress)
- **Delay.** Train the student to output the *current* maps from depth frames that are 60-120 ms old (the range Humanoid
  Parkour Learning randomises). The planner and tracker then need no change.
- **Camera randomisation.** Small, as SSR does it: position, angles of about 1-2 deg, field of view +-1 deg, centred on each
  mount's measured pose. The earlier wide tilt spread (pitch +-8, roll +-4 deg) is dropped: the user's concern is that it
  teaches the student to distrust good obstacle data.
- **Order.** Waist first, then chest. These can be tested on the robot without waiting for B.
- **Judged by:** 4x4 crossings in sim with 0 / 80 / 120 ms camera delay against the current student; map error against truth
  under the same delays; the apparatus score not falling; then the real beam.

### B. Planner + tracker: a growing buffer zone in front of obstacles (Nebius node, in design)
- **Idea (user).** A penalty zone on the approach side of every rising face, so the tracker learns to plant its feet further
  back and lift higher and earlier. Privileged: reward, critic and eval only; it never enters a model input.
- **Shape (user).** Not a hard box: a Gaussian-like penalty field, highest at the rising face and falling off as the swing
  foot is further from it. The schedule grows the field's width from narrow.
- **Swing only (user).** The penalty applies to a foot in swing inside the field. A planted foot is never penalised, and
  stepping onto the obstacle costs nothing: landing on a 4x4 or a tread is good in most situations. The eval tracks the share
  of crossings that step on top, so the penalty cannot quietly teach the robot to avoid obstacles.
- **Rising swing only (user).** The field is charged only while the swing foot is rising; a descending foot pays nothing.
- **Strikes and trips are penalised directly (user).** Recovering is not success: "even the real robot recovers - but the
  strike and trip has to be penalized". A per-event, bounded penalty on a swing foot striking a face and on the trip it causes;
  never per step (that froze the robots on 2026-11-27).
- **Incremental.** An earlier attempt at this froze the robot and hurt stair climbs. So the zone starts small and its area
  grows in stages; the weight stays modest; the first stage touches only the worst few percent of today's placements.
- **Judged by, per obstacle family:** share of swings that enter the zone, toe-to-face distance of the last stance, foot
  height over the face, strikes. **Guards:** goal success, the stair families, and time spent standing still under a forward
  goal. A stage advances only while the guards hold.

### C. Planner + tracker: train with late maps (built as a switch, OFF, awaiting the user's decision)
- Both height maps delivered a random 60-120 ms late in training. Recommended as a later stage of B, because delay is the
  cause we measured; B alone widens the margin without teaching the pair that its maps are old.

### D. Deploy-side measures (not started)
- Read the camera's hardware timestamps to measure the delay properly and hold it constant (Extreme Parkour enforces a
  constant 0.08 s; CReF selects frames by timestamp).
- Shift the maps forward by speed x delay before use. Not something the literature does; a stop-gap to test in sim only if A
  and B are too slow for the competition.

## 5. How we will know

Three grades of crossing: clean; low quality (a strike or a trip, but the robot got over); failed (fell or did not get
over). Clean crossings are reported first; walks finished alone is not the measure.

1. Sim, same seeds, before and after each option: the 4x4 course with camera or map delay of 0, 80 and 120 ms; walks with a
   strike; the four zone metrics.
2. The apparatus and the extended-map route scores must not fall.
3. Real robot, one protocol each time: a square-on approach to the 4x4 on the hard floor, recorded (colour, depth as the
   model receives it, black box), scored by how far ahead of the pelvis the beam is when the knee command first rises.
   Target: 0.3 m or more, as in sim.

## 6. Open questions

- Is the delay 60 ms or 150 ms? It decides how much of the gap A can close alone.
- Does the trailing-foot graze seen in sim matter on the robot, or only the leading foot?
- Does a larger approach margin cost the narrow sections of the apparatus, where there is little room to stand back?
- The arms: this pair has no arm target and parks them in odd poses on the robot; tucked arms are a separate item for the
  next training.
- 2026-11-30 Finding (deploy sim, release): both feet run into the 4x4 and rest against it before the first swing; the approach (no contact, last stance 15-25 cm back) is the target, not the swing. See docs/FINDINGS.md.

## 2026-11-30 MISMATCH: the eval sim does not reproduce the deploy sim (the robot's own pipeline) on 4x4s
- Same pair (release), same solid 8.9 cm beam, perfect maps, same goal length 1.0 and the same 0.63 m/s approach: eval 9/10 walks clean (one trail hit); deploy sim both feet hit on 8/10 (run 2) and 9/10 (run 3) beams, toes standing within 0.7 cm of the face before lifting (models/acp/sim_drive_beams10_20261130/run2, run3, true-scale charts).
- Consequence: every eval 4x4 number used to rank pairs this week is optimistic; training rewards and the eval share the eval's physics/pipeline, so training is optimised against the same optimistic setup.
- Rule (user, 2026-11-30): "make sure the evals use the same approach to match closer to reality". The eval must reproduce the deploy sim before it ranks anything again. Suspects being tested one at a time: map rate/staleness (deploy true scans ~16 Hz, up to ~60 ms old), command path delay and control loop timing (ROS bridge), PD / actuator model, foot collision geometry, start (gantry/assist), run-up (eval course only 1.1 m).

## 2026-11-30 Confirmed in the deploy sim: the pair reacts only after a foot meets the 4x4 (as the user observed on the real robot on 2026-11-29)
- User's real-robot observation, 2026-11-29: the lift happens only reactively, after the foot meets the beam - "blind perception but using proprioception".
- Deploy sim (robot's own pipeline, perfect maps, release pair, 10 solid 4x4s, runs 2 and 3): the pair keeps its 25-30 cm stride regardless of the beam; on 8-9 of 10 beams a foot walks into the face and rests against it, the other foot follows, and only then the first foot lifts. The single clean beam is where the stride happened to end 33 cm back. The perception is not the cause (perfect maps here).
- How it was missed: the eval sim did not reproduce it and was trusted over the user's report for a day. Rule: robot observations are reproduced first in the deploy sim.
- Next (understanding before any training): per step, the planner's planned landing vs where the foot went, and what the planner saw - planner or tracker.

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

## 2026-11-30 TARGET BEHAVIOUR (user: "this is the kind of activity we need our models to get good at")
Reference: release pair, flat, goal length 0.9, deploy sim, perfect maps, 4x4s #2-#7 (models/acp/sim_drive_beams10_20261130/goal_len/g0.9/beams10_approach.png, approach_metrics.json). Approach 0.56-0.60 m/s. No contact by either foot. Both feet lift well before the face in one smooth arc and land clear beyond.
| | lead foot | trail foot |
|---|---|---|
| last stance toe-to-face | 18.0-33.0 cm (median 20.6) | 4.3-11.7 cm (median 6.2) |
| lift-off toe-to-face | 17.9-33.0 cm | 4.4-11.7 cm |
| lowest sole point over the top | 0.3-9.8 cm (median 5.5) | 1.0-6.0 cm (median 4.0) |
| lands beyond the far face | 29-37 cm | 54-64 cm |
Every candidate is judged against this with approach_metrics.py in the deploy sim at robot-like map age. Margins to grow beyond the reference: trail stance >= 10 cm, sole clearance >= 3 cm.

## 2026-11-30 (evening) Real robot, s4x4 25,250 (big step in sim): no big step on the robot
- Pair s4x4 25,250 (straight-4x4-only training) + waist student fine_y3_last, goal 1.0. Deploy sim: stops 20-25 cm before the 4x4, one ~28-30 cm step, 30/30 clean.
- User's real-robot result: "on the small 2ft wide 4x4 block - not a single attempt to raise the feet. on the long straight 8ft wide 4x4 - didn't see any big step taken like we have seen in sim.. one reactive step after bumping into it. others - it just kept pushing the whole beam for a while with those small tiny steps.. so local model fails without any improvement.. but the sim reward seem to take in right direction."
- Recording: ~/x2_robot_logs/run_20261130_232400_s4x4_25250/. Analysis: next entry.

## 2026-11-30 (late) Real robot s4x4 25,250: what the logs show (the map saw every beam; no stop-short plan, no lift until contact)
Data (all copied read-only from the robot): `~/x2_robot_logs/run_20261130_232400_s4x4_25250/` with `blackbox/` (= robot `log/blackbox/run_20261130_232411`, the only black box of this start), `latest_logs/` (deploy, pad, depth, cam_record, face, relay logs as of 23:31 robot clock), camera `run_20261130_232400/walk_t0000674.5/`. Policy ran 23:24:23 to the e-stop at 23:26:51 (robot clock), 46 s of walking, 4 approaches: A1 and A2 the small 2 ft block (A1 at t 684-688, A2 at 713-716, monotonic black box time), A3 and A4 the long 8 ft 4x4 (774-777, 790-798).
Figures: `docs/findings/real_20261130_s4x4/approaches_timeline.png` (per approach: beam row in the planner scan, planned landing heights, sole heights from FK, pelvis speed from leg odometry, pad vx), `docs/findings/real_20261130_s4x4/frames_rgb_depth_scan.png` (waist RGB, depth into the student, planner scan with planned landings at 12 times before contact).
1. **Perception saw the beams, in time.** Planner scan (thresholded over the whole map, > 5 cm over the floor in >= 3 of the centre columns): the beam is there in every approach from the scan's far edge, 0.7-0.8 m ahead (A1 from standstill at 0.7 m, A2 at 0.5 m, A3 1.8 s before contact, A4 at 0.8 m), 9-12 cm high (real 8.9), 1-2 cells deep, and it moves in row by row, matching the RGB and depth frames (frames figure). Map age: student 25 Hz, age at publish p50 24 / p99 65 ms (sim 6 / 9 ms); scan age at the planner p50 39 / p99 76 ms.
2. **The map's error does not matter to the policy.** The planner and tracker ONNX reproduce the recorded outputs exactly from the logged inputs (error 0.0000). With the beam cells replaced by a clean 8.9 cm box the planned landings move 1-2 cm and the commanded knee does not change. With the beam removed from both scans the commanded knee is the same in A1/A2 and 1.70 -> 1.75 rad during the A3 lift (single-step counterfactual on the recorded proprio history; scripts in docs/findings/real_20261130_s4x4/: an.py builds the timeline from the black box, cf.py planner, cft.py tracker, fig.py the figures).
3. **Planner near the beam:** landings snap to the 0.1 m scan cells; mostly floor height, with short bursts of on-top landings (z 5-11 cm: A1 at 685.9 and 687.2, A2 713.7-714.6, A3 right foot on the beam cell 775.1-775.7, A4 792-797). No stop-short plan as in the sim (sim: lead stance 20-25 cm before the face): the robot kept stepping until the beam was 0.0-0.1 m ahead of the pelvis (toes at the face). In A1 the block stays 0.0-0.1 m ahead while the pelvis advances ~0.5 m: it was being pushed.
4. **Tracker:** 115 swings, apex median 2.6 cm, 90th pct 5.2 cm (sim flat swings are also low; the sim's only big swings are the 4x4 steps, ~27 cm). Above 10 cm only 4: A3 right 19.3 cm (776.13) and left 18.2 cm (776.73), the "one reactive step"; A4 left 15.0 / 12.2 cm (796.8 / 797.6) after ~4 s against the beam. A1/A2 max 3.1 / 4.5 cm, commanded knee peak 0.44 / 0.50 rad (flat walking 0.47). A3: hip and knee commands rise from 775.4, after the beam reached the feet; hip pitch lags its command ~200 ms in both sim and real; knee lag 75-80 ms real vs 40-55 ms sim (release run4 black box).
5. **Command and speed match the sim:** pad vx 0.50, goal length 1.0 (goal_x median 0.99), as the deploy-sim pad script (vx 0.5). Pelvis speed (leg odometry) 0.3-0.45 m/s in A1/A2, decelerating 0.5 -> 0.1-0.2 m/s in A3/A4; sim approach 0.35 m/s.
6. **Timing is 10x worse on the robot:** control step (tick.csv, WALK) p50 12.3 / p99 31.5 / max 60.8 ms, 7.9 % of steps over the 20 ms period, tick period p99 37.5 ms (deploy.log WALK lines: p50 12.3, p99 28 mean, 48 max); planner p50 4.5 / p99 15.1 ms, tracker 1.9 / 11.2 ms, on CPU. Deploy sim: step p50 1.3 / p99 2.6 ms, 0 % over.
**Explanation.** Proven: not perception (beam in the map 0.7-0.8 m out, with the right height and place), not the map's height error (counterfactual), not the command or speed. The planner never planned the sim's stop-short, and the tracker lifted only after the feet met the beam. Per step, both networks hardly react to the scan given the recorded proprio history, so what differs from the sim is the proprio state the policy is in. Test conditions that differ from the sim's 30/30: the long 4x4 was met at ~15-25 deg (diagonal in the scan; the README limits the pair to square-on); A1/A2 started from standstill 0.5-0.7 m from a light block that slid when touched (no run-up); control-step overruns and slower knee tracking. Guess (not tested): the sim's big step comes from a slow-down/stance state the real proprio history never reaches (timing jitter and dynamics put it out of distribution). Not tested: the same counterfactual on deploy-sim inputs of this pair (the student_check run kept no black box). Next: record a deploy-sim black box of s4x4 25,250 on a square 4x4 and repeat the counterfactual, then feed the robot's proprio history with sim scans to find which proprio channels cancel the stop-short.

## 2026-11-30 (late) Real robot, 8-GPU s3_all8 27,000 (heel-brush penalty since 24,922)
- Pair s3_all8 27,000 + waist student fine_y3_last, goal 1.0, started live 23:45 robot clock (actor.npz sha 3dc6e445...).
- User's observations: "the strike penalty seems to have taught it to more stably recover from a bump; but the step raise is still reactive; overall walking - degraded - doesn't want to move forward; takes tiny steps most of the time; turns got really bad.. only good thing i noticed - the recovery step feels better than in the past, but i haven't observed keenly in the past".
- Matches the deploy sim (26,750: toe into the face on every 4x4, reactive swing) and the training numbers (goal falls 0.16 -> 0.35-0.49 after the heel-brush penalty). Recording ~/x2_robot_logs/run_20261130_2345_s3all8_27000/ (analysis to follow).
- User, after the walk: "i also made it step onto a big single stair step, and it seems to have done fine. i will do some more runs later."
- **What the logs show** (vs s4x4 25,250 of 23:24). Data (read-only copies): `~/x2_robot_logs/run_20261130_2345_s3all8_27000/` with `blackbox/` (= robot `log/blackbox/run_20261130_234515`), camera `run_20261130_234505/walk_t0000119.8/`, `latest_logs/` (deploy, pad, depth, cam_record as of 23:53). WALK 119.8-354.9 s (monotonic). Course differs from the s4x4 run (concrete patio: two small concrete blocks at 130/147, the long 4x4 met 9 times mostly diagonally, a white box at 247-251, the big stair step at 297-316), so this is not a controlled A/B. Scripts and figures: `docs/findings/real_20261130_s3all8_27000/` (an.py, fig.py, tl.py as for s4x4, an.py now forward-fills two NaN IMU rows; cmp.py = the table below, output in cmp_out.txt; approaches_timeline.png = 4x4 approaches B3/B5/B8/B9; frames_rgb_depth_scan.png).
  Per 4x4 approach (contact = beam row <= 0.0 m in the planner scan; "lift" = first swing > 8 cm; distance is pelvis to beam face, 0.1 m cells, toes are ~0.15 m ahead of the pelvis; "-" = beam out of the detection strip at the lift, diagonal):
  | run | approach (t) | pelvis->face at lift | max swing 3 s before / after contact (cm) | beam <= 0.1 m: s / pelvis advance m | tilt peak deg / settle < 10 deg s |
  |---|---|---|---|---|---|
  | s4x4 | A3 775.9, A4 795.6 (long 4x4) | 0.20, 0.20 | 19.3/18.2, 9.6/15.0 | 0.9/0.15, 3.2/0.89 | 11.7/0.07, 14.1/1.74 |
  | s4x4 | A1 686.4, A2 714.9 (small block) | no lift | 3.0/3.1, 2.7/4.9 | 0.7/0.36, 0.3/0.32 | 6.8, 7.8 (never > 10) |
  | all8 | B3 188.3, B4 195.2, B5 222.5, B7 254.8 | 0.20, -, -, - | 9.1/13.7, 19.7/17.3, 17.0/19.1, 19.0/13.0 | 0.8/0.63, 0.1/0.13, 0.5/0.05, 0.4/0.15 | 16.6/1.81, 14.3/0.12, 10.9/0.06, 13.9/1.54 |
  | all8 | B8 286.9, B9 319.6, B10 333.2 | 0.20, 0.40, - | 16.5/12.0, 14.3/14.0, 17.1/3.0 | 0.9/0.25, 0.7/0.24, 0.4/0.05 | 15.1/0.34, 13.3/0.10, 11.6/0.28 |
  | all8 | B1 130.6, B2 146.6 (small concrete blocks) | no lift, 0.10 | 3.4/3.1, 13.2/4.2 | 0.5/0.18, 0.8/0.24 | 9.4, 11.3/0.13 |
  (B6 at 210.5, a 20.6 cm swing at the 4x4, is not in the table: the beam row was <= 0.1 m for under 0.1 s.) The lift starts 0.0-0.5 s before the beam row reaches 0 m, at 0.1-0.4 m pelvis-to-face, i.e. toes at the face: reactive, as with s4x4 (sim: lead stance 20-25 cm before the face). New: in B3, B5, B8 the pelvis crept at 0.0-0.15 m/s for 2-6 s with the beam 0.4-0.6 m ahead and the walk stick on (a stop at ~0.4 m with no big step after it); 277-283 it stood 6 s with the beam 0.4 m ahead. Pushing is shorter: beam <= 0.1 m for 0.1-0.9 s with 0.05-0.63 m pelvis advance (s4x4: 0.3-3.2 s, 0.15-0.89 m).
  Overall (s4x4 -> all8): pelvis speed while moving (flat = walk stick on, |wz| < 0.05, no beam within 0.3 m, speed > 0.1) median 0.30 -> 0.22 m/s; with the walk stick on, any terrain, median 0.23 -> 0.16 m/s; share of walk-stick time standing (< 0.05 m/s) 18 -> 16 %. Pad vx is a walk switch (goal length 1.0, ACP sets the pace), so there is no commanded speed to compare; the deploy-sim pace was 0.35 m/s. Flat steps: foot advance per lift median 0.29 -> 0.32 m (p90 0.52 -> 0.47), apex 2.1 -> 2.7 cm, lifts 1.3 -> 1.0 per s (both feet). Turns (turn stick |wz| > 0.5 = heading error 0.5-1.0 rad, not a rate; all8 used it 63 s vs 22 s): yaw rate median 0.61 -> 0.49 rad/s, in place 0.58 -> 0.42 (0.39 without the stair window), while walking 0.83 -> 0.60; torso tilt p95 during turns 6.3 -> 11.8 deg (11.5 without the stair), 0.5 s over 15 deg outside the stair. Torso tilt median while walking 3.8 -> 6.8 deg. Stair step (297-316): swings 28-36 cm, tilt peak 26.9 deg at 314.5, no fall.
  **Against the user's observations.** Step raise still reactive: backed (lift with toes at the face in every measurable 4x4 approach, as s4x4). Doesn't want to move forward: backed (moving pace -28 %, stops/creeps 2-6 s with the beam 0.4-0.6 m ahead). Tiny steps: not backed on the flat (foot advance per step not shorter, 0.32 vs 0.29 m); the slower pace comes from fewer steps per second (1.0 vs 1.3) and from the creeping near beams. Turns really bad: backed (yaw rate -20 to -33 % for the same stick, double the torso tilt while turning). Better recovery after a bump: not proven (tilt peak after 4x4 contact 10.9-16.6 deg, settle median 0.28 s over 7 contacts, vs 11.7/14.1 deg, 0.07/1.74 s over 2 s4x4 contacts, with a higher baseline tilt; too few s4x4 strikes). Pushes are shorter (0.1-0.9 s vs up to 3.2 s), which may be what feels better.
- Second session, same node, re-engaged 23:56 after clearing the e-stop (robot clock); e-stop again ~23:59. User: "not good. two stair climb and down -- climb stumbles, coming down - it is taking too big step that feet almost ends close to the edge instead of in the middle". Recording (same black box and video folders, continued): ~/x2_robot_logs/run_20261130_2356_s3all8_27000_stairs/.
- User (2026-11-30, on the "met diagonally" caveat): "i also tried several walks straight at the log and still the same behavior.. anyway, that shouldn't matter. in real world we will have it all directions. the local 4x4 big step proved our rewards worked, but way too much.. also since we only had one setup, it barely reflected in the real world even with 1-5 degree deviation.."
- Next run (proposed changes, from release s3_v2 23,000): docs/EXPERIMENTS_4X4_LIFT.md "2026-11-30 Plan for the next run".

## 2026-11-30 (late) Sim artifact: stairs and street-front obstacles are 4 cm height fields, not solids (training physics)
- Found by the user in a harvest render (real_stairs stairwell at an angle): stair nosings render as a zigzag of 4 cm steps. Cause: those tiles carry their steps only in the 40 mm height raster (hmap_ext_v5s_phys_40mm); no solid boxes. A diagonal edge on a 4 cm grid becomes teeth; the training physics (and the harvest drive) used exactly that geometry, so the robot learned and was scored on stairs with toothed nosings that do not exist.
- Solid audit of data v5s (next1 preflight, 2026-11-30): height-field-only obstacles in ext_real_stairs 548/984 tiles, ext_street_front 221/233, ext_stairs 82/657, ext_gauntlet 512/716, ext_loose_debris 206/618. Fully solid: the 4x4 families, stairs_up/down, ext_nosed_stairs. The s3_all8 and s3_v6* runs used the same data; the RUNBOOK's "solid audit before training" had passed only the 4x4 families.
- Fix done 2026-11-30 late (data v5t, LEDGER row 37, agentic/state/acp.md): every obstacle solid, audit 0 in every kept family, sim realism config + hard gate (config/sim_realism.yaml). Deploy-sim scenes from terrain tiles (park, park_all, full_v5) still have the artifact (23-52 thousand uncovered raster steps): open.
- Plan as written before the fix: rebuild ext_real_stairs, ext_stairs and ext_street_front with solid boxes / meshes for every step and obstacle (terrain-park's per-tile box lists), re-run the audit and accept zero height-field-only obstacles in every family the fresh run keeps (gauntlet and loose debris are skipped in it); re-harvest those families on the solid data and drop the stair clips harvested on the toothed raster. The local next1 test keeps the old data (its angled-stairwell numbers are affected; its 4x4 / turn / speed signals are not).

## 2026-11-30 (late) Why the deploy sim got past the "hard requirement"
- The realism config and gate were added the same afternoon (config/sim_realism.yaml 11:17). In run_sim.sh the gate checked only the run's SETTINGS (strike perturbation, latency, solid-beam flag); for a scene already built it printed "note: scene ... built before the gate: rebuild it" and RAN ANYWAY. make_scene.py audits only when a scene is rebuilt, so park / park_all / full_v5 (43,556 uncovered steps in park_all) kept running.
- Fixed: run_sim.sh now audits the exact scene.xml on every launch (config/sim_realism.py scene) and exits 3 on any uncovered step (verified: beams10 0, blocks12 0 -> run; park_all 43,556 -> refused, exit 3). Override only ACP_ALLOW_HEIGHTFIELD=scene, printed in red and recorded. The tile scenes are being rebuilt solid (agent running); until then they refuse to start.

## 2026-11-30 (late) Gamepad command mismatch: a sim-to-real gap in its own right
- Finding (next1 / next2 / next3 local runs, deploy-sim scoring): training routes always approach a waypoint and stop at stations; the robot is driven by the pad with a goal ~1 m ahead refreshed every step, so the goal never gets closer, and pad turns are a fixed bearing re-anchored every step, so the heading error never shrinks. In training next3 walks the flat families at 0.36-0.38 m/s (63 % of walking time in 0.3-0.5) and its flat-turn success rises 0.16 -> 0.55; under pad-style driving in the deploy sim the same checkpoints swing 0.38 / 0.36 / 0.82 m/s and turning left collapses at 23,750 (15 deg in 7 s, no steps; release 412 deg).
- User (2026-11-30): "of course we need that - this issue is adding to the sim to real gap where robot doesn't move in real world" (the real robot crept or did not move forward on 2026-11-30).
- Fix (approved, being built, ACP_PAD_ROUTES, Nebius run): ~25 % of goal environments get a pad-like goal ~1 m ahead on the route, refreshed every 0.1 s with node.py PadGoal's geometry, walk / stop / pad-style turn phases (turn-rate band 0.4-0.8 rad/s), same speed band, stability multiplier and step terms; pad episodes capped at 25 % of the planner replay. Design: docs/EXPERIMENTS_4X4_LIFT.md "gamepad-style training routes".
- Scoring: deploy-sim flat and turn tests now 3 walks per checkpoint (single walks were too noisy).

## 2026-11-30 (late) Front-of-foot collision: in training, missing in eval and the deploy sim
- User: sole corners must be reported; sole spheres alone cannot capture a head-on toe bump into a face.
- Training: build_x2(foot_terrain=True) (models/acp/code/acp/data.py 141, 156) adds a terrain foot box per foot (gear_sonic/supermimic/assets.py 86-109; footprint x -0.072..0.148 m, y +-0.065 m, bottom 1.5 cm above the sole spheres) that collides with obstacles and the height field: toe-front / heel-back faces collide.
- Eval (eval/x2.py) and the deploy sim (make_scene / bridge) do NOT add it: the toe front can pass ~2-3 cm into a face before a sole sphere meets it, so eval / deploy-sim face contacts and strikes are measured on a different foot than training. Fix in progress: same foot box in eval and the deploy sim, recorded in config/sim_realism.yaml and enforced by the gates; clip check reports corners and counts foot-box face contacts.
