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
