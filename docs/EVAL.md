# The common eval: apparatus walks on the X2

One definition for all three tracks, run by the eval monitor. Version of 2026-11-11 (phase 1: values filled in from the data;
the user's answers of 2026-11-11 are in). The code is `eval/` in this repo; every constant below is a named constant in
`eval/harness.py` and is written into each result file.

## Robot and simulators

- **Robot:** AgiBot X2 Ultra, the same model files for every track (`/mnt/filesystem-g4/data/robots/x2_ultra`; on the desktop
  `ssr-x2/assets/robot`). 31 joints, 43.5 kg.
- **Simulators:** each track's training simulator, plus MuJoCo on CPU as the common cross-check (`eval/harness.py`). A track's
  number counts only if it holds in MuJoCo too. MuJoCo set-up: time step 2.5 ms, implicitfast, PD inside the simulator with
  the gains the policy was trained with (default: the X2 deploy plant, `eval/config/x2_plant.json`), the robot's own collision
  geometry against a 2 cm height field and the wall boxes. The 12 sole spheres per foot are 2 cm in radius instead of the
  MJCF's 5 mm, same lowest point (on a height field the small ones get tilted contact normals on flat ground).
- **Solid floor is the default (coordinator's decision, 2026-11-12 19:00 UTC):** the feet collide with boxes (floor, steps, tilted
  ramp slabs, 4x4s; `eval/phys_floor.py`), the height field is drawn and scanned only. Why: the height field trapped feet (audit,
  `docs/findings/sim_artifact_audit.md`); ACP 7,000 seeds 1000-1049: solid 27/50 vs old 26/50, trapped-foot 0.1 s vs 8.3 s, flat x4 50/50.
  Old floor for controls: `PHYS_FLOOR=heightfield`; results from it are marked "old floor". Regression reference re-recorded on it.
  Ramp slabs trimmed (coordinator, 2026-11-12 ~21:15): each slab side and end sits where the raster crosses half-way (they stood
  1-2 cm proud of the scanned edge); `PHYS_FLOOR_TRIM=0` gives the untrimmed solid floor, results from it are marked "untrimmed".
- **Per-trial flags (measurement v2, `eval/harness.py`):** trapped-foot s, limb-clamp s, joint-limit s (any hinge more than
  **0.15 rad** past its range; 0.05 until 2026-11-12 21:10 UTC, when it fired in nearly every trial), and **ankle-roll-past s** (either
  ankle roll more than 0.05 rad past its +-0.262 rad range) as its own number (coordinator's decision, 2026-11-12). The last 1 s of a fall is excluded.

## Courses (held out of training)

The final result is the walk on both humanoid-challenge apparatuses. Neither goes into training as a whole. Parts (a 4x4
stepover, a crossing-ramp cell, a stair flight, a rail, a brace stand) may be copied into a track's training terrain as
separate, re-arranged, randomised pieces; each track lists in its state file which parts it copied. The full layouts and
these routes are for this eval only. Files and frames: the README in each folder.

| | Ours (`/mnt/filesystem-g4/data/apparatus/ours`) | NIST (`/mnt/filesystem-g4/data/apparatus/nist`) |
|---|---|---|
| Geometry | our CAD: `cad_20mm_walk.npz` + 344 wall boxes | organisers' CAD: `nist_20mm_walk.npz` + 1,920 wall boxes (the open door leaf is one) |
| Frame | metres, x along the lane, deck top z = 0 | metres, lane along -x, deck top z = 0.14 |
| Route | `route.json`: 22 waypoints, 19.2 m, 5 stations (buttons 1-5) | `route.json`: 35 waypoints, 22.5 m, 11 stations |
| 4x4 stepovers | front and back 4x4 (0.79 and 0.78 m long, 8.9 cm tall), a 0.37 m gap between their ends | upper and lower 4x4 of the V behind the door (1.33 and 1.36 m, 10 cm above the floor there) |
| Door | hinge (2.374, 1.651), leaf open 90 degrees toward the start, doorway 0.87 m clear | hinge (9.756, 3.765), leaf open 94.5 degrees toward the start, doorway 0.85 m clear |
| Sections | door, 4x4s, ramps, wall, stairs, landing | door, 4x4s, ramps, counter, stairs, landing |
| Stairs | 6 risers, 0.186 m, landing at 1.12 m | 5 risers, 0.20-0.21 m, landing 1.02 m above the deck |
| Start | (0.762, 0.762), facing +x | (11.90, 4.21), facing -x |

- **Ours, route:** the mobility route of `loco-manip-apparatus/sim/x2_route.py` (door -> front 4x4 -> button 1 -> back over it ->
  back 4x4 -> button 2 -> ramps -> button 3 -> ramps diagonal -> button 4 -> ramps -> round the wall -> stairs -> landing,
  turn left -> button 5 at the landing's far end). Five waypoints were moved after the checks: the door and the slot between
  the door wall and the front 4x4 (1 to 3 inches, wall clearance), and the two either side of the back 4x4, so the leg
  between them crosses the beam 0.27 m from its end instead of 0.14 m. Listed in the folder's README.
- **NIST, route:** the station route `NIST_ROUTE` of `loco-manip-apparatus/sim/pipeline/routepass.py` (keypad, door, bulbs,
  button stand, valves, counter twice, crusher, stairs, landing) with three additions asked for by the user on 2026-11-11.
  That source route was built to reach the manipulation stations, so it left the V of 4x4s over its lower beam only and
  stopped at the top of the stairs. Added: (1) the pocket behind the upper 4x4, the mobility trial's first button (rules:
  "walk through the open doorway and then turn right to press the first button, turn around and proceed to press the
  second ... step over two lengths of 4x4"): in over the upper beam, a 1 s station at (8.88, 5.00), and back out; (2) a
  square crossing of the lower beam, replacing two waypoints that sat 0.14 m from it; (3) the landing walked to its far end
  ("turn left, walk to and press the button"): a turn at (1.80, 4.965) and the last station at (1.84, 3.35).
- **Both 4x4s must be stepped over (user, 2026-11-11).** The route has a waypoint either side of each beam, with a straight leg
  that crosses it at 62 to 90 degrees and at least 0.27 m from its ends (ours: front beam twice, back beam once; NIST: upper
  beam twice, lower beam once). The eval also checks it in every trial: the pelvis path must cross each beam's centre line
  within the beam's length at least once. A trial that reaches the last waypoint without that fails as "went round a 4x4".
  On ours the gap between the two beams' ends makes going round possible; on NIST the pocket and the V are closed by walls,
  so the beams are the only way.
- **The door is open (user, 2026-11-11).** On both, the leaf stands open against the start side and is a wall box in the
  physics; the doorway is clear over 0.87 m (ours) and 0.85 m (NIST); the route passes it 0.35 m or more from either jamb and
  0.43 m (ours) / 0.50 m (NIST) from the leaf. `check_routes.py` fails if the clear width is under 0.60 m (robot width plus 5 cm
  a side). The slanted line outside each start is the start gate, standing open, off the route.
- **Route check (`eval/check_routes.py`, run 2026-11-11, both PASS):** every 2 cm of both routes, the floor never steps more than
  0.25 m along the centre line or 0.10 m to either side, and no wall, post, rail or brace box that overlaps the body (0.30 to
  1.30 m above the ground) is closer to the centre line than 0.25 m, the X2's half width. Tightest clearance: 0.25 m (ours,
  beside the door wall), 0.28 m (NIST). No arrival disc reaches a beam (nearest 0.21 m). The circle test ignores which way the
  robot faces. The X2's hands are 0.28 m from its centre line with the arms at the model's zero pose, so in the tightest spots
  a hand can still touch; that is counted (below), not excluded.
- **NIST, a low panel:** a sloping panel hangs over the corner of the pocket nearest the door wall (x 9.26 to 9.68, y above
  4.75), its lower edge 1.32 m above the deck, about the X2's standing height. The pocket leg and station are kept 0.26 m or
  more to the side of it.

## A trial

- One robot, one attempt at the whole route, from the start pose. The policy gets commands produced from the waypoints only: the
  current waypoint (position, and at a station the heading), and the harness's standard velocity command toward it (forward
  speed up to the track's stated limit, yaw rate up to 1 rad/s, turning on the spot when the waypoint is more than 60 degrees
  off the heading, zero at a station while holding). No reference motion replay and no privileged map: a policy may use what
  its deployed version would have on the robot (proprioception, the command, its depth camera or an on-robot height scan).
  Each track states what its policy observes; the adapter records it in every result file.
- **A waypoint is reached** when the pelvis is within **0.20 m** of it horizontally and within 0.30 m of standing height above
  its ground. At a **station** it must stay inside that disc for **1.0 s** without a break. Waypoints are taken in order. (The
  2026-11-02 ACP runs used 0.5 m; that would count a 4x4 as crossed with the pelvis still over it.)
- **Success:** every waypoint reached within the time limit, both 4x4s stepped over (above), no fall, never off the course,
  and still up 1.0 s after the last waypoint. (In the 2026-11-02 runs a robot that tipped after the last waypoint still counted.)
- **Fall:** the pelvis less than 0.35 m above the lowest ground under the pelvis and feet, or the pelvis tilted more than
  60 degrees, or the trunk or head on the ground.
- **Off the course:** the pelvis more than 1.0 m from the route line, or off the raster.
- **Time limit: 180 s** (confirmed by the user, 2026-11-11). The 2026-11-02 baseline finished in 54 s at best, 59 s
  median, 120 s at worst. A trial also ends, as "stalled", after 45 s without a new waypoint.
- Outcomes reported: success, fall, left the course, time limit, stalled, went round a 4x4; and the section each failure stopped in.

## Size, seeds, randomisation

- At least **200 trials** per checkpoint and apparatus for a tracked number; **500** before saying anything about 99 %; the final
  claim uses **1,000**. Every success count is given with its trial count and a 95 % Wilson interval (0 failures in 200 still
  only shows more than 98.1 %; in 1,000, more than 99.6 %).
- **Seeds:** trial i uses seed 1000 + i, the same for every track, apparatus and checkpoint. The seed fixes all of the below.
- **Randomised protocol (the headline number):** start position +-0.10 m, start heading +-15 degrees; friction 0.5 to 1.0
  (floor, walls and robot); every link's mass scaled 0.95 to 1.05 and 0 to 3 kg added to the torso; a push every 6 to 10 s, a
  velocity change of 0.2 to 0.5 m/s on the pelvis in a random horizontal direction.
- **Nominal protocol (reported beside it):** start +-0.03 m and +-3 degrees, friction 1.0, nominal mass, no pushes. This is the
  closer one to the 2026-11-02 baseline runs.

## What is reported per checkpoint and apparatus

1. Three headline numbers per checkpoint, track and apparatus: **success rate** (count, trials, 95 % interval), **clean
   success rate** and **mean stumble penalty** (both defined under "Side hits and the stumble penalty"); and the time of
   the successes (fastest, median, slowest).
2. Per section: how many trials entered it and how many completed it; where the failures stopped; by outcome.
3. Foot-contact quality, from every contact of every physics step (the feet are always checked; a result says so in
   `contacts.feet_checked`):
   - **side contacts of a foot** (`foot_side`): a foot contact over 5 N against a wall box, or a horizontal-dominant one
     (surface steeper than 60 degrees) where the raster has a face of more than 3 cm within 4 cm; counted as events
     (contacts closer than 0.2 s on the same foot and obstacle class are one), split into swing-foot and stance-foot. The
     ones on a 4x4, a wedge or a stair are the side hits scored below;
   - **edge landings:** at each touchdown (vertical load rising past 40 N after being under 10 N), the ground under the sole
     (22.5 x 10 cm, 21 points) departs more than 3 cm from a plane; reported per landing;
   - **knee, shin and thigh contacts** with the floor or a wall, as events; **arm, trunk and head contacts** with walls too
     (a trunk or head contact with the floor is a fall).
   Totals, per trial, and per section.
4. Renders for the user's review: a chase view and a side-on legs close-up of the best (fastest success), the median success and
   a failed trial (the median one by waypoints reached). From MuJoCo's own camera on the recorded states (and from the training
   simulator's camera for the track's own number). Walls are see-through in the chase view and not drawn in the close-up, so
   nothing hides the robot; the target is a magenta pole floating 0.9 to 1.6 m above the ground, never at foot height; every
   frame is labelled with simulator, track, checkpoint, apparatus and seed and carries the simulator's foot loads and pelvis
   height. The eval monitor looks at every render and checks it against the run data before passing it on.

## Side hits and the stumble penalty (user, 2026-11-11)

"Add negative score for hitting on the sides of the 4x4 as well as the side of the wedges and stairs which will cause
stumbles." The success rate is unchanged by this; two numbers are added beside it.

- **A side contact** is a contact of a foot with a near-vertical face of the floor: its normal is horizontal-dominant
  (|normal z| under 0.5, a surface steeper than 60 degrees) and the raster has a face there (heights within 4 cm of the
  contact point span more than 3 cm). A shin or knee contact with the floor where the raster has such a face is counted the
  same way, whatever its normal. A sole flat on a tread, on a beam top or on a ramp's sloped surface has a near-vertical
  normal and is not a side contact; an edge landing stays its own category.
- **Its class** comes from where it is (`route.json`): **4x4** within 0.12 m of a beam's centre line; **wedge** inside the
  crossing-ramp area (the faces between ramp cells and at their ends, not the 15 degree walking surfaces); **stair** inside
  the stair flight (risers and nosing fronts). Faces elsewhere (door threshold, a brace's foot) are "other": recorded, not
  scored.
- **One event per contact episode:** contacts of the same limb, side and class less than 0.2 s apart are one event. For each
  event: time, place, limb, class, peak horizontal force (N), horizontal impulse (the horizontal contact force summed over the
  episode, N s), whether the foot was in swing (carrying under 40 N or moving faster than 0.3 m/s), and the disturbance it
  caused: the largest change of the pelvis' horizontal velocity and of its tilt within 0.3 s of the contact starting.
- **Hit or scuff:** an event is a **side hit** when its peak horizontal force reaches 20 N or its impulse 0.5 N s; below
  both it is a **scuff**.
- **Penalty of one event:** scuff 0.02. Hit: `0.1 + 0.4 * min(1, impulse / 10 N s) + 0.5 * min(1, max(dv / 0.30 m/s,
  dtilt / 10 deg))`, so 0.1 for a light touch that moves nothing, up to 1.0 for a hard stub that jolts the body (10 N s
  is a 0.23 m/s change of the whole robot's velocity). If a push of the randomised protocol falls in the 0.3 s window the
  disturbance term is left out.
- **Stumble penalty of a trial** = the sum over its events (no cap). **Mean stumble penalty** = its mean over all trials of
  the checkpoint, failed ones included; also given per section (events are booked to the section of the waypoint the robot
  was heading to) and per class.
- **Head-level disturbance (user, 2026-11-26: "can we do that at head level ? That is farther above the floor and is more
  disturbance"):** per event also `head_dv`, the largest change of the head's (`head_pitch_link`) horizontal velocity within
  0.3 s of the contact starting; per trial `head_dv_quiet`, the same measure over hit-free, push-free 0.3 s windows of the walk
  (one every 1 s), the reference for ordinary gait sway (one perfect-map trial: median 0.36 m/s, 90th percentile 0.63 m/s).
  A hit is reported as a **jolt** when its `head_dv` is above the 90th percentile of the same run's quiet windows. The pelvis
  dv / tilt terms above stay as they were (the penalty is unchanged).
- **Clean success** = a success with no side hit (foot, shin or knee; scuffs allowed) on any 4x4, wedge or stair. **Clean
  success rate** = clean successes / trials, with its 95 % Wilson interval.
- Also reported: side hits per class (foot, of which in swing; shin or knee; scuffs), per trial and per section.
- **Force and impulse figures are not quoted for now (coordinator, 2026-11-11):** hits are reported as counts by class. On the
  height field a foot pinched over an edge, or pinned between a raster face and a wall box, reads contact forces of several
  kN that are not a net push on the body; until that contact is looked at, peak force, impulse and the impulse term of the
  penalty are logged (events.csv) but not used in reports, and the stumble penalty is to be read as a weighted hit count.
- **In the renders:** each side hit is a ball at the contact point with a thin post above it (red 4x4, yellow wedge, cyan
  stair) for at least 0.8 s, and a red banner with the limb, force, impulse, disturbance and penalty; a scuff is a small
  grey ball.
- **What the geometry can resolve.** The floor is a 2 cm height field, so a vertical face is a ramp one cell wide: an 8.9 cm
  4x4 side is 77 degrees, a stair riser 84 degrees, the 14 to 16 cm faces between wedge cells 82 degrees. Pressing a 2 cm
  sphere into each (`eval/selftest.py`, "normals") gives |normal z| 0.00 to 0.22 on the 4x4 side, 0.11 on a riser, 0.13 to
  0.19 on a wedge face, and 1.00, 1.00 and 0.97 on the beam top, a tread and a ramp surface: the classes separate cleanly, so
  the 4x4s, wedges and stairs are not added as separate box geoms. Limits: a face is placed to within one cell (2 cm); a
  face lower than about 4 cm (under 63 degrees on this raster) is not seen as a side; a toe rolling over a top corner gives
  normals in between and counts only while the normal is horizontal-dominant; overhanging nosings do not exist in a height
  field (the CAD stairs have none).
- **Verified (`eval/selftest.py`, all pass):** the robot set down moving toes-first at 0.6 m/s into a 4x4 side, a wedge side
  face and a stair riser: each logs foot hits in its own class only (e.g. riser: 314 and 377 N peak, 21 and 13 N s, penalty
  1.0 each). Set down on a 4x4's top, a ramp's slope, a stair tread and flat deck: no hit and no scuff. Not yet verified
  with a walking policy: the tests place and slide the robot, they do not swing a leg.

## Logs of every eval run (user, 2026-11-11: "enough logs ... so we have more transparency")

Each run folder on the shared filesystem (`/mnt/filesystem-g4/eval/<track>/<checkpoint>/<apparatus>_<protocol>/`) holds, beside
`summary.json` (the table row, with every constant of the definition) and `results.json` (everything, per trial):

**`trials.csv`, one row per trial**

| Column | Meaning |
|---|---|
| `seed` | the trial's seed (1000 + i); fixes start pose, friction, mass, payload, pushes |
| `outcome` | `success`, `fall: ...`, `left the course`, `time limit`, `stalled`, or `went round a 4x4: ...` |
| `success`, `clean` | 1 / 0; clean = success with no side hit on a 4x4, wedge or stair |
| `time_s`, `sim_time_s` | time the last waypoint was reached (or the trial ended); simulated time in total |
| `waypoints`, `of`, `last_waypoint` | waypoints reached, out of how many, and the name of the last one reached |
| `stopped_heading_to`, `stopped_section` | for a failure: the waypoint it was heading to and that waypoint's section |
| `sections_completed` | the sections whose waypoints were all reached |
| `beams_crossed` | per 4x4, how many times the pelvis path crossed its centre line within its length |
| `side_hits`, `side_hits_4x4`, `side_hits_wedge`, `side_hits_stair`, `scuffs` | counted events (foot, shin or knee) in total and per class; events under the hit threshold |
| `stumble_penalty` | sum of the trial's event penalties |
| `summed_impulse_Ns`, `peak_impulse_Ns`, `peak_force_N` | horizontal impulse over all side hits; the largest single one; the largest horizontal force |
| `landings`, `edge_landings` | touchdowns counted, and those on an edge |
| `foot_side_all` | every foot-side contact event, walls and unscored faces included |
| `shin`, `knee`, `thigh`, `arm`, `trunk`, `head` | contact events of those parts with the floor or a wall |
| `start_dx`, `start_dy`, `start_dyaw_deg`, `friction`, `mass_scale`, `torso_payload_kg` | the trial's randomisation |
| `final_x`, `final_y`, `final_pelvis_z` | where the pelvis was when the trial ended |

**`events.csv`, one row per contact event** (every side hit and scuff, every other foot-side, shin, knee, thigh, arm, trunk and
head contact, and edge landings as kind `edge_landing`; sorted by time within a trial)

| Column | Meaning |
|---|---|
| `seed`, `t_s`, `dur_s` | trial, start of the contact episode, its length |
| `kind`, `side`, `on` | `foot_side`, `shin`, `knee`, `thigh`, `arm`, `trunk`, `head`, `edge_landing`; left / right; `terrain` or `wall` |
| `class` | `4x4`, `wedge`, `stair`, `other`, `wall`, or empty when the floor has no face there |
| `hit`, `penalty` | 1 = side hit, 0 = scuff, empty = not a scored event; its penalty |
| `peak_horizontal_N`, `impulse_Ns`, `peak_normal_N` | peak horizontal force, horizontal impulse, peak normal force of the episode |
| `normal_z`, `in_swing`, `foot_speed` | for foot contacts: |normal z| at the start, whether the foot was in swing, its horizontal speed (m/s) |
| `pelvis_dv`, `pelvis_dtilt_deg`, `push_in_window` | largest change of the pelvis' horizontal velocity and tilt within 0.3 s; 1 if a protocol push fell in that window |
| `x`, `y`, `z` | contact point |
| `heading_to_waypoint`, `section` | the waypoint the robot was heading to, and its section |

The tracks also report their papers' own evaluations (each paper's success criteria as the paper defines them). Those are
track reports; they are kept apart from these common apparatus numbers and never mixed into one table with them.

## Baseline

The user's "around 25 %" matches one written result: **13 of 50 (26 %)**, ACP stage-3 policy `acp3_v2` (checkpoint 1000, planner
`planner_v2_hist1`), our apparatus, full mobility route (the same 22 waypoints before the five moves above), MuJoCo Warp,
2026-11-02 (`gwbc-v6/scripts/acp/README.md` line 25, `ISSUES_LOG.md` line 326). Its definition was looser than this one: 0.5 m
arrival radius, no stand at the end (12 of the 13 tipped after the last waypoint), no randomisation written down, no time
limit beyond the clip length; 95 % interval for 13 / 50 is 16 to 40 %. That policy is a SuperMimic tracker, which this round
does not reuse. No NIST success rate has ever been measured. So under this definition the baseline is **not yet measured**;
it will be once an adapter for `acp3_v2` exists (it needs the gwbc-supermimic code on a GPU node or a CPU port).

## Answered by the user (2026-11-11)

- Time limit: 180 s per trial.
- Button presses do not count: a station is a 1 s stand inside its 0.20 m disc; the heading there is recorded, not required.
- Both 4x4s have to be stepped over; the door has to be open; the NIST route visits the pocket behind the upper 4x4 and ends
  at the landing's far end.

No open questions at the moment.

## Eval ladder (user, 2026-11-11)

"Eval shouldn't go straight to the apparatus for evals, and instead do simpler tests on our terrain map with some of the
routes we reviewed earlier." Every checkpoint is scored bottom-up. Steps 1 and 2 are **on the training map**: they say what a
policy can do per skill, they are never the apparatus result, and their tables and renders are labelled so.

**Step 1: one skill per test** (`eval/ladder.py`, `STEP1`; 50 trials each, nominal protocol, 60 s limit, same 0.20 m arrival,
stumble score and logs as above). Flat tests are on a flat floor; the others on fixed tiles of the export
`/mnt/filesystem-g4/data/terrains/extended_v1` (floor raster + the boxes that are not in the raster), levels 3 to 4 of 9.

| Test | What the robot has to do | Course |
|---|---|---|
| `flat_walk` | walk 4 m straight (2 waypoints) | flat |
| `flat_stop_stand` | walk 2 m, stop and stand 1 s, walk 2 m, stop and stand 1 s | flat |
| `flat_turn_in_place` | on the spot: turn to face back and stand 1 s, turn to face ahead and stand 1 s (the station counts only within 20 degrees of the heading) | flat |
| `flat_turn_and_return` | walk 1.5 m, then back to the start (a 180 degree turn) | flat |
| `flat_backward` | 1.5 m backward, facing ahead | flat |
| `flat_sideways` | 1 m to the left, then 2 m to the right, facing ahead | flat |
| `log_single` | step over one level log (8 cm), square, from 0.9 m before to 0.8 m past it | `single_beams_L4_v1` |
| `log_slanted` | the same over a log with one end raised (14 cm at the top; a box, not in the raster) | `single_beams_L3_v0` |
| `wedges` | 4.9 m across a pinwheel of four wedges (11 to 13 degrees, crest 0.14 to 0.17 m) | `wedges_L3_v1`, route 0 |
| `stairs_up`, `stairs_down` | a straight flight of 6 steps (rise 0.14 m, run 0.31 m) with walls and handrails: from the floor up to the middle of the landing; from there down the far flight to the floor | `stairs_L3_v0`, route 0, first 3.0 m / the rest |
| `log_corridor_walls`, `log_corridor_rails` | 6.9 m along a 1.3 m corridor over four logs, between walls / between rails on posts | `log_corridors_L3_v0`, `_v1`, route 0 |

Tile routes are kept 0.6 m inside the tile (0.3 m for the start) and end at a 1 s station, because the export's routes end as
close as 9 cm to the tile's rim, where one more step is off the course. For backward and sideways the waypoint carries the heading to keep; the standard velocity command then has a backward or
sideways component, and goal-driven policies get the target direction with a zero heading change. A log on the route has to
be stepped over (pelvis path across its centre line), as on the apparatus.

**Step 2: reviewed routes on the map**: a fixed, named subset of the routes the user reviewed (loops with turns, routes
through the main walk area, a dead end with a turn in place), unblocked ones only (every route in the export passed the route
check). The list (`eval/ladder.py` `STEP2`, pictures in `eval/out/step2_proposal/`):
`street_out_and_back` (15.5 m), `street_doorway_out_and_back` (13.3 m, through a doorway), `corridor_walls_out_and_back` and
`corridor_rails_out_and_back` (13.8 m, four logs each way), `wedge_field_loop` (9.4 m round a pinwheel), `stairs_U_turn` (7.4 m,
up a U stair to 1.8 m), `amphitheatre_loop` (10.7 m round curved steps), `home_dead_end_and_back` (14.5 m, through a doorway into
a room and back). The export has no closed loops through the home or street tiles and its corridor and room routes are 5 to
8 m, so those are walked out and back: a 1 s station at the far end, a turn on the spot, and the same way home. All eight
pass the route check (0.25 m corridor, 0.25 m step); tightest wall clearance 0.27 m.

**Step 3: the two held-out apparatuses** (everything above this section): the result against the 99 % goal.

**Gates and the skill profile (user and coordinator, 2026-11-11).** The user: 50 of 50 on the four flat walking tests is
"fair"; on one pass mark for every obstacle: "not sure how you evaluate which obstacle is easy to learn". So:

1. **The flat tests are the only hard gate:** 50 of 50 on `flat_walk`, `flat_stop_stand`, `flat_turn_in_place` and
   `flat_turn_and_return`. Backward and sideways are reported, not gated.
2. **Each obstacle skill is its own ladder of three levels on held-out courses** (`eval/ladder_synth.py`, built here, not
   tiles of the training export), 50 trials each; a level is passed at 45 of 50 and levels count in order:

   | Skill | Level 1 | Level 2 | Level 3 (our apparatus's dimensions, re-arranged) |
   |---|---|---|---|
   | `log` | 5 cm beam, square | 8.9 cm beam, 20 degrees skew | 8.9 cm 4x4 reached along a 0.51 m slot behind a wall, a 90 degree turn to cross it, a post beside the far side |
   | `wedge` | 8 degree hill, crest 0.10 m | 12 degree hill, crest 0.15 m | 2 x 2 pinwheel of 1.22 m cells, 15 degrees, crest 0.16 m, crossed over the 16 cm faces between cells |
   | `stairs_up` | 4 steps of 10 cm, run 30 cm | 5 steps of 14 cm, run 28 cm | 6 steps of 18.6 cm, run 22 cm, 1.1 m wide between walls |
   | `stairs_down` | the same flights, from the landing down | | |
   | `corridor` | 1.3 m wide, 5 m long | 1.0 m wide, two 5 cm logs | 0.87 m wide (the doorway's width), two 8.9 cm logs at 15 degrees |

   The report is a **profile**: the highest level passed per skill, with the success and clean-success counts of all three
   levels, and the weakest skill named (`<run>/step1.txt` and `.json`).
3. **Step 2 routes are tagged with the skills and levels they need;** a checkpoint runs the routes whose skills it has
   passed, so a policy good at stairs but not at wedges still gets its stair routes scored. The eight routes (approved by the
   coordinator 2026-11-11) and their tags (`eval/ladder.py`, `STEP2_NEEDS`): `street_out_and_back` wedge 1; `street_doorway_out_and_back`
   wedge 1 and corridor 3; `corridor_walls_out_and_back` and `corridor_rails_out_and_back` log 2 and corridor 1; `wedge_field_loop`
   wedge 3; `stairs_U_turn` stairs_up 2; `amphitheatre_loop` stairs_up 2 and stairs_down 2; `home_dead_end_and_back` corridor 3.
4. **The apparatuses (step 3)** are run when every skill is passed at level 3, and in any case for the best checkpoint of
   each track once a day, so there is always a current apparatus number.
5. **Difficulty is measured, not assumed:** `eval/out/profile_table.*` keeps success per skill and level for every checkpoint
   and track scored, so the order in which each method learns the obstacles shows; each report names the track's weakest skill.

The baseline pair is run through the whole profile as the reference. The first version of step 1 (one tile of the training
export per skill, the table further up) is kept as `step1_v0` for continuity.

**Known limits of steps 1 and 2 as built:** the step-1 courses are built by hand to the dimensions above, one course per
skill and level (not a random family of them); step 2 uses tiles of the training export. Meshes
that are not in the raster (cylinders, stones, bushes) become their bounding boxes. One tile per skill: a test says "this
log", not "logs in general".
Found 2026-11-12: such boxes are in the physics but not in the walk raster, so neither the height scan nor the route check's step
test sees them, and the wall test starts 0.30 m above the ground. `street_doorway_out_and_back` has a block, a rock and a plant on
its centre line (all baseline trials fall at the block); its rows are marked COURSE DEFECT and are not results until the route is
fixed (`eval/ladder.py` `STEP2_DEFECT`). The other seven routes have no box on their path.
**Fixed the same day:** (a) the route check (`check_routes.py`, `check_floor_obstacles`) tests every physics box that stands on the
floor and is not a 4x4, at every height from 5 cm up to the 0.30 m where the wall band starts. A leg that passes closer than
0.18 m (the legs' half width: feet 0.10 m either side plus half a sole and 2 cm) is blocked; closer than 0.25 m is printed as
"near". (b) On step-2 courses the height scan reads a scan raster: the walk raster raised to the top of every such box
(`ladder.py` `add_scan_raster`, `adapters/base.py`); the physics height field stays the walk raster. Every summary records
`scan`. (c) `street_doorway_out_and_back` detours south of the block: (-1.6, 1.0), (-0.6, 1.0) replace the export point (-1.5, 1.5),
13.6 m. All eight routes pass. Step-2 rows run before the fix used the walk raster only for the scan (their `scan` field is
missing). On the apparatuses the scan is still the walk raster: our route's leg 10 passes 0.16 m from the foot of a brace at
(3.61, 1.48) that the raster does not hold (blocked by (a); legs 7-11 "near"). It is the held-out route, so it is left to the
coordinator.
**Superseded 2026-12-01 (user: "make sure such discrepancies don't creep up into training or evals"):** on every course the perfect-map
height scan reads `app.scan_height` = `eval/seen_map.py` `attach`, built by `x2.build` from the same objects as the physics: the height
field plus every box in contact (solids and walls), boxes more than 1.2 m above the ground under them and the route's floor left out
(door headers), hair cracks under a cell filled. Not selectable. The harness's `seen_gate` (every Trial and `main`, exit 3) audits it
against the compiled model (rays down into the terrain and wall groups) along the route +-0.6 m and refuses on any point off by more
than 3 cm (override `EVAL_ALLOW_SEEN_MISMATCH=1`, printed, recorded in realism.txt). Before: our apparatus 52 of 1007 points off (worst
1.12 m: deck plate, posts and walls missing from the walk raster), stairs_up_L3 24, stairs_down_L3 22 (2.12 m), log_L3 1, wedge_L3 1,
street_out_and_back 2; after: 0 on all 29 courses. Audit any course: `models/acp/code/tools/audit_seen_phys_eval.py [--legacy]`.
Scores before this date used the old scan; the release baseline was re-scored (`eval/out/baseline_release_20261201_seenmap`, same
50 seeds): perfect maps 26 / 50 (was 42; 12 of the 24 failures at waypoint 12 "button 3": 6 stalls + 6 falls; the button stands
0.3 m from a 1.5 m post and a 0.9-1.0 m wall that the old scan did not show), student clean 42 / 50 (42), student + noise 45 / 50
(46). These are the baseline for later checkpoints.

**Plant (user, 2026-11-11):** a policy is always run under the X2 plant it was trained with, taken from its adapter card (name
and per-joint kp, kd); the harness default is only for test fixtures. Every summary, table and render label states the plant.
A hand-over whose card does not state its plant and gains is refused. The 2 November baseline pair runs under
`vendor_20260823` (its checkpoint's own setting; the exported gains equal that plant's exactly).


## Strict stand (coordinator's decision of 2026-11-12, implementing the user's "a station is a 1 s stand"; confirmed by the user 2026-11-12)

Found by the eval monitor: under the disc-only check a robot that walks slowly through a station's 0.20 m disc, or is airborne
or stepping off the landing during the end stand, was scored as standing (our apparatus, ACP 4250, seed 1035: both feet off
the deck with 0 N load at the instant it was scored a success). The rule is tightened to mean what the user's rule says:

- **A station counts** when, for 1 s without a break: the pelvis is inside the 0.20 m disc (and within 0.30 m of standing
  height), the two feet together carry at least **50 % of the robot's weight** (so never both at 0 N), and the pelvis'
  horizontal speed stays **under 0.15 m/s**. The 1 s counts only while all three hold; the robot keeps the station command
  until it has stood (so entering the disc at walking speed and then stopping is fine).
- **The end stand** (1 s after the last waypoint): the same three conditions for the whole 1 s (when the last waypoint is
  itself a station; on ladder tests that end without a station only "upright" is checked), and the robot still upright
  **2 s after** the end stand (the trial runs on with a stand command). The other stations need no extra check: any fall
  later in the trial fails it anyway.
- **Reported:** the strict-stand success is the **main number** (`strict_successes`, `STAND_RULE=strict`, the harness default
  from 2026-11-12). The old disc-only count (`STAND_RULE=disc`: stations advance on 1 s inside the disc, success = still up
  1 s after the last waypoint) is reported beside it for every apparatus result, from its own run with the same seeds, so
  earlier results stay comparable. A disc run also checks the strict conditions on the window that counted
  (`strict_success` there is a lower bound, since a loose station is not retried). Every table says which rule each number uses;
  results made before 2026-11-12 09:00 UTC are disc-only.
- **Travel after a station** (the "does not stop" measure, in every apparatus and ladder output): the pelvis path length in
  the 1 s after each station counted (`station_travel_1s` in the summary: per station, how many trials reached it, median,
  maximum, and how many moved more than 0.2 m; `station_travel_1s_m` in trials.csv, `!` marks a station that failed the
  strict check in a disc run).
- Constants `STRICT_LOAD`, `STRICT_SPEED`, `STRICT_POST_END`, `TRAVEL_AFTER`, `STAND_RULE` in `eval/harness.py`.
- Course decisions the same day: the question about button 5's distance from the landing's y edge is withdrawn (the end-stand
  falls are at the west edge, x 9.74, after the robot fails to stop); the route is unchanged. The landing deck is in the
  physics twice (walk raster and box `wall_202`, top 1.118 m); it stays, labelled: with the box out of contact
  (`APP_NOCONTACT_WALLS=202`, a test option) ACP 4250 scored 13/50 against 17/50 with no systematic change.
- **End stand with retry (coordinator's decision of 2026-11-12, 11:50 UTC; confirmed by the user 2026-11-12: "i think its fine to take corrective steps, but the 1s should count from after the step").** The end stand is treated
  like a station: it counts once a continuous 1 s strict stand (in the last station's disc, feet carrying at least 50 % of the
  weight, pelvis under 0.15 m/s) is reached at the last station at any time before the trial's time limit (and within 45 s of the
  last waypoint counting), followed by 2 s upright; a re-balancing step restarts the 1 s, it does not fail the trial. Reason:
  stations already work that way, and the user's rule is "a 1 s stand", not "2 s without a correction". Harness: `END_RETRY=1`
  (made the default once the s2_v2 5750 200 + 200 run that started before it has finished); every result records `end_retry`
  and the number of corrections (`end_breaks`). Results before this decision used the end stand without retry.

## Ladder courses padded with flat floor (eval monitor, coordinator's decision of 2026-11-12)

Every ladder course (steps 1 and 2) was an 8 m height field that ended in nothing. A depth camera reads the missing ground as a
drop about 1 m ahead of a station near the course end, which a policy trained on large terrain never sees on flat ground. Found on
SSR r7 2250 (corridor level 1: 0/50, stops 0.21 m short of the last station, 1.1 m from the course edge; 119 of 1,296 depth pixels
read "nothing"). TEST with an endless ground plane under the course: SSR corridor L1 0/50 -> 20/20 (standard and floor40), Hiking
3000 street 37/50 -> 10/10. Fix from 2026-11-12 ~16:40 UTC: every ladder course is padded with flat floor 3 m beyond its edge (the
median height of the border cells), in the physics height field and in the scans / depth, which all read the same grid
(`eval/ladder.py`, `PAD_M`, `LADDER_PAD_M=0` reproduces the old courses). Each ladder summary records `course_padding_m`; rows run
before the fix carry no such field and are marked "before the edge fix" in reports. ACP's height scan was not affected (scan lookups
clamp to the last row of the raster, which continues the floor). The two apparatuses are walled rooms and are unchanged.

## Station legs (user, 2026-11-12; being implemented by the eval monitor)

The user: "instead of just the full route success rate, we should spawn, with some randomness, the robot at each manipulation and
see if it can make up to the next station successfully. This gives better view of the progress." Beside the full route, every
scored checkpoint is run on each leg of an apparatus on its own: start to button 1, button 1 to 2, 2 to 3, 3 to 4, 4 to 5 (the
full route's waypoints between those stations). The robot is spawned standing at the leg's first station with a random position
inside the 0.20 m disc and a heading within 20 degrees of the station's, gets 1 s of stand command, and must reach the next
station and hold the strict stand there. 50 trials per leg, seeds 1000-1049. Reported per leg with falls, stalls and where; the
product of the leg rates is shown beside the full-route rate. The full route remains the result against the 99 % goal. The eval
monitor fills in the final spawn rule and constants here when the first runs are done.

**Order (user, 2026-11-12):** "we should do the full route only after the model runs pass all of the individual stations." The
full route is run only when every leg passes (45 of 50 on each leg, the coordinator's mark, to be confirmed by the user);
otherwise the checkpoint is reported by its leg scores with "full route not run".

## Station legs (user, 2026-11-12)

The user: "instead of just the full route success rate, we should spawn, with some randomness, the robot at each manipulation and see
if it can make up to the next station successfully. This gives better view of the progress." and "May be we should do the full route
only after the model runs pass all of the individual stations." Implemented in `eval/legs.py` (constants at its top).

- **Legs (ours):** start -> button 1, button 1 -> 2, 2 -> 3, 3 -> 4, 4 -> 5, over the full route's own waypoints between those
  stations (NIST: its stations likewise). A 4x4 crossed by a leg's own path has to be stepped over.
- **Spawn:** leg 1 as a full trial (route start, nominal jitter). Legs 2-5: standing at the leg's first station, position uniform in
  its 0.20 m arrival disc, heading = the station heading +- 20 deg, drawn per seed (seeds 1000-1049); a draw is rejected and redrawn
  (up to 200 times) if the ground under the soles is not one plane (residual over a 0.26 x 0.40 m sole area > 2 cm; buttons 3 and 4
  stand on the 15 degree ramps, so "level" means no edge or step under the feet) or a wall / post box is within 0.25 m of the pelvis.
  Share of clean draws at the stations: button 1 51 %, button 2 31 %, button 3 37 %, button 4 66 % (the rest are redrawn). The rest of
  the nominal protocol is unchanged. Before the first waypoint the robot gets 1 s of stand command at its spawn pose (target where it
  stands, its spawn heading, hold), so every adapter's history fills with real standing frames: ACP's proprio history and its
  planner input (history, goal = stand, scan), SSR's 5-frame history and GRU (zero at reset, then 1 s of standing), Hiking's 8-step
  proprio and depth histories. Adapters reset exactly as at a route start.
- **Success:** the leg's last station counts under the strict rule (1 s stand, corrective steps allowed, the 1 s counted after the
  step); for the last leg the end stand as in a full trial. Falls, stalls (45 s) and leaving the course as in a full trial. Time limit
  per leg: 180 s x leg length / route length, at least 60 s, plus the 1 s stand.
- **Report:** per leg successes / 50 with the 95 % interval, falls, stalls and where; the product of the five leg rates beside the
  full-route rate.
- **Order per checkpoint (user):** flat gate and gait numbers, level 1, routes, then the five station legs; the full route (50, then
  200 for a candidate) only when every leg passes. Pass mark (coordinator's recommendation, to be confirmed by the user): 45 of 50 on
  each leg. A checkpoint that fails a leg is reported by its leg scores with "full route not run: leg X at N/50". Exceptions: ACP
  7000's 200 started before this rule finishes; an ACP pair gets 50 full-route trials if ACP's stage-3 rule needs the number.

## Final-station stop (user, 2026-11-13; agentic/docs/USER_RULES.md "Final-station stop")
Every adapter commands toward the final station until within 0.2 m. A trial ending in a stable stand within 0.4 m of the final station
(outside 0.2 m) is a success flagged "stopped short"; reports give the headline count (0.2 m + stopped short) and the strict 0.2 m count.

Implementation (eval monitor, 2026-11-13, live in the scorer from 16:43 UTC):
- `eval/harness.py` `SHORT_R = 0.40`. A trial is `stopped_short` when it is not a strict success, its outcome is "stalled", "time
  limit" or "not a stand: end stand never held", every waypoint before the last was reached, no earlier station failed the strict
  stand, no 4x4 was gone round, and its last 1 s (END_STAND) was a continuous strict stand (feet >= 50 % of the weight, pelvis
  < 0.15 m/s, standing height within Z_TOL, heading within the station's tolerance if it has one) with the pelvis within 0.4 m
  of the final station. Only for routes whose last waypoint is a station. The outcome (reason) and the strict count do not change.
  Per trial: `stopped_short`, `headline_success`, `end_dist_m` (also trials.csv). Per summary: `headline_successes`,
  `headline_ci95`, `stopped_short` beside `strict_successes`.
- Main number: the headline count (ladder tables and flat gate / skill profile, legs and their product, the scorer's flat, legs,
  route, train columns and route-eligibility). The strict 0.2 m count is reported beside it: ladder column STRICT, legs.txt
  "strict", results.csv `flat_strict`, `legs_strict`, `product_strict`, `route_strict`, `train_strict`, `stopped_short`;
  train_results.csv `strict_successes`, `stopped_short`. Results scored before the rule have no headline: their main number
  is the strict count (blank new columns).
- Adapters: Hiking's card command stands within `HIKING_STOP_R` = 0.20 m of a station (was the card's 0.4 m), and also stands
  when an overshot station is behind it within 0.4 m (no turn on the spot). Between 0.20 and 0.4 m it commands at least
  0.5 m/s forward (`HIKING_RING_VMIN`; the policy marks time in place at 0.4 m/s) and stands after 6 s there without reaching
  the disc (`HIKING_RING_T`). `HIKING_STOP_R=0.4` restores the old rule. SSR (harness command, floor40, keep) and ACP (goal
  bounded at goal_r toward the waypoint) already command until the 0.20 m disc: unchanged.
- Thread count: the eval runs single-threaded maths (OMP / MKL / OPENBLAS_NUM_THREADS = 1). A multi-threaded regression run
  changed 3 of the 10 trials (all baseline-adapter); harness.py and regression.py now default these to 1 before numpy loads.

## Extended-map routes as a pass mark (user, 2026-11-27)
From the ACP extended_v5 fine-tune on, a checkpoint is judged on our apparatus and on the routes of terrain-park extended_v5
(17 sections: the original nine, stepping stones, nosed stairs, wedge field, 4x4 pile, real-place stairs, loose debris, obstacle
course, slopes; straight, curved and turn-in-place routes). Target 98-99 % on both. Quick check per checkpoint: 306 routes, 18 per
section, seed 5 (`models/acp_depth/probe_routes_perfect.py`, table by `route_table.py`); confirmation: at least 100 routes per
section. A route counts as passed on the same rule as a ladder course (`eval/ladder.py`: every waypoint within 0.2 m, stations
held 1 s, no fall). Perfect-map baseline before the fine-tune (s3_v2): 511 / 612 (83 %) with the hold-heading fix of 2026-11-27 (470 without it).
Stepping-stone routes changed on 2026-11-28 (user: "apply both fixes to the eval tile as well - yes please. Remove all in place turns
on stepping stones. We are no where near that level and don't have compute to train those"): (1) the footprints kind's waypoints are
the pad centres, left and right in turn (they were at y = 0, in the slot between the two pad rows at pit height, so no walk could
count them: 0 / 12 at level 0 while the other four kinds passed 72 / 72); (2) no turn-in-place routes on stepping stones at any
level (140 removed; 140 plain crossings remain, 20 of them the fixed footprints routes). The tile geometry is unchanged. Stepping-stone
scores from exports scored after this change are NOT comparable with earlier ones (earlier: 6-8 / 18 with routes that could not
pass); the quick check still draws 18 routes for the section (seed 5), now all crossings. Old file: node
tracks/acp/_trash/pre_ss_turnfix_20261128/eval_set/.
Stumbles on the routes (user, 2026-11-27: "And with minimal stumbles - we haven't added an evaluation criteria for that"): each
route's clean flag and stumble penalty (definitions above) are reported per section beside the pass count (`route_table.py`:
"passed / walked (clean %, mean penalty)"). Target with the 98-99 %: clean on at least 90 % of the routes of every section and a
mean stumble penalty of at most 0.5 per route. Turn in place (user, 2026-11-28: "Stumbles at turn in place are acceptable as
there is not much we can know about height map behind without camera"): side hits while turning in place at a station do not
count against the clean target or the penalty target; the pass (no fall, waypoints, station held) still counts in full. Until
the scorer tags hits by phase, read the turn-in-place row's clean % and penalty as information only. Baseline s3_v2 on perfect maps: clean 38 % overall, mean penalty 3.38; 4x4
sections, wedge field and nosed stairs 0 % clean with penalties 6-8. Side-hit classes (2026-11-27): besides 4x4, wedge and stair, the faces of blocks and
stepping stones in the raster (`block`, `stone`), loose pieces (`loose`) and bushes (`bush`) count, so every section's stumbles
are scored (renders: orange, purple, pink, green). Clean means no side hit of any of these classes. s3_v2 on perfect maps with
them (36 routes each): blocks 33 passed, 3 % clean, penalty 3.51; stepping stones 8, 6 %, 5.09; loose debris 31, 17 %, 9.62;
slopes 33, 89 %, 0.04; homes 29, 31 %, 4.12.

## 2026-11-30 Eval physics changed: solid obstacles everywhere (user: "I don't want to see that issue again anywhere")
Every eval course (apparatus, ladders, ladder_synth, train_terrains; eval/audit_courses.py: 111 courses, 0 uncovered steps) is now built
by eval/solid_course.py: smooth ground in the height field, every obstacle, wall, rail and post a solid box with its full rotation.
eval/harness.py refuses any course that fails the audit (solid_gate, exit 3; override only SIM_REALISM_OVERRIDE="solid_obstacles=off",
printed and recorded). The old cell-box floor (default since 2026-11-12) and the raw height field are refused. Eval numbers from before
2026-11-30 are NOT directly comparable with numbers after it.

## 2026-11-30 (later) Contact physics changed again: obstacles = floor contact, foot perimeter ring
config/sim_realism.yaml (contact section) now sets the floor and every obstacle to the same contact (solref [0.01, 1], priority 1) and
adds a ring of 10 collision spheres per foot (toe 3, heel 3, side 4; 1.5 cm above the sole spheres; obstacles only), replacing the
terrain foot box, in training (ACP_BOX_SOLREF=0.01, ACP_FOOT_RING=1), eval (eval/x2.py), harvest and the deploy sim; every gate refuses
a mismatch. Eval / deploy-sim numbers from before this change are not directly comparable (boxes were 0.02, softer; eval and deploy sim
had no front-of-foot collider at all).

## 2026-11-30 (late) New reference: release pair (s3_v2 23,000) under the current physics (solid courses, floor contact, foot ring)
Eval agent, desktop; gates passed, no override (realism sha b95e8ccd). Output, scripts and logs: eval/out/baseline_release_20261130/
(apparatus/, apparatus_table.txt, table.py, run_apparatus.sh; deploy_sim/ from models/acp/code/ops/desk_score_next1.sh).
Apparatus "ours", 50 seeds 2000-2049, ACP_GOAL_R 0.2, ACP_LOOKAHEAD 0.3 (headline = strict for all; Wilson 95 % CI):
- perfect maps (acp:ACPHandover): 42 / 50 (71-92 %); falls: 4x4s 7, ramps 1. Pre-change reference was 48-49 / 50: the new contact costs ~6 on the 4x4s.
- waist student fine_y3_last, clean depth, no delay: 42 / 50 (71-92 %); falls: stairs 4, 4x4s 3, landing 1.
- fine_y3_last, D435 noise + 60-120 ms delay + hidden mount error (score_delay_dr.sh rel condition): 46 / 50 (81-97 %); falls 4x4s 3, ramps 1.
  The three are within each other's CIs (50 trials each); clean (no side hit) 0 / 50 in all three.
Deploy sim (perfect maps, strike perturbation on), grades good / mixed / bad: beams10 square-on walks 1/1/8, 1/1/8, 0/2/8;
angled 20 deg 0/0/10, 0/1/9; stairs2 risers 1/5/14 of 20; blocks12 1/0/11; map use: occupancy flip share 0.70,
landing shift mean 3.8 cm (p90 10 cm). Flat 3 walks + turns: see deploy_sim/flat/flat_agg.txt and next1_summary output (finished after this entry).

## 2026-12-01 Every checkpoint: apparatus and 306 routes, with and without the strike perturbation (user)
User: "make sure the evals also use the latest up to date maps with all solids etc including the stumble perturbations". Each fine-tune
checkpoint is scored on perfect maps, current physics (solid courses, floor contact, foot ring, seen map; solid and seen gates on, no
override): apparatus 50 seeds and the 306-route quick check (extended_v5, routes_plan_20261128.json), each plain and with the strike
perturbation read from config/sim_realism.yaml strike_perturbation.training_* (STRIKE_PERT=config, eval/strike_phys.py; 2026-12-01: probability, per-strike c and cap ranges, hold, refractory, release rule; 4x4, log and block faces)
(the eval's own fixed numbers, used until 2026-12-01 for diagnosis, differed from training: fixed c, every strike, 4x4 / stair faces;
the eval harness's config entry did not cover the strike, so nothing refused it - user: "this is like 10th time reminding to avoid such
inconsistencies"). Desktop maps checked byte-identical to the node's evalkit copy.
Known defect: 2 real_stairs routes (L2_v11_r7, L6_v6_r8) are refused by the solid gate (4-5 height-field steps outside solid boxes),
so the quick check scores 304 of 306 until eval/solid_course.py covers them.

## 2026-12-01 Riser tilt fix: phantom slab removed from 'ours' (user: "get rid of that red slab artifact")
models/acp/code/tools/solid_prims.py raster_risers: a top edge steeper than MAX_TILT = 30 deg is a spike, not a slope; its box now stands
upright at the higher end's height on its own cells instead of tilting (a 72 deg tilt laid solid_39 flat 0.24 m onto open ramp at button 3;
docs/FINDINGS.md). On 'ours': 286 solid boxes, 0 tilted over 30 deg (max 28.3), nothing above 0.2 m at x 5.90-6.08 y 2.0-2.2 except the two
boxes on the valve lever's own cells (x 6.04-6.14); solid gate and seen gate pass. eval/solid_course.py's cache key includes solid_prims.py,
so every course rebuilds. Apparatus numbers on 'ours' from before this fix are not directly comparable (release re-scored:
eval/out/baseline_release_20261201_nophantom). Training data: the import (tools/import_extended_v5.py) uses the same function; the data the
running fine-tune uses was imported before the fix (audit of it running).

## 2026-12-01 Route rules v2: variation, gamepad-driven runs, station rules (user; all opt-in, default off)
User, 2026-12-01: routes "in the middle with max clearance between walls and in the middle tall posts"; "do in place turns after
reaching the buttons ... turn towards the direction of clean area, rather turning into tall structures"; per-run small variation and
some gamepad-driven runs, the old fixed-route score kept beside the new one; at a button "walk towards the station, then we can turn
the torso a bit to the left, stretch hand and press button without going so close to it"; "x2 arms can easily reach 30cm away button".
Then: evaluation moves to the apparatus built from the official CAD (`ours_v2`); these rules are course-independent and are applied
there. Code: `eval/route_v2.py`; tests: `eval/test_route_v2.py` (synthetic course + harness plumbing, CPU, seconds).
- **Tall structure** (what clearance is measured to): every wall-file box (walls, jambs, posts, panels, rails, braces) between 0.10 and
  1.30 m above the ground under it, a tilted box (leaning brace) counted down to the ground (user: "stay away at 6 - too close to the
  side leaning beam at post"); every solid of `eval/solid_course.py` standing more than 0.25 m over the ground beside it; raster steps
  over 0.25 m within 0.12 m. A 4x4 (0.089 m), a ramp or a 0.186 m riser is not tall. Clearance = exact distance transform, 2 cm grid.
- **Per-trial variation** (`APP_VARY=1`, route file with a `vary` block): pass-through waypoints shifted up to +-0.15 m perpendicular
  to the path and their headings +-15 deg, drawn from (trial seed, 7919), so reproducible and independent of the harness's own draws.
  Stations, turn and back-up waypoints, and points whose base clearance is under 0.30 m are not moved. A shifted point is redrawn
  until it has >= 0.30 m clearance, no ground face within 0.10 m (no target on or in an obstacle) and its arrival disc off every 4x4;
  the whole draw is redrawn while a 4x4 crossing changes (same beams, 62-90 deg, >= 0.27 m from the ends) or a leg gets tighter than
  min(its base clearance, 0.30 m). `check_routes.py ours --vary 50` runs the route check on 50 draws.
- **Pad column fix (eval monitor, 2026-12-08):** the 150-trial tables (fixed / vary / pad x seeds 2000-2049) ran the pad column with
  `APP_VARY=1 APP_PAD=1` alone, so only 10 of its 50 trials were gamepad-driven; the other 40 repeated the vary trials of the same seeds
  (deterministic sim: identical results, 40/40 for every checkpoint scored 2026-12-06/07). Those tables hold 110 independent trials, not 150.
  From 2026-12-08 the third column is `padall` (`APP_PAD_EVERY=1`: every trial pad-driven); check with
  `eval/out/nist_v4_app_20261206/tools/test_tea_pad.py`. `padall` numbers are not comparable with old `pad` numbers.
- **Gamepad-driven trials** (`APP_PAD=1`; trials with seed % `APP_PAD_EVERY` (default 5) == 0, i.e. 10 of seeds 2000-2049): the target
  fed to the policy follows `models/acp/code/acp/pad_routes.py` (its functions are imported): the route polyline point at s_proj + L,
  L ~ U(0.8, 1.2) m per trial, refreshed every 5 control steps (0.1 s), clamped at sharp vertices (> 30 deg) and stations until 0.2 m
  before them, shortened on bends to a 4 cm chord (not below 0.3 m); goal (cos b, sin b, b), b clamped to +-1 rad (deploy PadGoal).
  Once the target reaches the current station the station is the target with the normal station rules (pad_routes "end" rule); in-place
  turns get PadGoal's turn goal (0, 0, b); a back-up gets the back stick (-1, 0, held-heading error). A pass-through waypoint counts in
  a pad trial when the robot's projection on the route passes it (the stick does not aim at the disc); stations still need the disc
  and the 1 s stand; 4x4 crossing, fall and off-course rules unchanged. Results carry `pad_driven`, `pad_steps`, `route_varied`,
  `route_xy`; the run meta carries `route_file`, `route_vary`, `route_pad`.
- **Station rules** (route builder: `route_v2.place_station`, `station_waypoints`): the stop is the point with the most clearance
  (>= 0.35 m to tall structure, off obstacles) from which the near-side shoulder (MJCF: 0.19 m beside, 0.41 m above the pelvis) is
  within 0.30 m horizontally of the target and the target lies 30-120 deg to that side; the robot faces the walking direction, with an
  approach waypoint 0.5-1.2 m back on that heading. (Straight arm, shoulder to farthest hand vertex: 0.59 m.) After the 1 s hold:
  in-place turn waypoints (kind `turn`, hold 0.3 s, faced within 20 deg, at most 60 deg each, so the shortest-wrap heading error of
  the harness and the ACP adapter always turns the chosen way) to the heading of the next leg, the shorter way unless the longer way
  keeps >= 0.05 m more least free distance over its sweep (180 deg: by the mean). If the best sweep has under 0.35 m free distance and
  a point 0.30 m straight back is roomier, a back-up waypoint (kind `backup`, `face_deg` = the stop heading) comes first and the turn
  is made there. Turn waypoints are not stations: no strict-stand check, no station record. Verified on the release pair, one trial
  each on our old apparatus (route_v2): every turn went the chosen way (yaw change signs from the trajectory).
- **Route files:** `APP_ROUTE=<file>` makes `eval/apparatus.py` load that route file of `ours` (default `route.json`, unchanged).
  `eval/tools/build_route_v2.py` built `route_v2.json` for the old `ours` (in its data folder beside route.json; check_routes PASS,
  50 of 50 draws PASS; the old route.json now FAILS check_routes at the brace (3.61, 1.48), as noted above). It was not scored: the
  user moved evaluation to `ours_v2` the same day. Its button-3 stop uses the 0.30 m reach rule ((5.58, 2.09), heading 10 deg).

## 2026-12-01 ours_v2: the official apparatus (user: "lets start evaluating against official apparatus")
Our eval apparatus `ours` is the user's own design built from the rules pictures; the organisers' CAD (`LocoManipulationTestbed.dae`,
unchanged 2026-10-23..11-18) differs in ways that change walking (4x4 V at 47 degrees with no gap, ramp cell layout, station
positions, a 1.57 m valve post near button 3 that only ours has, small wall 0.61 vs 0.91 m, stairs 5 x 20.3 cm vs 6 x 18.6 cm,
landing 1.02 vs 1.12 m; comparison: docs/findings/apparatus_official_vs_ours_20261201.png). **`--apparatus ours_v2`** is the
official apparatus in our frame (`eval/data/apparatus/ours_v2/README.md`): raster from the official MuJoCo scene by the user's
hmap pipeline, every obstacle a box from the CAD parts (`eval/build_ours_v2.py`; 174 terrain solids, 432 wall boxes, each within 3
cm of its mesh), the ramps in the raster. `eval/apparatus.py` reads an optional route key `solids` (source primitives for
eval/solid_course.py); courses without it are unchanged.
- **Route** (`eval/tools/build_route_ours_v2.py`): November rules, floor target regions A1, A2 (4x4 V), B1, B2 (ramps, Z pattern),
  C1, C2 (either side of the small wall), D (landing end); centres from the rules picture, **approximate +-0.2 m**; station rule:
  stop within 0.30 m, facing the walking direction, turn in place toward the open side. check_routes PASS, --vary 50: 50/50.
- **Headline vs stairs (user, 2026-12-01: "5 steps of 20.3 cm, 77 cm wide -- that was my bigger concern ... didn't want that to be
  part of our testing until we get to the 99% success on our training routes"):** the ours_v2 headline is start -> door -> 4x4 V ->
  ramps -> flat/wall up to the C2 hold (sections door, 4x4s, ramps, flat completed, both 4x4s crossed; route key
  `headline_sections`); the second number continues up the official stairs to the D region (the harness's success). Never quote
  the stairs number as the headline. (Measured clear width between the stair's side ledgers: 0.84 m; treads 0.91 m.)
- **Gates:** solid audit 0 uncovered faces, riser_reach 0 of 101, seen map 0 of 809 points off; no override. Runs pin the
  solid_prims version used (`eval/out/ours_v2_build/env.sh`: ACP_TOOLS_DIR = a frozen copy, sha1 ce841e78c626, own solid cache) so
  a concurrent edit of solid_prims cannot change the physics mid-run.
- **Scores:** `eval/out/ours_v2_scores/<ckpt>_<plain|strike>_<fixed|vary|pad>/run`, table by `eval/out/ours_v2_build/summarize.py`.

## 2026-12-01 Desktop scorer v3: solid code frozen per course, official apparatus added
The ACP agent is rewriting solid_prims.raster_risers (clip every riser to its source cells) in the shared file; checkpoint 27,000 was
scored partly on a half-finished version (22 gauntlet routes refused). Its outputs moved to eval/out/_inconsistent_solid_prims_20261201/
and 27,000 is re-scored. eval/out/ft1_watch/watch3.sh pins solid_prims per course with ACP_TOOLS_DIR + its own SOLID_COURSE_CACHE:
every course at the riser-clip build copy eval/out/ours_v2_build/frozen_tools (sha1 ce841e78c626; git HEAD is refused by the new
riser_reach gate: phantom risers reach 0.52 m on 'ours'). Checked: 'ours' passes the solid gate (incl. riser_reach) and the seen gate with it.
Scores from 27,000 on are on these solids; earlier checkpoints are not directly comparable. Per checkpoint (500 first):
ours apparatus, routes, both with STRIKE_PERT=config, and ours_v2 fixed route. When the riser fix is final, both courses are rebuilt
with it and the release plus the current checkpoint are re-scored once.

## 2026-12-01 Route eval without the skipped types (user)
models/acp_depth/routes_plan_20261201.json: routes_plan_20261128.json minus gauntlet, stepping_stones and loose_debris (53 courses; the
user skipped them in training, so their scores were noise), plus 53 held-out routes (seed 20261201; tiles / routes not in the training
goal data) for single_beams +11, beam_fields +11, stairs +10, real_stairs +11, nosed_stairs +10: 305 courses, 4x4 and stair types 28-29
routes each, the rest 18. Beam pile stays (it returns to training). Scorer v4 (eval/out/ft1_watch/watch4.sh) uses it from the checkpoint
after 28,250, with a stall guard (a route run whose log does not grow for 15 min is stopped by its PIDs). Route totals from v4 on are not
comparable with the old plan's; per-type numbers of the 252 kept courses are.

## 2026-12-03 Apparatus geometry in training: seen geometry, unseen routes (user: "Apparatus fine-tune - do this"; first run ACP C_app_1gpu)
**Apparatus geometry in training (from the first fine-tune that uses `ft_s3_df_v5zb_app.json`, 2026-12-03 on).** The families
`ext_app_ours` and `ext_app_nist` put both apparatuses, whole and in their eval geometry, into ACP training with training-only
routes. The eval routes stay held out: `apparatus/ours/route.json`, `apparatus/ours/route_v2.json`, the NIST `route.json`
(`eval/data/apparatus/ours_v2/route.json`), and every APP_VARY / APP_PAD draw of them. The builder refuses a training route that
holds three official stations in the official order or lies over 85 % within 0.20 m of an official route. From that checkpoint
on, an ACP apparatus score means **seen geometry, unseen routes**; it is no longer a held-out-course result. Scores of earlier
checkpoints and of tracks without these families keep the old meaning; the scoreboard marks the switch per checkpoint. The
held-out-course question is then answered by the extended_v5 held-out routes and the ladders only.
First checkpoint with these families: C_app_1gpu after 35,250 (pairs pair_C_app_1gpu_<it>); detail docs/findings/APPARATUS_TILES_20261203.md.

## 2026-12-04 Course version ours_v3 (ramp slabs removed) and hold latch v2 (user, 2026-12-03: "Fix them")
**Apparatus scores before 2026-12-04 are on ours_v2 with slabs on the ramps and hold latch v1; they are not comparable with scores
on ours_v3 (latch v1 is kept: v2 was measured and not adopted, below).** Old results (`eval/out/ours_v2_scores`, acp2 `eval/apparatus_C`, the desktop watchers' series) keep their
old-course label and are not re-labelled. Every `summary.json` now carries `course_version`, `slope_gate` and `hold_latch`.

**Course.** `--apparatus ours_v3` = the ours_v2 data (CAD raster, walls, CAD solids, routes, APP_VARY / APP_PAD draws: all unchanged)
with riser tops that follow sloped surfaces. Defect (docs/findings/RENDER_REVIEW_C_APP_20261203.md): `eval/solid_course.py` made
riser boxes 16 cm deep with a flat or edge-tilted top; under a 15 deg ramp face they stood out of the face. Fix:
`solid_course.solidify(..., slope_tops=True)` cuts every riser whose top is more than 1 cm over the raster into 3 cm pieces and
lowers each piece to the raster under it (by its least excess, so never below a raster cell); footprints, rotations and bottoms are
unchanged. Default `slope_tops=False` is the 2026-11-30 build, bit-identical for existing callers (checked against the committed
builder: same grid, same 288 boxes). `Apparatus("ours_v3")` sets it; its cache is `<solid cache>/slope_tops/`. `ours_s` is the
same for the old apparatus `ours`.

| Course (frozen solid_prims ce841e78c626) | sloped walkable cells over 2 cm (slope gate) | ramp zone, cells over 2 cm above (review's measure) | max above on slopes | boxes | solid audit / riser reach / seen map / routes |
|---|---|---|---|---|---|
| ours_v2 (before) | 1,120 of 12,164 (9.21 %) REFUSED | 1,417 of 13,537 (10.5 %) | 11.5 cm | 304 | 0 uncovered / 0 past 3 cm / pass / pass |
| **ours_v3 (after)** | **20 of 12,164 (0.16 %) PASS** | 130 of 13,537 (1.0 %; the rest is CAD solids standing on the ramps and one-cell edges) | 3.2 cm (9 cells beside the wall at x 5.7 y 2.3, unchanged) | 2,418 | 0 uncovered / 0 past 3 cm / pass / fixed route PASS, 50 of 50 varied draws PASS |
| ours (old apparatus) | 604 of 13,415 (4.50 %) REFUSED: 102 above (max 21.7 cm), 502 below | 145 of 13,930 | 21.7 cm | 405 | 0 uncovered |
| ours_s | 502 of 13,415 (3.74 %) REFUSED: 0 above, 502 below | 13 of 13,930 | 1.6 cm | 2,850 | 0 uncovered |

`ours` is NOT fixed by this: on six ramp side edges a strip two cells (4 cm) wide is up to 13 cm BELOW the raster in both builds
(the raster's edge cells are eroded and the riser there is low), so `ours_s` still fails the gate. Open (owner eval monitor).

**Slope gate** (new; the 2026-12-01 gates did not test height on slopes): `solid_course.slope_gate(app)`. Sloped walkable cells =
raster cells with slope 5-40 deg, eroded by one cell, not under a wall box or a CAD solid (on `ours`: not the removed brace wedge).
Physics = max(physics height field, solid box tops with their full rotation). Pass: at most 1 % of those cells (the edge share)
with |physics - raster| > 2 cm. It runs in `eval/audit_courses.py` (apparatus courses; a failure counts as a failed course), in
`eval/test_solid_gate.py::test_slope_gate_refuses_flat_topped_risers`, and in `harness.solid_gate` at every apparatus eval, recorded
in `realism.txt` (`eval_slope`). Harness mode `COURSE_SLOPE_GATE`: `strict` refuses (exit 3), `warn` prints a red warning and records the failure, `off` (old-course
comparisons only). The default is `strict` since 2026-12-04 02:10 UTC (it was `warn` until the watchers were repointed).

**Switch to ours_v3 done (2026-12-04 02:10-02:30 UTC).** Scoring standard from here: course `ours_v3`, hold latch v1
(`ACP_HOLD_LATCH` default 1; latch v2 is measured, not adopted), slope gate strict. Every apparatus table names both.
- acp2 kit (`/mnt/filesystem-g4/tracks/acp/evalkit_C`): repo copy updated to the fixed eval code (old files in `repo_pre_v3_backup/`),
  the ours_v3 solid cache copied from the desktop, scorers `score_Capp.sh`, `score_Ctg.sh`, `score_Mgait.sh` now use
  `--apparatus ours_v3`, export `ACP_HOLD_LATCH=1 COURSE_SLOPE_GATE=strict`, and write to **`eval/apparatus_v3/`** (table
  `eval/apparatus_v3/table.txt`, header names course and latch). Old-course results stay in `eval/apparatus_C/` untouched; the
  old scripts are `score_*.sh.ours_v2.bak`. M_gait pairs (every 500th after 31,000) are scored on ours_v3 from the first pair.
- Desktop: the live watchers (`eval-capp-watch`, `eval-mgait-watch`) score routes only; the M_gait turn / arm replays moved from
  ours_v2 to ours_v3 (so that column is not comparable with C_app's render-review numbers on ours_v2). The 50-seed apparatus runs
  are on acp2 only.

**Hold latch v2: built, measured, NOT adopted** (`ACP_HOLD_LATCH=2`, opt-in; the default stays `1` = the 2026-12-03 latch for
heading-less stations only; `0` = 2026-11-27). v2: at a station WITH a heading, once the robot has held there and then leaves the
0.20 m disc, the command keeps the station's heading while it walks back (the adapter's back-up "face" branch) instead of turning
to the bearing of the point (about 160 deg away at B1 on the down ramp). `eval/adapters/acp.py`; the depth adapter inherits it.
Before / after, C_app 35,500, vary, seeds 2000-2049, OLD course ours_v2 so only the latch differs (`eval/out/apparatus_v3/latch_*`):

| Latch | full route | to C2 | ramps section | hold flips (total / worst trial) | station time per trial, median | time of successes, median | failures |
|---|---|---|---|---|---|---|---|
| v1 (before) | 45 / 50 (90 %, CI 79-96) | 48 / 50 | 48 / 50 | 209 / 17 | 40.3 s | 91.3 s | 5 falls (waypoints 18-29) |
| v2 (after) | 30 / 50 (60 %, CI 46-72) | 38 / 50 | 38 / 50 | 122 / 5 | 42.6 s | 89.6 s | 7 stalls and 1 fall at waypoint 13 (B1), 2 stalls at 18, falls later |

v2 removes the back-and-forth (flips 209 -> 122, worst trial 17 -> 5) but costs 15 successes of 50: asked to walk back up the ramp
to B1 backwards / sideways with the heading held, the policy stalls or falls there. So v2 is not the default. Seed 2006 alone had
looked better (115.4 -> 102.5 s). From 2026-12-04 01:10 to 01:47 UTC the default in the working tree was 2 while the comparison
ran; a run's `summary.json` `hold_latch` says which it used.

**Re-score on ours_v3, hold latch v1** (perfect maps, MuJoCo CPU on the desktop, seeds 2000-2049, 50 trials per cell; full route =
the harness's success, in brackets the headline to C2; `eval/out/apparatus_v3/v3l1_*`, table.txt, stats.txt). Old-course column =
ours_v2 with slabs, latch v1, from acp2 `eval/apparatus_C/table.txt` (not comparable as a series; shown to size the change).

| Pair | fixed | vary | pad | old course: fixed / vary / pad |
|---|---|---|---|---|
| C_tg 34,500 | 42 / 50, 84 % (CI 71-92) [46] | 42 / 50, 84 % (71-92) [47] | 39 / 50, 78 % (65-87) [45] | 34 / 37 / 35 |
| C_app 35,500 | 44 / 50, 88 % (76-94) [46] | 41 / 50, 82 % (69-90) [45] | 41 / 50, 82 % (69-90) [45] | 39 / 45 / 42 |
| C_app 36,000 | 46 / 50, 92 % (81-97) [46] | 42 / 50, 84 % (71-92) [47] | 38 / 50, 76 % (63-86) [42] | 42 / 42 / 40 |

Median time of the full route 77-88 s; side hits 26-39 per trial; ramps section 42-47 of 50. With 50 trials the intervals are about
+-10 points, so no cell's change from the old course is significant on its own. The same nine cells with latch v2 (not adopted,
`eval/out/apparatus_v3/v3_*`): C_tg 37 / 38 / 35, C_app 35,500 27 / 28 / 30, C_app 36,000 39 / 43 / 40 of 50.
Not done: no trial renders on ours_v3 (one course frame only: `eval/out/course_v3/ramps_before_after_cam0.png`, plot
`wedge_before_after.png`); acp2's scorer kit and the six desktop watchers still run ours / ours_v2; park_all_v2 (deploy scene) still
has the 114 flat riser boxes of ours_v2.

## 2026-12-05 Route plans v2: route / eval-rule artefacts fixed on the routes (user ~5:40 am PT: "Let's fix the route and eval artifacts first")
**From the first M_main checkpoint after 39,000 the 300-route eval uses `models/acp_depth/routes_plan_20261205_4x4_stairs_v2.json`
(161) and `eval/out/M_main_watch/routes_plan_20261205_extra_v2.json` (144)**; the old plans are kept and 39,000 is scored on both
(old 274/300, v2 283/300). Same courses in the same order, so the same seeds; 55 routes carry an override (4th course element:
spawn [x, y, yaw deg] + waypoints; logged as `<name>_fix`, `route_table.py` strips the suffix). The eval rules are unchanged; the
routes moved. List with reason and old -> new coordinates: `eval/out/route_fix_20261205/changes.md`.
- **One station audit for training and eval** (`eval/tools/station_audit.py --tread --res4`): stations are judged on training's
  4 cm physics raster (the eval's 2 cm grid resampled at both cell phases, worse phase; a step edge exempts a steep reading only if
  both phases see it). Why the 4 cm measure: it is what decides the training data, so a station the eval keeps is one the policy can
  have trained on. Verdict change against the 2 cm audit: one (wedge_field_L6_v1_r14 wp6, 21.0 deg, no fair spot -> dropped,
  the pass point stays; held-out course change, flagged for the user). Unfair = blend band, > 20 deg, or on a stair tread mid-flight.
- **Beam crossings >= 0.25 m from a beam end** (check_routes END_CLEAR): the crossing leg's two points are moved along the beam,
  crossing angle kept, to 0.27 m from the end (further if 0.27 adds a check_routes problem). 10 routes (5 were < 8 cm).
- **Start spots**: no step >= 5 cm within 0.20 m of the spawn, no wall box < 0.20 m (body band): spawn moved to the nearest spot
  with +-5 cm ground within 0.30 m and no wall box within 0.30 m (else the rule's own measure <= 4 cm within 0.20 m) on the first
  leg, same heading; never past a station. 16 routes; real_stairs_L9_v4_r2 by hand (no fair spot on its bleacher tiers: starts on the
  aisle's first tread facing up the aisle, the 2.3 m tier-lane walk removed).
- **Legs / stations against walls**: real_stairs_L2_v4_r5 wp6-9 (0.10-0.14 m from a bench) moved 0.10-0.17 m to >= 0.25 m.
- Every changed route: check_routes.check + check_beams add no problem kind against the original route.
- Not fixed (tile geometry, not the route): 5 real_stairs routes are refused by the sim-realism gate in every run (the 161 plan scores
  156); wedges_L5_v0_r19 starts on wedge slope (5.9 cm over 0.20 m; no flat spot within 4 m; far below the reach rule's 0.30 m).

## 2026-12-05 Stair quality metrics (user: success alone "is no where good enough")
Every stair result reports, beside success: placements per flight tread (ideal 1.0), re-steps on the same tread, step-backs to a lower
tread, same-foot double steps going down, edge stances (< 75 % of the sole on the tread), riser / nose hits, torso back-lean while
climbing and descending, tilt > 15 deg events, lateral drift on flights (p95), landing-turn time and placements; and a clean-success
rate = success with no step-back, no stance < 50 % supported, no back-lean < -15 deg, no tilt > 20 deg. One tool for eval trajectories
and gamepad-sim trails (eval/tools/stair_quality.py, being built). First numbers (C39 + 39,000, garage stair): eval 1.0 placements per
tread, 0 re-steps, 0 step-backs, tilt p95 5 deg; gamepad sim 1.12-1.69, 2-5 re-steps, 2-3 step-backs, tilt p95 11-13 deg.
Tool and thresholds (2026-12-05 evening, eval/tools/stair_quality.py; aligned with docs/findings/WALKING_QUALITY_METRICS_SURVEY_20261205.md
section 3). Ground truth is the course re-built (eval) or the park_all scene (gamepad trails), ray-cast on a 1 cm raster.
- Sole: the training foot collider (12 sole spheres of *_ankle_roll_link: x -0.070..0.144, y -0.065..0.065 m in the ankle frame, bottom
  0.073 m under the ankle), sampled on a ~2.5 cm grid (10 x 6). Touchdown/placement: foot speed < 0.08 m/s for >= 0.08 s, sole within 3 cm
  of the terrain. Support: grid points within eps = 2 cm of the touchdown's tread height. MSR = mean support, SFR = share > 0.75; edge
  stance (user rule) = support < 0.75; clean (user rule) fails at support < 0.50.
- Edge band (survey metric 3): a sole point within 5 cm (SQ_EDGE_BAND) of the upper cell of a > 3 cm drop. On the 28 cm garage treads with
  a 21 cm sole this flags about half of all good touchdowns (eval C39 cap_garage_up 0.56), so it is reported but not yet used in a gate;
  the support ratio is the discriminating edge measure there.
- Flight tread = a level whose depth along the heading is < 0.5 m (landings, floor, top are deeper). Steps per tread = flight touchdowns /
  distinct (tread, pass) pairs, ideal 1.0. Re-step = same foot again on its last flight tread. Step-back = lower level than that foot's
  last touchdown going up (higher going down), "top edge" when the last was the top. Retreat = > 5 cm behind the same foot's last
  touchdown along the heading, not onto a higher tread. Double-down = two consecutive touchdowns of one foot, the second lower, going down.
- Nose / riser hit (kinematic stand-in for contact impulse): in swing (foot > 0.15 m/s) a sole point or the toe >= 2.5 cm inside the terrain.
- Lean: torso pitch (+ forward) while climbing / descending (pelvis |vz| > 0.05 m/s): p5, min, share < -10 deg; user clean rule fails below
  -15 deg. Tilt: pelvis from vertical, events > 15 deg (0.5 s apart), user clean rule fails above 20 deg. Survey angle limit: |roll| or
  |pitch| > 0.20 rad (share of time and max).
- Lateral drift: pelvis velocity across the heading (0.2 s smoothing) while over a flight tread, p95. Landing turn: active time (moving
  > 0.03 m/s or turning > 0.05 rad/s) over a landing, and its touchdowns.
- Clean success (user rule): success, no step-back, no stance < 50 %, no torso lean < -15 deg, no tilt > 20 deg. Clean strict (survey
  metric 1): success, every stair touchdown support >= 0.75 and off the edge band, no nose hit, no step-back / retreat / re-step, |roll|,
  |pitch| <= 0.20 rad. Failure taxonomy: forward / backward (pelvis pitch at the end) x ascent / descent.
- Not computed yet (not logged): foothold error vs planner targets (needs per-step targets in the trajectory), contact impulse and stumbles
  (|F_xy| > 2-3 F_z; contact forces only in the eval's events.csv).

## 2026-12-06 Course version ours_v4 = NIST r3, the one canonical NIST apparatus (user: "Make sure the training, eval, sim setup all use the same one")

`--apparatus ours_v4` is the NIST apparatus. Its data (eval/data/apparatus/ours_v4, gitignored; built by ~/acp_local/nist_r3/build_ours_v4.py)
is the r3 training tile itself: the 720 boxes of tile_walls["app_nist"] (md5 5baa9186) in the course frame (432 the ours_v2 walls, 288
solids) and the r3 physics raster at the eval's 2 cm cells (bilinear, every 4 cm vertex the training value); nothing is re-fitted. The
scan / scoring raster is the built surface (physics raster, solid tops, wall tops that are the CAD walk surface such as stair treads;
tall walls at the floor); the slope gate checks the built surface against the CAD design raster (3 of 12,164 sloped cells > 2 cm, pass).
Solid audit 0 uncovered faces; fixed route PASS. Renders draw it with the drone build's photo textures (r3_look.json; EVAL_LOOK=0 for
plain colours; walls keep the render's wall alpha). `ours_v2`, `ours_v3`, `*_nosed` and `nist` are refused at load (eval/nist_canonical.py)
unless NIST_NONCANONICAL_REASON names why (old-result comparisons). Results on ours_v3 are not comparable with ours_v4 (curbs 7.6 cm,
threshold 4.5 cm, wedge solids, different riser boxes). Test: eval/test_nist_canonical.py. Proofs: eval/out/nist_r3_consumers/.

## 2026-12-07 B1 cardboard panel: any contact is a failure (user, organizers' rule)
The kitchen end panel at B1 on the NIST apparatus (`group_38` in the NIST r3 walls: 1.2 cm, 0.79 m tall, x 6.084–6.096, y 1.22–2.44) is cardboard on the real course. The organizers told the user that breaking it loses the run.
- In every ours_v4 / NIST eval, any robot contact with `group_38` counts as a failure ("touched the cardboard panel"), reported separately from falls and stalls.
- Report both the old success and the new one until the harness is updated.
- Training must keep clear of it: the panel goes into the training and eval maps as a wall (thin boxes widened to one cell).
- Generalised the same day (user): no contact with ANY wall or fence on any course. Any wall contact by any body part counts as a failure ("wall contact"), with minimum clearance per body part and the share under 5 / 10 cm reported. Walls are not told apart by type, because the depth camera cannot tell them apart.
