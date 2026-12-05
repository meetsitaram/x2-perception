# Run C 33,000 turn-station stalls: is the route at fault? (route probe)

Eval monitor, 2026-12-03, desktop CPU only (24G cap, shared CPU eval lock). User: "check if there is a problem in the route itself. If
you alter the route a bit check if robot executes then." Starts from `C_FAILURES_33000.md` and `C_TURNS_STANDING_33000.md`.
Tools and raw output: `eval/out/c_stall_probe/` (`tools/geom.py` -> `geom.jsonl`, `tools/probe.py` + `tools/run_all.sh` ->
`runs/<route>__<variant>/`, `tools/summ.py` -> `summary.txt`). Pair `gaitall_033000` (C 33,000), ACP planner + tracker, perfect maps,
MuJoCo, the watcher's settings (`eval/out/c_turns_33000/tools/env.sh`), the scored seed of each route; eval harness and ACP adapter
unchanged, only the course's waypoint list is edited after `ladder.tile` builds it.

## Answer first

**Not a route bug; a policy limitation that any small disturbance of the "stand in the disc" state gets around.** The 8 stall stations
are well formed (no unit, wrap or frame error; target heading as the generator intends; standable spot). In all 8 the robot stops
turning 20-44 deg short of whatever heading it is given: moving the target heading by 15 deg moves the stopping point with it
(residual 22-38 deg). Moving the station 0.15 m, or making it a walking turn, lets the robot finish the turn and go on in 4-6 of 8
routes per variant, and every one of the 8 routes passes its turn under at least one variant. Fix in training (the station rule of
`C_TURNS_STANDING_33000.md`), not in the route generator. Every number below is one trial per route and variant.

## 1. The route at each stalled station

| Route | station k | face | need (robot) | next leg bearing | face vs next leg | next wp | ground |
|---|---|---|---|---|---|---|---|
| beam_pile L1_v0 r14 | 4 | -162.5 | -69 | -90 | -73 | 0.60 m | floor, 4x4 (9 cm) within 0.4 m |
| beam_pile L2_v0 r10 | 4 | 83.6 | 71 | 0 | 84 | 0.76 m | floor, 4x4 within 0.4 m |
| nosed L8_v2 r10 | 5 | -155.7 | -169 | 0 | -156 | 0.98 m | 1.29 m top, drop within 0.25 m |
| real L1_v5 r7 | 5 | -78.6 | -66 | -4 | -75 | 0.51 m | 0.50 m landing, 0.14 m step down within 0.4 m |
| real L5_v8 r8 | 1 | 42.3 | -136 | 180 | -138 | 0.80 m | 1.75 m top, 0.45 m drop within 0.4 m |
| slopes L4_v0 r14 | 2 | -74.4 | 106 | 180 | 106 | 1.01 m | slope, +-7 cm within 0.4 m |
| wedge_field L0_v2 r12 | 4 | 30.0 | -53 | 90 | -60 | 1.06 m | on a 10 cm wedge |
| wedge_field L6_v1 r14 | 6 | 144.5 | 151 | -2 | 146 | 0.78 m | floor beside an 11 cm wedge |

(`geom.jsonl`; need = heading error on entering the station, from `c_turns_33000/tools/turns.jsonl`.)

Checks, each with its answer:
- **Heading convention:** `face_deg` is world degrees; `ladder.wp` stores it as `heading_deg`, the harness converts with
  `math.radians` and wraps (`harness.py` 294, 351-352), the ACP adapter sends `dpsi = wrap(target - yaw)` unclamped at a hold
  (`adapters/acp.py` 326-328), as training does. No deg/rad, frame or wrap error; the robot turns the right way in all 8 (it covers
  14-149 deg of the need before stopping).
- **Target heading against the next leg:** by design unrelated. The generator (`terrain-park/.../add_turns_in_place.py` 89-91) sets
  `face = travel +- (60 + 13.3 x level) deg, max 180`, so the robot turns to look away and then turns back 60-156 deg to walk on.
  The next waypoint is 0.5-1.1 m away, never in the disc. Training imports the same stations (ACP `import_extended_v5.py`).
- **Station placement:** the spot lies on the route leg, as intended (leg indexing in the generator and in `ladder.tile` agree); it is
  standable by the generator's rule (6 cm patch within 8 cm). By design it is a "tough" spot (4 cm or more of relief within 0.25 m):
  2 of 8 are 0.16-0.25 m from a stair-top drop, 4 of 8 have flat ground under any rotation of the feet (C_TURNS feet check).
- **Commands:** the goal xy at the station is the bounded vector to the station point (|g| 0.1-0.85 during the stalls), dpsi
  0.35-0.66 rad; the harness's own yaw command is not an ACP input. Nothing saturates or is zero.
- **Eval rule vs training** (the known mismatch, unchanged): the eval needs the heading within 20 deg for 1 s; training advances a
  station after 1 s in the 0.2 m disc with no heading check. Side note: turn stations built by `ladder.tile` carry no `kind="turn"`,
  so the strict stand rule (load, speed) also applies to them; not a factor in these stalls (they fail the heading first).
- A defect of my own, fixed before the walking-turn runs: my first `geom.py` read the height grid transposed (`grid[y, x]`; the
  eval's is `grid[x, y]`). The table above is from the corrected run; the `dz` notes of the early fwd / back / side runs are not used.

## 2. Altered stations, re-simulated (same pair, same seed per route)

Variants of the stalled station only (yaw_in = face - need, the robot's arrival heading):
fwd15 / back15 = station moved 0.15 m along yaw_in; side15 = 0.15 m sideways toward the turn; hless15 / hmore15 = target heading
15 deg less / more turn; split = an extra station at half the turn first; walk03 = the station becomes a pass-through and a 1 s
station facing `face` (tol 20 deg) is put 0.3 m along `face` (0.15 m on wedge_field L0_v2, where 0.3 m was not flat).

Result: T = turn done and the next waypoint reached (route outcome in brackets when not success), S = stalled at the turn again
(residual deg), F = fell at the turn station.

| Route | base | fwd15 | back15 | side15 | hless15 | hmore15 | split | walk03 |
|---|---|---|---|---|---|---|---|---|
| beam_pile L1_v0 | S -27 | S -29 | S -44 | T | S -29 | S -34 | S -36 | turn done, fell before the next waypoint |
| beam_pile L2_v0 | S 26 | S 28 | T | T | S 22 | T | T | F |
| nosed L8_v2 | S -20 | S -36 | T | T | S -34 | T | S -23 | S -26 |
| real L1_v5 | S -34 | T | T (time limit) | T | T | S -30 | T (time limit) | T |
| real L5_v8 | S -27 | S -35 | S -20 | F | T (fell later) | S -25 | T (time limit) | T (fell later) |
| slopes L4_v0 | S 31 | T | T | T | S 25 | T (end stand) | S 31 | T |
| wedge_field L0_v2 | S -38 | T | T | T | S -28 | S -28 | S -24 | T |
| wedge_field L6_v1 | S 32 | T | T | S 22 | S 25 | S 38 | S 26 (time limit) | T |
| **turn done** | **0 / 8** | **4 / 8** | **6 / 8** | **6 / 8** | **2 / 8** | **3 / 8** | **3 / 8** | **6 / 8** |
| full route success | 0 / 8 | 4 / 8 | 5 / 8 | 6 / 8 | 1 / 8 | 2 / 8 | 1 / 8 | 4 / 8 |

The base re-simulation reproduces all 8 scored stalls (same waypoint, same stop time). Falls: real L5_v8 side15 (the station moved
toward the 1.75 m top's edge), beam_pile L2_v0 walk03 (the 0.3 m leg toward a 4x4).

What it says:
- Changing the target heading does not help: the robot stops 22-38 deg short of the new target too (hless15 2 / 8, hmore15 3 / 8,
  split 3 / 8). The stopping point is set relative to the goal heading error, which is the learned habit of C_TURNS (every run stops
  turning at about 10-35 deg error; training never needed more because the station advanced after 1 s anyway).
- Moving the station 0.15 m or adding a 0.3 m walking leg does help (4-6 / 8): the goal vector is then not near zero on arrival,
  the robot keeps stepping, and the turn completes while it steps. Likely mechanism, not measured step by step here.
- Each route passes under at least one variant, so none of the 8 stations is geometrically impossible for this policy.
- One trial per cell: a single re-roll of a turn that stops close to 20 deg. Read the counts as "which variants break the stall",
  not as rates.

## 3. Verdict and fix

- **Route generator: no bug to fix.** Headings, units, frames, wrap, placement and leg indexing are as specified. Keep the stations;
  they test what the user asked for (turns in place at tough spots). Altering stations would only hide the policy's habit.
- **Policy limitation:** C 33,000 cannot finish a standing in-place turn from about 0.35-0.65 rad of error with the goal vector near
  zero; it can when the goal makes it step (station offset or walking turn). Fix in training as in `C_TURNS_STANDING_33000.md`
  ("Fix"): advance a turn station only when the heading is within 15 deg, restart the 1 s count otherwise, time out after about 6 s,
  pay the at-goal reward only when faced, and extend the turn terms below 0.3 rad. Owner: ACP track; the eval monitor re-runs
  these 8 routes (base) at the first checkpoint trained with it.
- Eval-side note for the record (no change made): ladder turn stations get no `kind="turn"`, so the strict stand rule applies to
  them; harmless here, worth a look if a turn station ever fails on "not a stand" with the heading inside 20 deg.
