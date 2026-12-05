# Run C (gaitall_1gpu) at 33,000: where the failed route walks fail

Eval monitor, 2026-12-03. Pair `pair_gaitall_1gpu_033000` (desktop copy `$HOME/acp_robot_candidates/gaitall_033000`, fetched by
`eval/out/gaitall_watch/watch_gaitall.sh`), ACP planner + tracker, perfect maps, MuJoCo eval, one seed per route.
Sources: `eval/out/gaitall_033000_routes` (A/B route set, 156 routes) and `eval/out/gaitall_033000_extra_routes` (extra families, 144
routes): `results.json`, `events.csv`, `traj/*.npz`, `strict.json` per route. Tools and per-failure numbers:
`eval/out/c_failures_33000/tools/` (`locate.py` -> `locate.json`, `loc2.py` -> `loc2.log`).

## Answer first

30 failures in 300 routes (A/B 21 of 156 by the success column, 135 / 156; extra 9 of 144, 135 / 144).
1. **Turn-in-place stations: 11 of 30** (8 stalls where the robot stands in the station disc and never rotates, 3 falls while
   turning there). Turn-in-place routes pass 18 / 34 (53 %); straight-leg routes 134 / 142, curved 119 / 124 (route_table.py).
2. **Trips walking forward over obstacles: 8** (foot, then knee / shin / thigh on a riser, 4x4 or wedge): beam pile 3,
   nosed stairs 3 (first riser, start, mid-flight), wedges / wedge field 2.
3. **Top of a tall nosed flight: 4** (tops 0.88-1.03 m, all at waypoint 2 = the top, 7-8 s in): after the last riser the
   robot stays in a deep crouch on the top tread, the left knee comes down on it, and it topples (2 of them off the side,
   scored "left the course"). Walking forward (harness yaw under 0.4 rad/s), not turning.
4. Other 7: falls while standing at the last station beside a block (homes 2), strict "went round a 4x4" with every waypoint
   reached (beam fields 2), end not held (stairs top 0.22 m short, headline counts it; slope 0.03 m from the end), 1 fall 0.96 s
   after spawn against a wall (real stairs L9_v4 r2, suspect route).

Correction made while writing this: ACP's own command saved at the end of a trial (`stop.adapter_cmd`, large yaw for the nosed
tops and homes) is taken after the fall; the harness command before the onset (traj `cmd`) shows those walks were not turning.

## Per-family pass counts

| Set | Family | Pass | Failures |
|---|---|---|---|
| A/B | single beams | 29 / 29 | - |
| A/B | beam fields | 27 / 29 | 2 strict "went round a 4x4" |
| A/B | beam pile | 12 / 18 | 4 falls, 2 turn stalls |
| A/B | stairs | 27 / 28 (headline 28: stopped short) | 1 stall at the top, 0.22 m from the last waypoint |
| A/B | nosed stairs | 19 / 28 | 6 falls, 2 left the course (fell off the side), 1 turn stall |
| A/B | real stairs | 21 / 24 | 2 turn stalls, 1 fall at spawn |
| extra | log corridors | 18 / 18 | - |
| extra | blocks | 18 / 18 | - |
| extra | wedges | 17 / 18 | 1 fall |
| extra | wedge field | 14 / 18 | 2 turn stalls, 2 falls |
| extra | slopes | 16 / 18 | 1 turn stall, 1 time limit at the last waypoint |
| extra | tight spots | 18 / 18 | - |
| extra | homes | 16 / 18 | 2 falls |
| extra | street front | 18 / 18 | - |

By route motion (models/acp_depth/route_table.py): A/B straight 73 / 78, turn in place 10 / 20, curved 53 / 58; extra straight
61 / 64, turn in place 8 / 14, curved 66 / 66.

## Every failure

Progress = share of the route's waypoint path covered at the failure onset (pelvis projected on the path). Onset = first tilt
over 20 deg for a fall, last movement for a stall. Height = ground under the pelvis at onset above the start ground. Contacts =
eval side-contact events in the 1.5 s before onset (class, part).

| Set | Route (seed) | Kind | Waypoint | Progress | Where | Turn? | Evidence |
|---|---|---|---|---|---|---|---|
| A/B | beam_fields L4_v1 r12 (6240) | strict: went round a 4x4 | 26 / 26 | 99 % | beam 0 not stepped over | no | all waypoints reached |
| A/B | beam_fields L9_v2 r5 (5230) | strict: went round a 4x4 | 5 / 5 | 98 % | beam 15 not stepped over | no | all waypoints reached |
| A/B | beam_pile L1_v0 r14 (5510) | stall | 4 / 9 | 50 % | turn-in-place station (to -162 deg), floor | yes | 0 deg turned in the last 15 s, cmd yaw -0.67 |
| A/B | beam_pile L1_v2 r13 (5480) | fall 63 deg | 5 / 7 | 71 % | turn station (to -108 deg) beside a 4x4, one foot on it (0.09 m) | yes | foot 4x4 hits L+R, then left shin/knee on the 4x4, dv 0.8 |
| A/B | beam_pile L2_v0 r10 (5460) | stall | 4 / 7 | 68 % | turn station (to 84 deg), floor | yes | 0 deg turned in 15 s; ACP's own cmd 0.40 m/s, 0.46 rad/s, no motion |
| A/B | beam_pile L4_v1 r14 (5400) | fall 61 deg | 4 / 7 | 52 % | walking turn (harness yaw 0.8-1.0) between 4x4s | walking turn | right knee on a 4x4, dv 0.93 |
| A/B | beam_pile L7_v0 r8 (5500) | fall 60 deg | 7 / 20 | 34 % | walking over a 4x4 (right foot 0.40 m up) | no | right knee + foot on a 4x4 |
| A/B | beam_pile L9_v2 r11 (5370) | fall 63 deg | 2 / 7 | 41 % | walking over the pile, feet 0.21-0.30 m up | no | foot hits L+R on 4x4s dv 0.8-0.9, then right shin/knee dv 1.46 |
| A/B | nosed_stairs L0_v0 r5 (5880) | fall 62 deg | 4 / 17 | 20 % | first riser up (0.21 m step) | no | left knee, right foot, left thigh on the stair |
| A/B | nosed_stairs L2_v2 r3 (5870) | fall 61 deg | 4 / 7 | 61 % | turn station (to 83 deg) on the top (0.48 m) | yes | foot hits on the stair, left knee dv 1.30 |
| A/B | nosed_stairs L3_v0 r6 (5800) | fall 61 deg | 0 / 18 | 1 % | first steps after spawn, down off a 0.21 m start | no | left foot, both thighs on the stair, dv 0.9-1.9 |
| A/B | nosed_stairs L4_v2 r0 (5820) | fall (pelvis 0.27 m) | 2 / 6 | 42 % | top (0.88 m), after the last riser, walking | no (harness yaw -0.37) | left knee on the stair, dv 1.20 |
| A/B | nosed_stairs L6_v1 r0 (5770) | left the course | 2 / 6 | 38 % | top (1.01 m), after the last riser, walking | no | left knee on the stair, dv 1.20 |
| A/B | nosed_stairs L7_v0 r7 (5850) | left the course | 2 / 10 | 37 % | top (0.94-1.10 m), after the last riser, walking | no | left foot / thigh / knee on the stair |
| A/B | nosed_stairs L8_v2 r10 (5840) | stall | 5 / 9 | 55 % | turn station (to -156 deg) on the top (1.29 m) | yes | 0 deg turned in 15 s |
| A/B | nosed_stairs L9_v1 r2 (6590) | fall 72 deg | 2 / 6 | 40 % | top (1.03 m), after the last riser, walking (render) | no | left knee, foot, thigh on the stair, dv 1.0-1.2 |
| A/B | nosed_stairs L9_v1 r4 (5730) | fall 60 deg | 13 / 16 | 79 % | climbing, 5th-6th riser (0.67 -> 0.85 m) | no | left knee, right thigh, right knee on the stair |
| A/B | real_stairs L1_v5 r7 (6470) | stall | 5 / 12 | 49 % | turn station (to -79 deg) on a 0.50 m landing | yes | 0 deg turned in 15 s |
| A/B | real_stairs L5_v8 r8 (5990) | stall | 1 / 7 | 22 % | turn station (to 42 deg) on the 1.75 m top | yes | 0 deg turned in 15 s |
| A/B | real_stairs L9_v4 r2 (6450) | fall 64 deg | 0 / 6 | 1 % | 0.96 s after spawn, spawn 0.3 m off the route beside a wall / drop (0.90 vs 0.60 m) | no | right knee, both feet on a "wall" dv 1.1-2.2: suspect spawn / course defect |
| A/B | stairs L8_v5 r9 (5660) | stall (headline success: stopped short) | 14 / 15 | 96 % | top (0.89 m), 0.22 m from the last waypoint | no | ACP cmd 0.97 m/s forward, no motion |
| extra | homes L6_v1 r1 (6200) | fall 62 deg | 4 / 4 | 100 % | standing at the end station beside a block (cmd 0) | no | left knee + right foot on a block, dv 0.7-1.2 |
| extra | homes L6_v2 r1 (6150) | fall 63 deg | 3 / 4 | 100 % | standing at the last station beside a block (cmd 0) | no | foot hits L+R on a block, right knee |
| extra | slopes L4_v0 r14 (5820) | stall | 2 / 11 | 24 % | turn station (to -74 deg) on a 0.27 m slope | yes | 11 deg turned in 15 s |
| extra | slopes L8_v2_r15 (5750) | time limit | 8 / 9 | 100 % | 0.03 m from the last waypoint, on a slope | no | end stand not completed in 60 s |
| extra | wedge_field L0_v2 r12 (5580) | stall | 4 / 7 | 56 % | turn station (to 30 deg) on a 0.10 m wedge | yes | 0 deg turned in 15 s |
| extra | wedge_field L6_v1 r14 (5670) | stall | 6 / 12 | 41 % | turn station (to 144 deg) | yes | 0 deg turned in 15 s |
| extra | wedge_field L8_v1 r14 (5570) | fall 74 deg | 6 / 11 | 58 % | turn station (to -108 deg) on wedges | yes | right knee / shin on a wedge, dv 0.6-1.2 |
| extra | wedge_field L8_v2 r14 (5610) | fall 62 deg | 8 / 12 | 74 % | walking over wedges | no | foot hits on a wedge, dv 0.6 |
| extra | wedges L2_v0 r8 (5430) | fall 62 deg | 5 / 6 | 82 % | walking over wedges, turning (ACP yaw -0.77) | partly | right foot twice, right knee on a wedge, dv 0.9 |

## By cause

| Cause | A/B | extra | Total | Where |
|---|---|---|---|---|
| Stall at a turn-in-place station: stands in the disc, rotates 0-11 deg in the last 15 s while the harness commands yaw 0.6-1.0 rad/s (ACP's own goal also asks to turn) | 5 | 3 | 8 | beam-pile floor, stair tops / landings (nosed 1.29 m, real 0.50 and 1.75 m), slope, wedge field |
| Fall at a turn-in-place station, straddling an obstacle; knee / shin hits it | 2 | 1 | 3 | beam pile L1_v2 r13, nosed L2_v2 r3 (0.48 m top), wedge field L8_v1 r14 |
| Trip walking forward (incl. walking turns): foot, then knee / shin on the obstacle | 6 | 2 | 8 | beam pile L4_v1 / L7_v0 / L9_v2, nosed L0_v0 (first riser) / L3_v0 (start) / L9_v1 r4 (5th-6th riser), wedge field L8_v2, wedges L2_v0 |
| Top of a tall nosed flight: deep crouch after the last riser, left knee on the top tread, topples | 4 | 0 | 4 | nosed L4_v2 r0, L6_v1 r0, L7_v0 r7, L9_v1 r2 (tops 0.88-1.10 m) |
| Fall while standing at the last station beside a block | 0 | 2 | 2 | homes L6_v1 r1, L6_v2 r1 |
| Strict "went round a 4x4" | 2 | 0 | 2 | beam fields (all waypoints reached) |
| End not held | 1 | 1 | 2 | stairs L8_v5 r9 (headline success), slopes L8_v2 r15 |
| Spawn fall beside a wall (suspect route) | 1 | 0 | 1 | real stairs L9_v4 r2 |

Nosed stairs (19 / 28): 4 tall-top falls, 3 trips, 1 turn-station fall, 1 turn stall. Beam pile (12 / 18): 3 trips, 1 turn-station
fall, 2 turn stalls.

## Renders

`eval/out/c_failures_33000/` (MuJoCo replay of the eval walk, re-simulated with the same pair, settings and seed: same outcome
and time as the scored run for all four re-simulated routes; ACP overlay from the maps ACP was given, chest depth camera inset,
red robot during a stumble). CPU render (Mesa llvmpipe under Xvfb; the GPU was in use).

Each render was looked at frame by frame (check sheets of 4 frames per clip): robot in view in every frame, footholds on tread or
beam tops, the planner tiles follow the beams and treads. Height-tile colours are relative to the robot's feet: the floor turns
dark once the robot stands on a 4x4 or higher treads.

| File | Shows |
|---|---|
| `nosed_L9_v1_r2_chase.mp4` (7.0 s, 0.3-7.28 s) | climbs six nosed risers to the 1.03 m top cleanly, then at the top crouches deep and topples left-forward; red from 6.86 s (left knee, foot, thigh on the top tread), fall at 7.28 s |
| `nosed_L9_v1_r2_low.mp4` (half speed, 4.6-7.28 s) | 2 o'clock close-up from above the top: right foot loaded 935 N at the front of the top tread, left leg folded, knee coming down, then the fall |
| `nosed_L9_v1_r2_fail.png` | t 6.80 s, onset (tilt 20 deg): deep crouch on the top tread, left knee near the tread |
| `pile_L1_v2_r13_chase.mp4` (7.2 s, 5.6-12.72 s) | crosses the pile, stumbles stepping onto the 4x4 at the turn station (red from ~10 s), then turns in place straddling the 4x4 (cmd yaw +-1.0) and falls backward over it at 12.72 s |
| `pile_L1_v2_r13_low.mp4` (half speed, 8.75-12.72 s) | close-up of the straddle: one foot on the 4x4, one on the floor, turning; foot hits on the 4x4 at 12.21 / 12.27 s, shin and knee at 12.52 s |
| `pile_L1_v2_r13_fail.png` | t 12.52 s: red robot tipping back over the 4x4, harness cmd vx 0.17, yaw -1.00 |

What the renders do not show: the depth inset is the chest camera's view for reference only (this ACP is given perfect height
maps, not depth); the eval's contact forces are not drawn (only the red flash); the stall cause (no rotation at a station) is
not rendered, it is in the trajectories (0-11 deg turned in the last 15 s).

## What is open

- Turn-in-place is the largest single fault (11 of 30: 8 zero-rotation stalls, 3 falls turning while straddling an obstacle).
  Owner: ACP track (C run); the eval monitor re-checks at the next C checkpoint.
- Tall nosed tops (4 of 9 nosed failures): the deep crouch after the last riser. Owner: ACP track.
- real_stairs L9_v4 r2: falls 0.96 s after spawn against a wall; check the spawn of that route before counting it against ACP.
