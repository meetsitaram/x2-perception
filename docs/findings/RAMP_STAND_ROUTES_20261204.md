# Ramp-stand goal routes (2026-12-04, data and tests only; no training started, nothing committed)

User (2026-12-04): "add some extra routes for standing still on ramps - important for the apparatus runs in the competition";
"Walk to a point in the wedge field and stand still on a slope"; "Same on driveway - walk stop walk stop walk - both ways";
"Stop for 3 seconds"; on the real robot it "slowly drifted backward into a curb", so stops with a curb behind.

## Result

970 new routes with 1,089 stops on 5-15.5 deg slopes, in a new goal file beside the old one (rasters unchanged, no new solids).
Solid audit, slope check, stamp: clean. Every stop ray-checked in MuJoCo: 1,089 of 1,089 on one plane. Realism gate: see "Gate".

| output family | source | routes | of which |
|---|---|---|---|
| `ext_rs_wedges` (new) | ext_wedge_field | 416 | walk through the field (2.5 m or more) to a stop on a wedge face; stop 215, stop-go 96, stop-turn 105; facing up 178, down 78, across 160; curb behind 112 |
| `ext_rs_wedges` (new) | ext_wedges | 117 | stop 53, stop-go 29, stop-turn 35; up 40, down 24, across 53; curb behind 21 |
| `ext_rs_slopes` (new) | ext_slopes | 403 | stop 124, stop-go 88, stop-turn 107, multi-stop 84 (driveway tiles: 31 up + 33 down on 7 tiles; cross-slope tiles 20); up 128, down 120, across 155; curb behind 11 |
| `ext_app_ours` (existing family, `info.kind = ramp_stand`) | the user's apparatus | 18 | all on the wedge ramps; stop 13, stop-go 3, stop-turn 2; up 12, down 3, across 3; curb behind 11 |
| `ext_app_nist` (existing family, `info.kind = ramp_stand`) | organisers' CAD (shared filesystem only) | 16 | all on the wedge ramps; stop 7, stop-go 6, stop-turn 3; up 7, down 5, across 4; curb behind 1 |

- **Slopes at the stops** (deg, 5-7 / 7-9 / 9-11 / 11-13 / 13-15.5): ext_rs_slopes 120 / 94 / 120 / 115 / 73 (median 9.8);
  ext_rs_wedges 42 / 56 / 93 / 119 / 223 (median 12.4); apparatus ramps all 15.0 (the ramps are 15 deg; there is no shallower one).
- **Stop types.** stop = arrive at a walk along the facing and hold 3 s (route ends). stop-turn = hold 3 s, turn in place by
  +-20 / 30 / 45 deg, hold 3 s. stop-go = hold 3 s, then walk on 1.0-1.8 m along the facing (a climb or descent started from a
  stand); on the apparatus the walk-on goes to a roadmap spot 1.2-4 m away. multi-stop = walk, stop 3 s, walk, stop 3 s, (stop 3 s,)
  walk to the top, along the fall line, 2 stops on 49 routes and 3 on 35, at drawn positions (lower / middle / upper: 0.1-0.9 of the
  slope run), and the same coming down. Every restart is from a stand on the slope.
- **Curb behind** (157 stops): facing uphill, a raised step of 5 cm or more on the downhill ray 0.30-1.0 m behind the stop
  (median 0.46 m behind, 9 cm high; the tallest 0.87 m is a wall). 133 are in the wedge tiles (the next wedge's raised edge or a
  slab), 12 on the apparatus ramps, 11 on slope tiles. The slope tiles have almost no curbs at a slope foot and street_front has
  almost no slope (33 s of 251 s of its station time), so a driveway-into-curb scene as at the car does not exist in the data;
  building one means new solids and a raster change (not done; open).
- **Hold = 3 s, how it is timed.** The route format has a station flag, no hold time: `acp/env.py` counts steps inside the 0.2 m
  disc (`g_stand`, `STATION_STEPS` 50 = 1 s), resets the count when the robot leaves the disc, and advances after 1 s inside. A 3 s
  stop is three station waypoints in a row at one spot with one heading: 3 x 1 s inside the disc. The time runs from arrival inside
  the radius, not from standing still; neither stillness nor heading is needed to advance (the turn gate only pays the turn terms),
  and a robot that slides out of the disc starts that second again. No code change. "Without a target heading" cannot be
  expressed: every waypoint carries a heading and standatgoal pays it.

## Station time on slopes, before and after

Measured, not assumed: a station second counts as "on a slope" when the 0.16 m disc round the station is one plane of 5-15.5 deg
on the tile's own surface (raster + the tile's solids).

- Before, by file (1 s per station waypoint, all 6,418 routes): 737 of 10,372 s = 7.1 %. With the main run's weights (20 families
  at 2, the two apparatus families at 8): **5.8 %**. It is not 0: 454 of the 959 s of ext_slopes end on a slope (the last
  waypoint of a route is a 1 s station), 128 s of the apparatus routes are on the ramps. What was missing is a hold longer than
  1 s, a stop mid-slope followed by a restart, and any stand on a wedge-field face (30 of 332 s).
- After, same measure: **13.9 %** with the two new families at weight 1 (ramp-stand routes = 6.7 % of goal envs), 17.9 % at
  weight 2 (9.8 % of goal envs), 21.5 % at weight 3 (12.7 %).
- Gamepad routes (item 2 of the brief): `ACP_PAD_FAMS` is flat_turns, corridor, ext_slopes; 52 % of the ext_slopes route length
  is on a 5-15.5 deg slope, so about half the stop phases drawn on ext_slopes fall on a slope (stop phases are about 5 % of
  gamepad time with side / back steps on, 9 % without). The share is still not logged. The new families are not in
  `ACP_PAD_FAMS`; the pad code is unchanged.

## How a stop is accepted (eval/tools/build_ramp_stand.py)

1. One plane, 5-15.5 deg, over a disc round the stop in the physics raster and the scan raster (max residual 1.5 cm, map vs
   physics 2 cm, 3 cm on wedge tiles): disc 0.30 m on slope tiles, 0.24 m on the apparatus ramps, 0.20 m on wedge faces.
2. The 0.2 m arrival disc + 3 cm on the exact surface (raster + exact tops of the tile's own solids), one plane within 1.5 cm.
3. The fall line and slope over the 0.2 m disc agree with the wider disc (1 deg, 10 deg); the stop's numbers are the 0.2 m disc's.
4. Approach: the prefix of an existing, already checked route of the same tile, then a leg to a point 0.8-1.5 m before the stop
   and the last leg along the wanted facing. New legs: no raster step over 3 cm on slope tiles, 20 cm on wedge tiles (a wedge
   edge; the apparatus builder's FLAT_STEP), nothing over 25 cm above the centre line at the robot's half width.
5. Whole route: eval/check_routes' step rule (no step over 0.25 m on the centre line and both foot lanes). Worst leg 0.231 m.
6. Apparatus: the approach is planned on build_app_tiles' roadmap (stairs avoided), and the route must pass
   `build_app_tiles.final_check` (eval/check_routes.check + leg, point and turn-clearance rules) and the held-out rule
   (`heldout_reason`: the eval's route files stay held out; 3 candidates were refused as held out, 13 by final_check).

## What the simulator check found (eval/tools/simcheck_ramp_stand.py)

MuJoCo, the tile's training physics (physics raster as a height field + the tile's solid boxes, full rotation). Rays from above
over the 0.2 m arrival disc of every stop: slope within 1 deg of the builder's, one plane within 1.5 cm, z within 2 cm, heading
against the fall line within 12 deg. A sample of 38 stops also with the eval's X2 model set at the stop in the reset pose.
CPU only (MuJoCo); the 5090 was not needed.

Final: **1,089 of 1,089 stops pass; 38 of 38 in the robot sample.** Four defects were found on the way and fixed:

| found | evidence | fix |
|---|---|---|
| a stop on the neighbouring tile's wedge | simulator: flat ground (0 deg, z 0.00) at a stop built as 12.6 deg, z 0.042. A route's env loads only its own tile's solids; the builder had every wedge tile's solids in one surface | surface per tile: raster + that tile's solids only |
| arrival disc over a wedge's side edge | 6.1 cm off the plane in the simulator where the 4 cm raster showed 1.3 cm (stop 10 cm from the edge) | exact-surface ring check (rule 2); wedge-field disc 0.16 -> 0.20 m |
| curved ground | 7.2 deg over 0.30 m was 10.4 deg and 42 deg off over 0.20 m (hills); driveway stops 13-17 deg off the fall line | rule 3; multi-stop stops within 10 deg of the walk line |
| the check's own scene at the raster's +x edge | 7 "failures" on slopes_L9: the cropped height field was narrower and stretched | crop clipped; all pass |

Not shown by this check: it is not the training simulator and no policy ran. A 3 s stand under the plain joint PD at the default
pose fell on 42 of 45 stops and on flat ground too (the control), so it says nothing about slopes and was removed. The flat
reset pose set on a tilted face dips up to 4.0 cm into it (level soles on 15 deg); the env does not reset at a stop (the spawn is
the source route's), so this is information only.

Previews looked at: `eval/out/ramp_stand/preview/stops_*.png` (five sheets: stops, fall-line arrow, heading arrow, curb mark).

## Audit, stamp, gate

- `eval/tools/audit_app_tiles.py` (APP_GOAL_FILE=goal_tiles_v5zb_app_rs.json): 0 height-field-only faces, 0 dropped solids, 0
  waypoints in a box, wall_slots 768, 289 apparatus tiles (255 + 34); slope check unchanged (map vs physics 0 %, map vs design
  0.96 %, rasters untouched: scan 93633c2b, physics c9ac1378). Stamp `goal_tiles_v5zb_app_rs.json.app_solid_audit.json`.
- Goal file sha 98fed146 (7,388 routes = 6,418 + 970; longest new route 14 waypoints, old maximum 37).
- Gate: see the state file (`agentic/state/apparatus_tiles.md`, "Ramp-stand routes") for the result.

## Files

- Shared filesystem (`$B` = the ACP track folder): `$B/data/goals/goal_tiles_v5zb_app_rs.json`, its stamp
  `...app_solid_audit.json` and `...build_report.json`; cfg `$B/data/cfg/ft_s3_df_v5zb_app_rs.json` (= ft_s3_df_v5zb_app.json
  with only `goal_tiles.file` changed); gate `$B/dev/ramp_stand_gate`. Old goal files untouched.
- Local, git-ignored: `eval/out/ramp_stand/` (build/, preview/, simcheck_all.json, simcheck.json, stats.json, pipeline.sh).
- Tools: `eval/tools/build_ramp_stand.py`, `simcheck_ramp_stand.py`, `preview_ramp_stand.py`, `ramp_stand_stats.py`;
  `audit_app_tiles.py` and `slope_check.py` take the goal file name from APP_GOAL_FILE (default unchanged).
- NIST-derived data is only in the goal file on the shared filesystem and in the git-ignored folder.

## To use it in a run (proposal; not applied, the move script is not mine)

- `--data .../cfg/ft_s3_df_v5zb_app_rs.json` and
  `ACP_GOAL_FAM_W=<the 20 families>:2,ext_app_ours:8,ext_app_nist:8,ext_rs_slopes:1,ext_rs_wedges:1`: ramp-stand routes 6.7 % of
  goal envs (3.4 % the two new families, 3.3 % the 34 apparatus routes inside their families). Weight 2 gives 9.8 %.
- Needs checking before a launch, not checked here:
  1. Episode time: a multi-stop route has up to 10 station waypoints and about 8 m of walking; with the 15 s default it cannot
     finish. `ACP_GOAL_T_FAMS` must be "all" or name the two new families.
  2. `ACP_GOAL_TURN_REPEAT`: its turn test (two waypoints in a row at one spot, the second a station) is true for every 3 s hold,
     so a value over 1 would repeat all ramp-stand routes.
  3. The clip label cache is named after the cfg file; the sets are unchanged, so the cache of ft_s3_df_v5zb_app.json should be
     reusable under the new name, but I did not test that.
  4. New families start at level 0 (levels are deciles of slope, curb, stop count and walk length; every level has 40-54 routes).
  5. Reward table (track rule for any share change that is not the paper's): no reward term or weight is added, but the per-term
     pay per second for standing at the stop against sliding off it has not been computed. Owner: the ACP track agent, before launch.

## Posture terms and H_lean

- standatgoal's posture factor is `exp(-(feet off + (1 - R22^2) + mean |q - default_q|) / 3)`, paid only with the position,
  height and heading gates. Its tilt part is weak: a pelvis leaned 5 deg costs 0.3 % of the term, 10 deg 1 %. The joint part
  pays the flat default pose (on a 15 deg face the ankles alone are 0.26 rad off: about 0.6 %). So standatgoal by itself hardly
  fights a lean into the slope; it also pays nothing for one. flat_orientation I did not read in this task; the slope-stand
  finding says it pays a gravity-vertical trunk.
- What these routes add without any posture change: a robot that slides or steps back out of the 0.2 m disc restarts that
  second and loses the standatgoal pay, and with a curb behind it collides. That is the first direct cost on the driveway
  drift, on 5.8 % -> 13.9 % of station time.
- They make sense with or without H_lean. Without it the policy has to find the ankle / hip strategy against terms that pay
  vertical; with a terrain-relative posture term (what H_lean tests) the same routes are where that term gets its samples. If
  H_lean shows the terrain-relative posture helps, add it to the run that uses these routes; if not, the routes alone are the test.

## Not done

- The render of the main run's newest pair on a wedge-field route and a driveway route (waist-camera inset, render recipe): not
  started. The eval harness has no course built from a goal tile of this file; that adapter is the missing piece.
- Driveway-into-curb scene (new solids), see above.
- Driveway multi-stop routes exist on 7 of the 10 driveway tiles; on the other 3 no fall-line run of 2.4 m passed the rules.
