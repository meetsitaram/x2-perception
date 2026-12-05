# Apparatus goal tiles for ACP fine-tuning (2026-12-03)

User: "build a new tile for the apparatus - one ours and one the original NIST one - add several routes along the apparatus, not just
the one single path". Plus the same day's additions (station mixes and headings, many in-place turns, curved and gamepad routes,
door and gate entry and exit, stairs up and down with no tread waypoints, gamepad weave, U-turns at the rail). Build phase only: no
training started.

## What was built
- Two goal-tile families on the shared FS (`$T` = the ACP track folder):
  - `ext_app_ours`: the user's apparatus (`eval/data/apparatus/ours`, from terrain-park `apparatus/ours/eval`), 99 routes.
  - `ext_app_nist`: the organisers' CAD as the eval builds it (`eval/data/apparatus/ours_v2`), 119 routes.
- Files: `$T/data/goals/goal_tiles_v5zb_app.json` (all v5zb tiles + the two families), `$T/data/clips/hmap_ext_v5zb_app_40mm.npz`
  and `..._phys_40mm.npz` (v5zb raster plus 478 rows above it: ours at y 464.5, NIST at y 474.0, x 42), data cfg
  `$T/data/cfg/ft_s3_df_v5zb_app.json` (C_amp's `ft_s3_df_v5zb_nh_ns.json` with these three files). Hashes:
  `eval/tools/app_tiles_manifest.json`.
- Code (repo, scripts only): `eval/tools/build_app_tiles.py` (build), `eval/tools/preview_app_tiles.py` (pictures + review page),
  `eval/tools/audit_app_tiles.py` (solid audit). Local build output (git-ignored): `eval/out/app_tiles/build/`.

## Geometry: the eval's solid build
`eval/solid_course.ensure` (walkable physics height field + solid boxes from the CAD solids and the wall file; no fitted spike
boxes), the 2 cm physics raster max-pooled onto the training 4 cm grid (placement snapped so 2x2 cells pair exactly), the floor
round the deck lifted to 0 (ours +0.108 m, NIST +0.14 m; training clips the raster at 0), and import_extended_v5's last-resort cell
box for any 4 cm face outside every solid (ours 0, NIST 2). Boxes per tile: ours 765 (344 wall + 421 solid), NIST 722
(432 + 288); the run's 512 wall slots keep those nearest the route, none dropped within 0.6 m of a route. Scan raster = max(physics,
box tops). No movable (mass) boxes in either wall file.

## Gates
- Solid audit (`tools/audit_solid.audit_files`, 512 slots, the two families): **0 height-field-only faces, 0 dropped solids** on all
  218 tiles; 0 waypoints inside a box.
- Every route: `eval/check_routes.check` (steps, 0.25 m body corridor, floor obstacles, doorways) passes; builder rules: points
  >= 0.30 m from tall structure (stations by a rail >= 0.15 m, no turn there), legs >= 0.25 m, 4x4 crossings at >= 62 deg and
  >= 0.27 m from the ends (min crossing angle used: ours 64.3, NIST 63.2 deg), flights climbed square (<= 12 deg), the deck left
  only through the gate's clear band.
- Realism gate (`acp.realism_gate`, C_amp flags + the two families): run after rebuild b, REFUSED by its object audit (see "Rebuild b").

## Routes (counts from `eval/out/app_tiles/build/counts.json`)
| | ours | NIST |
|---|---|---|
| total | 99 | 119 |
| tour / curved / turn drill / stairs / door-gate / gamepad / 4x4 / U-turn kinds | 14/10/8/30/11/16/0/10 | 14/10/8/30/12/21/14/10 |
| straight / curved / gamepad | 73 / 10 / 16 | 87 / 11 / 21 |
| stairs: up / down / both / any | 38 / 42 / 32 / 48 (48 %) | 46 / 45 / 36 / 55 (46 %) |
| entry-exit door-door / gate-gate / gate-door / door-gate | 3 / 3 / 3 / 2 | 3 / 3 / 3 / 3 |
| in-place turns 90 L/R, 135 L/R, 180 L/R | 59/21, 35/30, 24/30 | 88/45, 47/42, 38/38 |
| turns by surface (flat, ramp, start area, outside, landing) | 65, 41, 26, 24, 50 | 105, 64, 41, 25, 78 |
| U-turns at the rail (150-180 deg): total / left / right / in gamepad routes | 19 / 8 / 11 / 9 | 24 / 7 / 17 / 14 |
| U-turns by place: landing / flat / start area | 12 / 4 / 3 | 7 / 11 / 5 (+1 outside) |
| gamepad routes over the stairs | 4 | 6 |
| 4x4 crossings (legs) | 5 | 132 |
| levels 0-9 (difficulty quantiles) | 9-10 each | 11-12 each |

Route rules: waypoint `[x, y, z, heading, station]`; in-place turns as station waypoints of <= 67.5 deg each at the same spot
(90 -> 2, 135 -> 2, 180 -> 3); station headings drawn from along / against / sideways / diagonal. Stairs: no waypoint on a tread;
one leg from 0.35 m before the first riser to the rest place on the landing (most open point 0.30-0.85 m past the top edge, ours
x 10.29, NIST x 10.31; clearance 0.44 / 0.36 m), and back. Curved: Chaikin-smoothed roadmap paths, points every 0.3-0.5 m (above the
env's 0.2 m arrival radius, GOAL_R3). Gamepad: PadGoal-style unicycle (0.3-0.5 m/s, turn rate <= 0.8 rad/s; turn stick alone =
turn in place, used when the bearing error is over 45 deg); waypoint every 0.4 m with the held heading; weave = smooth heading
offset to a new 5-10 deg target every 1-3 s (cap 15 deg, 5-8 deg near a flight), tau 0.8 s, seeded per route (`weave_seed` in the
tile info). U-turns: spots 0.30-0.45 m from tall structure (turning footprint radius about 0.25-0.28 m: the **minimum gap used is
0.30 m centre-to-structure**, i.e. 2-5 cm margin), arrive square or 30-60 deg off, turn 150-180 deg either way, leave.

## Held out (never training routes)
`ours/route.json`, `ours/route_v2.json`, `ours_v2/route.json` and every APP_VARY / APP_PAD draw of them. A training route is refused
if it holds three official stations in the official order, or if over 85 % of it (routes over 5 m) lies within 0.20 m of an official
route (the doorway, the flight and the 4x4 gaps are shared corridors, so a stricter rule refused most routes). Refused this build:
ours 25, NIST 12 by overlap; none by station order.

## Rebuild b (2026-12-03, later the same day): 4x4 crossings on ours, gamepad length, wall slots
Numbers below supersede the table above where they differ. Build seed unchanged (20261203); files re-uploaded to node acp (old copies kept
as `*.prev_20261203a` beside them); hashes in `eval/tools/app_tiles_manifest.json`.
- **4x4 crossings on ours: 5 -> 125 legs** (front 4x4 32, back 4x4 93; +x 77 / -x 48; crossing angle 63-84 deg on the front 4x4,
  63 deg on the back one, which is the most square a crossing can be there with the door frame 0.3 m west of it). 57 routes cross a 4x4;
  of those 26 start in the start area (enter through the door) and 19 outside (enter through the gate and the door). NIST: 182 legs
  (62-90 deg, median 72).
  Cause and fix: the crossing waypoints needed 0.30 m wall clearance (pass rule) and the whole crossing leg 0.25 m; the back 4x4's west
  end is 0.3 m from the door frame and the front one's east side 0.55 m from the middle wall, so only one pair fitted. Now the waypoint
  before and after a 4x4 needs 0.20 m to tall structure (`BEAM_PT_CLEAR`; the official route stops 0.2-0.3 m from the same walls),
  the crossing line needs 0.20 m too, and `eval/check_routes` (0.25 m body corridor from the centre line) decides the leg; it refused
  about 90 candidate routes at 0.20-0.25 m. Crossing pairs: along the beam's free middle (>= 0.30 m from its ends), square and
  10 / 18 / 27 deg off square, waypoints 0.28-0.80 m either side, up to 5 per angle class per beam; the 4x4 route kind (24 per
  family, was 14) picks a beam, then an angle class, then a pair, 1-3 crossings, 60 % starting in the start area or outside, and
  stops for in-place turns only at a turn-safe station spot near the crossing, never on the crossing waypoint.
- **Gamepad routes: shortest 4.02 m (ours) / 4.06 m (NIST)**, was 0 m. A `pad` / `pad_stairs` route under 4 m (`PAD_MIN_M`) is refused
  and the stick driver keeps driving until 4 m (up to 18 segments). Rail U-turn gamepad routes (`pad_uturn`) are exempt but all of
  them reached 4 m in this build. Gamepad routes: ours 17, NIST 23.
- **Wall slots**: the first rebuild had one ours route (curved, up the stairs, 11.5 m) whose 0.6 m corridor held more than 512 boxes,
  so the run would have dropped a solid (audit failed 1 tile). The builder now refuses such a route (`WALL_SLOTS`, same rule as
  `audit_solid`); 1 refused.
- Totals: ours 124 routes, NIST 131. Stairs any: ours 60 (48 %), NIST 53 (40 %). Door/gate entry-exit: all 4 combinations on both
  (ours door->gate 2, others 3). U-turns at the rail: ours 23, NIST 22.
- Gates after rebuild b: solid audit 0 height-field-only faces, 0 dropped solids, 0 waypoints in a box (both families); an independent
  re-run of `eval/check_routes.check` on every built route: 0 blocked (124 + 131). Realism gate: **REFUSED** (ran 19:52-19:53 UTC on node acp,
  detached with systemd-run; `$T/dev/app_tiles_gate/gate.log`, EXIT 3): "no cached object audit
  (goal_tiles_v5zb_app.json.objaudit_s3_ws512_36bafe879b860eb8.json) and the extended_v5 sources are not here". Cause:
  `tools/audit_objects.sources_present` treats every `ext_*` family as an extended_v5 tile and looks up `app_ours` / `app_nist` as
  extended_v5 source files, which do not exist, so the stage-3 object audit can never run on this goal file (on any machine). Not a
  defect of the tiles; the gate's object audit does not know apparatus families. Fix needed in the track code (not done here: changing
  the gate's audit, or writing its cache from a patched copy, needs the coordinator's OK): teach `audit_objects` that tiles with
  `info.source = apparatus_*` are covered by `tools/audit_solid` (or give it the apparatus solids as objects, 2 m corridor), then re-run
  `$T/dev/app_tiles_gate/run.sh`. Note the corridors differ: audit_solid guarantees solids within 0.6 m of a route, the object audit 2 m.
- Previews: `eval/out/app_tiles/build/routes_ext_app_{ours,nist}.png` (overviews, looked at), `sheet_ext_app_{ours,nist}.png`,
  `review.html`.

## Gate fix: apparatus families on the solid-audit stamp (2026-12-03, user: "You can go ahead")
- `models/acp/code/tools/audit_objects.py`: `APP_FAMS = (ext_app_ours, ext_app_nist)` are no longer looked up as extended_v5 source
  tiles (`sources_present` skips them). In the stage-3 audit they are accepted only on the result of `eval/tools/audit_app_tiles.py`:
  a stamp `<goal>.app_solid_audit.json` in `ACP_APP_AUDIT_DIR` (default `$T/data/goals`) whose apparatus-content sha256 (the two
  families' tiles + their tile_walls, canonical JSON) equals the goal's, whose goal file and physics raster still have the sha256 it
  names (re-hashed at gate time), with wall_slots = the gate's (512), and 0 height-field-only faces, 0 height-field-only tiles,
  0 dropped solids, 0 waypoints inside a box. Otherwise every apparatus tile counts as dropped and the gate refuses. Every other tile
  is audited as before. The file names the two families only; no apparatus geometry.
- `eval/tools/audit_app_tiles.py` now also writes the stamp; it was copied to `$T/data/goals/goal_tiles_v5zb_app.json.app_solid_audit.json`
  (goal 36bafe87, raster c9ac1378, 255 tiles, all counts 0).
- Regression check `eval/tools/audit_app_tiles_test.py BUILD_DIR` (desktop, CPU, ~15 s): clean build accepted (0 dropped); one
  ext_app_ours waypoint moved inside the tile's largest box and re-audited: stamp reports 1 waypoint in a box, refused (255 dropped);
  the same goal against the clean stamp: refused (no stamp for this content). PASS.
- The gate runs from a dev copy of the C_amp code, `$T/dev/app_tiles_gate/code` (only audit_objects.py differs); the C_amp run
  snapshot is unchanged (md5 a95c34a0 of its audit_objects.py). The old run.sh is `old/run.sh.camp_code`, the refused try `old/try2/`.
- Caveat: the gate caches its object audit by the goal file's sha only (`*.objaudit_s3_ws512_<sha>.json`); a refusal is cached too.
  After a new stamp for an unchanged goal file, move that cache away before re-running the gate.
- Gate re-run 20:19-20:21 UTC (systemd-run, `$T/dev/app_tiles_gate/gate.log`): the object audit now PASSES (stage 3: 0 dropped over
  all families; ext_app_ours 124 / ext_app_nist 131 tiles accepted on the stamp; cache `goal_tiles_v5zb_app.json.objaudit_s3_ws512_36bafe879b860eb8.json`).
  The gate then stopped at the next check, EXIT 1 (crash, not a refusal): `seen_phys` -> `tools/audit_seen_phys.global_patches` reads
  `t["boxes"]` and the apparatus tiles have no "boxes" key (KeyError). Fix proposed, not done (changes the shared goal file and its sha,
  so the stamp and manifest must be redone): write `"boxes": []` on every apparatus tile in `eval/tools/build_app_tiles.py` (or patch the
  JSON), re-run audit_app_tiles.py, upload goal + stamp, update app_tiles_manifest.json, move the objaudit cache away, re-run the gate.
  The training loader may index `t["boxes"]` the same way, so the key is needed for the fine-tune too.
- Done the same evening (coordinator: "Go ahead with your proposed seen_phys fix"): seen_phys reads a tile's solids from two places,
  `t["boxes"]` (props) and `tile_walls[info.tile_id]` (wall slots, `wall_rows`, 512 nearest the route); both go into the physical side
  and the route-seen patch. Every other ext_* tile has `"boxes": []` with its solids in tile_walls, and the apparatus solids live in
  tile_walls too (app_ours 765 rows, app_nist 722), so `"boxes": []` does not hide them. Added in build_app_tiles.py (tile dict) and
  patched into the built JSON (255 tiles); goal sha 36bafe87 -> 4f34ea53 (old kept as `*.prev_20261203b` locally and on the node), new
  stamp (all counts 0), manifest updated, old objaudit cache moved to `$T/dev/app_tiles_gate/old/try3/caches/`.
- Gate re-run 20:22-20:46 UTC: **EXIT 0, passed**. heightfield_gate passed (0 height-field-only tiles in every family); riser_reach
  13,515 risers, 0 past 3 cm; solid_objects stage3 dropped 0; seen_phys routes off 0 of 6,418 tiles (1,525,788 points), clips off 0.
- seen_phys on the apparatus tiles alone (same audit_routes, route_seen_maps on, wall_slots 512, run separately on the node, CPU):
  every one of the 255 tiles is checked against 512 wall-slot solids from tile_walls (0 props boxes). ext_app_ours 124 routes,
  54,894 points, 0 off by > 3 cm; ext_app_nist 131 routes, 62,660 points, 0 off; worst 0.00 m.

## EVAL.md note (applied to docs/EVAL.md 2026-12-03 with the C_app launch)
> **Apparatus geometry in training (from the first fine-tune that uses `ft_s3_df_v5zb_app.json`, 2026-12-03 on).** The families
> `ext_app_ours` and `ext_app_nist` put both apparatuses, whole and in their eval geometry, into ACP training with training-only
> routes. The eval routes stay held out: `apparatus/ours/route.json`, `apparatus/ours/route_v2.json`, the NIST `route.json`
> (`eval/data/apparatus/ours_v2/route.json`), and every APP_VARY / APP_PAD draw of them. The builder refuses a training route that
> holds three official stations in the official order or lies over 85 % within 0.20 m of an official route. From that checkpoint
> on, an ACP apparatus score means **seen geometry, unseen routes**; it is no longer a held-out-course result. Scores of earlier
> checkpoints and of tracks without these families keep the old meaning; the scoreboard marks the switch per checkpoint. The
> held-out-course question is then answered by the extended_v5 held-out routes and the ladders only.

## Wedge slabs in the planner's map (2026-12-04, user render review: "wedges are messed up - check if that bug exists in training as well")
**Cause (confirmed in `eval/tools/build_app_tiles.py`, tile_geometry):** the scan raster was `max(physics raster, SP.footprint(tops=True))`.
`solid_prims.footprint` gives, for each box, its HIGHEST CORNER over its whole (grown) xy projection ("conservative for tilted boxes"). Every
tilted CAD solid, which is what the wedge ramps are, became a flat slab at the height of its upper edge in the map; the physics uses the real
tilted boxes. So it was not the eval's 16 cm risers (those are in the physics too, under 3 cm on the faces).
**Fix:** scan = max(physics raster, `solid_course.top_surface`) = the exact top of every box over the cell centre. Map = physics by
construction on every cell; upright boxes (walls, posts) give the same value as before. `build_app_tiles.py OUT --maps-only` rewrites only the
scan raster of an existing build and refuses if placement, solids or physics raster would differ. Goal file, routes, physics raster: unchanged.

| Whole tile, sloped walkable cells (design slope 8-25 deg, face interiors, below 0.30 m) | cells | map vs physics > 3 cm (max) | map vs design > 3 cm (max) | physics vs design > 3 cm |
|---|---|---|---|---|
| ext_app_nist before | 2,386 | 198 (13.1 cm) | 217 = 9.1 % (13.4 cm) | 23 |
| ext_app_nist after | 2,386 | **0** (0.0) | 23 = 0.96 % (8.8 cm) | 23 |
| ext_app_ours before | 2,635 | 45 (10.7 cm) | 46 = 1.75 % (10.7 cm) | 1 |
| ext_app_ours after | 2,635 | **0** (0.0) | 1 = 0.04 % (3.7 cm) | 1 |

(The review's 165 / 38 cells were the ramp rectangle only; these are the whole tile.) Scan cells changed: nist 1,334 (998 lowered by over 3 cm,
none raised), ours 885 (427). Cells lowered by more than 0.3 m (430 / 167) were the conservative projections of tilted tall boxes (braces);
cells where the map is more than 0.3 m under the design: 7 / 36 before and after, so no wall or post left the map.
**Left over, in the physics itself:** on ext_app_nist 23 sloped cells where the physics (and now the map) is 3-9 cm over the CAD: one row beside
the side wall (y 2.35, x 4.67-5.23) and one column at a ramp foot (x 5.95, y 0.11-0.51). They come from the eval's solid build (riser lips,
also in the ours_v2 eval physics) and are not changed here (the eval course needs the user's yes).
**Slope check (new, `eval/tools/slope_check.py`, called by audit_app_tiles.py; in the stamp; required by tools/audit_objects.py):** per apparatus
family, share of sloped walkable cells with |map - physics| > 3 cm at most **0.1 %**, with |map - design| > 3 cm at most **1 %** (1 % because of
the 0.96 % physics lips above; the slabs were 9.1 % and 1.75 %). The stamp also carries the scan raster's sha; the gate refuses a stamp without
the slope fields, over the limits, or with a changed scan raster. Regression `audit_app_tiles_test.py` PASS, 6 cases: yesterday's scan raster
re-audited is refused (map vs physics 8.3 %), the old raster under the clean stamp is refused, a stamp without slope fields is refused (also
shown on the node with yesterday's stamp), the fixed build is accepted.
**Regular families of goal_tiles_v5zb (not changed), design = terrain-park source raster `height`, slope 5-35 deg, obstacle cells left out:**

| Family (tiles) | sloped cells | map vs physics > 3 cm | map vs design > 3 cm | physics vs design > 3 cm |
|---|---|---|---|---|
| ext_wedges (10) | 79,731 | 96 (0.12 %) | 28 (0.04 %) | 106 |
| ext_wedge_field (30) | 140,256 | 751 (0.54 %) | 506 (0.36 %) | 1,174 |
| ext_slopes (50) | 820,835 | 2,705 (0.33 %) | 3,201 (0.39 %) | 3,467 |

No slabs: looked at the worst tile of each (`eval/out/app_tiles/slope_regular_worst.png`). The cells are one-cell-wide lines where two faces
meet (ridges, face feet): the physics is 3-7 cm BELOW the map there (4 cm wide grooves between adjacent solids; wedge_field_L2_v0 86 cells in
12 lines, slopes_L6_v0 one line of 130 cells). Maxima of 0.5-1.0 m are single cells beside objects that the source obstacle mask does not
cover (ext_slopes source match 0.89-0.95, the tiles carry objects). The review's "0 cells" used a narrower mask (8-25 deg on the map).
Open, owner ACP agent: decide whether the seam grooves need closing (a 4 cm groove is narrower than a foot).
Plots (looked at; git-ignored): `eval/out/app_tiles/wedge_before_after_ext_app_{nist,ours}.png`, `tile_bad_cells_*.png`; numbers in
`build/slope_check.json`, `before_20261204/slope_check.json`, `slope_regular.json`.
**Node:** scan raster 883c7741 -> 93633c2b (old `*.prev_20261204`), goal 4f34ea53 unchanged (copy kept as `*.prev_20261204`), new stamp (old
`*.prev_20261204`), audit caches moved to `data/goals/_old_audit_cache_20261204`, `dev/app_tiles_gate/code/tools/audit_objects.py` updated.
Realism gate (dev/app_tiles_gate, detached, started 01:24 UTC): PASSED (EXIT 0, 2026-12-04 01:58 UTC, CPU, nice 19).
**Training:** C_app_1gpu (35,250 -> 36,180) trained on the slab map; the coordinator decided not to resume it. A fresh run **C_app2_1gpu**
(from C_tg ckpt_035250, same flags, diff: walklog and probe paths only, fixed data) is prepared in `$T/runs/C_app2_1gpu` but NOT launched: the
user paused the apparatus run for the main run (2026-12-04 ~01:35 UTC). C_app's folder is untouched. How to launch: agentic/state/apparatus_tiles.md.

## What went wrong / open
0. Items 1 and 2 below are fixed by rebuild b (see above); item 5's EVAL.md note is applied (docs/EVAL.md, 2026-12-03).
1. **ours has almost no 4x4 crossings (5 legs; the 4x4 route kind produced 0).** The front 4x4 is 0.5 m from the door wall; the
   builder's pass points need 0.30 m clearance and 0.20 m disc off the beam, so no crossing pair fits. Next: admit crossing pairs
   with the official route's clearance (0.16-0.26 m tall-mask, body-band test of check_routes as the decider). NIST has 132.
2. Some gamepad routes are short or turn-only (NIST #74-78: 0 m, stop-and-turn only; free drives get blocked within 1-2 m). Count them
   as turn drills or drop them in the next build.
3. **Gamepad weave on the treads cannot be written in the goal format** (no tread waypoints, user rule): the flight is one leg; only
   the arrival heading at the rest place carries a 5-8 deg stick offset. Representing it needs a moving-carrot goal mode in the env
   (the user asked to be asked first).
4. "Up the stairs and down the ramp" is not possible on either apparatus: the landing is reached only by the flight. Routes do
   stairs up and down plus ramps before or after.
5. docs/EVAL.md held the apparatus out of training as a whole; training on these tiles makes the apparatus eval seen-geometry,
   unseen-route. The user asked for it; record it in EVAL.md when the fine-tune starts.
6. NIST data: only on the shared FS and git-ignored `eval/out` / `eval/data`; nothing NIST-derived is committed or in terrain-park.

## How to add the families to a fine-tune (not started)
- Data cfg: `--data $T/data/cfg/ft_s3_df_v5zb_app.json` (same sets and weights as C_amp's cfg; hmap, hmap_phys, goal_tiles swapped).
- Family weights: append `ext_app_ours:W,ext_app_nist:W` to the run's `ACP_GOAL_FAM_W` (families missing from the list get weight 1,
  so a run with no FAM_W trains them at the default share; weight 0 pauses them). Example from C_amp's last line:
  `ACP_GOAL_FAM_W=<C_amp list>,ext_app_ours:2,ext_app_nist:2`.
- Keep `ACP_GOAL_T_FAMS=all` (routes up to 16 m: episode time = length / 0.3 m/s + 2 s + 1 s per station).
- Run the realism gate on the exact cfg and flags first (it caches by input sha beside the goal file).
