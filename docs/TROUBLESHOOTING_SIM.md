# Simulator troubleshooting: terrain, contacts and data (ACP stage 3)

Bugs that made the training simulator wrong without crashing it. Each one cost hours or days before anyone noticed, because the
run kept going and only progress stalled. Read this before changing terrain, the import tool or the env. Read it again when a
family's level stops rising. Detail and evidence for each item are in `docs/FINDINGS.md` under the date given.

## The rule that would have caught most of these

**Progress stalls are bugs until proven otherwise.** The simulator does not fail loudly. Here is how each bug in this file
showed up:
- A contact deeper than 5 cm ends the episode as a "simulator fault", with no fall and no penalty.
- A wall the robot walks through looks like an easy tile.
- A gap at the start of every tile looks like a hard level 0.

So after any terrain or data change, and whenever a family's level sits still for two refreshes:
1. Run `models/acp/code/tools/fault_by_family.py <ckpt> <out.json> 8 800` on the CPU (`CUDA_VISIBLE_DEVICES=`, the run's
   environment variables). Every family should be near **0 % faults**, as the original families are. Anything above about 5 %
   is a simulator problem, not a policy problem.
2. Read the per-family table, not the total: falls, timeouts and successes per family, and the episode count per level. A
   family with hundreds of episodes in 800 steps means robots die right after spawn.
3. For "depth" faults read `depth_pairs` in the output json: the geom pair and depth of each one (`course_<i>_<j>` is a
   height-field chunk, `wslot_<k>` a per-world box). On 2026-11-28 every remaining depth fault was a sole sphere in a
   height-field chunk, none in a box.
4. Render or replay at least one failing episode per changed family (`models/acp/replay_fault_walks.py`, `REPLAY_FAMILIES=...`)
   and look at it before restarting training.

## 1. Height-field edges push feet into the terrain (2026-11-27 / 28)

**Symptom.** "depth" faults (a contact more than 5 cm deep) on 25-92 % of episodes of the extended_v5 families. The original
families had 0 %. The log also shows `height field collision overflow, number of collisions >= 50`. Levels stall: stepping
stones sat at level 0.0 for days.

**Cause.** The import tool rasterised every extended_v5 tile into one 4 cm height field. A vertical edge (stair riser, 4x4, block,
stepping-stone rim) becomes a slope one cell wide. MuJoCo's height-field collider pushes a sole sphere into it, and drops
contacts once a pair has more than 50. The original families' props were always real box geoms, which is why they never showed
this. The policy also learns from the broken contacts: stepping stones reached level 2 on height-field stones and then fell on
solid ones.

**Fix.** Every box of a tile is a per-world solid box: `tools/import_extended_v5.py`, `SOLID_BOXES=1`, the default since
2026-11-28. That covers fixed and loose boxes, in the raster or not. The physics raster (`hmap_phys`) keeps only the ground
and shapes that are not boxes (meshes, round pipes, ramps, wedge planes, logs, domes). The scan raster (`hmap`, what the robot's
height scans read) keeps everything. Generators that drew boxes straight into the raster now also list them as boxes, with
`in_raster True` and the raster unchanged: terrain-park `make_gauntlet.py` and `make_real_stairs.py`.

**Rule.** Anything with a vertical edge a foot can touch must be a real geom, never only height-field cells. A new generator
lists its boxes, even if it also draws them into the raster.

**Still height field (check these first if faults return).**
- wedge_field and wedges: their wedges are meshes.
- gauntlet: ramp, wedge planes, logs and domes.
- real_stairs: bowed, spiral, winder and sloping treads, and the roof.
- slopes: natural ground.
- The v2 rows whose source tile no longer matches the placed raster: single_beams 7 tiles, beam_fields 3. The import report
  lists them as "tiles left as they are".

## 2. MuJoCo Warp ignores moved world-body geoms unless their world pose is written (2026-11-28)

**Symptom.** With stepping stones as per-world boxes, every episode fell within 0.4 s: the pelvis dropped at free-fall speed
through a box that was in place. Walls, rails and posts had been see-through since 2026-11-27, and nothing flagged it: the
scans showed them, the physics let the robot through.

**Cause.** MuJoCo Warp (3.17) computes the world pose of static world-body geoms once. Writing per-world `geom_pos` /
`geom_quat` / `geom_size` (batched model fields) moves what is rendered and scanned, but collision keeps using the old pose,
which for wall slots is the parking place 50 m down.

**Fix.** At reset, `acp/env.py` also writes `data.geom_xpos` and `data.geom_xmat` of the slots.

**Check.** After touching anything that moves geoms per world: drop a ball (or spawn a robot) on a moved slot and count the
contacts. A ball resting on a box placed in the model, but falling through the same box moved per world, means this bug.

## 3. Per-world box slots: cap and choice (2026-11-28)

The number of slots per world is `wall_slots` in the config: the largest box count of any tile, capped at 96 (80 after the
solid-box import: loose debris). If a tile has more boxes than slots, `acp/data.py` keeps the ones nearest the route. The
others are then in neither the physics raster nor a slot, so the robot walks through them. Check the import report's
`walls per tile` max against `wall_slots`. More slots cost simulation speed: compare the heartbeat `fps` before and after.

## 4. The contact-label cache goes stale when the goal-tile count changes (2026-11-28)

**Symptom.** The trainer crash-looped on restart ("label cache does not match the clip sets") and the GPU sat idle for 5 min.

**Fix.** The import tool moves `data/cfg/labels_stage3v5_sets.json.pt` aside to `.stale`, and the next start rebuilds it.
After any import, check the supervisor log for a clean start and the line `goal tiles: <n>`.

## 5. Route pieces that start on narrow footing (2026-11-28)

**Symptom.** 377 of 382 stepping-stone episodes fell about 0.4 s after spawn.

**Cause.** The route split (`ROUTE_SPLIT_FAMILIES`, pieces of at most 5 m) also cut stepping-stone routes, so each later piece
spawned the robot on a single stone, and the spawn yaw noise tipped it off.

**Rule.** Split only families whose waypoints stand on wide ground. Spawns must be on a platform or flat floor.

## 6. Generator gaps at the start or end of every tile (2026-11-27)

**Symptom.** Stepping stones stuck at level 0, even after an easier level 0 was added.

**Cause.** `make_stepping_stones_v2.py` put the start and end platforms at fixed x, whatever the stones reached, so every tile
began or ended with a 0.2-0.65 m jump.

**Fix.** Platforms are now placed from the route's own first and last stones, and the generator asserts that the first and last
gaps are at most the nominal gap + 6 cm.

**Rule.** Measure a new tile type on the training raster along its routes, at level 0, before training on it.

## 7. Eval pit rule scored standing robots as falls (2026-11-27)

`eval/harness.py` called it a fall when the ground under an ankle was below 0.15 m, which is true for an ankle over a gap while
the foot stands on a stone edge. Now the ankle's own z must also be below 0.25 m. Rule: a new fall rule gets checked against
renders of the episodes it flags.

## 8. Regenerating terrain-park tiles without changing the routes

The route add-ons (`add_turns_in_place.py`, `add_curved_routes.py`) do not reproduce the same route list when run again: the
order and some routes change. To change only boxes (as on 2026-11-28), regenerate the `.npz`, check that `height` and
`height_top` are bit-identical, and keep the old `.json` routes (update only `labels`, `n_boxes`, `realised`).
- New box labels must not collide with labels the eval reads (`eval/ladder.py`: `beam`, `stair_step`, `stair_zone`, `block`,
  `stone`), or held-out scoring changes. That is why gauntlet uses `crossed_4x4` and `step`, and real stairs uses `tread`.

## 9. Known limits of one height raster (by design, not bugs)

An overhang becomes solid underneath it: the slot under a stair nosing, the space under a leaning 4x4. Gaps narrower than
about 8 cm are one or two 4 cm cells. Both go away for anything that is now a solid box, and remain for raster-only shapes.

## 10. Prop slots are keyed by exact box size (2026-11-28)

`gear_sonic/supermimic/terrain.py` gives every distinct box size its own slot type, with as many slots as the most boxes of that
size in any one clip. Every slot is a box in every world. Fitted props with a different size per clip (gen_stonefit: pit depth per
clip) would multiply the slots. Quantise sizes before adding a set; the trainer prints `prop slots <n>` at start (85 -> 112 with
the Pico sets): compare and check fps.

## 11. Review renders (2026-11-28, user: "why do you show me images with messed up floor ... dont do that again")

- Never draw a height field at the same height as the floor plane: they z-fight into a blotchy floor. models/acp/replay_fault_walks.py
  puts the plane 2 cm under the height field and draws no height field for a flat patch.
- An extra light's shadow map speckles flat ground (shadow acne); MuJoCo's default look (blue gradient sky, blue checker floor, no
  extra light) is what the user wants.
- One EGL context at a time: close the Renderer before making the next (a second open one failed with EGLError).
- No "/" in output file names built from captions.
- A caption must say what the clip is ("IN-PLACE TURN", "STEPPING CROSSING"); "turn 37 deg" on a crossing read as a turn clip.

## 12. Route waypoints must be reachable, and the hardest motion must not sit on the easiest level (2026-11-28)

**Symptom.** Stepping stones "failing at level 0 with 5 cm gaps" for days. Renders showed the robot spinning in place on a pad and
stepping into a slot.

**Causes.** (a) The footprints kind put every waypoint at y = 0, in the 0.12 m slot between its two pad rows, at pit height: the
harness counts a waypoint only near standing height above that point's ground, so it could never be reached; next to an unreachable
waypoint the steering saturates into "vx 0, yaw +-1 rad/s". (b) add_turns_in_place.py added turn-in-place routes to stepping stones
at every level, level 0 included: the hardest motion on the easiest rung.

**Fix.** Waypoints on the pad centres; no turn-in-place routes on stepping stones (training import SS_TURN_MIN_LEVEL=99, eval tile).

**Checks for any new tile type or route add-on.**
- Every waypoint: the ground height under it equals the walking surface (not a pit / slot); assert in the generator.
- Walk every level-0 route with the current pair (3 seeds) and look at one render per failing route BEFORE reading a low score as
  "the policy is weak". Per-kind pass counts, not the section total: one broken kind hid behind 6-8 / 18.
- Turn stations at least 0.15 m from any edge of the surface they stand on (a level-1 station sat 6 cm from a stone corner).
- A route add-on (turns, curves) states the levels it applies to per tile type.

## 13. A fixed episode time silently fails long routes (2026-11-28; the same fault three times)

**Symptom.** A family's training success sits around 30-50 % and its level stops rising, while the eval passes its easy levels;
few falls. Overall goal success plateaus near 0.5. Stepping stones sat at level 0.0-0.5 of 19 for a day.

**Cause.** Goal episodes had one fixed length, 15 s, whatever the route. A route longer than about 5 m cannot be finished in
15 s at the 0.3-0.5 m/s the robot really walks on rough terrain, so a correct walk ends as a time-out. A time-out is not a
success, so: no promotion in the curriculum, and - because only successful episodes are handed to the planner - the good walk is
thrown away. Measured on 2026-11-28: share of training routes needing more than 15 s at 0.4 m/s: stepping stones 100 %, wedge
field 69 %, stairs 63 %, log corridors 63 %, nosed stairs 59 %, beam pile 56 %, real stairs 50 %, wedges 45 %, beam fields 40 %,
single beams 36 %, blocks 35 %, homes 33 %. On the 20 level-0 stepping-stone routes: 48 episodes = 14 successes, 34 time-outs
at the last waypoints, 0 falls. A second limit hid behind the first: the planner's recorder kept only the first 10 s of an
episode, so even a counted success on a long route gave the planner only its beginning.

**History.** First seen on slopes / gauntlet / corridor (2026-11-27; fixed there by cutting routes into 5 m pieces), again on
stepping stones (cannot be cut: a piece would start on a stone), then found on eleven more families.

**Fix (the rule).** The time allowed follows the route, never the other way round:
- episode time per route = length / 0.3 m/s + 2 s + 1 s per station, at least 15 s (`ACP_GOAL_T_FAMS=all`, `acp/data.py goal_T`);
  the critic's time input is normalised by the route's own limit;
- the planner's recorder keeps the longest episode whole (`ACP_REC_MAXT=auto`);
- a successful walk is never dropped because its route is long (user: "You CANT ignore a perfectly successful walk just
  because we included longer paths"; "just increase timeout accordingly").

**Checks for every new family, route add-on or time limit.**
- The import prints route length min / median / max per family: compare with (time limit) x (speed really walked there).
- `FBF_LEVEL=0 FBF_ROUTES=<family> python tools/fault_by_family.py <ckpt> out.json 8 800` lists each route's outcomes with
  the waypoint and time at the end. "time-out at the last waypoint at exactly the limit" means this fault.
- Read the per-family training metrics, not only the level: `goal/success_rate/<family>`, `goal/fall_rate/<family>`,
  `goal/progress/<family>` (share of the route's waypoints reached). Success low + falls low + progress high = a time limit.
- A family whose training success does not match its eval is a setup suspect before it is a policy problem.
- Any buffer with a fixed length (recorder, replay, episode) is checked against the longest episode whenever routes change.

## Checklist before restarting training on changed terrain or data

- [ ] Route lengths against the episode time and the recorder length (section 13); per-family success / fall / progress read.
- [ ] Import report read: tiles, routes kept and dropped, `walls per tile` max vs `wall_slots`, "tiles left as they are".
- [ ] Old data and code copied to `tracks/acp/_trash/<reason>_<date>/` on the node.
- [ ] `fault_by_family` on the latest checkpoint with the new data: every family near 0 % faults, no family dying at spawn.
- [ ] One replay or render per changed family looked at.
- [ ] After the restart: supervisor log clean, `goal tiles: <n>` as expected, heartbeat iteration advancing, fps vs before.
- [ ] Watch the changed families' levels for the next two refreshes. Expect a drop first when the physics becomes real.
