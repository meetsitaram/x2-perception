# Routes set aside (kept, never deleted)

User, 2026-12-05: "keep them as unlearnable routes that will stay somewhere in the repo so it won't be a adjust your data and tests
to get better scores. May be in future we will find a way to fix them."

Every held-out route, station or training route that is changed or dropped because it looked unfair or broken is recorded here with
its original definition and the reason, before the change is used. Nothing here is deleted. Scores are always reported two ways:
on the current plans and on the original plans (the originals of the changed routes), so a gain from changing a route is never
presented as a model gain.

## 2026-12-05 route fix (20261205_route_fix/)
- Original plans (unchanged, tracked): models/acp_depth/routes_plan_20261202_4x4_stairs.json (161) and
  models/acp_depth/routes_plan_20261203_gaitall_extra.json (144). The routes come from terrain-park extended_v5 by (type, tile, route).
- New plans: models/acp_depth/routes_plan_20261205_4x4_stairs_v2.json, routes_plan_20261205_extra_v2.json.
- INDEX.md: the 55 changed routes by category (why unfair, future fix, outcome original/v2 per checkpoint), plus the unfixable ones; rebuilt by eval/routes_set_aside/make_index.py from changes.json, outcomes.json, unfixable.json.
- changes.md / changes.json: the 55 changed routes, each with its reason and old -> new values (stations moved off stair treads or
  dropped, beam crossings moved away from beam ends, starts moved off steps, narrow start lanes, waypoints too close to a bench).
- Bleacher route real_stairs_L9_v4_r2: the original spawn puts the left thigh inside a bench at t = 0.003 s (render and map: eval/out/bleacher_route_20261205/, not tracked).
- Notable: wedge_field_L6_v1_r14 wp6 turn station dropped (21 deg on training's 4 cm raster, no fair spot); real_stairs_L9_v4_r2
  rewritten by hand (no fair start on the bleacher tiers).
- Not fixable on the route, kept as they are: 5 real_stairs routes refused by the sim-realism gate (the 161 plan scores 156);
  wedges_L5_v0_r19 (starts on a slope, no flat spot within 4 m).
- Scores on the 55 changed routes, same seeds (rescore_table.md): 36,000 42 -> 51, 38,000 44 -> 51, 39,000 42 -> 51 of 55.
  Full 300 at 39,000: 274 (original plans) vs 283 (v2 plans).
- train_scan.json: the same checks on the training goal file v3c (first pass, not hand-checked). Before any cleaning, the removed or
  changed training routes are listed here the same way.

## Persistent model failures (not set aside: they stay in the eval)
nosed_stairs_L4_v2_r6 (toe under the nose), the apparatus B1 / B2 twin-corner pockets, beam_pile_L9_v2_r11, nosed_stairs_L3_v1_r3,
wedge_field_L8_v1_r14. See docs/findings/FAIL_REVIEW_36000_20261204.md and docs/FINDINGS.md (2026-12-05).
