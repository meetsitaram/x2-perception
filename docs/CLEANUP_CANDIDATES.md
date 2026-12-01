# Not proven yet: things that are in the code but have not earned their place

User, 2026-11-28: "Make note of things that are not working so we might need cleanup later - like the custom rewards for turns
that are not helping, also the adaptive sampling that hasn't been proven to work yet etc". Each entry: what it is, where it
lives, the evidence so far, and what decides keep or delete. Switch names and defaults are in `models/acp/SWITCHES.md`.
Whoever proves or disproves an entry updates it here the same day.

## Not helping so far (delete unless a measurement changes this)

| What | Where | Evidence | Decide by |
|---|---|---|---|
| Turn-style rewards `ACP_TURN_LOOK` (torso lead, inner foot first, alternate feet, no drift) | `models/acp/code/acp/env.py` (TURN_LOOK block), set in `ops/run_s3v6.sh` and `ops/run_s3v6f.sh` | On since 29,750. The signals did not move in 1,700 iterations: turn_inner stays about 0 (inner and outer foot lift first equally often), turn_alt 0.0015, turn_lead 0.0002, turn_drift 0.008. The apparatus recovered (34 -> 48 / 50) at the same time, but that coincides with solid terrain and the Pico turn clips. | Renders of apparatus turns at 31,000+: if the robot steps like the Pico clips, drop the rewards; if it still pivots, raise the weights once (x5) for 500 iterations, then drop if flat. |
| Reference contacts for chosen sets `ACP_REF_CONTACT_SETS` | `acp/env.py` | Test on the Pico stone clips with the clip's own footholds: 6 finishes vs 8 with the planner's (no gain). Off. | Delete if unused by 2026-12-01. |
| Time-stretched "slow" clips | removed already (`slow_variants.py` was a scratch script) | The user meant takes walked slowly, not slowed playback. | Done; listed so nobody redoes it. |

## Unproven (running or planned; no result yet)

| What | Where | Status | Decide by |
|---|---|---|---|
| Focus fork `s3_v6f` (stepping stones 8 of 30 goal robots, turn routes x4, Pico sets x3) | `ops/run_s3v6f.sh`; switches `ACP_GOAL_FAM_W`, `ACP_GOAL_TURN_REPEAT`, `ACP_SET_W_MULT` | Started 2026-11-28 13:21 UTC from s3_v6 31,500; the regular run s3_v6 is paused at 31,540. | Its exports against s3_v6 31,000 (48 / 50, 277 / 306): stepping stones and turn routes up without the other sections falling. If good: feed its successful walks back as reference clips (`data_build/walks_to_clips.py`), do not merge weights. |
| Failure-weighted route picks `ACP_ROUTE_ADAPT` (70 % of goal resets pick a route by its failure rate within family + level, 30 % uniform, weight cap 3 x pool mean, reset after 20 failures in a row; whole routes, no bins - the user rejected SONIC's 1-second bins) | `acp/env.py` (ROUTE_ADAPT), `ops/run_local_adapt.sh` | Running on the desktop RTX 5090 since 2026-11-28 18:35 UTC as `~/acp_local/runs/s3_v6a` (8,000 robots, from fork 32,671, 1,500 iterations). First 80 iterations: picked routes fail 0.40 vs pool mean 0.37 (rates still near their 0.5 start; 7,833 routes need a few episodes each). | Per-family success and level against the node's fork at the same iteration; delete if no gain by 34,171. |
| Shallow-pit and flat versions of the Pico crossings (`pico1128s_*`, `pico1128_cross_flat`) | terrain-park `tools/pico/build_fitted_sets.py`, weights in `tools/import_extended_v5.py` | Deep-pit stone clips went 2 % -> 32-49 % finish in 1,200 iterations after they went in; no A/B, so the share of the credit is unknown. | Keep while stones improve; drop the flat ones once deep-pit clips pass 80 %. |
| Close-feet retarget (`X2_FOOT_SPACING=human`) | terrain-park `capture/pico_mocap_lib/x2_ik.py`; sets `pico1128c_*` | Finishes a little more often than the wide-stance sets (turns 0.92 vs 0.88). Feet centres 0.30 m vs 0.38 m median. | Keep as extra data; no decision needed. |
| Turn stations next to 4x4s / mid-flight on the original stairs (`_bt`, `_mt` routes) | `tools/import_extended_v5.py` | In since 29,750 / 30,250. Stairs levels unchanged; no separate measurement. | The turn-in-place row of the route eval per section. |
| 20 stepping-stone rungs | terrain-park `make_stepping_stones_v2.py --ladder`, `acp/data.py goal_nlev` | Level 0.44 of 19 after 1,500 iterations: robots are still on rung 0. Rungs above ~3 are untested by any robot. | Level trend in the fork. |
| `ACP_DR2`, `ACP_GOAL_RESET_Q=0.05` | `acp/env.py` | Reference sets hold (no set under 0.8), term_diverged 0.09 (0.20 before the solid boxes). No A/B. | Make default or remove after the competition. |

## Known defects left in place

- Done 2026-11-28: the Pico tool copies were removed from `models/acp/code/data_build/` (user: "No recording references needed there"); they live in terrain-park `capture/` and `tools/pico/`. `walks_to_clips.py` (ACP eval walks -> clips) stays here.

- `NJMAX=450`: "nefc overflow" warnings in every run (pre-existing). Raise at a restart after a memory check.
- Height-field shapes still in the physics raster (spiral / winder / roof stairs, wedges, gauntlet ramp and domes, 10 old beam tiles): depth faults 20-70 % on those families (`docs/TROUBLESHOOTING_SIM.md` 1).
  2026-11-30 (ACP, 8-GPU node): the 10 old beam tiles (single_beams L3-L9, beam_fields L7-L9) are fixed in data v5s (re-stamped
  from their source as solid boxes; tools/import_extended_v5.py RESTAMP_V2, audit tools/audit_solid.py, data/solid_audit_v5_v5s.md).
  The import now FAILS if a 4x4 family keeps a height-field obstacle (STRICT_SOLID). Still height-field-only in the physics
  (tiles with such obstacles / tiles): ext_wedges 400/400, ext_wedge_field 240/240, ext_real_stairs 548/984, ext_gauntlet 512/716,
  ext_street_front 221/233, ext_loose_debris 206/618, ext_stairs 82/657, ext_homes 30/89, ext_slopes 809/811 (slopes are terrain).
  Making them solid needs the source shapes as primitives (wedges / ramps as tilted boxes or convex meshes, stair steps as boxes,
  domes as capsules / convex hulls) in terrain-park's tile export, then the same per-world placement; not done.
- `finish/pico_2026-10-29_2x2_train_hold` shows 0.0: the set has weight 0 (replaced by its v1_1 versions); remove it from the config.
- The planner's 17 x 11 grid at 0.1 m sees a 5 cm gap in only 64-69 % of frames; planned landings jump 0.1-0.2 m between frames near stone edges.
- `STONES_AS_BOXES` is covered by `SOLID_BOXES`; `ACP_HF_FIX` should become the default.
- Stepping-stone eval scores before 2026-11-28 are not comparable with later ones (`docs/EVAL.md`).
