# Wall experiment (slab19WALL), 2026-12-07/08 - helper agent state

User rules: zero contact with any wall / fence / furniture by any body part (the B1 cardboard panel = a lost run); walls separated from
stairs and obstacles; "add it as its own experiment and dont mix that to main until proven". Finding: docs/FINDINGS.md X24.

## What exists
- Eval (measurement, this repo's worktree; live loops unaffected unless a flag is set):
  - eval/notouch.py: classify() (wall / walk / under / low / overhead; walk = top is design-raster surface over >= half its footprint AND
    reached from the route by standable cells), rule_walls(), clearance() by MuJoCo collision with margin (NOT mj_geomDistance: it returned
    0.0 for mesh-box pairs apart: 270 of 298 replayed "touches" were false; the fence_B1 report's clearances used it).
  - eval/harness.py: per trial `wall_contact` (first touch per body group, waypoints), `headline_success_nowall`, `notouch` (panel group_38),
    `headline_success_notouch`; foot soles on a wall box's top excluded.
  - eval/seen_map.py: EVAL_SEEN_TALL_WALLS=1 (default off) stamps walls one cell wide; md5s in eval/nist_canonical.py SEEN_GRID_MD5, test
    eval/test_nist_canonical.py test_seen_map_tall_walls; refs ~/acp_local/nist_r3/walls_b1/.
  - eval/tools/notouch_rescore.py: rescoring of saved trials; results eval/out/slab19D/notouch_B1/rescore_0?.md (+ summary_all.json);
    box classes render eval/out/slab19D/notouch_B1/box_classes_ours_v4.png.
- Training kit: node dev/slab19WALL2 (launcher launch_slab19WALL.sh, smoke_watch_WALL.sh, flags_slab19WALL.env, README); repo copy
  models/acp/runs_code/slab19WALL (patch + new files). dev/slab19WALL (P2b-based) and dev/wall_b1 are superseded scratch kits.

## What went wrong (2026-12-08)
- First launch 02:25 UTC: realism gate REFUSED at 03:42 UTC (seen_phys: 294 of 9,134 routes, 758 of 1.95 M points off > 3 cm, worst 2.40 m
  ext_app_ours): the widened wall cells (half a cell of growth) sit up to 1.5 cells from the wall, the audit allowed 1. Fix: the audit
  (tools/audit_seen_phys.py) lets seen reach the physics of boxes grown by 1.5 cells only where the map's wall label marks the cell; tested
  0 off on ext_app_ours + ext_tight_spots (221 tiles). Refused run moved to _trash/slab19WALL_20261208/. Relaunched 03:55 UTC (tree bd59f592f4ce4f93).
- mj_geomDistance returned 0.0 for mesh-box pairs not in contact: replay clearances now use MuJoCo collision with a margin.
- Wall rule iterations: route-proximity rule mislabelled stair blocks / missed fence posts; now reachability of standable ground.
- FH_MIX (docs/FINDINGS.md X34): P2w flags carry clean:1.0; switch_fhmix.sh sets clean:0.6,raw:0.3,script:0.1 after the gate passes and
  restarts run.sh (gate from cache) before any checkpoint.

## HOW TO RESUME (2026-12-08 04:40 UTC)
- Node acp tmux: slab19WALL_wall_train (gate running since 03:55 UTC), slab19WALL_wall_smoke, slab19WALL_wall_export, wall_fhswitch
  (log dev/slab19WALL2/switch_fhmix.log). Expected: gate done ~05:30-06:00 UTC, FH switch, cached gate, route maps built (cache miss, ~25-40
  min), first iteration ~06:15-06:45 UTC; smoke after 32 rows (dev/slab19WALL2/smoke_slab19WALL_wall_1gpu.status, ALERT_WALL on failure).
- Next: per pair (every 250), NIST 150 with EVAL_SEEN_TALL_WALLS=1 + notouch_rescore.py, scorer_D families; control = slab19P2w2 pairs.
- Open: student detection of raised boxes; deploy guard (proposal only).
