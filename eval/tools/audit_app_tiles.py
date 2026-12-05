"""Solid audit of the apparatus goal tiles (tools/audit_solid.audit_files, the rule of config/sim_realism.yaml solid_obstacles) on the
built files, the two apparatus families only, with the run's wall_slots (512): 0 height-field-only faces and 0 dropped solids near a
route is the pass. Also: route waypoints' stand height vs the physics raster + box tops (a waypoint inside a box shows here).
Writes BUILD_DIR/audit.json and the stamp BUILD_DIR/goal_tiles_v5zb_app.json.app_solid_audit.json (counts + sha256 of the goal file, the
physics raster and the apparatus tiles' content) that tools/audit_objects.py (the realism gate's object audit) accepts the apparatus
families on; copy the stamp beside the goal file on the node (data/goals/).
2026-12-04: + the slope check (eval/tools/slope_check.py; needs BUILD_DIR/build_report.json and the scan raster): on sloped walkable
cells of each apparatus family |map - physics| and |map - design| under 3 cm, shares over that at most 0.1 % / 1 %. The stamp carries
the counts, the shares and the scan raster's sha256; the gate refuses a stamp without them, over the limits, or with a changed scan raster.

    python eval/tools/audit_app_tiles.py BUILD_DIR
"""
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "models" / "acp" / "code" / "tools"))
import audit_objects as AO  # noqa: E402
import audit_solid as AS  # noqa: E402
import solid_prims as SP  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import slope_check as SK  # noqa: E402

B = pathlib.Path(sys.argv[1])
GOAL = os.environ.get("APP_GOAL_FILE", "goal_tiles_v5zb_app.json")     # 2026-12-04: the ramp-stand goal file is audited under its own name
fams = list(AO.APP_FAMS)
# 2026-12-03 (C_app launch): the trainer (acp/data.py) refuses a tile with a solid within 2 m of its route beyond wall_slots; the
# apparatus tiles hold up to 765 solids, all within 2 m, and audit_solid's 1 m rule passed them at 512. Run cfg wall_slots 768 and this
# audit with the same value; a tile with more solids than the slots counts as a dropped-solid tile below (the loader's rule, stricter).
WS = int(os.environ.get("APP_WALL_SLOTS", "768"))
G = json.load(open(B / GOAL))
res = AS.audit_files(G, str(B / "hmap_ext_v5zb_app_phys_40mm.npz"), WS, families=set(fams))
bad = AS.failing(res, set(fams))
out = dict(audit=res, failing=bad)
# waypoint inside a solid: the point 10 cm above the waypoint's stand height inside any box of the tile
Z = np.load(B / "hmap_ext_v5zb_app_phys_40mm.npz")
inside = []
for t in G["tiles"]:
    if t["family"] not in fams:
        continue
    W = G["tile_walls"][t["info"]["tile_id"]]
    prims = [(w[:3], w[3:6], w[6:10]) for w in W]
    P = np.array([t["spawn"][:3]] + [w[:3] for w in t["route"]]) + [0, 0, 0.10]     # 10 cm above the stand height: inside a box = bad
    for c, h, q in prims:
        R = SP.quat_R(q); L = (P - np.asarray(c)) @ R
        hit = np.all(np.abs(L) <= np.asarray(h), axis=1)
        for k in np.nonzero(hit)[0]:
            inside.append((t["name"], int(k), [round(float(v), 2) for v in P[k]]))
out["waypoints_under_a_box_top"] = inside
slope = SK.app_check(B)
out["slope_check"] = slope
json.dump(out, open(B / "audit.json", "w"), indent=1, default=float)
stamp = dict(tool="eval/tools/audit_app_tiles.py", families=fams, wall_slots=WS,
             goal_file=GOAL, goal_sha256=AO.file_sha(B / GOAL),
             hmap_phys_file="hmap_ext_v5zb_app_phys_40mm.npz", hmap_phys_sha256=AO.file_sha(B / "hmap_ext_v5zb_app_phys_40mm.npz"),
             app_content_sha256=AO.app_content_sha(G),
             hf_only_faces=int(sum(v["max_raster_faces"] for v in res.values())),
             hf_only_tiles=int(sum(v["raster_only_tiles"] for v in res.values())),
             dropped_solids=int(sum(v["tiles_with_dropped_solids"] for v in res.values()))
             + sum(1 for t in G["tiles"] if t["family"] in fams and len(G["tile_walls"][t["info"]["tile_id"]]) > WS),
             waypoints_in_box=len(inside),
             hmap_scan_file=SK.SF, hmap_scan_sha256=AO.file_sha(B / SK.SF),
             slope_cells=int(min(v["cells"] for v in slope.values())),
             slope_map_phys_over3=int(sum(v["map_phys_over3"] for v in slope.values())),
             slope_map_design_over3=int(sum(v["map_design_over3"] for v in slope.values())),
             slope_map_phys_share=float(max(v["map_phys_share"] for v in slope.values())),
             slope_map_design_share=float(max(v["map_design_share"] for v in slope.values())),
             slope_max_m=float(max(max(v["map_phys_max"], v["map_design_max"]) for v in slope.values())),
             slope_limits=dict(tol_m=SK.TOL, map_phys_share=SK.SHARE_PHYS, map_design_share=SK.SHARE_DESIGN),
             tiles=int(sum(v["tiles"] for v in res.values())))
json.dump(stamp, open(B / (GOAL + ".app_solid_audit.json"), "w"), indent=1)
print("stamp", {k: stamp[k] for k in ("tiles", "hf_only_faces", "hf_only_tiles", "dropped_solids", "waypoints_in_box", "slope_map_phys_over3", "slope_map_design_over3", "slope_map_phys_share", "slope_map_design_share", "slope_max_m")})
for k, v in slope.items():
    print("slope", k, v)
print("failing", bad, "| waypoints under a box top:", len(inside), inside[:5])
for k, v in res.items():
    print(k, v)
