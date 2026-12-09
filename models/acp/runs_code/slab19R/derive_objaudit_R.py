"""slab19R: stage-3 object audit cache of goal_tiles_..._slab19R.json, derived from slab19D's cached audit (no machine has the
extended_v5 sources), as derive_objaudit_D.py did. Valid because (1) every source tile is byte-identical except the family name of the
ext_app_nist tiles of kind beams / ramp_stand / stairs (-> nist_beams / nist_ramps / nist_stair_routes; same routes, same app_nist walls,
audited by the apparatus stamp as ext_app_nist), (2) tile_walls are identical, (3) the appended tiles (nist_wedge_drills, nist_station1)
use the walls of the audited tile_id app_nist (route_check_r3.py on the new file is the route gate).
    python derive_objaudit_R.py D_GOALS.json R_GOALS.json [WALL_SLOTS=768]   (run from the run code dir)"""
import collections, json, sys
from acp import realism_gate as RG
src, dg = sys.argv[1], sys.argv[2]
ws = int(sys.argv[3]) if len(sys.argv) > 3 else 768
c_src = "%s.objaudit_s3_ws%d_%s.json" % (src, ws, RG._sha([src])[:16])
res = json.load(open(c_src))
S, G = json.load(open(src)), json.load(open(dg))
SPLIT = {"beams": "nist_beams", "ramp_stand": "nist_ramps", "stairs": "nist_stair_routes"}
n = len(S["tiles"])
moved = collections.Counter()
for a, b in zip(S["tiles"], G["tiles"][:n]):
    if a["family"] == "ext_app_nist" and a["info"].get("kind") in SPLIT:
        assert b["family"] == SPLIT[a["info"]["kind"]]; moved[b["family"]] += 1
        b = dict(b); b["family"] = "ext_app_nist"
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), ("tile changed", a["name"])
assert json.dumps(G["tile_walls"], sort_keys=True) == json.dumps(S["tile_walls"], sort_keys=True), "tile walls changed"
new = collections.Counter(t["family"] for t in G["tiles"][n:])
assert all((t.get("info") or {}).get("tile_id") == "app_nist" for t in G["tiles"][n:])
old_app = res["stage3"]["ext_app_nist"]
print("D cache ext_app_nist:", old_app)
assert not old_app.get("dropped") and not old_app.get("tile offset not found")
res["stage3"]["ext_app_nist"] = {"apparatus (solid audit stamp)": sum(1 for t in G["tiles"] if t["family"] == "ext_app_nist")}
for f, k in moved.items():
    res["stage3"][f] = {"apparatus (solid audit stamp, as ext_app_nist in slab19D)": k}
for f, k in new.items():
    res["stage3"][f] = {"n/a (derived: walls of audited tile_id app_nist; route_check_r3)": k}
res["derived_from"] = "%s (slab19R derive_objaudit_R.py: family renames %s, + %s)" % (c_src.split("/")[-1], dict(moved), dict(new))
out = "%s.objaudit_s3_ws%d_%s.json" % (dg, ws, RG._sha([dg])[:16])
json.dump(res, open(out, "w"))
print("wrote", out, dict(moved), dict(new), "dropped", sum(r.get("dropped", 0) for r in res["stage3"].values()))
