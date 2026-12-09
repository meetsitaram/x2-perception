"""stair starts (2026-12-07, copy of slab19D derive_objaudit_D.py): the stage-3 object audit of goal_tiles_ss.json, derived from the source goal file's cached real audit (no machine
here has the extended_v5 sources the audit reads), as derive_objaudit.py did for A / B / C. Valid because (1) the source tiles are
byte-identical (checked), (2) every new tile either has no tile walls (turn180, flat_walk: flat procedural area) or reuses the walls of
an audited source tile by its tile_id (slab19 / slab19_stairs(_down): blocks_L0-2_v0 + the slab / block-stair props; nist_stairs:
app_nist; garage_up / garage_down: garage_stairs_real_size_*), checked below, and (3) the props are solid boxes (no height-field
obstacle). New families are marked "n/a (derived: walls of audited tile_ids ...)".
    python derive_objaudit_D.py SRC_GOALS.json D_GOALS.json [WALL_SLOTS=768]   (run from the run code dir: imports acp.realism_gate)"""
import collections, json, sys
from acp import realism_gate as RG
src, dg = sys.argv[1], sys.argv[2]
ws = int(sys.argv[3]) if len(sys.argv) > 3 else 768
c_src = "%s.objaudit_s3_ws%d_%s.json" % (src, ws, RG._sha([src])[:16])
res = json.load(open(c_src))
S, G = json.load(open(src)), json.load(open(dg))
n = len(S["tiles"])
assert json.dumps(G["tiles"][:n], sort_keys=True) == json.dumps(S["tiles"], sort_keys=True), "source tiles changed"
assert json.dumps(G["tile_walls"], sort_keys=True) == json.dumps(S["tile_walls"], sort_keys=True), "tile walls changed"
src_ids = {(t.get("info") or {}).get("tile_id") for t in S["tiles"]}
new = collections.Counter(t["family"] for t in G["tiles"][n:])
ids = collections.defaultdict(set)
for t in G["tiles"][n:]:
    tid = (t.get("info") or {}).get("tile_id")
    assert tid is None or tid in src_ids, ("tile_id not audited", t["name"], tid)
    ids[t["family"]].add(tid)
for f, k in new.items():
    res["stage3"][f] = {"n/a (derived: walls of audited tile_ids %s + solid props)" % sorted(x for x in ids[f] if x): k}
res["derived_from"] = "%s (stair-starts derive_objaudit_ss.py: source tiles and walls identical, + %s)" % (c_src.split("/")[-1], dict(new))
out = "%s.objaudit_s3_ws%d_%s.json" % (dg, ws, RG._sha([dg])[:16])
json.dump(res, open(out, "w"))
print("wrote", out, dict(new))
