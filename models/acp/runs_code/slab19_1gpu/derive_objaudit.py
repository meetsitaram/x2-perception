"""slab19: the stage-3 object audit of goal_tiles_..._slab19.json, derived from the source goal file's cached audit (no machine here has
the extended_v5 sources the audit reads). Valid because the slab file = the source file's tiles, byte-identical (checked below), + the
procedural families slab19 / slab19_stairs, which have no extended_v5 source (the audit marks such families "n/a (not extended_v5)",
as for blocks / stairs_up). Same wall_slots. Writes the cache under the slab file's own content key (realism_gate._sha).
    python derive_objaudit.py SRC_GOALS.json SLAB_GOALS.json [WALL_SLOTS=768]   (run from the run code dir: imports acp.realism_gate)"""
import collections, glob, json, sys
from acp import realism_gate as RG
src, slab = sys.argv[1], sys.argv[2]
ws = int(sys.argv[3]) if len(sys.argv) > 3 else 768
c_src = "%s.objaudit_s3_ws%d_%s.json" % (src, ws, RG._sha([src])[:16])
res = json.load(open(c_src))
S, G = json.load(open(src)), json.load(open(slab))
n = len(S["tiles"])
assert json.dumps(G["tiles"][:n], sort_keys=True) == json.dumps(S["tiles"], sort_keys=True), "source tiles changed"
new = collections.Counter(t["family"] for t in G["tiles"][n:])
assert set(new) <= {"slab19", "slab19_stairs"} and all(not f.startswith("ext_") for f in new)
for f, k in new.items():
    res["stage3"][f] = {"n/a (not extended_v5)": k}
res["derived_from"] = "%s (slab19 derive_objaudit.py: source tiles identical, + %s)" % (c_src.split("/")[-1], dict(new))
out = "%s.objaudit_s3_ws%d_%s.json" % (slab, ws, RG._sha([slab])[:16])
json.dump(res, open(out, "w"))
print("wrote", out, dict(new))
