"""object audit (tools/audit_objects.py of the run's code) of the captured-stairs and nosed tiles of a goal file. audit_objects maps a
tile id to its type by the text before "_L"; garage / home stair ids have no "_L" ("n/a (not extended_v5)" = not audited), so the
type is taken from the id prefix here. Cylinders (handrails, bars) are audited as the square bars the build imports them as
(audit_objects reads a cylinder as radius h[0] along local z; terrain-park cylinders run along local x with radius h[1])."""
import json, sys, collections
sys.path.insert(0, "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205/mmain_code/tools")
import audit_objects as AO
_tile = AO.Source.tile
def tile(self, tile_id):
    for p in ("garage_stairs", "home_stairs"):
        if tile_id.startswith(p + "_") and "_L" not in tile_id:
            if p not in self.cache:
                import numpy as np
                z = dict(np.load(f"{AO.E5_TRAIN}/{p}.npz")); z["box_shape"] = np.zeros_like(z["box_shape"]); z = type("Npz", (dict,), {"files": property(lambda s_: list(s_.keys()))})(z); meta = json.load(open(f"{AO.E5_TRAIN}/{p}.json"))
                self.cache[p] = (z, {t["tile_id"]: t["index"] for t in meta["tiles"]}); self.meta.update({t["tile_id"]: t for t in meta["tiles"]})
            z, idx = self.cache[p]
            return (z, idx[tile_id]) if tile_id in idx else None
    return _tile(self, tile_id)
AO.Source.tile = tile
G = json.load(open(sys.argv[1]))
G = dict(G, tiles=[t for t in G["tiles"] if t["family"] in ("ext_captured_stairs", "ext_nosed_stairs")])
res = AO.audit(G, 768, do_stage3=True)
for f, r in res["stage3"].items():
    print(f, dict(r))
bad = sum(r.get("dropped", 0) + r.get("tile offset not found", 0) + r.get("n/a (not extended_v5)", 0) for r in res["stage3"].values())
print("drop labels:", {k: dict(v) for k, v in res.get("stage3_dropped_labels", {}).items()})
print("BAD", bad)
sys.exit(1 if bad else 0)
