"""Riser boxes changed by the solid_prims tilt fix: per family, wall boxes (tile_walls) of v5w that are not in v5u and vice versa, and
how many of the new ones are upright (no tilt) / how many old ones were tilted > 30 deg. Read-only.
    python tools/riser_diff.py goal_tiles_v5u.json goal_tiles_v5w.json"""
import collections, json, math, sys

u, w = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
fam = {}
for t in u["tiles"] + w["tiles"]:
    fam[(t.get("info") or {}).get("tile_id")] = t["family"]


def tilt(r):                                    # angle of the box's z axis from vertical (deg)
    qw, qx, qy, qz = r[6:10]
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))


out = collections.defaultdict(lambda: collections.Counter())
for k in set(u["tile_walls"]) | set(w["tile_walls"]):
    a = {tuple(round(x, 5) for x in r) for r in u["tile_walls"].get(k, [])}
    b = {tuple(round(x, 5) for x in r) for r in w["tile_walls"].get(k, [])}
    f = fam.get(k, "(no route: " + str(k).split("_L")[0] + ")")
    c = out[f]
    c["boxes_v5u"] += len(a); c["boxes_v5w"] += len(b); c["removed"] += len(a - b); c["added"] += len(b - a)
    c["removed_tilted_over_30deg"] += sum(1 for r in a - b if tilt(r) > 30.01)
    c["v5w_tilted_over_30deg"] += sum(1 for r in b if tilt(r) > 30.01)
    c["tiles_changed"] += int(a != b)
print(json.dumps({f: dict(c) for f, c in sorted(out.items()) if c["removed"] or c["added"]}, indent=1))
print("total changed boxes (removed, added):", sum(c["removed"] for c in out.values()), sum(c["added"] for c in out.values()))
