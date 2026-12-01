"""Stage-1 props of harvested reference clips from their goal tile, with full rotation (ACP agent 2026-11-30).

The props harvest_reference_all wrote kept only a yaw per box (harvest_metrics.boxes_of: yaw = 2 atan2(qz, qw)), which flattened
every tilted solid, and kept only boxes whose centre was within 2 m + half size of the walk. Here each clip gets EVERY solid of its
route's tile (the tile's prop boxes + its tile_walls: walls, rails, posts, bushes, wedges, treads, door headers ... as the import
converted them) whose footprint is within KEEP_M (2 m) of the route polyline or of the walk, PLUS every box of every source object
(extended_v5, as tools/audit_objects.py enumerates them) that reaches within 2 m of the route or the walk, however long the object is
(2026-11-30 night: a fixed 3.5 m pick radius dropped 25 long objects: stair flights, street-front rails / paving), with "quat" (wxyz)
and "yaw" (for old readers). Clips of tiles not in the goal file keep their old props, with the quat of their yaw (flat boxes only, listed).

    python tools/props_from_tiles.py <reference dir (harvest_release.pkl, manifest.json, harvest_release_props.json)> <goal_tiles.json> <out.json>
"""
import collections, json, math, os, sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_objects as A

KEEP_M = A.KEEP_M         # 2 m by footprint; whole objects reaching 2 m are completed from the source objects (object_boxes)
_SRC = A.Source()
HALF_MIN = 0.005
_PREP = {}


def object_boxes(t, B, P2):
    """mask over the tile's solids B (c, h, R): boxes holding any inside sample (grown COVER_GROW) of a source object whose samples
    come within KEEP_M of the points P2 (route + walk); flat covers (< FLAT_M) are ground, as in the audit. Per tile, each object's
    samples and box mask are computed once; per clip only a KD-tree distance query."""
    from scipy.spatial import cKDTree
    tid = (t.get("info") or {}).get("tile_id")
    if tid not in _PREP:
        objs = _SRC.objects(tid) if tid else None
        off = None
        if objs:
            off = A.tile_offset_boxes(objs, B)
            if off is None:
                off = A.tile_offset_meshes(objs, B)
            if off is None:
                off = A.tile_offset(_SRC.meta.get(tid), t)
        pts, oid, masks = np.zeros((0, 2)), np.zeros(0, int), []
        if objs and off is not None:
            c, h, R = B
            pl, il = [], []
            for o in objs:
                if o["top"] < A.FLAT_M:
                    continue
                Pw = o["P"] + off
                loc = np.einsum("nji,mnj->mni", R, Pw[:, None, :] - c[None])          # (m, n, 3) box frame
                masks.append((np.abs(loc) <= h[None] + A.COVER_GROW).all(-1).any(0))
                pl.append(Pw[:, :2]); il.append(np.full(len(Pw), len(masks) - 1))
            if pl:
                pts, oid = np.concatenate(pl), np.concatenate(il)
        _PREP[tid] = (bool(objs) and off is None, pts, oid, np.array(masks) if masks else np.zeros((0, len(B[0])), bool))
    no_off, pts, oid, masks = _PREP[tid]
    m = np.zeros(len(B[0]), bool)
    if len(pts):
        d, _ = cKDTree(P2).query(pts, distance_upper_bound=KEEP_M + 1e-9)
        near = np.unique(oid[np.isfinite(d)])
        if len(near):
            m = masks[near].any(0)
    return m, no_off


def main():
    ref, gp, op = sys.argv[1:4]
    G = json.load(open(gp)); M = json.load(open(os.path.join(ref, "manifest.json")))
    old = json.load(open(os.path.join(ref, "harvest_release_props.json")))
    clips = joblib.load(os.path.join(ref, "harvest_release.pkl"))
    by = {t["name"]: t for t in G["tiles"]}; TW = G.get("tile_walls") or {}
    out, st = {}, collections.defaultdict(collections.Counter)
    for c in M["clips"]:
        nm, fam = c["clip"], c["family"]
        t = by.get(c["route"])
        if t is None:
            st[fam]["clips without goal tile (old props, yaw quat)"] += 1
            out[nm] = [dict(b, quat=A.box_q(b)) for b in old.get(nm, [])]
            continue
        rows = [dict(kind="box", center=[float(x) for x in b["center"]], half=[float(x) for x in b["half"]], quat=[float(x) for x in A.box_q(b)])
                for b in t.get("boxes", [])]
        rows += [dict(kind="wall", center=[float(x) for x in w[:3]], half=[float(x) for x in w[3:6]], quat=[float(x) for x in w[6:10]])
                 for w in TW.get((t.get("info") or {}).get("tile_id"), [])]
        if not rows:
            st[fam]["clips"] += 1; continue
        B = A.as_boxes(rows)
        P = A.dense([t["spawn"][:2]] + [w[:2] for w in t["route"]])
        walk = np.asarray(clips[nm]["root_trans_offset"])[::10, :2] if nm in clips else np.zeros((0, 2))
        P2 = np.concatenate((P, walk))
        d = A.route_dist(B, P2)
        om, no_off = object_boxes(t, B, P2)
        st[fam]["tile offset not found"] += int(no_off)
        st[fam]["boxes added to complete objects"] += int((om & (d >= KEEP_M)).sum())
        keep = [r for r, dd, oo in zip(rows, d, om) if dd < KEEP_M or oo]
        for r in keep:
            if min(r["half"]) < HALF_MIN:                       # zero-thickness panels in v5u homes (12): MuJoCo refuses size 0
                st[fam]["half extents raised to 5 mm"] += 1; r["half"] = [max(v, HALF_MIN) for v in r["half"]]
            w_, x_, y_, z_ = r["quat"]
            r["yaw"] = math.atan2(2 * (x_ * y_ + z_ * w_), 1 - 2 * (y_ * y_ + z_ * z_))
        if keep:
            out[nm] = keep
        st[fam]["clips"] += 1; st[fam]["boxes"] += len(keep); st[fam]["tilted"] += sum(A.box_q(r)[1] ** 2 + A.box_q(r)[2] ** 2 > 1e-8 for r in keep)
        st[fam]["max boxes per clip"] = max(st[fam]["max boxes per clip"], len(keep))
    json.dump(out, open(op, "w"))
    for f in sorted(st):
        print(f, dict(st[f]))
    print("clips", len(out), "max boxes per clip", max(len(v) for v in out.values()))


if __name__ == "__main__":
    main()
