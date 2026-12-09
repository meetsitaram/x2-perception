"""slab19W goal tiles: in-place turns ON the wedges (2026-12-07). CPU, numpy only. Kit README "slab19W".

Why: slab19D 36,000 on the NIST r3 eval fails 49 of 150 trials, 36 of them while the route driver commands an in-place turn on the
wedge field (B2: falls; B1 side: the turn stalls); the D mix trained turns only on flat ground (turn180) and the wedge families at 0.

Family wedge_turn: copies of existing wedge routes (ext_wedge_field, ext_rs_wedges, ext_wedges, ext_app_nist) with one in-place turn
inserted at a point ON the wedges: the route is kept up to that point, a station there with the arrival heading, then 1-3 turn
stations at the same point (total 90 / 135 / 180 / 270 deg, either side, steps of <= 90 deg, as the eval's "turn 1-3/3"), then the rest
of the original route. NIST tiles: turn points inside the NIST wedge field only (B1 / B2-like spots, not the stairs). Turn point (densified route, 5 cm): scan height range within 0.25 m >= 4 cm (on / among wedge panels), no cell
within 0.35 m more than 0.25 m above the point (walls, blocks), not inside a tile wall box 10 cm above the ground (_in_box, the
audit_app_tiles rule), no box top more than 3 cm above the
raster ground under the point or 5 cm around it, scan
ground within 3 cm of the physics raster (cfg hmap_phys) at the point (route_check_r3's stand rule: the raster misses thin strips), >= 0.6 m from the spawn and from the route end. Same tile_id, level and walls as the source tile (no new solids).

    python tools/build_wedge_turn.py GOALS.json CFG.json OUT_DIR [PER_SRC=1] [SEED=20261207]
Writes OUT_DIR/<goal>_W.json, OUT_DIR/<cfg>_W.json, OUT_DIR/wedge_turn_summary.json."""
import collections
import copy
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_slab19D as BD  # noqa: E402

SRC_FAMS = ("ext_wedge_field", "ext_rs_wedges", "ext_wedges", "ext_app_nist")
DS, R_SLOPE, MIN_RANGE, R_WALL, WALL_DH, END_M = 0.05, 0.25, 0.04, 0.35, 0.25, 0.6
ANG = ((90, 0.30), (135, 0.20), (180, 0.35), (270, 0.15))
NIST_WIN = (45.60, 48.14, 473.97, 476.50)   # NIST wedge field in the training frame (app_nist panel centres +- 0.305 + 5 cm; = ACP_WEDGE_WIN)


def disc(scan, x, y, r):
    a = np.arange(-r, r + 1e-9, scan.r)
    X, Y = np.meshgrid(a, a, indexing="ij")
    m = X ** 2 + Y ** 2 <= r * r
    return scan.h(x + X[m], y + Y[m])


def box_top(x, y, z, walls):
    """highest tile-wall box top under (x, y) within z +- 0.4 m (route_check_r3's ground rule), -inf if none"""
    zs = np.arange(z - 0.4, z + 0.4, 0.005)
    V = np.c_[np.full_like(zs, x), np.full_like(zs, y), zs]
    best = -np.inf
    for w in walls or []:
        m = np.all(np.abs((V - np.asarray(w[:3], float)) @ BD._qR(w[6:10])) <= np.asarray(w[3:6], float), axis=1)
        if m.any():
            best = max(best, float(zs[m].max()))
    return best


def turn_tile(t, scan, walls, rng, k, phys=None):
    pts = [list(t["spawn"][:3])] + [list(w[:3]) for w in t["route"]]
    seg, cum = [], 0.0
    for i in range(len(pts) - 1):
        a, b = np.asarray(pts[i][:2], float), np.asarray(pts[i + 1][:2], float)
        L = float(np.linalg.norm(b - a))
        for s in np.arange(0.0, L, DS):
            p = a + (b - a) * (s / max(L, 1e-9))
            seg.append((i, p, cum + s, math.atan2(b[1] - a[1], b[0] - a[0])))
        cum += L
    cand = []
    nist = t["family"] == "ext_app_nist"
    for (i, p, s, h) in seg:
        if s < END_M or s > cum - END_M:
            continue
        if nist and not (NIST_WIN[0] <= p[0] <= NIST_WIN[1] and NIST_WIN[2] <= p[1] <= NIST_WIN[3]):
            continue                                       # NIST tile: turn points on its wedge field only (not on the stairs)
        z = float(scan.h(p[0], p[1]))
        hs = disc(scan, p[0], p[1], R_SLOPE)
        if hs.max() - hs.min() < MIN_RANGE:
            continue
        if (disc(scan, p[0], p[1], R_WALL) > z + WALL_DH).any():
            continue
        if BD._in_box([[p[0], p[1], z]], walls):
            continue
        if phys is not None and abs(float(phys.h(p[0], p[1])) - z) > 0.03:
            continue                                       # seen (scan) ground != physics ground at the turn point (route_check_r3 stand rule)
        cand.append((i, p, z, h))
    if not cand:
        return None
    pick = None
    for c_ in rng.permutation(len(cand)):                  # lazily: the first candidate (random order) with no box top above it
        i, p, z, h = cand[int(c_)]
        near = [w for w in walls if abs(w[0] - p[0]) < 1.0 and abs(w[1] - p[1]) < 1.0]
        if any(box_top(p[0] + dx, p[1] + dy, z, near) > z + 0.03 for dx, dy in ((0, 0), (0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05))):
            continue                                       # a box top (wedge back strip, curb) under / within 5 cm of the turn point
        pick = (i, p, z, h)
        break
    if pick is None:
        return None
    i, p, z, h = pick
    A = float(rng.choice([a for a, _ in ANG], p=[w for _, w in ANG])) * (1 if rng.random() < 0.5 else -1)
    n = int(math.ceil(abs(A) / 90.0 - 1e-9))
    st = [BD.wp(p[0], p[1], z, h, 1)] + [BD.wp(p[0], p[1], z, h + math.radians(A) * (j + 1) / n, 1) for j in range(n)]
    route = [list(w) for w in t["route"][:i]] + st + [list(w) for w in t["route"][i:]]
    t2 = copy.deepcopy(t)
    t2["route"] = route
    t2["family"] = "wedge_turn"
    t2["name"] = "wturn_%s_k%d" % (t["name"], k)
    t2["info"] = dict(t2.get("info") or {})
    t2["info"].update(turn_from=t["name"], src_family=t["family"], variant="wedge_turn", turn_deg=round(A), turn_xy=[round(float(p[0]), 3), round(float(p[1]), 3)],
                      turn_at_wp=i)
    return t2


def main():
    src_g, src_c, out = sys.argv[1], sys.argv[2], sys.argv[3]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 20261207)
    g = json.load(open(src_g))
    c = json.load(open(src_c))
    assert "wedge_turn" not in g["families"], "wedge_turn already in the goal file"
    scan = BD.Scan(c["hmap"] if os.path.isabs(c["hmap"]) else os.path.join(c["dir"], c["hmap"]))
    TW = g.get("tile_walls") or {}
    hp = c.get("hmap_phys")
    phys = BD.Scan(hp if os.path.isabs(hp) else os.path.join(c["dir"], hp)) if hp else None
    new, miss = [], collections.Counter()
    dz = []
    for t in g["tiles"]:
        if t["family"] not in SRC_FAMS:
            continue
        for w in t["route"][:3]:
            dz.append(float(w[2]) - float(scan.h(w[0], w[1])))
        walls = list(TW.get((t.get("info") or {}).get("tile_id"), [])) + list(t.get("boxes") or [])
        for k in range(per):
            t2 = turn_tile(t, scan, walls, rng, k, phys)
            if t2 is None:
                miss[t["family"]] += 1
            else:
                new.append(t2)
    dz = np.abs(np.array(dz))
    print("route z - scan ground: p50 %.3f p90 %.3f max %.3f m (n %d)" % (np.median(dz), np.percentile(dz, 90), dz.max(), len(dz)))
    lv = collections.Counter(t["level"] for t in new)
    print("wedge_turn: %d tiles; by source %s; no turn point %s; levels %s" % (
        len(new), dict(collections.Counter(t["info"]["src_family"] for t in new)), dict(miss), dict(sorted(lv.items()))))
    print("turns %s" % dict(collections.Counter(t["info"]["turn_deg"] for t in new)))
    g2 = dict(g)
    g2["tiles"] = g["tiles"] + new
    g2["families"] = list(g["families"]) + ["wedge_turn"]
    g2["note"] = g.get("note", "") + " | slab19W (2026-12-07, tools/build_wedge_turn.py): + wedge_turn %d" % len(new)
    os.makedirs(out, exist_ok=True)
    gname = os.path.basename(src_g).replace(".json", "_W.json")
    json.dump(g2, open(os.path.join(out, gname), "w"))
    c2 = copy.deepcopy(c)
    c2["goal_tiles"] = dict(c["goal_tiles"])
    c2["goal_tiles"]["file"] = os.path.join(os.path.abspath(out), gname)
    c2["note"] = "slab19W (2026-12-07): = %s with + wedge_turn (%s) | %s" % (os.path.basename(src_c), gname, c.get("note", ""))
    cname = os.path.basename(src_c).replace(".json", "_W.json")
    json.dump(c2, open(os.path.join(out, cname), "w"), indent=1)
    json.dump(dict(n=len(new), by_source=dict(collections.Counter(t["info"]["src_family"] for t in new)), levels=dict(lv), miss=dict(miss),
                   turns=dict(collections.Counter(t["info"]["turn_deg"] for t in new)), goal_file=gname, cfg=cname),
              open(os.path.join(out, "wedge_turn_summary.json"), "w"), indent=1)
    print("->", os.path.join(out, gname), os.path.join(out, cname))


if __name__ == "__main__":
    main()
