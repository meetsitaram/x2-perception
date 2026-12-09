"""slab19R (2026-12-08): family nist_wedge_drills = the user's drawn routes on the NIST r3 wedge section (ours_v4 course frame), mapped
into the training tile app_nist (world = course + (OX, OY); same r3 boxes, tile_walls["app_nist"]).
  python gen_drills.py SRC_GOALS.json PHYS.npz OUT_GOALS.json OUT_ROUTES.json
Appends tiles (family nist_wedge_drills, info.tile_id app_nist, kind wedge_drill_*) to the source goal file; nothing else changes.
Per route: every 4 cm sample along the path must have (a) not inside a box 10 cm over its stand height (route_check_r3 rule)
and (b) >= 0.25 m to any wall (box top > 0.40 m over the deck; spawn / stations: not within 5 cm of a box side). Stand heights = max(physics raster, box tops) (route_check_r3 rule)."""
import json, math, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.environ.get("REPO", "."), "models/acp/code/tools"))
import solid_prims as SP

OX, OY, ZS = 41.99105083938718, 474.01550440162026, 0.14000000059604645
G = json.load(open(sys.argv[1])); Z = np.load(sys.argv[2]); grid, x0, y0, res = Z["grid"], float(Z["x0"]), float(Z["y0"]), float(Z["res"])
W = G["tile_walls"]["app_nist"]
prims = [(np.asarray(w[:3], float), np.asarray(w[3:6], float), SP.quat_R(w[6:10])) for w in W]
# only boxes near the wedge section matter (speed)
near = [(c, h, R) for c, h, R in prims if 1.4 < c[0] - OX < 7.0 and -0.8 < c[1] - OY < 3.3]
top = lambda c, h, R: c[2] + float(np.abs(R[2, :]) @ h)        # noqa: E731
walls = [(c, h, R) for c, h, R in near if top(c, h, R) > ZS + 0.40]


def ground(x, y):
    i, j = int(round((x - x0) / res)), int(round((y - y0) / res))
    g = float(grid[i, j])
    zs = np.arange(ZS - 0.1, ZS + 0.7, 0.005)
    V = np.c_[np.full_like(zs, x), np.full_like(zs, y), zs]
    for c, h, R in near:
        if top(c, h, R) > ZS + 0.40:
            continue
        m = np.all(np.abs((V - c) @ R) <= h, axis=1)
        if m.any():
            g = max(g, float(zs[m].max()))
    return g


ZW = np.arange(ZS, ZS + 1.5, 0.02)


def wall_dist(x, y):
    """horizontal clearance to the nearest wall: min over heights of the 3D distance to the (rotated) box"""
    d = 9.0
    V = np.c_[np.full_like(ZW, x), np.full_like(ZW, y), ZW]
    for c, h, R in walls:
        L = np.abs((V - c) @ R) - h
        q = np.linalg.norm(np.maximum(L, 0), axis=1)
        d = min(d, float(q.min()))
    return d


def bad_point(x, y, z, grow=0.0):
    """route_check_r3 rule: the point 10 cm over its stand height inside a box (grown by grow in x / y)"""
    for c, h, R in near:
        if top(c, h, R) <= z + 0.10:
            continue
        L = (np.array([x, y, z + 0.10]) - c) @ R
        if np.all(np.abs(L) <= h + np.array([grow, grow, 0.0])):
            return True
    return False


def wp(xc, yc, hd, st):
    x, y = xc + OX, yc + OY
    return [x, y, ground(x, y), float(hd), float(st)]


def dense(pts, step=0.35):
    """course-frame polyline -> points every <= step (keeps the corners)"""
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def walk_route(pts, end_station=True):
    P = dense(pts)
    R = []
    for k in range(1, len(P)):
        hd = math.atan2(P[k][1] - P[k - 1][1], P[k][0] - P[k - 1][0])
        R.append(wp(P[k][0], P[k][1], hd, 0.0))
    if end_station:
        R[-1][4] = 1.0
    h0 = math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])
    sx, sy = P[0][0] + OX, P[0][1] + OY
    return [sx, sy, ground(sx, sy), h0], R


def turn_route(xc, yc, yaw0, total, sgn):
    n = max(2, int(math.ceil(abs(total) / (math.pi / 3))))
    R = [wp(xc, yc, yaw0 + sgn * total * k / n, 1.0) for k in range(1, n + 1)]
    for r in R:
        r[3] = math.atan2(math.sin(r[3]), math.cos(r[3]))
    sx, sy = xc + OX, yc + OY
    return [sx, sy, ground(sx, sy), yaw0], R


def check(spawn, R):
    """samples every 4 cm between consecutive points; returns (ok, min wall distance, worst reason)"""
    P = [spawn[:2]] + [r[:2] for r in R]
    dmin, why = 9.0, None
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.dist(a, b) / 0.04))
        for k in range(n + 1):
            x, y = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
            dmin = min(dmin, wall_dist(x, y))
            if bad_point(x, y, ground(x, y)):
                why = "inside a box at course (%.2f, %.2f)" % (x - OX, y - OY)
    for k, r in enumerate([spawn] + [r for r in R if r[4] > 0.5]):
        if bad_point(r[0], r[1], ground(r[0], r[1]), 0.05):
            why = why or "spawn / station within 5 cm of a box side at course (%.2f, %.2f)" % (r[0] - OX, r[1] - OY)
    if dmin < WMIN:
        why = why or "wall %.2f m" % dmin
    return why is None, dmin, why


WMIN = 0.20      # m, route centre line to any wall (feet are within ~0.12 m of it)
rng = np.random.default_rng(20261208)
TURN_PTS = [(4.40, 0.65), (5.45, 0.70), (5.60, 1.85)]
CIRCLES = [((4.50, 0.67), 0.27), ((5.45, 0.72), 0.35)]      # first centre 5 cm right of the drawing (wall clearance)
LINES = [((4.20, 0.58), (5.80, 2.10)), ((4.70, 0.28), (5.90, 1.80)), ((4.05, 1.38), (6.30, 1.09)), ((4.20, 0.45), (6.35, 0.67)),
         ((3.40, 2.05), (6.00, 2.13))]
RECT = [(3.78, 1.85), (5.80, 1.50), (6.20, 0.30), (3.88, 1.36)]   # drawn (6.25,1.55),(3.65,1.22) are past / on the x 6.09 and x 3.65 walls
VMAX = (0.35, 0.45, 0.6)
cands = []        # (kind, level, spawn, route, desc)
J = lambda s: (float(rng.uniform(-s, s)), float(rng.uniform(-s, s)))     # noqa: E731
for (xc, yc) in TURN_PTS:
    for total, lv in ((math.pi / 2, (0, 1)), (math.pi, (1, 2, 3)), (2 * math.pi, (2, 3, 4))):
        for sgn in (1, -1):
            for l in lv:
                for v in range(2):
                    jx, jy = J(0.04)
                    yaw0 = float(rng.uniform(-math.pi, math.pi))
                    sp, R = turn_route(xc + jx, yc + jy, yaw0, total, sgn)
                    cands.append(("wedge_drill_turn", l, sp, R, "turn %d deg %s at (%.2f, %.2f)" % (round(math.degrees(total)), "ccw" if sgn > 0 else "cw", xc, yc)))
for (cx, cy), r in CIRCLES:
    for sgn in (1, -1):
        for l in (3, 4, 5, 6):
            for v in range(2):
                a0 = float(rng.uniform(0, 2 * math.pi)); rr = r + float(rng.uniform(-0.03, 0.03))
                loops = 1 if l < 5 else 2
                n = int(math.ceil(2 * math.pi * rr * loops / 0.18))
                pts = [(cx + rr * math.cos(a0 + sgn * 2 * math.pi * loops * k / n), cy + rr * math.sin(a0 + sgn * 2 * math.pi * loops * k / n)) for k in range(n + 1)]
                sp, R = walk_route(pts)
                cands.append(("wedge_drill_circle", l, sp, R, "circle r %.2f at (%.2f, %.2f) %s x%d" % (r, cx, cy, "ccw" if sgn > 0 else "cw", loops)))
for (a, b) in LINES:
    for d in (0, 1):
        p, q = (a, b) if d == 0 else (b, a)
        for l in (4, 5, 6, 7, 8):
            for v in range(2):
                ja, jb = J(0.05), J(0.05)
                P0, Q0 = np.array([p[0] + ja[0], p[1] + ja[1]]), np.array([q[0] + jb[0], q[1] + jb[1]])
                u = (Q0 - P0) / np.linalg.norm(Q0 - P0)
                for tr in np.arange(0.0, 0.45, 0.05):          # snap: shorten the ends that come near a wall
                    a_ = P0 + u * (tr if wall_dist(*(P0 + [OX, OY])) < WMIN + 0.02 else 0.0)
                    b_ = Q0 - u * (tr if wall_dist(*(Q0 + [OX, OY])) < WMIN + 0.02 else 0.0)
                    sp, R = walk_route([tuple(a_), tuple(b_)])
                    if check(sp, R)[0]:
                        break
                cands.append(("wedge_drill_line", l, sp, R, "line (%.2f, %.2f)->(%.2f, %.2f)" % (p + q)))
for d in (1, -1):
    for s0 in range(4):
        for l in (6, 7, 8, 9):
            C = [RECT[(s0 + d * k) % 4] for k in range(5)]
            C = [(x + J(0.04)[0], y + J(0.04)[1]) for x, y in C[:4]]
            C = C + [C[0]]
            sp, R = walk_route(C)
            cands.append(("wedge_drill_rect", l, sp, R, "rectangle loop %s from corner %d" % ("ccw" if d < 0 else "cw", s0)))

# nist_station1 (user 2026-12-07 22:50 PT): ours_v4 station A1. Start in front of the front 4x4 on the V side (3 starts), over the beam
# into A1 (3.22, 0.42, arrive heading -61.1 deg), turn in place ~180 deg LEFT or RIGHT (3 x 60 deg, as the eval's A1 turn), back over
# the beam to (2.9, 1.0), through the door (2.85, 1.215) to (2.05, 1.215).
A1, H_A1 = (3.22, 0.42), math.radians(-61.1)
ST_STARTS = [(2.85, 1.05, 0.0, 0.0), (2.85, 1.05, 0.10, -15.0), (2.85, 1.05, -0.10, 15.0)]     # centre, +-10 cm across, heading +-15 deg
for k0, (sx0, sy0, acr, dh) in enumerate(ST_STARTS):
    h0 = math.atan2(A1[1] - sy0, A1[0] - sx0)
    sx, sy = sx0 - acr * math.sin(h0), sy0 + acr * math.cos(h0)
    for sgn in (1, -1):
        for l in range(10):
            for v in range(2):
                jx, jy = J(0.03)
                P = dense([(sx + jx, sy + jy), A1])
                R = [wp(P[k][0], P[k][1], math.atan2(P[k][1] - P[k - 1][1], P[k][0] - P[k - 1][0]), 0.0) for k in range(1, len(P))]
                R[-1][3], R[-1][4] = H_A1, 1.0
                for q in (1, 2, 3):
                    R.append(wp(A1[0], A1[1], math.atan2(math.sin(H_A1 + sgn * q * math.pi / 3), math.cos(H_A1 + sgn * q * math.pi / 3)), 1.0))
                B_ = dense([A1, (2.9, 1.0), (2.85, 1.215), (2.05, 1.215)])
                R += [wp(B_[k][0], B_[k][1], math.atan2(B_[k][1] - B_[k - 1][1], B_[k][0] - B_[k - 1][0]), 0.0) for k in range(1, len(B_))]
                R[-1][4] = 1.0
                sp = [sx + jx + OX, sy + jy + OY, ground(sx + jx + OX, sy + jy + OY), h0 + math.radians(dh)]
                cands.append(("station1_" + ("left" if sgn > 0 else "right"), l, sp, R,
                              "A1 start %d (across %+.2f, heading %+d deg), turn %s" % (k0, acr, dh, "left" if sgn > 0 else "right")))

tiles, rows, fails = [], [], collections.Counter()
for i, (kind, l, sp, R, desc) in enumerate(cands):
    ok, dmin, why = check(sp, R)
    rows.append(dict(i=i, kind=kind, level=l, ok=ok, wall_min=round(dmin, 3), why=why, desc=desc,
                     course=[[round(r[0] - OX, 3), round(r[1] - OY, 3), round(r[2] - ZS, 3), round(r[3], 3), r[4]] for r in R],
                     spawn_course=[round(sp[0] - OX, 3), round(sp[1] - OY, 3)]))
    if not ok:
        fails[kind] += 1
        continue
    fam_ = "nist_station1" if kind.startswith("station1") else "nist_wedge_drills"
    tiles.append(dict(name="%s_L%d_v0_wd%03d" % (fam_, l, i), family=fam_, level=l, boxes=[], spawn=sp, route=R,
                      v_max=VMAX[i % 3], info=dict(source="slab19R user drawing 2026-12-08 (ours_v4 wedge section)", tile_id="app_nist",
                                                  kind=kind, desc=desc)))
# NIST section split in the data (user 2026-12-07 23:00 PT: no code changes): ext_app_nist tiles of kind beams / ramp_stand / stairs get
# their own family names (tiles otherwise byte-identical); the rest stays ext_app_nist; nist_curved unchanged.
SPLIT = {"beams": "nist_beams", "ramp_stand": "nist_ramps", "stairs": "nist_stair_routes"}
G2 = dict(G)
NEWF = ["nist_beams", "nist_ramps", "nist_stair_routes", "nist_wedge_drills", "nist_station1"]
assert not set(NEWF) & set(G["families"])
G2["families"] = list(G["families"]) + NEWF
old = []
for t in G["tiles"]:
    k_ = (t.get("info") or {}).get("kind")
    if t["family"] == "ext_app_nist" and k_ in SPLIT:
        t = dict(t); t["family"] = SPLIT[k_]
    old.append(t)
G2["tiles"] = old + tiles
print("split", dict(collections.Counter(t["family"] for t in old if t["family"] in NEWF + ["ext_app_nist"])))
G2["note"] = G.get("note", "") + " | 2026-12-08 slab19R (gen_drills.py): ext_app_nist kinds beams / ramp_stand / stairs -> nist_beams / nist_ramps / nist_stair_routes; + %d tiles nist_wedge_drills (user-drawn wedge-section routes) / nist_station1 (A1 out-and-back), tile app_nist" % len(tiles)
json.dump(G2, open(sys.argv[3], "w"))
json.dump(rows, open(sys.argv[4], "w"), indent=0)
lv = collections.Counter(t["level"] for t in tiles); kd = collections.Counter(t["info"]["kind"] for t in tiles)
print("candidates", len(cands), "kept", len(tiles), "fails", dict(fails), "levels", sorted(lv.items()), "kinds", dict(kd))
print("fail examples", [(r["desc"], r["why"]) for r in rows if not r["ok"]][:6])
