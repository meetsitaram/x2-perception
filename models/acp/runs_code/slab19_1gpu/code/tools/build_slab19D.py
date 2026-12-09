"""slab19D goal tiles (2026-12-06; user: "for this run, in the interest of time, narrow down the universe of motions - add the slab and
two step slab to the existing tile we have for blocks - that tile should be somewhere next to 4x4 section in the extended map, and
include routes from apparatus - official nists, and include one staircase - the garage one"). CPU, numpy only. Kit README "slab19D".

Source = the v3c goal file WITHOUT the C slab families (goal_tiles_v5zb_app_rs_v3c.json). Appends:
  slab19              the 19 cm slab (tools/build_slab19.py tile(), same geometry, scripted footholds) placed in the extended map's
                      blocks lane (x 40-64, the strip y 15.8-17.6 between the 4x4 beam-field lane and the blocks, L0-L2), tile_id =
                      the blocks tile at that x (its blocks are physical: tile_walls), position checked flat in the scan raster.
                      Variants: up-and-down (as C), up-and-down with a 1 s zero-goal station at the spawn ("start pause") or just
                      before the face ("face pause"), back-and-forth with 180 deg in-place turns on the top and on the floor.
                      Starts: NEAR_P from rest 0.02-0.45 m (toe to face), else walking approaches 1.2-3.0 m.
  slab19_stairs       the user's block stairs (3 steps: rise 17-21 cm, treads 0.25 / 0.28 / 0.25, 1.0 m landing; build_slab19
                      stairs_tile()) placed the same way; ascents, and up-turn-down (180 deg turn on the landing, then down).
  slab19_stairs_down  descents of the block stairs from rest on the landing (front toe 0.02-0.60 m behind the top edge).
  nist_stairs         the NIST apparatus stairs (ext_app_nist geometry, tile_id app_nist: 5 risers ~0.20 m, x 50.55-51.45, landing
                      1.16 m at x 51.45-52.95, y ~474.3-474.8): up from the deck (near / farther starts), down from the landing,
                      up-turn-down. Tile info copied from an ext_app_nist tile (same walls, the option-c build).
  garage_up           copies of the garage-stairs tiles of ext_captured_stairs (tile_id garage_stairs_real_size_*), as they are.
  garage_down         the same tiles reversed (spawn at the route end, heading + 180 deg, waypoints back to the old spawn).
  turn180             flat in-place turns at the procedural area (x -40): 180 deg (60 %), 90 / 135 deg (40 %), 1-2 per route.
  flat_walk           flat walks 2-5 m with one bend and a final station (x -40).
    python tools/build_slab19D.py SRC_GOALS.json SRC_CFG.json OUT_DIR [PER=48] [SEED=20261206]
Writes OUT_DIR/goal_tiles_..._slab19D.json, OUT_DIR/<cfg>_slab19D.json and OUT_DIR/slab19D_tiles_summary.json (counts per variant)."""
import collections
import copy
import inspect
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_slab19 as B  # noqa: E402

NEAR_P = float(os.environ.get("SLAB19D_NEAR_P", "0.35"))      # share of slab / stairs tiles started from rest near the face
LANE_X = (40.4, 63.6)                                          # blocks tiles L0-L2 (x 40-48, 48-56, 56-64)
LANE_Y = 16.7                                                  # the strip between the beam-field lane (y <= 15.0) and the blocks
FLAT_TOL = 0.02
D0_LINE = "d0 = float(rng.uniform(0.02, 0.30) if rng.random() < 0.4 else rng.uniform(0.02, 0.95))"


def _d0(rng):
    return float(rng.uniform(0.02, 0.45)) if rng.random() < NEAR_P else float(rng.uniform(1.2, 3.0))


def _patched(fn):
    src = inspect.getsource(fn)
    assert src.count(D0_LINE) == 1, fn.__name__
    ns = dict(vars(B)); ns["_d0"] = _d0
    exec(src.replace(D0_LINE, "d0 = _d0(rng)"), ns)
    return ns[fn.__name__], ns


class Scan:
    def __init__(self, path):
        z = np.load(path)
        self.g, self.x0, self.y0, self.r = z["grid"], float(z["x0"]), float(z["y0"]), float(z["res"])

    def h(self, xs, ys):
        i = np.clip(((np.asarray(xs) - self.x0) / self.r).astype(int), 0, self.g.shape[0] - 1)
        j = np.clip(((np.asarray(ys) - self.y0) / self.r).astype(int), 0, self.g.shape[1] - 1)
        return self.g[i, j]

    def flat(self, xs, ys):
        i = ((np.asarray(xs) - self.x0) / self.r).astype(int); j = ((np.asarray(ys) - self.y0) / self.r).astype(int)
        ok = (i >= 0) & (i < self.g.shape[0]) & (j >= 0) & (j < self.g.shape[1])
        return bool(ok.all()) and float(np.abs(self.g[i, j]).max()) < FLAT_TOL


def place(t, scan, rng, x_lo, x_hi):
    """Move a tile built at X_OFF = Y_OFF = 0 into the lane: the footprint (spawn - 0.4 .. route end + 0.4, |y| <= 0.95 around the
    tile's axis) must be flat in the scan raster. Returns the moved tile and its blocks tile_id."""
    xs_l = [t["spawn"][0]] + [w[0] for w in t["route"]] + [b["center"][0] for b in t["boxes"]]
    lo, hi = min(xs_l) - 0.4 - 0.9, max(xs_l) + 0.4 + 0.9          # + the tiers' depth beyond the route end
    gx, gy = np.meshgrid(np.arange(lo, hi, 0.04), np.arange(-0.95, 0.951, 0.04), indexing="ij")
    for _ in range(400):
        ox = float(rng.uniform(x_lo - lo, x_hi - hi)); oy = LANE_Y + float(rng.uniform(-0.2, 0.2))
        if scan.flat(gx + ox, gy + oy):
            break
    else:
        raise RuntimeError("no flat spot for %s" % t["name"])
    sh = lambda p: [p[0] + ox, p[1] + oy] + list(p[2:])   # noqa: E731
    t = copy.deepcopy(t)
    t["spawn"] = sh(t["spawn"]); t["route"] = [sh(w) for w in t["route"]]
    for b in t["boxes"]:
        b["center"] = sh(b["center"])
    inf = t["info"]
    if "footholds" in inf:
        inf["footholds"] = [sh(p) for p in inf["footholds"]]
    sl = inf.get("slab") or {}
    for k in ("face_x0", "far_x0"):
        if k in sl:
            sl[k] += ox
    sl["y0"] = oy
    lvl = int((ox + 0.5 * (lo + hi) - 40.0) // 8.0)
    inf["tile_id"] = "blocks_L%d_v0" % max(0, min(9, lvl))
    inf["placed"] = dict(ox=ox, oy=oy, lane="ext blocks lane, strip y 15.8-17.6 beside the 4x4 beam fields")
    return t


def wp(x, y, z, h, st):
    return [float(x), float(y), float(z), float(h), 1.0 if st else 0.0]


def slab_variants(level, k, rng, tile_fn):
    """slab19 tile + its variant kind: updown / start_pause / face_pause / bnf."""
    t = tile_fn(level, k, rng)
    sl = t["info"]["slab"]; d0 = t["info"]["start_toe_m"]
    r = rng.random()
    st_top = t["route"][0]; goal = t["route"][1]
    if r < 0.20:
        kind = "bnf"                                        # back-and-forth: up, 180 on top, down the near side, 180 on the floor, up, down
        fx = sl["face_x0"]                                  # still in the X_OFF frame here (X_OFF = 0)
        near = fx - 0.45 - B.TOE_OFF
        t["route"] = [wp(st_top[0], 0, st_top[2], 0.0, 1), wp(st_top[0], 0, st_top[2], math.pi, 1), wp(near, 0, 0.0, math.pi, 1),
                      wp(near, 0, 0.0, 0.0, 1), wp(st_top[0], 0, st_top[2], 0.0, 1), goal]
        t["info"].pop("footholds", None)
    elif r < 0.35:
        kind = "start_pause"                                # 1 s zero-goal station at the spawn, then as C
        t["route"] = [wp(t["spawn"][0], 0, 0.0, 0.0, 1)] + t["route"]
    elif r < 0.50 and d0 > 0.45:
        kind = "face_pause"                                 # walk up, stop 1 s with the toe 0.05-0.35 m from the face, then go
        x = sl["face_x0"] - float(rng.uniform(0.05, 0.35)) - B.TOE_OFF
        t["route"] = [wp(x, 0, 0.0, 0.0, 1)] + t["route"]
    else:
        kind = "updown"
    t["info"]["variant"] = kind
    t["info"]["start"] = "near" if d0 <= 0.45 else "walk"
    t["name"] = "slab19D_%s_L%d_k%d" % (kind, level, k)
    return t


def stairs_variants(level, k, rng, st_fn, down_p):
    t = st_fn(level, k, rng)
    sl = t["info"]["slab"]; r_ = sl["rise"]; th = math.radians(sl["yaw_deg"]); c = math.cos(th)
    xs = [0.0, B.TREADS[0], B.TREADS[0] + B.TREADS[1], sum(B.TREADS) + B.ST_LANDING]
    edge = B.X_FACE0 + xs[2] / c                            # top edge (third riser) at y = 0
    floor_x = B.X_FACE0 - 0.6 - B.TOE_OFF
    land = t["route"][0]
    if rng.random() < down_p:
        e0 = float(rng.uniform(0.02, 0.60))
        t["spawn"] = [edge + e0 + B.TOE_OFF, 0.0, 3 * r_, math.pi]
        t["route"] = [wp(floor_x, 0, 0.0, math.pi, 1)]
        t["family"] = "slab19_stairs_down"; kind = "down"
        t["info"]["down_toe_m"] = e0; t["info"]["start"] = "near"
    elif rng.random() < 0.25:
        kind = "up_turn_down"
        t["route"] = [land, wp(land[0], 0, land[2], math.pi, 1), wp(floor_x, 0, 0.0, math.pi, 1)]
    else:
        kind = "up"
    if kind != "down":
        t["info"]["start"] = "near" if t["info"]["start_toe_m"] <= 0.45 else "walk"
    t["info"]["variant"] = kind
    t["name"] = "slab19D_st_%s_L%d_k%d" % (kind, level, k)
    return t


NIST_R1, NIST_TOP_EDGE, NIST_LAND_END, NIST_DECK, NIST_TOP = 50.55, 51.45, 52.95, 0.14, 1.16
NIST_Y = (474.35, 474.75)                              # rail at y 474.0, a 0.93 m panel at x 49.3 (y < 474.62): far starts <= 0.8 m


def nist_tile(level, k, rng, base):
    y = float(rng.uniform(*NIST_Y))
    r = rng.random()
    foot_x = lambda d: NIST_R1 - d - B.TOE_OFF               # noqa: E731
    land_x = 52.2
    if r < 0.40:
        kind = "up"; d0 = float(rng.uniform(0.02, 0.35)) if rng.random() < NEAR_P else float(rng.uniform(0.35, 0.8))
        spawn = [foot_x(d0), y, NIST_DECK, 0.0]; route = [wp(land_x, y, NIST_TOP, 0.0, 1)]
    elif r < 0.80:
        kind = "down"; e0 = float(rng.uniform(0.02, 0.9)); d0 = e0
        spawn = [NIST_TOP_EDGE + e0 + B.TOE_OFF, y, NIST_TOP, math.pi]; route = [wp(49.95, y, NIST_DECK, math.pi, 1)]
    else:
        kind = "up_turn_down"; d0 = float(rng.uniform(0.02, 0.35)) if rng.random() < NEAR_P else float(rng.uniform(0.35, 0.8))
        spawn = [foot_x(d0), y, NIST_DECK, 0.0]
        route = [wp(land_x, y, NIST_TOP, 0.0, 1), wp(land_x, y, NIST_TOP, math.pi, 1), wp(49.95, y, NIST_DECK, math.pi, 1)]
    inf = copy.deepcopy(base["info"]); inf.update(variant=kind, start="near" if d0 <= 0.45 or kind == "down" else "walk", start_toe_m=d0,
                                                  derived_from=base["name"])
    return dict(name="nist_stairs_%s_L%d_k%d" % (kind, level, k), family="nist_stairs", level=level, boxes=[], spawn=spawn,
                route=route, v_max=0.8, info=inf)


def reverse(t):
    """the route walked backwards: spawn = the last waypoint (heading + 180 deg), waypoints back to the old spawn (a station), each old
    waypoint keeps its station flag."""
    flip = lambda h: math.atan2(math.sin(h + math.pi), math.cos(h + math.pi))   # noqa: E731
    pts = [list(t["spawn"][:4]) + [1.0]] + [list(w[:5]) for w in t["route"]]
    pts = pts[::-1]
    sp = pts[0]
    route = [wp(p[0], p[1], p[2], flip(p[3]), p[4] > 0.5) for p in pts[1:]]
    t2 = copy.deepcopy(t); t2["spawn"] = [sp[0], sp[1], sp[2], flip(sp[3])]; t2["route"] = route
    t2["name"] = t["name"] + "_rev"; t2["family"] = "garage_down"; t2["info"]["variant"] = "reversed"; t2["info"]["derived_from"] = t["name"]
    return t2


CURVE_DS, CLEAR_R, WALL_DH, FLOOR_DZ = 0.5, 0.30, 0.45, 0.30


def _cr(P, n_per):
    """centripetal Catmull-Rom through the points P (k, 3) (x, y, z), n_per samples per segment; returns (m, 3) and the segment index."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out, seg = [], []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        def tj(ti, a, b):
            return ti + max(np.linalg.norm((b - a)[:2]), 1e-3) ** 0.5
        t0 = 0.0; t1 = tj(t0, p0, p1); t2 = tj(t1, p1, p2); t3 = tj(t2, p2, p3)
        for t in np.linspace(t1, t2, n_per[i - 1], endpoint=False):
            A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
            C_ = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
            z = P[i - 1][2] + (t - t1) / (t2 - t1) * (P[i][2] - P[i - 1][2])   # z linear between the control points
            out.append([C_[0], C_[1], z]); seg.append(i - 1)
    out.append(list(P[-1])); seg.append(len(P) - 1)
    return np.array(out), seg


def _qR(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _in_box(P, walls):
    """2026-12-06 (NIST r3 route check): True if any point 10 cm above its stand height lies inside a tile wall box (the rule of
    eval/tools/audit_app_tiles.py); thin solids (wedge back strips, curbs) are finer than the 4 cm scan raster the curve reads"""
    Q = np.asarray(P, float)[:, :3] + [0, 0, 0.10]
    for w in walls or []:
        if (np.abs((Q - np.asarray(w[:3], float)) @ _qR(w[6:10])) <= np.asarray(w[3:6], float)).all(1).any():
            return True
    return False


def curve(t, scan, rng, wiggle=0.25, walls=None):
    """A gamepad-like smooth variant of a route: a centripetal Catmull-Rom spline through spawn, the waypoints (and, for a single
    segment, one extra control point offset sideways by up to `wiggle`), sampled every ~CURVE_DS as pass-through waypoints; the
    original stations stay stations (same place, heading). Kept only if every sample is on walkable ground of the route's level
    (scan height within FLOOR_DZ of the interpolated route height) and no cell more than WALL_DH above it lies within CLEAR_R (walls,
    rails, posts: the 0.3 m wall clearance); else None (the straight route stays). The pass-through z is the scan ground under the sample."""
    pts = [list(t["spawn"][:3])] + [list(w[:3]) for w in t["route"]]
    st = [False] + [w[4] > 0.5 for w in t["route"]]
    hd = [t["spawn"][3]] + [w[3] for w in t["route"]]
    if len(pts) == 2:
        a, b = np.array(pts[0]), np.array(pts[1]); d = b[:2] - a[:2]; L = np.linalg.norm(d)
        if L < 1.0:
            return None
        nrm = np.array([-d[1], d[0]]) / L
        m = 0.5 * (a + b); m[:2] += nrm * float(rng.uniform(-wiggle, wiggle))
        pts = [pts[0], list(m), pts[1]]; st = [st[0], False, st[1]]; hd = [hd[0], hd[1], hd[1]]
    keep = [0] + [i for i in range(1, len(pts)) if np.linalg.norm(np.array(pts[i][:2]) - np.array(pts[i - 1][:2])) > 0.05]
    pts = [pts[i] for i in keep]; st = [st[i] for i in keep]; hd = [hd[i] for i in keep]
    if len(pts) < 3:
        return None
    n_per = [max(1, int(np.ceil(np.linalg.norm(np.array(pts[i + 1][:2]) - np.array(pts[i][:2])) / CURVE_DS))) for i in range(len(pts) - 1)]
    C_, seg = _cr(pts, n_per)
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], -1)
    for q in C_:
        x, y, zl = q
        h0 = float(scan.h(np.array([x]), np.array([y]))[0])
        if abs(h0 - zl) > FLOOR_DZ + 0.75:                 # far off the route's level (a gap, a wall top): reject
            return None
        z = q[2] = h0                                       # the ground under the sample (stairs: the tread)
        for r in (0.1, 0.2, CLEAR_R):
            hr = scan.h(x + r * ring[:, 0], y + r * ring[:, 1])
            if (hr > z + WALL_DH).any():
                return None
    route = []
    for j in range(1, len(C_)):
        x, y, z = C_[j]; i = seg[j]
        on_cp = j == len(C_) - 1 or (j < len(C_) - 1 and seg[j + 1] != seg[j] and False)
        dx, dy = C_[min(j + 1, len(C_) - 1)][:2] - C_[j - 1][:2]
        h = float(np.arctan2(dy, dx))
        route.append(wp(x, y, z, h, 0))
    # put the original stations back at their control points (exact positions and headings)
    cps = np.cumsum([0] + n_per)
    for i in range(1, len(pts)):
        k = cps[i] - 1
        if st[i]:
            route[k] = wp(pts[i][0], pts[i][1], pts[i][2], hd[i], 1)
            if i < len(pts) - 1 and abs(np.arctan2(np.sin(hd[i] - route[k][3]), np.cos(hd[i] - route[k][3]))) > 1e-6:
                pass
    route[-1] = wp(pts[-1][0], pts[-1][1], pts[-1][2], hd[-1], 1)
    if _in_box([w[:3] for w in route], walls):          # a pass-through point inside a solid of the tile: keep the straight route
        return None
    t2 = copy.deepcopy(t); t2["route"] = route
    t2["info"] = dict(t2.get("info") or {}); t2["info"]["curved_from"] = t["name"]; t2["info"]["variant"] = "curved_" + str(t2["info"].get("variant", "route"))
    t2["name"] = t["name"] + "_cv"
    return t2


def flat_tiles(level, k, rng):
    X, Y = -40.0, 0.0
    if rng.random() < 0.55:
        h0 = float(rng.uniform(-math.pi, math.pi)); turns = []
        h = h0
        for _ in range(1 + int(rng.random() < 0.5)):
            a = math.pi * (1 if rng.random() < 0.5 else -1) if rng.random() < 0.6 else float(rng.choice([0.5, 0.75])) * math.pi * (1 if rng.random() < 0.5 else -1)
            h = h + a; turns.append(a)
        route = [wp(X, Y, 0.0, h0 + sum(turns[:i + 1]), 1) for i in range(len(turns))]
        return dict(name="turn180_L%d_k%d" % (level, k), family="turn180", level=level, boxes=[], spawn=[X, Y, 0.0, h0], route=route,
                    v_max=0.8, info=dict(variant="turn180" if all(abs(abs(a) - math.pi) < 1e-6 for a in turns) else "turn_other",
                                         turns_deg=[round(math.degrees(a)) for a in turns], start="near"))
    h0 = float(rng.uniform(-math.pi, math.pi)); L1 = float(rng.uniform(1.0, 2.5)); L2 = float(rng.uniform(1.0, 2.5))
    b = float(rng.uniform(-0.8, 0.8))
    p1 = (X + L1 * math.cos(h0), Y + L1 * math.sin(h0)); h1 = h0 + b
    p2 = (p1[0] + L2 * math.cos(h1), p1[1] + L2 * math.sin(h1))
    return dict(name="flat_walk_L%d_k%d" % (level, k), family="flat_walk", level=level, boxes=[], spawn=[X, Y, 0.0, h0],
                route=[wp(p1[0], p1[1], 0.0, h1, 0), wp(p2[0], p2[1], 0.0, h1, 1)], v_max=0.8, info=dict(variant="flat_walk", start="walk"))


def main():
    src_g, src_c, out = sys.argv[1], sys.argv[2], sys.argv[3]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 48
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 20261206)
    g = json.load(open(src_g)); c = json.load(open(src_c))
    assert "slab19" not in g["families"], "use the source file without the C slab families"
    scan = Scan(c["hmap"] if os.path.isabs(c["hmap"]) else os.path.join(c["dir"], c["hmap"]))
    B.X_OFF, B.Y_OFF = 0.0, 0.0
    tile_fn, _ = _patched(B.tile); st_fn, _ = _patched(B.stairs_tile)
    new = []
    for lv in range(10):
        for k in range(per):
            new.append(place(slab_variants(lv, k, rng, tile_fn), scan, rng, *LANE_X))
        for k in range(per):
            new.append(place(stairs_variants(lv, k, rng, st_fn, 0.5), scan, rng, *LANE_X))
    nist0 = next(t for t in g["tiles"] if t["family"] == "ext_app_nist")
    new += [nist_tile(lv, k, rng, nist0) for lv in range(10) for k in range(per // 2)]
    gar = [t for t in g["tiles"] if t["family"] == "ext_captured_stairs" and "garage" in (t["info"].get("tile_id") or "")]
    for i, t in enumerate(gar):                                    # levels cycled 0-9 (data.py needs every level of a family)
        t = copy.deepcopy(t); t["level"] = i % 10
        up = copy.deepcopy(t); up["family"] = "garage_up"; up["name"] = t["name"] + "_D"
        up["info"]["variant"] = "up" if t["route"][-1][2] >= t["spawn"][2] else "down_in_source"
        new.append(up)
        new.append(reverse(t))
    new += [flat_tiles(lv, k, rng) for lv in range(10) for k in range(per // 2)]
    # curved, gamepad-like variants (user 2026-12-06: "When you can have curves on flat terrain, why can't we have on the apparatus and
    # stairs?"): the official NIST routes as a new family nist_curved (ext_app_nist itself unchanged); half of nist_stairs / garage
    # tiles replaced by their curved variant where the clearance check passes
    ncv, TW = 0, g.get("tile_walls") or {}
    for t in [t for t in g["tiles"] if t["family"] == "ext_app_nist"]:
        c_ = curve(t, scan, rng, walls=TW.get((t.get("info") or {}).get("tile_id")))
        if c_ is not None:
            c_["family"] = "nist_curved"; new.append(c_); ncv += 1
    curved_n = collections.Counter()
    for i, t in enumerate(new):
        if t["family"] in ("nist_stairs", "garage_up", "garage_down") and rng.random() < 0.5:
            c_ = curve(t, scan, rng, walls=TW.get((t.get("info") or {}).get("tile_id")))
            if c_ is not None:
                new[i] = c_; curved_n[t["family"]] += 1
    print("curved: nist_curved %d of %d official routes; %s" % (ncv, sum(1 for t in g["tiles"] if t["family"] == "ext_app_nist"), dict(curved_n)))
    fams = ["slab19", "slab19_stairs", "slab19_stairs_down", "nist_stairs", "garage_up", "garage_down", "turn180", "flat_walk", "nist_curved"]
    g2 = dict(g); g2["tiles"] = g["tiles"] + new; g2["families"] = list(g["families"]) + fams
    g2["note"] = g.get("note", "") + " | slab19D (2026-12-06, tools/build_slab19D.py): + %s" % dict(collections.Counter(t["family"] for t in new))
    os.makedirs(out, exist_ok=True)
    gname = os.path.basename(src_g).replace(".json", "_slab19D.json")
    json.dump(g2, open(os.path.join(out, gname), "w"))
    c2 = copy.deepcopy(c); c2["goal_tiles"] = dict(c["goal_tiles"]); c2["goal_tiles"]["file"] = os.path.join(os.path.abspath(out), gname)
    c2["note"] = "slab19D (2026-12-06): = %s with the goal tiles + slab19D (%s) | %s" % (os.path.basename(src_c), gname, c.get("note", ""))
    cname = os.path.basename(src_c).replace(".json", "_slab19D.json")
    json.dump(c2, open(os.path.join(out, cname), "w"), indent=1)
    summ = collections.Counter((t["family"], t["info"].get("variant", "-"), t["info"].get("start", "-")) for t in new)
    json.dump(dict(counts=[[f, v, s, n] for (f, v, s), n in sorted(summ.items())], goal_file=gname, cfg=cname),
              open(os.path.join(out, "slab19D_tiles_summary.json"), "w"), indent=1)
    for (f, v, s), n in sorted(summ.items()):
        print(f"{f:20s} {v:16s} {s:5s} {n}")
    print("->", os.path.join(out, gname), os.path.join(out, cname))


if __name__ == "__main__":
    main()
