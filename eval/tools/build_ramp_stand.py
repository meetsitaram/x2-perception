"""Ramp-stand goal routes (2026-12-04, user: "add some extra routes for standing still on ramps - important for the apparatus runs").

Adds routes whose stops sit ON sloped walkable ground to a copy of the apparatus goal file. No raster change, no new solids.

  families out: ext_rs_slopes  (slope tiles of ext_slopes: walk-and-stop, stop-turn, stop-go, multi-stop "driveway" both ways, curb behind)
                ext_rs_wedges  (ext_wedge_field + ext_wedges: walk through the field to a stop on a wedge face)
                ext_app_ours / ext_app_nist get more tiles, info.kind = "ramp_stand" (the gate knows the apparatus by these two names)
  a stop = HOLD_N (3) consecutive station waypoints at one spot with one heading: the env counts 1 s inside the 0.2 m disc per station
           waypoint (acp/env.py STATION_STEPS), so three in a row are a 3 s hold (user 2026-12-04: "Stop for 3 seconds").
  a stop is valid when a disc of R_ST (0.30 m) round it is one plane in the physics raster AND the scan raster (max residual RES_MAX,
           |scan - physics| under MAP_TOL), slope LO..HI degrees: no riser, box, wall, curb or ridge inside the disc.
  approach = the prefix of an existing (already checked) route of the same tile up to a point Q, then a smooth leg Q -> A -> stop, the
           last leg A -> stop along the wanted facing (uphill, downhill, across), so the robot arrives at a walk facing that way.
  new legs are "smooth": no raster step over STEP_MAX between 4 cm samples on the centre line and both foot lanes (physics and scan)
           and nothing over BODY_STEP above the centre line at the robot's half width.
  apparatus routes also pass build_app_tiles.final_check (eval/check_routes.check + the leg and point rules) and the held-out rule.

    python3 eval/tools/build_ramp_stand.py SRC_BUILD_DIR OUT_DIR      (CPU, a few minutes; seed 20261204)
"""
import collections
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import scipy.ndimage as ndi
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import solid_course as SC  # noqa: E402
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve()
SEED = 20261204
R_ST, RES_MAX, MAP_TOL = 0.30, 0.015, 0.02
LO, HI = 5.0, 15.5
HOLD_N = 3
STEP_MAX, BODY_STEP, HALF_W, FOOT = 0.03, 0.25, 0.25, 0.10
CURB_MIN, CURB_NEAR, CURB_FAR = 0.05, 0.30, 1.00
SRC = {"ext_slopes": "ext_rs_slopes", "ext_wedge_field": "ext_rs_wedges", "ext_wedges": "ext_rs_wedges",
       "ext_app_ours": "ext_app_ours", "ext_app_nist": "ext_app_nist"}
# stops wanted per source tile (tile_id): single-stop routes, multi-stop (driveway) routes per direction
PER_TILE = {"ext_slopes": 6, "ext_wedge_field": 12, "ext_wedges": 10, "ext_app_ours": 60, "ext_app_nist": 60}
APP_KEEP = 24          # apparatus ramp-stand routes kept per family after final_check (60 are tried)
# per source family: stop disc radius (m), largest raster step on a new leg (m), least walk before the first stop (m), |scan - physics| limit
# slopes: smooth ground, 0.30 m disc. Wedge faces are small (wedge_field median 0.46 x 0.57 m, ext_wedges 0.77 x 1.18 m): the disc is
# 0.20 m (the arrival radius; 0.16 m let a neighbouring slab into the arrival disc, simcheck 2026-12-04) and a leg may step a wedge's edge (up to 0.20 m, build_app_tiles.FLAT_STEP: the eval's own route steps 0.16-0.19 m ramp edges)
PAR = {"ext_slopes": (0.30, 0.03, 1.2, 0.02), "ext_wedge_field": (0.20, 0.20, 2.5, 0.03), "ext_wedges": (0.20, 0.20, 1.5, 0.03),
       "ext_app_ours": (0.24, 0.20, 1.5, 0.02), "ext_app_nist": (0.24, 0.20, 1.5, 0.02)}
MULTI = {"driveway": 5, "cross_slope": 1, "mound": 0, "berms": 0, "rolling_hills": 0}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Rast:
    def __init__(self, phys, scan):
        Zp, Zs = np.load(phys), np.load(scan)
        self.P0, self.S = Zp["grid"], Zs["grid"]
        self.P = self.P0
        self.x0, self.y0, self.res = float(Zp["x0"]), float(Zp["y0"]), float(Zp["res"])

    def use_tile(self, walls=None, overlay=True):
        """the physics surface ONE route's env has: the raster + the solids of the route's own tile (acp/data.py loads tile_walls of
        the route's tile_id only). 2026-12-04: with every wedge tile's solids in one surface, a stop near a tile border sat on the
        neighbour tile's wedge, which that route's env does not have (found by simcheck_ramp_stand.py: flat ground at a 12.6 deg stop)."""
        self.P = self.P0
        self.W = None
        if walls is not None and len(walls):
            self.W = np.asarray(walls, float).reshape(-1, 10)
            if overlay:
                self.P = self.P0.copy(); self.overlay(walls)

    def exact_ok(self, x, y, r=0.20):
        """the arrival disc on the EXACT surface (raster under it, exact tops of the tile's solids; the 4 cm raster alone let a disc
        hang 10 cm over a wedge's side edge, simcheck 2026-12-04): rings at 0.5 r, r and r + 3 cm, one plane within RES_MAX"""
        if self.W is None:
            return True
        W = self.W[np.hypot(self.W[:, 0] - x, self.W[:, 1] - y) < 2.5]
        bx = [(w[:3], w[3:6], SC.quat_R(w[6:10])) for w in W]
        pts = [(x, y)] + [(x + q * math.cos(a), y + q * math.sin(a)) for q in (0.5 * r, r, r + 0.03) for a in np.arange(16) * math.pi / 8]
        z = np.array([max(float(self.P0[self.ij(px, py)]), float(SC.top_surface(np.array([px]), np.array([py]), bx)[0, 0])) for px, py in pts])
        A = np.c_[np.array(pts) - (x, y), np.ones(len(pts))]
        c, *_ = np.linalg.lstsq(A, z, rcond=None)
        return float(np.abs(A @ c - z).max()) <= RES_MAX

    def overlay(self, walls):
        """physics surface of a tile whose raster is flat and whose shapes are solids only (ext_wedges, ext_wedge_field): the raster
        becomes max(raster, exact box tops), as eval/tools/slope_check.py builds the physics"""
        W = np.asarray(walls, float).reshape(-1, 10)
        (i0, j0), (i1, j1) = self.ij(W[:, 0].min() - 2.5, W[:, 1].min() - 2.5), self.ij(W[:, 0].max() + 2.5, W[:, 1].max() + 2.5)
        xs = self.x0 + self.res * np.arange(i0, i1 + 1); ys = self.y0 + self.res * np.arange(j0, j1 + 1)
        top = SC.top_surface(xs, ys, [(w[:3], w[3:6], SC.quat_R(w[6:10])) for w in W])
        self.P[i0:i1 + 1, j0:j1 + 1] = np.maximum(self.P[i0:i1 + 1, j0:j1 + 1], top).astype(self.P.dtype)

    def ij(self, x, y):
        return (np.clip(np.round((np.asarray(x) - self.x0) / self.res).astype(int), 0, self.P.shape[0] - 1),
                np.clip(np.round((np.asarray(y) - self.y0) / self.res).astype(int), 0, self.P.shape[1] - 1))

    def zp(self, x, y):
        i, j = self.ij(x, y)
        return self.P[i, j].astype(float)

    def zs(self, x, y):
        i, j = self.ij(x, y)
        return self.S[i, j].astype(float)

    def fit(self, x, y, r=R_ST):
        """plane fit of the physics raster over the disc: slope deg, uphill unit vector, max residual (physics), max residual of the scan
        against the same plane, max |scan - physics|"""
        i, j = self.ij(x, y)
        k = int(math.ceil(r / self.res))
        if i - k < 0 or j - k < 0 or i + k >= self.P.shape[0] or j + k >= self.P.shape[1]:
            return None
        a = np.arange(-k, k + 1) * self.res
        dx, dy = np.meshgrid(a, a, indexing="ij")
        m = dx ** 2 + dy ** 2 <= r ** 2 + 1e-9
        zp = self.P[i - k:i + k + 1, j - k:j + k + 1].astype(float)[m]
        zs = self.S[i - k:i + k + 1, j - k:j + k + 1].astype(float)[m]
        A = np.stack((dx[m], dy[m], np.ones(m.sum())), 1)
        c, *_ = np.linalg.lstsq(A, zp, rcond=None)
        g = np.hypot(c[0], c[1])
        return dict(slope=math.degrees(math.atan(g)), up=(c[0] / g, c[1] / g) if g > 1e-6 else (1.0, 0.0), res_p=float(np.abs(A @ c - zp).max()),
                    res_s=float(np.abs(A @ c - zs).max()), map=float(np.abs(zs - zp).max()))

    def stop_ok(self, x, y, r=R_ST, mt=MAP_TOL):
        f = self.fit(x, y, r)
        if not (f and LO <= f["slope"] <= HI and f["res_p"] <= RES_MAX and f["res_s"] <= RES_MAX + (mt - MAP_TOL) and f["map"] <= mt
                and self.exact_ok(x, y)):
            return None
        # curved ground (hills): the slope and fall line over the 0.2 m arrival disc must be those of the wider disc (simcheck
        # 2026-12-04: 7.2 deg over 0.30 m was 10.4 deg and 42 deg off over 0.20 m); the stop's numbers are the arrival disc's
        f2 = self.fit(x, y, 0.20)
        if not (f2 and LO <= f2["slope"] <= HI and abs(f2["slope"] - f["slope"]) <= 1.0 and f2["up"][0] * f["up"][0] + f2["up"][1] * f["up"][1] >= math.cos(math.radians(10))):
            return None
        return dict(f, slope=f2["slope"], up=f2["up"])

    def cand(self, i0, i1, j0, j1, r=R_ST, mt=MAP_TOL):
        """candidate stop cells of a raster window (fast pass; stop_ok re-checks each pick): (x, y) arrays"""
        k = int(math.ceil(r / self.res)); a = np.arange(-k, k + 1) * self.res
        dx, dy = np.meshgrid(a, a, indexing="ij"); Kb = dx ** 2 + dy ** 2 <= r ** 2 + 1e-9
        p = k + 2
        i0, j0 = max(i0 - p, 0), max(j0 - p, 0)
        Z = self.P[i0:i1 + p, j0:j1 + p].astype(np.float64)
        D = np.abs(self.S[i0:i1 + p, j0:j1 + p].astype(np.float64) - Z)
        K = Kb.astype(float); n = K.sum()
        sxx = (K * dx ** 2).sum()
        m = ndi.correlate(Z, K, mode="nearest") / n
        gx = ndi.correlate(Z, K * dx, mode="nearest") / sxx
        gy = ndi.correlate(Z, K * dy, mode="nearest") / sxx
        rss = ndi.correlate(Z * Z, K, mode="nearest") - n * m * m - (gx * gx + gy * gy) * sxx
        rms = np.sqrt(np.maximum(rss, 0) / n)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        ok = (sl >= LO) & (sl <= HI) & (rms < 0.006) & (ndi.maximum_filter(D, footprint=Kb) <= mt)
        ok[:p] = ok[-p:] = False; ok[:, :p] = ok[:, -p:] = False
        ii, jj = np.nonzero(ok)
        return self.x0 + self.res * (ii + i0), self.y0 + self.res * (jj + j0)

    def leg_ok(self, a, b, step=STEP_MAX):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return True
        n = max(2, int(L / self.res) + 1)
        c = a + (b - a) * np.linspace(0, 1, n)[:, None]
        u = (b - a) / L; nr = np.array([-u[1], u[0]])
        zc = self.zs(c[:, 0], c[:, 1])
        for off in (0.0, -FOOT, FOOT):
            for fn in (self.zp, self.zs):
                if np.abs(np.diff(fn(c[:, 0] + nr[0] * off, c[:, 1] + nr[1] * off))).max() > step:
                    return False
        for off in (-HALF_W, HALF_W, -0.17, 0.17):
            if (self.zs(c[:, 0] + nr[0] * off, c[:, 1] + nr[1] * off) - zc).max() > BODY_STEP:
                return False
        return True

    def curb_behind(self, x, y, up):
        """facing uphill at (x, y): the nearest raster step of CURB_MIN or more on the downhill ray, CURB_NEAR..CURB_FAR m behind;
        (distance, signed height: + raised edge / box / curb, - drop) or None"""
        s = np.arange(CURB_NEAR - 0.04, CURB_FAR + 1e-6, 0.04)
        best = None
        for off in (0.0, -FOOT, FOOT):
            px = x - up[0] * s - up[1] * off; py = y - up[1] * s + up[0] * off
            z = self.zp(px, py)
            # expected: the plane goes on down; a curb is a rise against the previous sample, a drop is a fall of more than the slope's
            d = np.diff(z)
            k = np.nonzero((d >= CURB_MIN) | (d <= -CURB_MIN - 0.02))[0]
            if len(k) and (best is None or s[k[0] + 1] < best[0]):
                best = (float(s[k[0] + 1]), float(d[k[0]]))
        return best


def dense(pts, ds=0.2):
    out = []
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        L = math.dist(a, b)
        if L < 1e-3:
            continue
        for t in np.arange(0, L, ds):
            out.append((k, a[0] + (b[0] - a[0]) * t / L, a[1] + (b[1] - a[1]) * t / L))
    return out


class Group:
    """the existing routes of one source tile: where a new leg may leave them"""

    def __init__(self, R, tiles):
        self.R, self.tiles = R, tiles
        self.samples = []            # (route index, waypoints of the prefix, x, y, length walked)
        for n, t in enumerate(tiles):
            pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
            cum = np.concatenate(([0.0], np.cumsum([math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])])))
            for k, x, y in dense(pts):
                self.samples.append((n, k, x, y, cum[k] + math.dist(pts[k], (x, y))))
            self.samples.append((n, 0, pts[0][0], pts[0][1], 0.0))
        self.tree = cKDTree(np.array([[s[2], s[3]] for s in self.samples]))
        P = np.array([[s[2], s[3]] for s in self.samples])
        self.bbox = (P[:, 0].min() - 0.8, P[:, 0].max() + 0.8, P[:, 1].min() - 0.8, P[:, 1].max() + 0.8)

    def approach(self, A, rng, max_leg=2.5, max_walk=9.0, min_walk=1.2, step=STEP_MAX):
        """a route prefix and a smooth leg to A: (tile, prefix waypoints, Q) of the shortest total walk, or None"""
        idx = self.tree.query_ball_point(A, max_leg)
        best = None
        order = sorted(idx, key=lambda i: self.samples[i][4] + math.dist(self.samples[i][2:4], A))
        for i in order[:40]:
            n, k, x, y, walked = self.samples[i]
            tot = walked + math.dist((x, y), A)
            if tot < min_walk or tot > max_walk:
                continue
            if self.R.leg_ok((x, y), A, step):
                best = (self.tiles[n], k, (x, y), tot)
                break
        return best


def wp(R, x, y, h, st):
    return [float(x), float(y), float(R.zp(x, y)), float(wrap(h)), 1.0 if st else 0.0]


def prefix_wps(R, t, k, Q):
    """the first k waypoints of tile t as pass-through points (stations and in-place turns dropped), then Q"""
    out, last = [], t["spawn"][:2]
    for w in t["route"][:k]:
        if math.dist(w[:2], last) < 0.05:
            continue
        out.append([w[0], w[1], w[2], math.atan2(w[1] - last[1], w[0] - last[0]), 0.0]); last = w[:2]
    if math.dist(Q, last) >= 0.15:
        out.append(wp(R, Q[0], Q[1], math.atan2(Q[1] - last[1], Q[0] - last[0]), False)); last = Q
    return out, last


def hold(R, x, y, h):
    return [wp(R, x, y, h, True) for _ in range(HOLD_N)]


FACE = {"up": 0.0, "down": math.pi, "across_l": math.pi / 2, "across_r": -math.pi / 2}


def single(R, G, P, f, facing, kind, rng, step=STEP_MAX, min_walk=1.2):
    """one stop at P: arrive along the facing, hold 3 s, then (kind) end / turn in place and hold / walk on"""
    h = math.atan2(f["up"][1], f["up"][0]) + FACE[facing]
    u = (math.cos(h), math.sin(h))
    for L in rng.permutation([0.8, 1.1, 1.5]):
        A = (P[0] - u[0] * L, P[1] - u[1] * L)
        if not R.leg_ok(A, P, step):
            continue
        ap = G.approach(A, rng, min_walk=min_walk, step=step)
        if ap is None:
            continue
        t, k, Q, tot = ap
        route, last = prefix_wps(R, t, k, Q)
        if math.dist(A, last) >= 0.15:
            route.append(wp(R, A[0], A[1], math.atan2(A[1] - last[1], A[0] - last[0]), False))
        route += hold(R, P[0], P[1], h)
        extra = {}
        if kind == "stop_turn":
            d = float(rng.choice([-45, -30, -20, 20, 30, 45]))
            route += hold(R, P[0], P[1], h + math.radians(d)); extra["turn_deg"] = d
        elif kind == "stop_go":
            done = False
            for Lg in rng.permutation([1.0, 1.4, 1.8]):
                B = (P[0] + u[0] * Lg, P[1] + u[1] * Lg)
                if R.leg_ok(P, B, step) and abs(R.zp(*B) - R.zp(*P)) > 0.03 * (facing in ("up", "down")):
                    route.append(wp(R, B[0], B[1], h, True)); extra["go_m"] = float(Lg); done = True
                    break
            if not done:
                kind = "stop"
        return t, route, kind, extra, tot
    return None


def multi(R, G, P, f, direction, fracs, rng):
    """walk - stop - walk - stop - walk along the fall line through P, uphill or downhill (the driveway routes)"""
    up = np.array(f["up"])
    def run(sgn):
        s = 0.0
        while s < 12.0:
            q = P + sgn * (s + 0.2) * up
            g = R.fit(q[0], q[1], 0.25)
            if not g or not (4.0 <= g["slope"] <= 16.5) or g["res_p"] > 0.02 or g["map"] > MAP_TOL or (np.array(g["up"]) @ up) < 0.94:
                break
            s += 0.2
        return s
    lo, hi = -run(-1), run(+1)
    if hi - lo < 2.4:
        return None
    stops = []
    for fr in fracs:
        s = lo + fr * (hi - lo)
        q = P + s * up
        g = R.stop_ok(q[0], q[1])
        if g is None or (np.array(g["up"]) @ up) < math.cos(math.radians(10)):       # the walk line is the fall line at every stop
            return None
        stops.append((q, g, fr))
    if direction == "down":
        stops = stops[::-1]
    sg = 1.0 if direction == "up" else -1.0
    h = math.atan2(up[1], up[0]) + (0.0 if direction == "up" else math.pi)
    e0, e1 = (lo, hi) if direction == "up" else (hi, lo)
    A = P + (e0 - sg * 0.6) * up
    if not R.leg_ok(A, stops[0][0]):
        A = P + e0 * up
        if not R.leg_ok(A, stops[0][0]):
            return None
    T = P + (e1 + sg * 0.6) * up
    if not R.leg_ok(stops[-1][0], T):
        T = P + e1 * up
    if math.dist(T, stops[-1][0]) < 0.5 or not R.leg_ok(stops[-1][0], T):
        return None
    for a, b in zip(stops[:-1], stops[1:]):
        if not R.leg_ok(a[0], b[0]) or math.dist(a[0], b[0]) < 0.6:
            return None
    ap = G.approach(tuple(A), rng, max_walk=12.0, min_walk=0.0)
    if ap is None:
        return None
    t, k, Q, tot = ap
    route, last = prefix_wps(R, t, k, Q)
    if math.dist(A, last) >= 0.15:
        route.append(wp(R, A[0], A[1], math.atan2(A[1] - last[1], A[0] - last[0]), False))
    for q, g, fr in stops:
        route += hold(R, q[0], q[1], h)
    route.append(wp(R, T[0], T[1], h, True))
    return t, route, stops, tot, float(hi - lo)


def app_rows(BA, cs, off, zs, R, cx, cy, fam, tid, proto, rng, want, rad, mt):
    """apparatus ramp stops: the approach is planned on build_app_tiles' roadmap (its leg and point rules), from a random spot 1.5-6 m
    away, stairs avoided; the last leg runs along the wanted facing when the course allows, else the stop faces the nearest of
    up / down / across to the arrival heading (a turn of 45 deg or less on the ramp)"""
    ox, oy = off
    rm = BA.Roadmap(cs); S = BA.stations_of(cs, rm)
    starts = [tuple(map(float, q[:2])) for q in S] + [tuple(map(float, q)) for q in rm.P[::5]]
    Z = lambda x, y: BA.stand_z(cs, x, y, zs)
    W = lambda w, st=0.0: [w["x"] + ox, w["y"] + oy, Z(w["x"], w["y"]), math.radians(w["heading_deg"]), st]
    H = lambda pa, h: [[pa[0] + ox, pa[1] + oy, Z(*pa), float(wrap(h)), 1.0] for _ in range(HOLD_N)]
    rows, picked = [], []
    order = rng.permutation(len(cx))
    curbs = []
    for i in order[:3000]:
        P = (float(cx[i]), float(cy[i])); f = R.stop_ok(P[0], P[1], rad, mt)
        c = R.curb_behind(P[0], P[1], f["up"]) if f else None
        if c and c[1] > 0:
            curbs.append(i)
    seq = [(i, True) for i in curbs] + [(i, False) for i in order]
    n_curb = 0
    for i, want_curb in seq:
        if len(rows) >= want:
            break
        if want_curb and n_curb >= want // 3:
            continue
        P = (float(cx[i]), float(cy[i])); pa = (P[0] - ox, P[1] - oy)
        if any(math.dist(P, q) < 0.15 for q in picked):
            continue
        f = R.stop_ok(P[0], P[1], rad, mt)
        if f is None or cs.surface(*pa) != "ramp" or not cs.point_ok(pa[0], pa[1], turn=True):
            continue
        facing = "up" if want_curb else ["up", "down", "across_l", "across_r"][len(rows) % 4]
        kind = "stop" if want_curb else ["stop", "stop_go", "stop_turn"][(len(rows) // 4) % 3]
        upa = math.atan2(f["up"][1], f["up"][0])
        st = [q for q in starts if 1.5 <= math.dist(q, pa) <= 6.0]
        r = None
        for L in (0.9, 0.6, None):
            if L is None and want_curb:
                break
            s0 = st[int(rng.integers(len(st)))]
            q = BA.Route(cs, "ramp_stand", s0, math.degrees(math.atan2(pa[1] - s0[1], pa[0] - s0[0])))
            h = upa + FACE[facing]
            if L is not None:
                A = (pa[0] - math.cos(h) * L, pa[1] - math.sin(h) * L)
                if not (cs.point_ok(*A) and cs.leg_ok(A, pa)):
                    continue
                BA.go(q, rm, A, avoid_stairs=True)
                if not q.ok:
                    continue
                q.add_pass(pa)
            else:
                BA.go(q, rm, pa, avoid_stairs=True)
                if not q.ok or not q.wps:
                    continue
                rel = wrap(math.radians(q.wps[-1]["heading_deg"]) - upa)
                facing = min(FACE, key=lambda k_: abs(wrap(rel - FACE[k_])))
                h = upa + FACE[facing]
            if not q.wps or math.dist((q.wps[-1]["x"], q.wps[-1]["y"]), pa) > 1e-6 or not (1.2 <= q.length() <= 10.0):
                continue
            r = q
            break
        if r is None:
            continue
        tot = r.length()
        route = [W(w) for w in r.wps[:-1]] + H(pa, h)
        extra = {}
        if kind == "stop_turn":
            d = float(rng.choice([-45, -30, -20, 20, 30, 45]))
            route += H(pa, h + math.radians(d)); extra["turn_deg"] = d
        elif kind == "stop_go":
            n0 = len(r.wps)
            tg = [q for q in starts if 1.2 <= math.dist(q, pa) <= 4.0]
            BA.go(r, rm, tg[int(rng.integers(len(tg)))], avoid_stairs=True)
            if r.ok and len(r.wps) > n0:
                route += [W(w) for w in r.wps[n0:]]; route[-1][4] = 1.0; extra["go_m"] = round(r.length() - tot, 2)
            else:
                kind = "stop"
        sp = r.spawn
        src = dict(name="roadmap", spawn=[sp[0] + ox, sp[1] + oy, Z(sp[0], sp[1]), math.radians(sp[2])], boxes=[], v_max=proto["v_max"],
                   info={k_: proto["info"][k_] for k_ in ("source", "tile_id")})
        c = R.curb_behind(P[0], P[1], f["up"]) if facing == "up" else None
        rows.append(dict(fam=fam, tid=tid, src=src, route=route, type=kind, facing=facing, stops=[[P[0], P[1], f["slope"], facing]], walk_m=tot,
                         curb=c, extra=extra, vk=None))
        picked.append(P); n_curb += bool(want_curb)
    return rows


def route_steps_ok(R, t, route, lim=0.25):
    """eval/check_routes' step rule on the whole route (source-route prefix included) on the tile's own surface: no raster step over
    0.25 m between 2 cm samples on the centre line and both foot lanes"""
    pts = [t["spawn"][:2]] + [w[:2] for w in route]
    for a, b in zip(pts[:-1], pts[1:]):
        L = math.dist(a, b)
        if L < 1e-6:
            continue
        n = max(2, int(L / 0.02) + 1); c = np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, n)[:, None]
        u = (np.array(b) - np.array(a)) / L; nr = np.array([-u[1], u[0]])
        if max(float(np.abs(np.diff(R.zp(c[:, 0] + nr[0] * o, c[:, 1] + nr[1] * o))).max()) for o in (0.0, -FOOT, FOOT)) > lim:
            return False
    return True


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


WEDGE_FAMS = ("ext_wedges", "ext_wedge_field", "ext_rs_wedges")


def station_time(R, tiles, G=None):
    """seconds of station time (1 s per station waypoint, the last waypoint included) and the part on a 5-15.5 deg slope (one plane
    over a 0.16 m disc, so stair treads and edges do not count)"""
    tot = on = 0
    last_tid = None
    own = lambda t_: (t_.get("info") or {}).get("tile_id") if (t_["family"].startswith("ext_") and not t_["family"].startswith("ext_app")
                                                                and (t_.get("info") or {}).get("tile_id") in G["tile_walls"]) else None
    for t in sorted(tiles, key=lambda t_: str(own(t_))):
        tid = own(t)
        if tid != last_tid:
            R.use_tile(G["tile_walls"][tid] if tid else None); last_tid = tid
        rt = t["route"]
        for n, w in enumerate(rt):
            if w[4] > 0.5 or n == len(rt) - 1:
                tot += 1
                f = R.fit(w[0], w[1], 0.16)
                on += bool(f and LO <= f["slope"] <= HI and f["res_p"] <= RES_MAX)
    return tot, on


def main():
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    G = json.load(open(src / "goal_tiles_v5zb_app.json"))
    rep = json.load(open(src / "build_report.json"))
    R = Rast(src / "hmap_ext_v5zb_app_phys_40mm.npz", src / "hmap_ext_v5zb_app_40mm.npz")
    rng = np.random.default_rng(SEED)
    groups = collections.defaultdict(list)
    for t in G["tiles"]:
        if t["family"] in SRC:
            groups[(t["family"], t["info"]["tile_id"])].append(t)
    app_cs = {}
    if "--no-app-check" not in sys.argv:
        sys.path.insert(0, str(HERE.parent))
        import build_app_tiles as BA
        for fam, name, rf, held in BA.FAMS:
            app_cs[fam] = (BA, BA.Course(name, rf, held), rep["families"][fam]["offset"])
    new, rows, refused = [], [], collections.Counter()
    for (fam, tid), tiles in sorted(groups.items()):
        # every family: the tile's own solids are part of the surface (slope tiles too: on slopes_L9 a solid's top was 13.4 deg where
        # the raster under it is 7.9 deg, simcheck 2026-12-04). The apparatus raster already holds its ramps: exact check only.
        R.use_tile(G["tile_walls"].get(tid), overlay=not fam.startswith("ext_app"))
        Gp = Group(R, tiles)
        x0, x1, y0, y1 = Gp.bbox
        if fam in app_cs or fam.startswith("ext_app"):
            i0, j0, ni, nj = rep["families"][fam]["raster_cells"]
        else:
            (i0, j0), (i1, j1) = R.ij(x0, y0), R.ij(x1, y1); ni, nj = i1 - i0, j1 - j0
        rad, step, min_walk, mt = PAR[fam]
        cx, cy = R.cand(i0, i0 + ni, j0, j0 + nj, rad, mt)
        if not len(cx):
            refused[fam + ": no candidate cell"] += 1
            continue
        if fam in app_cs:
            BA, cs, off = app_cs[fam]
            rows += app_rows(BA, cs, off, rep["families"][fam]["z_shift"], R, cx, cy, fam, tid, tiles[0], rng, PER_TILE[fam], rad, mt)
            continue
        vk = tiles[0]["info"].get("variant_kind")
        order = rng.permutation(len(cx))
        picked = []          # (x, y)
        want = PER_TILE[fam]
        facings = ["up", "down", "across_l", "across_r"]
        kinds = ["stop", "stop_go", "stop_turn"]
        n_try = made = 0
        # curb-behind picks first: a third of the tile's stops, facing uphill with a step 0.3-1.0 m behind
        curb_first = []
        for i in order[:6000]:
            if len(curb_first) >= max(2, want // 3):
                break
            P = (float(cx[i]), float(cy[i]))
            f = R.stop_ok(P[0], P[1], rad, mt)
            if f is None:
                continue
            c = R.curb_behind(P[0], P[1], f["up"])
            if c and c[1] > 0 and all(math.dist(P, q) > 0.5 for q in curb_first):
                curb_first.append(P)
        seq = [(P, True) for P in curb_first] + [((float(cx[i]), float(cy[i])), False) for i in order[:600]]
        for P, want_curb in seq:
            if made >= want + (len(curb_first) if not want_curb else 0) or n_try > 400:
                break
            if any(math.dist(P, q) < (0.45 if rad >= 0.3 else 0.12) for q in picked):
                continue
            f = R.stop_ok(P[0], P[1], rad, mt)
            if f is None:
                continue
            n_try += 1
            facing = "up" if want_curb else facings[len(rows) % 4]
            kind = kinds[(len(rows) // 4) % 3] if not want_curb else "stop"
            res = single(R, Gp, P, f, facing, kind, rng, step, min_walk)
            if res is None:
                refused[fam + ": no smooth approach"] += 1
                continue
            t, route, kind, extra, tot = res
            if not route_steps_ok(R, t, route):
                refused[fam + ": a leg of the source route steps over 0.25 m"] += 1
                continue
            c = R.curb_behind(P[0], P[1], f["up"]) if facing == "up" else None
            rows.append(dict(fam=fam, tid=tid, src=t, route=route, type=kind, facing=facing, stops=[[P[0], P[1], f["slope"], facing]], walk_m=tot,
                             curb=c, extra=extra, vk=vk))
            picked.append(P); made += 1
        # multi-stop along the fall line (driveways, both ways)
        nm = MULTI.get(vk, 0) if fam == "ext_slopes" else 0
        got = collections.Counter()
        FR = [(0.2, 0.5, 0.8), (0.15, 0.55), (0.45, 0.85), (0.25, 0.7), (0.3, 0.6, 0.9), (0.1, 0.4, 0.75)]
        for i in order[:300]:
            if nm == 0 or min(got["up"], got["down"]) >= nm:
                break
            P = np.array([cx[i], cy[i]], float)
            f = R.stop_ok(*P)
            if f is None:
                continue
            for d in ("up", "down"):
                if got[d] >= nm:
                    continue
                fr = FR[int(rng.integers(len(FR)))]
                res = multi(R, Gp, P, f, d, fr, rng)
                if res is None:
                    refused[fam + ": multi-stop refused"] += 1
                    continue
                t, route, stops, tot, run_m = res
                if not route_steps_ok(R, t, route):
                    refused[fam + ": a leg of the source route steps over 0.25 m"] += 1
                    continue
                rows.append(dict(fam=fam, tid=tid, src=t, route=route, type="multi_stop", facing=d,
                                 stops=[[float(q[0]), float(q[1]), g["slope"], d] for q, g, _ in stops], walk_m=tot, curb=None,
                                 extra=dict(fracs=list(fr), run_m=run_m), vk=vk))
                got[d] += 1
    # apparatus: eval/check_routes + leg / point rules + held-out rule
    keep, n_app = [], collections.Counter()
    for r in rows:
        if r["fam"] in app_cs:
            if n_app[r["fam"]] >= APP_KEEP:
                continue
            BA, cs, (ox, oy) = app_cs[r["fam"]]
            sp = r["src"]["spawn"]
            q = BA.Route(cs, "ramp_stand", (sp[0] - ox, sp[1] - oy), math.degrees(sp[3]))
            prev = None
            for w in r["route"]:
                x, y = w[0] - ox, w[1] - oy
                same = prev is not None and math.dist(prev, (x, y)) < 1e-6
                kd = "pass" if w[4] < 0.5 else ("turn" if same else "station")
                q.wps.append(dict(x=x, y=y, heading_deg=math.degrees(w[3]), station=int(w[4] > 0.5), kind=kd, surface=cs.surface(x, y)))
                prev = (x, y)
            probs = BA.final_check(cs, q)
            ho = BA.heldout_reason(cs, q)
            if probs or ho:
                refused[r["fam"] + ": " + ("held out" if ho else "final_check " + probs[0].split(":")[0][:40])] += 1
                continue
            r["surface"] = [cs.surface(s[0] - ox, s[1] - oy) for s in r["stops"]]
            n_app[r["fam"]] += 1
        keep.append(r)
    rows = keep
    # levels: deciles of a difficulty score per output family
    by = collections.defaultdict(list)
    for r in rows:
        r["score"] = max(s[2] for s in r["stops"]) + 3.0 * bool(r["curb"]) + 2.0 * (r["type"] != "stop") + 2.0 * len(r["stops"]) + 0.3 * r["walk_m"]
        by[SRC[r["fam"]]].append(r)
    tiles_new = []
    for fo, rs in by.items():
        qs = np.quantile([r["score"] for r in rs], np.linspace(0, 1, 11)[1:-1])
        for n, r in enumerate(rs):
            lvl = int(np.searchsorted(qs, r["score"], side="right"))
            t = r["src"]
            info = dict(t["info"]); info.pop("tags", None); info.pop("turns", None)
            info.update(kind="ramp_stand", rs=dict(type=r["type"], facing=r["facing"], stops=[[round(v, 3) if isinstance(v, float) else v for v in s] for s in r["stops"]],
                                                   hold_s=HOLD_N, curb_behind=r["curb"], src_route=t["name"], src_family=r["fam"],
                                                   walk_m=round(r["walk_m"], 2), **r["extra"]))
            if "surface" in r:
                info["rs"]["surface"] = r["surface"]
            name = ("%s_L%d_v0_rs%03d" % (fo, lvl, n)) if fo.startswith("ext_app") else ("ext_rs_%s_r%03d" % (r["tid"], n))
            tiles_new.append(dict(name=name, family=fo, level=lvl, boxes=list(t.get("boxes", [])), spawn=list(t["spawn"]), route=r["route"],
                                  v_max=t["v_max"], info=info))
    G2 = dict(G)
    G2["note"] = G["note"] + (" | v5zb_app_rs (2026-12-04, eval/tools/build_ramp_stand.py): + ramp-stand routes (3 s stops on 5-15 deg slopes; "
                              "families ext_rs_slopes, ext_rs_wedges, and info.kind ramp_stand tiles in ext_app_ours / ext_app_nist); rasters unchanged")
    G2["families"] = list(G["families"]) + ["ext_rs_slopes", "ext_rs_wedges"]
    G2["tiles"] = list(G["tiles"]) + tiles_new
    json.dump(G2, open(out / "goal_tiles_v5zb_app_rs.json", "w"))
    json.dump(dict(tiles=tiles_new), open(out / "ramp_stand_only.json", "w"))
    t0, o0 = station_time(R, G["tiles"], G); t1, o1 = station_time(R, G2["tiles"], G)
    fam_time = {}
    for fo in sorted({t["family"] for t in G2["tiles"]}):
        a, b = station_time(R, [t for t in G2["tiles"] if t["family"] == fo], G)
        a0, b0 = station_time(R, [t for t in G["tiles"] if t["family"] == fo], G)
        fam_time[fo] = dict(routes=sum(t["family"] == fo for t in G2["tiles"]), station_s=a, slope_s=b, before_station_s=a0, before_slope_s=b0)
    cnt = collections.Counter(); sl = collections.defaultdict(list)
    for t in tiles_new:
        rs = t["info"]["rs"]
        cnt[(t["family"], rs["src_family"], rs["type"], rs["facing"])] += 1
        cnt[(t["family"], "all")] += 1
        if rs["curb_behind"] and rs["curb_behind"][1] > 0:
            cnt[(t["family"], "curb_behind")] += 1
        if t["info"].get("variant_kind") == "driveway" and rs["type"] == "multi_stop":
            cnt[(t["family"], "driveway_multi_" + rs["facing"])] += 1
        if rs["src_family"] == "ext_wedge_field" or (rs.get("surface") and "ramp" in rs["surface"]):
            cnt[(t["family"], "on_wedge_face")] += 1
        for s in rs["stops"]:
            sl[t["family"]].append(s[2])
    summary = dict(seed=SEED, new_routes=len(tiles_new), counts={"|".join(k): v for k, v in sorted(cnt.items())}, refused=dict(refused),
                   slope_deg={f: dict(n=len(v), hist=dict(zip(["5-7", "7-9", "9-11", "11-13", "13-15.5"], np.histogram(v, [5, 7, 9, 11, 13, 15.6])[0].tolist())),
                                      median=float(np.median(v))) for f, v in sl.items()},
                   station_time=dict(before=dict(total_s=t0, slope_s=o0), after=dict(total_s=t1, slope_s=o1)), family_time=fam_time,
                   inputs={p: sha(src / p) for p in ["goal_tiles_v5zb_app.json", "hmap_ext_v5zb_app_40mm.npz", "hmap_ext_v5zb_app_phys_40mm.npz"]},
                   outputs={"goal_tiles_v5zb_app_rs.json": sha(out / "goal_tiles_v5zb_app_rs.json")})
    json.dump(summary, open(out / "ramp_stand_report.json", "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("new_routes", "counts", "refused", "slope_deg", "station_time")}, indent=0)[:6000])
    print("DONE")


if __name__ == "__main__":
    main()
