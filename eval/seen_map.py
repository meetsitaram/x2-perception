"""The eval's perfect-map height = what its physics stands on (2026-12-01; user: "make sure such discrepancies don't creep up into
training or evals and result in sim to real gap").

Before: the height scan (adapters/base.py height_scan) read the walk raster (app.grid; tall geometry set to the floor, the solid boxes
not in it) or, on ladder step-2 tiles, that raster raised to floor-standing box tops; the physics (eval/x2.py) is the height field
app.phys_grid (eval/solid_course.py) + every solid box + every wall box. On our apparatus 65 of 905 route points were off by up to 1.1 m.

attach(app, z): app.seen_grid on the walk raster's grid = max(the physics height field z, the top of every box in contact in the model
at each cell centre), boxes the robot walks under left out, cracks narrower than a cell filled; app.scan_height reads it (nearest
cell, as training's Terrain.height reads its raster). The same rules as the training's per-route maps (models/acp/code/acp/route_seen.py):
overhead = bottom more than 1.2 m above the median ground under the box's footprint and above the route's floor next to it; crack fill
only where the physics is that high half a cell to both sides. Not selectable: x2.build always attaches it.

audit(m, d, app): the hard check. Physical heights come from the compiled MuJoCo model itself (mj_ray straight down into the terrain and
wall geom groups from high above; a box whose bottom is more than 1.8 m over the route's floor is looked under); seen = app.scan_height. A point is
off when seen is more than 3 cm outside the physical heights at the point, at +-1 cell around it and at its cell centre. Points every 0.1
m along spawn -> waypoints and 0.3 / 0.6 m to both sides; points 1.2 m or more above the route's floor (inside a wall) not counted.
"""
from __future__ import annotations

import math
import os

import numpy as np

OVERHEAD_Z, PHYS_CLEAR, TOL, STAND_MAX = 1.2, 1.8, 0.03, 1.2
# Tall walls one cell wide (2026-12-07, docs/FINDINGS.md X24): EVAL_SEEN_TALL_WALLS=1 stamps every wall box (top > 0.45 m and bottom < 1.2 m
# over the floor, no route point within 0.30 m of it standing less than 0.30 m below its top) grown by half a cell, as training's
# ACP_SEEN_TALL_WALLS=1 (models/acp route_seen.py) does, so a wall thinner than a cell (the B1 end panel, 1.2 cm) is in the map. Default off:
# policies trained without it are scored on the map they trained with; turn it on for checkpoints trained with ACP_SEEN_TALL_WALLS=1.
TALL_TOP, TALL_BOT, TALL_NEAR, TALL_STAND = 0.45, OVERHEAD_Z, 0.30, 0.30   # bottom below 1.2 m: raised rails, boards, cabinet parts (coordinator 2026-12-07)


def tall_walls_on() -> bool:
    return os.environ.get("EVAL_SEEN_TALL_WALLS", "0") == "1"


def box_top_grown(c, h, R, X, Y, g):
    """box_top_at with the horizontal axes grown by g (an upright axis barely grows), as Terrain.height(grow=g)"""
    hg = np.asarray(h, float) + g * np.clip(1.0 - R[2, :] ** 2, 0.0, None)
    return box_top_at(c, hg, R, X, Y)
GROUP_TERRAIN, GROUP_WALL = 4, 5


def quat_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_top_at(c, h, R, X, Y):
    """top of a box (centre c, half h, rotation R) on vertical lines at (X, Y); -inf where a line misses it (slab test, full rotation;
    the same test as gear_sonic/supermimic/terrain.py Terrain._height)"""
    dx, dy = X - c[0], Y - c[1]
    lo = np.full(X.shape, -1e9); hi = np.full(X.shape, 1e9)
    for k in range(3):
        a = R[0, k] * dx + R[1, k] * dy - R[2, k] * c[2]
        d = R[2, k]
        if abs(d) < 1e-6:
            out = np.abs(a) > h[k]; lo = np.where(out, 1e9, lo); hi = np.where(out, -1e9, hi)
            continue
        t1, t2 = (-h[k] - a) / d, (h[k] - a) / d
        lo = np.maximum(lo, np.minimum(t1, t2)); hi = np.minimum(hi, np.maximum(t1, t2))
    return np.where(lo <= hi, hi, -np.inf)


def _nocontact():
    v = os.environ.get("APP_NOCONTACT_WALLS", "")
    return {t.strip() for t in v.split(",") if t.strip()}


def contact_boxes(app):
    """(centre, half, R) of every box the model collides with: the solids (eval/solid_course.py) and the wall boxes (loose objects at
    their start pose; APP_NOCONTACT_WALLS test variants out), as eval/x2.py builds them"""
    import phys_floor
    out = []
    if phys_floor.mode() == "solid_prims":
        for b in getattr(app, "solid_boxes", None) or []:
            out.append((np.asarray(b["center"], float), np.maximum(np.asarray(b["half"], float), 1e-4), quat_R(b["quat"])))
    nc = _nocontact()
    for i, b in enumerate(app.boxes or []):
        if str(i) in nc:
            continue
        out.append((np.asarray(b["center"], float), np.maximum(np.asarray(b["half"], float), 1e-4), quat_R(b["quat"])))
    return out


def _corners(c, h, R):
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T + c


def route_floor(app):
    """(m, 3) spawn -> waypoints every 0.1 m, z = the walk raster there (the route's floor)"""
    P = np.asarray(app.path() if hasattr(app, "path") else [app.spawn[:2]] + [[w["x"], w["y"]] for w in app.waypoints], float)[:, :2]
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 0.1)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    Q = np.concatenate(out)
    return np.c_[Q, np.asarray(app.height(Q[:, 0], Q[:, 1]), float)]


def attach(app, z):
    """app.seen_grid / app.scan_height from the physics height field z (same grid as app.grid) and the model's boxes"""
    key = (hash(np.asarray(z).tobytes()), len(getattr(app, "solid_boxes", None) or []), len(app.boxes or []), os.environ.get("APP_NOCONTACT_WALLS", ""),
           tall_walls_on())
    if getattr(app, "_seen_key", None) == key:
        return app
    x0, y0, res = app.x0, app.y0, app.res
    G = np.asarray(z, float)
    nx, ny = G.shape
    boxes = contact_boxes(app)
    route = route_floor(app) if getattr(app, "waypoints", None) is not None else None
    bot = [float(_corners(*b)[:, 2].min()) for b in boxes]
    tops = []                                                # per box: (i0, j0, top patch) over its footprint cells
    for c, h, R in boxes:
        cr = _corners(c, h, R)
        i0 = max(int(math.floor((cr[:, 0].min() - x0) / res)), 0); i1 = min(int(math.ceil((cr[:, 0].max() - x0) / res)), nx - 1)
        j0 = max(int(math.floor((cr[:, 1].min() - y0) / res)), 0); j1 = min(int(math.ceil((cr[:, 1].max() - y0) / res)), ny - 1)
        if i1 < i0 or j1 < j0:
            tops.append(None); continue
        I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        tops.append((i0, j0, box_top_at(c, h, R, x0 + I * res, y0 + J * res)))
    keep = []
    for k, (c, h, R) in enumerate(boxes):
        if tops[k] is None:
            continue
        if bot[k] > OVERHEAD_Z:                              # overhead? the median ground under its footprint, and the route's floor
            i0, j0, t = tops[k]
            m = np.isfinite(t)
            g = G[i0:i0 + t.shape[0], j0:j0 + t.shape[1]].copy()
            for q in range(len(boxes)):
                if q != k and bot[q] < bot[k] and tops[q] is not None:
                    a0, b0, tq = tops[q]
                    ia, ib = max(i0, a0), min(i0 + t.shape[0], a0 + tq.shape[0]); ja, jb = max(j0, b0), min(j0 + t.shape[1], b0 + tq.shape[1])
                    if ia < ib and ja < jb:
                        g[ia - i0:ib - i0, ja - j0:jb - j0] = np.maximum(g[ia - i0:ib - i0, ja - j0:jb - j0], tq[ia - a0:ib - a0, ja - b0:jb - b0])
            under = float(np.median(g[m])) if m.any() else 0.0
            if route is not None:
                under = max(under, float(route[np.argmin(((route[:, :2] - c[:2]) ** 2).sum(1)), 2]))
            if bot[k] - under > OVERHEAD_Z:
                continue
        keep.append(k)
    S = G.copy()
    for k in keep:
        i0, j0, t = tops[k]
        S[i0:i0 + t.shape[0], j0:j0 + t.shape[1]] = np.maximum(S[i0:i0 + t.shape[0], j0:j0 + t.shape[1]], t)
    n_tall = 0
    if tall_walls_on():                                      # walls: every cell they overlap (thin ones at least one cell wide)
        for k in keep:
            c, h, R = boxes[k]
            cr = _corners(c, h, R)
            if route is not None:
                lo_, hi_ = cr[:, :2].min(0) - TALL_NEAR, cr[:, :2].max(0) + TALL_NEAR
                nr = (route[:, 0] >= lo_[0]) & (route[:, 0] <= hi_[0]) & (route[:, 1] >= lo_[1]) & (route[:, 1] <= hi_[1])
                if bool((nr & (route[:, 2] > cr[:, 2].max() - TALL_STAND)).any()):
                    continue
            P = np.vstack((cr[:, :2], c[None, :2]))
            ii = np.clip(np.round((P[:, 0] - x0) / res).astype(int), 0, nx - 1); jj = np.clip(np.round((P[:, 1] - y0) / res).astype(int), 0, ny - 1)
            fl = float(G[ii, jj].min())
            if not (cr[:, 2].max() - fl > TALL_TOP and cr[:, 2].min() - fl < TALL_BOT):
                continue
            i0 = max(int(math.floor((cr[:, 0].min() - x0) / res)) - 1, 0); i1 = min(int(math.ceil((cr[:, 0].max() - x0) / res)) + 1, nx - 1)
            j0 = max(int(math.floor((cr[:, 1].min() - y0) / res)) - 1, 0); j1 = min(int(math.ceil((cr[:, 1].max() - y0) / res)) + 1, ny - 1)
            if i1 < i0 or j1 < j0:
                continue
            I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            t = box_top_grown(c, h, R, x0 + I * res, y0 + J * res, 0.5 * res)
            S[i0:i1 + 1, j0:j1 + 1] = np.maximum(S[i0:i1 + 1, j0:j1 + 1], t)
            n_tall += 1
    # cracks narrower than a cell (hair gaps between abutting boxes), checked on the exact boxes half a cell to either side
    q = np.pad(S, 1, mode="edge")
    for axis in (0, 1):
        f = np.minimum(q[:-2, 1:-1], q[2:, 1:-1]) if axis == 0 else np.minimum(q[1:-1, :-2], q[1:-1, 2:])
        ci, cj = np.nonzero(f > S)
        if not len(ci):
            continue
        cx, cy = x0 + ci * res, y0 + cj * res
        hs = []
        for sgn in (-0.5, 0.5):
            px, py = (cx + sgn * res, cy) if axis == 0 else (cx, cy + sgn * res)
            hv = np.full(len(ci), -np.inf)
            for k in keep:
                c, h, R = boxes[k]
                hv = np.maximum(hv, box_top_at(c, h, R, px, py))
            hs.append(np.maximum(hv, S[ci, cj]))
        fv = f[ci, cj]
        ok = np.minimum(hs[0], hs[1]) >= fv - 0.01
        S[ci[ok], cj[ok]] = np.maximum(S[ci[ok], cj[ok]], fv[ok])
    app.seen_grid = S
    app.seen_stats = dict(boxes=len(boxes), overhead=len([k for k in range(len(boxes)) if tops[k] is not None]) - len(keep), tall_walls=n_tall)
    app.scan_height = lambda x, y: S[app.cell(x, y)]
    app._seen_key = key
    return app


def _side_points(route):
    P, Z = [], []
    for a, b in zip(route[:-1], route[1:]):
        L = np.linalg.norm(b[:2] - a[:2])
        if L < 1e-6:
            continue
        n = max(1, int(L / 0.1)); d = (b[:2] - a[:2]) / L; nr = np.array([-d[1], d[0]])
        for k in range(n):
            c = a + (b - a) * k / n
            P += [c[:2] + o * nr for o in (-0.6, -0.3, 0.0, 0.3, 0.6)]; Z += [c[2]] * 5
    if not P:                                                # a route that stays on one spot (turn in place): a cross around it
        for c in route[:1]:
            P += [c[:2] + np.array(o) for o in ((0, 0), (0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6))]
            Z += [c[2]] * 9
    return np.array(P), np.array(Z)


def audit(m, app):
    """seen (app.scan_height) vs the compiled model m (rays down into the terrain + wall groups) along the route: dict with n, off,
    worst (m) and examples"""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    route = route_floor(app)
    P, Z = _side_points(route)
    res = app.res
    gg = np.zeros(6, np.uint8); gg[GROUP_TERRAIN] = gg[GROUP_WALL] = 1
    gid = np.zeros(1, np.int32)

    def bottom(g):                                           # lowest point of geom g (boxes; anything else counts as standing)
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            return -np.inf
        R = d.geom_xmat[g].reshape(3, 3)
        return float(d.geom_xpos[g][2] - np.abs(R[2]) @ m.geom_size[g])

    def phys(Q, zr):
        """highest physics surface under each point that the robot cannot walk under: a ray from high above; if what it hits starts
        more than PHYS_CLEAR above the route's floor (a header), the ray from just under PHYS_CLEAR instead (a ray starting inside a
        wall would miss the wall, so the high ray comes first)"""
        out = np.empty(len(Q))
        dn = np.array([0.0, 0.0, -1.0])
        for i, (x, y) in enumerate(Q):
            hi = zr[i] + 10.0
            r = mujoco.mj_ray(m, d, np.array([x, y, hi]), dn, gg, 1, -1, gid)
            if r >= 0 and bottom(int(gid[0])) > zr[i] + PHYS_CLEAR:
                lo = zr[i] + PHYS_CLEAR
                r = mujoco.mj_ray(m, d, np.array([x, y, lo]), dn, gg, 1, -1, gid)
                out[i] = lo - r if r >= 0 else -np.inf
            else:
                out[i] = hi - r if r >= 0 else -np.inf
        return out
    offs = [np.array([a, b]) * res for a in (-1, 0, 1) for b in (-1, 0, 1)]
    ctr = np.stack([app.x0 + np.round((P[:, 0] - app.x0) / res) * res, app.y0 + np.round((P[:, 1] - app.y0) / res) * res], -1)
    ph = np.stack([phys(Q, Z) for Q in [P + o for o in offs] + [ctr]])
    seen = np.asarray(app.scan_height(P[:, 0], P[:, 1]), float)
    lo, hi = ph.min(0), ph.max(0)
    stand = np.isfinite(ph[4]) & (ph[4] < Z + STAND_MAX)
    err = np.maximum(lo - seen, seen - hi)
    off = stand & (err > TOL)
    k = np.argsort(-np.where(off, err, 0))[:5]
    ex = [dict(x=round(float(P[i, 0]), 2), y=round(float(P[i, 1]), 2), seen=round(float(seen[i]), 3), phys_lo=round(float(lo[i]), 3),
               phys_hi=round(float(hi[i]), 3)) for i in k if off[i]]
    return dict(course=getattr(app, "name", None), n=int(stand.sum()), off=int(off.sum()), worst=round(float(err[off].max()), 3) if off.any() else 0.0,
                examples=ex)
