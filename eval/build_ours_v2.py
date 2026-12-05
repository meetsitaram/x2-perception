"""Build eval/data/apparatus/ours_v2: the official competition apparatus (organisers' CAD) in our eval frame (user, 2026-12-01:
"lets start evaluating against official apparatus"). Desktop, CPU. Old 'ours' is untouched.

Inputs (both made from the organisers' LocoManipulationTestbed.dae, git blob 4f7aa99, unchanged 2026-10-23..11-18):
  NIST_HMAP  the top-surface raster of the official MuJoCo scene by the user's pipeline (loco-manip-apparatus sim/pipeline/hmap.py,
             Course('nist'): door open at -1.65 rad as in the mobility trials, thin panels drawn in), saved as npz (grid, classes,
             walkable, x0, y0, res, floor)
  PARTS      loco-manip-apparatus build/nist/parts.json + parts/<id>.obj: every CAD leaf part's mesh in metres (NIST frame)

Frame: x_ours = XS - x_nist, y_ours = YS - y_nist (a 180 deg turn), z_ours = z_nist - FLOOR. XS, YS are the deck's start-end and
high-y edges, so the deck spans x 0..10.97, y 0..2.44 with its top at z = 0, like ours.

Geometry (user / coordinator 2026-12-01: every obstacle a real box from the CAD parts, not raster-fitted risers, wherever possible):
  each CAD part is split into connected pieces and every piece gets its smallest box (rotation about a world axis, then a tilt about
  the box's own axis; 3 deg then 1 deg search). A piece whose box reaches more than PAST_TOL past its own mesh (one-sided distance
  from points on the box surface to the mesh surface) is not used as a box ("unfit", reported).
  solids (cad_solids.json; physics terrain, eval/solid_course.py source primitives): pieces up to LOW_TOP above the deck (4x4s,
             station feet, crate, stair cleats) and the stair treads and landing (pieces in the stair / landing zone whose top is a
             walkable raster surface). The ramps' sloped plates stay in the raster (exact as a height field).
  walls (cad_walls.json; contact = side hit): every other piece above LOW_TOP (rails, posts, panels, counter, door frame, boards),
             plus the open door leaf (a jointed body in the CAD).

    python eval/build_ours_v2.py NIST_HMAP OUT_DIR [PARTS_DIR]
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

XS, YS, FLOOR = 12.192, 5.4324, 0.14
LOW_TOP = 0.55            # m above the deck: lower pieces are terrain solids
PAST_TOL = 0.03           # m: a box may reach this far past its own mesh
TALL_Z = 0.50             # m: walk raster: obstacle cells taller than this are set to the floor (as ours)
RAMP_PANELS = False      # tried 2026-12-01: the panels as boxes left more raster risers past their source (88 > 3 cm vs 52); off
RAMP = (3.655, 6.105, -0.02, 2.46, 0.205)      # x0, x1, y0, y1, top: ramp plates and their side panels stay raster
STAIR_LANDING = (8.50, 11.00, -0.05, 2.47)
REGION = (-1.6, 11.6, -0.45, 2.9)              # pieces outside are dropped (nothing near the course)
DOOR_LEAF = dict(center=[XS - 10.224, YS - 3.6875, 1.2435 - FLOOR], half=[0.469, 0.0875, 0.9915], quat=[1.0, 0.0, 0.0, 0.0],
                 part="door_leaf (open pose, joint -1.65 rad; eval/collect_apparatus.py)", type="door_leaf")


def rot(axis, a):
    ca, sa = math.cos(a), math.sin(a)
    R = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = ca, -sa, sa, ca
    return R


def _cands(step, around=None, span=None):
    out = []
    if around is None:
        for ax in range(3):
            for a in np.arange(0, 90, step):
                R0 = rot(ax, math.radians(a))
                for t in np.arange(0, 90, step):
                    for tax in range(3):
                        if tax == ax:
                            continue
                        out.append(R0 @ rot(tax, math.radians(t)))
                    if t == 0:
                        continue
    else:
        ax, a0, tax, t0 = around
        for a in np.arange(a0 - span, a0 + span + 1e-9, step):
            for t in np.arange(t0 - span, t0 + span + 1e-9, step):
                out.append((ax, a, tax, t, rot(ax, math.radians(a)) @ rot(tax, math.radians(t))))
    return out


_COARSE = None


def fit_box(V):
    """smallest box over rotations R = Rax(a) @ Rtax(t): world-axis turn then a tilt about another axis -> (center, half, R)"""
    global _COARSE
    if _COARSE is None:
        _COARSE = []
        for ax in range(3):
            for tax in range(3):
                if tax == ax:
                    continue
                for a in np.arange(0, 90, 3.0):
                    for t in np.arange(0, 90, 3.0):
                        _COARSE.append((ax, a, tax, t, rot(ax, math.radians(a)) @ rot(tax, math.radians(t))))
    try:
        from scipy.spatial import ConvexHull
        V = V[ConvexHull(V).vertices]                           # the box of a point set is the box of its hull
    except Exception:
        pass
    Vfull = V
    if len(V) > 1500:
        V = np.concatenate([V[np.argmin(V, 0)], V[np.argmax(V, 0)], V[np.random.default_rng(0).choice(len(V), 1500, replace=False)]])
    Rs = np.stack([c[4] for c in _COARSE])
    vol = np.concatenate([np.prod(np.maximum((lambda P: P.max(1) - P.min(1))(np.einsum("nk,ckj->cnj", V, Rs[s:s + 600])), 2e-3), axis=1)
                          for s in range(0, len(Rs), 600)])
    k = int(np.argmin(vol))
    ax, a, tax, t, _ = _COARSE[k]
    fine = _cands(1.0, (ax, a, tax, t), 3.0)
    Rs = np.stack([c[4] for c in fine])
    P = np.einsum("nk,ckj->cnj", Vfull, Rs)
    lo, hi = P.min(1), P.max(1)
    vol = np.prod(np.maximum(hi - lo, 2e-3), axis=1)
    k = int(np.argmin(vol))
    R = Rs[k]
    return R @ ((lo[k] + hi[k]) / 2), np.maximum((hi[k] - lo[k]) / 2, 1e-3), R


def mat_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q.tolist()


def tri_points(V, F, step=0.01):
    out = [V]
    for f in F:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        n = int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step) + 1
        if n <= 1:
            continue
        u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
        m = u + v <= 1
        out.append(a + u[m][:, None] * (b - a) + v[m][:, None] * (c - a))
    return np.concatenate(out)


def box_points(c, h, R, step=0.015):
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        g = [np.linspace(-h[i], h[i], max(2, int(2 * h[i] / step) + 1)) for i in o]
        A, B = np.meshgrid(*g, indexing="ij")
        for s in (-1, 1):
            L = np.zeros((A.size, 3))
            L[:, ax] = s * h[ax]; L[:, o[0]] = A.ravel(); L[:, o[1]] = B.ravel()
            pts.append(L)
    return np.concatenate(pts) @ R.T + c


def past_of(V, F, c, h, R):
    return float(cKDTree(tri_points(V, F)).query(box_points(c, h, R))[0].max())


def clip_hull(V, c, n):
    """the piece's convex hull cut by the plane through c with normal n, the side n points to -> (V, F) of its hull, or None. CAD
    boards are convex; for a non-convex piece this is the hull of the cut part (a box of it is the same either way)."""
    from scipy.spatial import ConvexHull
    try:
        H = ConvexHull(V)
    except Exception:
        return None, None
    P = V[H.vertices]
    d = (V - c) @ n
    pts = [V[d >= 0]]
    E = set()
    for t in H.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            E.add((min(a, b), max(a, b)))
    for a, b in E:
        if (d[a] > 0) != (d[b] > 0) and abs(d[a] - d[b]) > 1e-12:
            pts.append((V[a] + (V[b] - V[a]) * (d[a] / (d[a] - d[b])))[None])
    Q = np.concatenate(pts)
    if len(Q) < 4:
        return None, None
    try:
        Hq = ConvexHull(Q)
    except Exception:
        return None, None
    return Q, Hq.simplices


def fit_split(V, F, depth=4):
    """box(es) of one piece: one box if it reaches at most PAST_TOL past the mesh, else the piece is cut in two (mesh sliced by a plane
    through the box centre, normal to the axis that helps most) and each half is fitted the same way, down to `depth` levels.
    -> [(c, h, R, past)]"""
    c, h, R = fit_box(V)
    past = past_of(V, F, c, h, R)
    if past <= PAST_TOL or depth == 0 or len(F) < 2:
        return [(c, h, R, past)]
    best = None
    for ax in np.argsort(-h)[:3]:
        if h[ax] < 0.01:
            continue
        n = R[:, ax]
        halves = []
        for s in (1, -1):
            Vh, Fh = clip_hull(V, c, s * n)
            if Vh is None:
                break
            ch, hh, Rh = fit_box(Vh)
            halves.append((Vh, Fh, past_of(Vh, Fh, ch, hh, Rh)))
        if len(halves) == 2:
            worst = max(hv[2] for hv in halves)
            if best is None or worst < best[0]:
                best = (worst, halves)
    if best is None or best[0] >= past - 1e-4:
        return [(c, h, R, past)]
    return [b for Vh, Fh, _ in best[1] for b in fit_split(Vh, Fh, depth - 1)]


def load_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V, float), np.array(F, int)


def pieces(V, F):
    """connected pieces (vertices merged at 0.1 mm) -> [(V, F)]"""
    key = np.round(V / 1e-4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    Fm = inv[F]
    n = inv.max() + 1
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for f in Fm:
        r0 = find(f[0])
        for v in f[1:]:
            r = find(v)
            if r != r0:
                parent[r] = r0
    roots = np.array([find(i) for i in range(n)])
    Vm = np.zeros((n, 3))
    Vm[inv] = V
    out = []
    for r in np.unique(roots[Fm[:, 0]]):
        sel = roots[Fm[:, 0]] == r
        Fs = Fm[sel]
        used = np.unique(Fs)
        remap = -np.ones(n, int); remap[used] = np.arange(len(used))
        out.append((Vm[used], remap[Fs]))
    return out


def main():
    hm, out = sys.argv[1], sys.argv[2]
    pdir = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/Projects/loco-manip-apparatus/build/nist")
    os.makedirs(out, exist_ok=True)
    z = np.load(hm)
    g, cls, walk_ok = z["grid"], z["classes"], z["walkable"]
    res, x0n, y0n = float(z["res"]), float(z["x0"]), float(z["y0"])
    nx, ny = g.shape
    G = g[::-1, ::-1] - FLOOR
    CL = cls[::-1, ::-1]; WK = walk_ok[::-1, ::-1]
    x0 = XS - (x0n + (nx - 1) * res); y0 = YS - (y0n + (ny - 1) * res)
    np.savez_compressed(os.path.join(out, "cad_20mm.npz"), grid=G.astype(np.float32), x0=x0, y0=y0, res=res)
    W = G.copy()
    tall = (CL == 2) & (G > TALL_Z)
    W[tall] = 0.0
    np.savez_compressed(os.path.join(out, "cad_20mm_walk.npz"), grid=W.astype(np.float32), x0=x0, y0=y0, res=res)
    print("raster", G.shape, "x0 %.4f y0 %.4f" % (x0, y0), "range %.3f..%.3f" % (G.min(), G.max()), "tall cells set to floor", int(tall.sum()))

    def cell(x, y):
        return (np.clip(np.round((np.asarray(x) - x0) / res).astype(int), 0, nx - 1),
                np.clip(np.round((np.asarray(y) - y0) / res).astype(int), 0, ny - 1))

    parts = json.load(open(os.path.join(pdir, "parts.json")))["parts"]
    solids, walls, report = [], [], dict(unfit_solid=[], unfit_wall=[], skipped=dict(door=0, deck=0, ramp=0, outside=0))
    for p in parts:
        path = "/".join(p["path"])
        if "door_2" in path:
            report["skipped"]["door"] += 1
            continue
        V, F = load_obj(os.path.join(pdir, "parts", p["id"] + ".obj"))
        V = np.stack([XS - V[:, 0], YS - V[:, 1], V[:, 2] - FLOOR], 1)
        F = F[:, ::-1]                                          # the 180 deg turn keeps handedness; winding is irrelevant here
        for k, (Vp, Fp) in enumerate(pieces(V, F)):
            lo, hi = Vp.min(0), Vp.max(0)
            if hi[0] < REGION[0] or lo[0] > REGION[1] or hi[1] < REGION[2] or lo[1] > REGION[3]:
                report["skipped"]["outside"] += 1
                continue
            if hi[2] <= 0.03:
                report["skipped"]["deck"] += 1
                continue
            ramp = lo[0] >= RAMP[0] and hi[0] <= RAMP[1] and lo[1] >= RAMP[2] and hi[1] <= RAMP[3] and hi[2] <= RAMP[4]
            if ramp:
                # sloped top plates stay raster (exact as a height field); the upright side panels under the cells' edges become
                # boxes (their vertical faces are the ramps' steps), cut into pieces until each is within PAST_TOL of the panel
                c0, h0, R0 = fit_box(Vp)
                if not RAMP_PANELS or abs(R0[2, int(np.argmin(h0))]) > 0.5:
                    report["skipped"]["ramp"] += 1
                    continue
            fits = fit_split(Vp, Fp, depth=6 if ramp else 4)
            # stair / landing walk surfaces: the box top is the raster top and walkable over its footprint
            in_sl = lo[0] >= STAIR_LANDING[0] and hi[0] <= STAIR_LANDING[1] and lo[1] >= STAIR_LANDING[2] and hi[1] <= STAIR_LANDING[3]
            walk_top = False
            if in_sl and hi[2] > LOW_TOP:
                xs = np.linspace(lo[0] + 0.01, hi[0] - 0.01, 6); ys = np.linspace(lo[1] + 0.01, hi[1] - 0.01, 6)
                XX, YY = np.meshgrid(xs, ys)
                i, j = cell(XX.ravel(), YY.ravel())
                walk_top = bool(np.mean(WK[i, j] & (np.abs(G[i, j] - hi[2]) < 0.02)) >= 0.5)
            for q, (c, h, R, past) in enumerate(fits):
                rec = dict(center=[round(float(v), 5) for v in c], half=[round(float(v), 5) for v in h], quat=[round(float(v), 7) for v in mat_quat(R)],
                           part=p["id"] + ":%d.%d" % (k, q), name=path[-80:], past_m=round(past, 4))
                if hi[2] <= LOW_TOP or walk_top:
                    if past > PAST_TOL:
                        report["unfit_solid"].append(dict(rec, top=round(float(hi[2]), 3)))
                        continue
                    solids.append(dict(rec, label="cad_solid"))
                else:
                    if past > PAST_TOL:
                        report["unfit_wall"].append(dict(rec, top=round(float(hi[2]), 3)))
                    walls.append(rec)
    walls.append(DOOR_LEAF)
    # the door wall either side of the doorway is a 1 cm panel (x 2.445-2.455) with rails on its far face (x 2.455-2.55) at 0.02,
    # 1.11 and 2.06 m and open recesses between them: filled as one box per side, so the perfect-map scan (eval/seen_map.py: the top
    # rail is not overhead because the middle rail is under it) and the physics agree; a 9 cm recess in a wall nobody walks into.
    for ya, yb in ((-0.002, 0.73), (1.70, 2.44)):
        walls.append(dict(center=[2.4975, (ya + yb) / 2, 1.06], half=[0.0525, (yb - ya) / 2, 1.04], quat=[1.0, 0.0, 0.0, 0.0],
                          part="door wall frame fill", type="door_wall_fill"))
    json.dump(dict(source="organisers' CAD LocoManipulationTestbed.dae (blob 4f7aa99) via loco-manip-apparatus build/nist/parts.json; "
                   "eval/build_ours_v2.py; frame x = %.4f - x_nist, y = %.4f - y_nist, z = z_nist - %.2f" % (XS, YS, FLOOR),
                   tall_z=LOW_TOP, boxes=walls), open(os.path.join(out, "cad_walls.json"), "w"), indent=0)
    json.dump(dict(source="as cad_walls.json; terrain solids (eval/solid_course.py source primitives)", boxes=solids),
              open(os.path.join(out, "cad_solids.json"), "w"), indent=0)
    json.dump(report, open(os.path.join(out, "build_report.json"), "w"), indent=1)
    print("walls %d (unfit %d) | solids %d (unfit, dropped: %d) | skipped %s" % (len(walls), len(report["unfit_wall"]), len(solids),
                                                                              len(report["unfit_solid"]), report["skipped"]))


if __name__ == "__main__":
    main()
