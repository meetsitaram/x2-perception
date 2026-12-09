"""Every obstacle of a course as solid boxes; the physics height field keeps only smooth ground (2026-11-30, late).

User, 2026-11-30: "I don't want to see that issue again anywhere - training, eval, deploy simulation. Make sure we have solid
objects everywhere - obstacles, walls, side rails everything." The training data was converted by
models/acp/code/tools/import_extended_v5.py (SOLID_ALL=1) with tools/solid_prims.py; this module applies the same conversion to
the eval courses (eval/x2.py builds the physics from it) and the deploy-sim scenes (deploy/hiking/sim/make_scene.py):

  source primitives   (boxes drawn into the raster, terrain-park meshes, 4x4 centre lines): solid boxes with their FULL rotation
                      (quaternion as given; meshes by solid_prims.mesh_boxes, cylinders by disc_boxes); their footprint (grown
                      solid_prims.GROW) is cut out of the physics raster and refilled from the cells around it
  raster-only steps   (stairs, platforms, curbs, pits drawn only in the raster): solid_prims.raster_risers (riser boxes along the
                      fitted edge, two passes), then one small box over the upper cell of any face still outside every solid

The scans keep the source raster (what the robot's map sees); only the physics changes. audit() is the rule of config/sim_realism.yaml
solid_obstacles (tools/audit_solid.py): a step of the physics raster (> face_m, >= 2x its same-signed neighbours) not inside a box
(both cells within cover_grow_m) is a failure. fidelity() compares the built surface (physics raster and box tops, boxes with their
full rotation) with the source surface: a tilted part stored without its tilt, a lost or a too-wide obstacle shows there.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np

_TOOLS = pathlib.Path(__file__).resolve().parents[1] / "models" / "acp" / "code" / "tools"
sys.path.insert(0, os.environ.get("ACP_TOOLS_DIR") or str(_TOOLS))
import solid_prims as SP  # noqa: E402

FACE_M, COVER_GROW = 0.04, 0.02               # config/sim_realism.yaml solid_obstacles (checked against it in audit_config())
BEAM_W = 0.089
FID_TOL = 0.03                                # m: built surface vs source surface
CACHE = pathlib.Path(os.environ.get("SOLID_COURSE_CACHE", pathlib.Path(__file__).resolve().parent / "out" / "solid_cache"))
VERSION = "solid_course v3 2026-11-30"


def audit_config():
    """face_m / cover_grow_m from config/sim_realism.yaml (the one source of the rule)"""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "config"))
    import sim_realism as SR
    so = (SR.load()[0].get("solid_obstacles") or {})
    return float(so.get("face_m", FACE_M)), float(so.get("cover_grow_m", COVER_GROW))


def quat_R(q):
    """rotation of a quaternion, normalised first (MuJoCo normalises a geom's quat; an unnormalised one made the cover too big)"""
    q = np.asarray(q, float)
    return SP.quat_R(q / max(float(np.linalg.norm(q)), 1e-12))


def box_list(boxes):
    """dict boxes (center, half, quat) -> [(c, half, R)]"""
    return [(np.asarray(b["center"], float), np.asarray(b["half"], float), quat_R(b["quat"])) for b in boxes]


def cover(xs, ys, boxes, grow):
    """cells (xs[:, None], ys[None]) inside the xy projection of any (c, half, R), grown; boxes prefiltered by their xy extent"""
    m = np.zeros((len(xs), len(ys)), bool)
    if not boxes:
        return m
    C = np.array([b[0] for b in boxes]); H = np.array([b[1] for b in boxes]); R = np.array([b[2] for b in boxes])
    E = np.einsum("nij,nj->ni", np.abs(R[:, :2, :]), H)          # xy half extents of the projection's bounding box
    sel = (C[:, 0] + E[:, 0] + grow >= xs[0]) & (C[:, 0] - E[:, 0] - grow <= xs[-1]) & \
          (C[:, 1] + E[:, 1] + grow >= ys[0]) & (C[:, 1] - E[:, 1] - grow <= ys[-1])
    for k in np.nonzero(sel)[0]:
        c, hh, Rk = C[k], H[k], R[k]
        si = np.abs(xs - c[0]) <= E[k, 0] + grow; sj = np.abs(ys - c[1]) <= E[k, 1] + grow
        if not si.any() or not sj.any():
            continue
        dx = xs[si][:, None] - c[0]; dy = ys[sj][None, :] - c[1]
        ins = np.ones((int(si.sum()), int(sj.sum())), bool)
        for a_ in range(3):
            ax = Rk[:2, a_]; la = float(np.linalg.norm(ax))
            if la < 1e-6:
                continue
            u = ax / la; e = float(np.abs(Rk[:2, :].T @ u) @ hh)
            ins &= np.abs(dx * u[0] + dy * u[1]) <= e + grow
        m[np.ix_(si, sj)] |= ins
    return m


def uncovered_faces(grid, x0, y0, res, boxes, face=None, grow=None):
    """(fx, fy) step faces of the physics raster not inside a box (the audit rule); boxes [(c, half, R)]"""
    if face is None or grow is None:
        f_, g_ = audit_config()
        face = f_ if face is None else face; grow = g_ if grow is None else grow
    fx, fy = SP.step_faces(np.asarray(grid, float), face)
    if not fx.any() and not fy.any():
        return fx, fy
    xs = x0 + res * np.arange(grid.shape[0]); ys = y0 + res * np.arange(grid.shape[1])
    cv = cover(xs, ys, boxes, grow)
    return fx & ~(cv[1:] & cv[:-1]), fy & ~(cv[:, 1:] & cv[:, :-1])


def audit(grid, x0, y0, res, boxes):
    """number of height-field steps outside every box (0 = passes)"""
    fx, fy = uncovered_faces(grid, x0, y0, res, boxes)
    return int(fx.sum() + fy.sum())


def top_surface(xs, ys, boxes):
    """highest point of any box (c, half, R; full rotation) over each cell centre; -inf where none"""
    top = np.full((len(xs), len(ys)), -np.inf)
    for c, hh, R in boxes:
        e = np.abs(R[:2, :]) @ hh
        si = np.abs(xs - c[0]) <= e[0]; sj = np.abs(ys - c[1]) <= e[1]
        if not si.any() or not sj.any():
            continue
        dx = xs[si][:, None] - c[0]; dy = ys[sj][None, :] - c[1]
        lo = np.full(dx.shape[:1] + dy.shape[1:], -np.inf); hi = np.full_like(lo, np.inf)
        for k in range(3):
            r = R[:, k]; s = dx * r[0] + dy * r[1]                 # r . (p - c) = s + r_z (z - c_z) in [-h, h]
            if abs(r[2]) < 1e-9:
                ok = np.abs(s) <= hh[k]
                lo = np.where(ok, lo, np.inf)
                continue
            a = (-hh[k] - s) / r[2]; b = (hh[k] - s) / r[2]
            lo = np.maximum(lo, np.minimum(a, b)); hi = np.minimum(hi, np.maximum(a, b))
        t = np.where(hi >= lo, hi + c[2], -np.inf)
        sub = top[np.ix_(si, sj)]; top[np.ix_(si, sj)] = np.maximum(sub, t)
    return top


def fidelity(src_grid, phys_grid, x0, y0, res, src_boxes, built_boxes, tol=FID_TOL):
    """cells where the built surface (physics raster, box tops) is more than tol from the source surface (source raster, the boxes
    the source already had as collision geometry), away from the source's own steps (a stamped raster edge vs an exact box edge
    differs by one cell). A part stored without its tilt, lost, or grown shows here. -> (cells, share of compared cells)"""
    xs = x0 + res * np.arange(src_grid.shape[0]); ys = y0 + res * np.arange(src_grid.shape[1])
    ref = np.maximum(src_grid, top_surface(xs, ys, src_boxes))
    got = np.maximum(phys_grid, top_surface(xs, ys, built_boxes))
    fx, fy = SP.step_faces(ref, 0.015, ratio=1.0)
    edge = np.zeros(ref.shape, bool)
    edge[1:] |= fx; edge[:-1] |= fx; edge[:, 1:] |= fy; edge[:, :-1] |= fy
    from scipy.ndimage import binary_dilation
    edge = binary_dilation(edge, iterations=3)                   # 6 cm: stamped edges, riser fits (TOL 2.5 cm)
    bad = (np.abs(got - ref) > tol) & ~edge
    return int(bad.sum()), float(bad.sum()) / max(int((~edge).sum()), 1)


def beam_box(bm, grid, x0, y0, res, width=BEAM_W):
    """a 4x4 drawn into the raster along its centre line (a, b): a box with its top at the raster's top along the line"""
    a = np.asarray(bm["a"], float); b = np.asarray(bm["b"], float)
    c, L = (a + b) / 2, float(np.linalg.norm(b - a))
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    nx, ny = grid.shape
    pts = a + (b - a) * np.linspace(0, 1, max(2, int(L / res) + 1))[:, None]
    ii = np.clip(np.round((pts[:, 0] - x0) / res).astype(int), 0, nx - 1); jj = np.clip(np.round((pts[:, 1] - y0) / res).astype(int), 0, ny - 1)
    top = float(bm.get("top") or np.max([grid[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].max() for i, j in zip(ii, jj)]))
    n = np.array([-math.sin(ang), math.cos(ang)])
    ring = np.array([c + n * s + (b - a) * t for s in (-0.25, 0.25) for t in np.linspace(-0.4, 0.4, 5)])
    ri = np.clip(np.round((ring[:, 0] - x0) / res).astype(int), 0, nx - 1); rj = np.clip(np.round((ring[:, 1] - y0) / res).astype(int), 0, ny - 1)
    floor = float(np.percentile(grid[ri, rj], 10))
    zb = min(floor, top - 0.02) - 0.05
    return dict(center=[float(c[0]), float(c[1]), (top + zb) / 2], half=[L / 2, width / 2, (top - zb) / 2],
                quat=[math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)], label="beam")


def mesh_prims(verts, label, stats, in_raster=True, ground=None):
    """solid boxes of one source mesh (solid_prims); [] for gravel-sized ones (they stay a raster bump below the audit's face)"""
    v = np.asarray(verts, float)
    g = v[:, 2].min() if ground is None else max(v[:, 2].min(), ground)
    if float(v[:, 2].max() - g) < SP.MIN_SOLID_H:
        return []
    mb = SP.mesh_boxes(v, label, stats)
    if mb is None:
        if in_raster:
            return []                                           # a lean wedge: its sloped top stays raster, its faces get risers
        lm, SP.LEAN_MAX = SP.LEAN_MAX, 9.0
        try:
            mb = SP.mesh_boxes(v, "", stats)
        finally:
            SP.LEAN_MAX = lm
    return mb


def _trim_riser(b, g, x0, y0, res, st):
    """a riser box reaches solid_prims.RISER_W (16 cm) into the upper surface; on a narrower raised strip (a 4x4, a curb, a rail
    drawn in the raster) that would widen the obstacle onto the floor beyond it. Its depth is cut to the strip's width, measured
    along the box's normal from its outer face at 5 points along the edge (the narrowest)."""
    R = quat_R(b["quat"]); u, n = R[:, 0], R[:, 1]
    c = np.asarray(b["center"], float); hu, hw = b["half"][0], b["half"][1]
    nx, ny = g.shape
    at = lambda P: g[np.clip(np.round((P[..., 0] - x0) / res).astype(int), 0, nx - 1), np.clip(np.round((P[..., 1] - y0) / res).astype(int), 0, ny - 1)]
    n2 = n[:2] / max(np.linalg.norm(n[:2]), 1e-9); u2 = u[:2] / max(np.linalg.norm(u[:2]), 1e-9)
    edge = c[:2] - n2 * hw
    ws = []
    for s in np.linspace(-0.6, 0.6, 5) * max(hu - 0.03, 0.0):
        p = edge + u2 * s
        hi, lo = float(at(p + n2 * 0.03)), float(at(p - n2 * 0.03))
        if hi - lo < 0.02:
            continue
        t = np.arange(0.01, 2 * hw + 1e-9, res / 2)
        up = at(p[None] + n2[None] * t[:, None]) > (hi + lo) / 2
        k = np.argmin(up) if not up.all() else len(t)
        ws.append(float(t[k - 1] + res / 2) if k > 0 else res)
    if ws and min(ws) < 2 * hw - 1e-6:
        w = max(min(ws), res)
        b = dict(b, center=(c - n * (hw - w / 2)).tolist(), half=[hu, w / 2, b["half"][2]])
        st["risers trimmed to a narrow strip"] = st.get("risers trimmed to a narrow strip", 0) + 1
    return b


# ---- slope-following riser tops (2026-12-04, course version ours_v3) -----------------------------------------------------------
SLOPE_TOL, SLOPE_KEEP, SLOPE_PIECE = 0.02, 0.01, 0.03    # gate tolerance; a riser top this far over the source is rebuilt; piece size
SLOPE_LO, SLOPE_HI, SLOPE_SHARE = 5.0, 40.0, 0.01         # sloped walkable cells (deg); share of them allowed over SLOPE_TOL (edges)
SLOPE_TOPS_VERSION = "slope_tops v1 2026-12-04"


def _slope_tops(new, src, x0, y0, res, st):
    """riser boxes whose top stands over the source surface on the upper side (a flat or edge-tilted top under a ramp face: up to
    16 cm x tan 15 deg = 4.3 cm, docs/findings/RENDER_REVIEW_C_APP_20261203.md) are cut into pieces of SLOPE_PIECE along the edge
    (and across it, if the excess changes across) and each piece's top is lowered to the source surface under it (by its least excess, so never under a source cell).
    Footprints, rotations and bottoms are unchanged, so the solid audit, the riser reach and the faces are as before."""
    nx, ny = src.shape
    xs = x0 + res * np.arange(nx); ys = y0 + res * np.arange(ny)
    out = []
    for b in new:
        if b.get("label") != "riser":
            out.append(b); continue
        c = np.asarray(b["center"], float); hh = np.asarray(b["half"], float); R = quat_R(b["quat"])
        if abs(R[2, 1]) > 1e-6 or R[2, 2] < 0.5 or hh[1] < 0.04:      # depth axis must be horizontal; narrow strips have no upper side
            out.append(b); continue
        e = np.abs(R[:2, :]) @ hh + 0.08
        si = np.nonzero(np.abs(xs - c[0]) <= e[0])[0]; sj = np.nonzero(np.abs(ys - c[1]) <= e[1])[0]
        if not len(si) or not len(sj):
            out.append(b); continue
        X, Y = xs[si], ys[sj]; S = src[np.ix_(si, sj)]
        n2 = R[:2, 1] / np.linalg.norm(R[:2, 1]); u2 = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
        yl = (X[:, None] - c[0]) * n2[0] + (Y[None] - c[1]) * n2[1]; sl = (X[:, None] - c[0]) * u2[0] + (Y[None] - c[1]) * u2[1]
        hu = hh[0] * np.linalg.norm(R[:2, 0])
        band = lambda lo, hi: S[(yl > lo) & (yl < hi) & (np.abs(sl) < hu)]
        a_, b_ = band(hh[1], hh[1] + 0.06), band(-hh[1] - 0.06, -hh[1])
        if not a_.size or not b_.size or abs(a_.mean() - b_.mean()) < 0.02:
            out.append(b); continue
        sgn = 1.0 if a_.mean() < b_.mean() else -1.0            # the lower side is at sgn * +y
        tt = hh[1] - sgn * yl                                     # distance into the upper side from the outer face
        top = top_surface(X, Y, [(c, hh, R)])
        ok = np.isfinite(top) & (tt >= 0.03)
        if not ok.any():
            out.append(b); continue
        ex = np.where(ok, top - S, np.nan)
        if np.nanmax(ex) <= SLOPE_KEEP:
            out.append(b); continue
        kx = max(1, int(math.ceil(2 * hu / SLOPE_PIECE)))
        ky = max(1, int(math.ceil(2 * hh[1] / SLOPE_PIECE)))
        bands = [np.nanmedian(ex[ok & (tt >= 2 * hh[1] * k / ky) & (tt < 2 * hh[1] * (k + 1) / ky)]) for k in range(ky)
                 if (ok & (tt >= 2 * hh[1] * k / ky) & (tt < 2 * hh[1] * (k + 1) / ky)).any()]
        if len(bands) < 2 or max(bands) - min(bands) <= SLOPE_KEEP:
            ky = 1
        low = np.full((kx, ky), np.nan); subs = {}
        for i in range(kx):
            for j in range(ky):
                cl = np.array([-hh[0] + 2 * hh[0] * (i + 0.5) / kx, -hh[1] + 2 * hh[1] * (j + 0.5) / ky, 0.0])
                sc_, sh_ = c + R @ cl, np.array([hh[0] / kx, hh[1] / ky, hh[2]])
                subs[i, j] = (sc_, sh_)
                m = np.isfinite(top_surface(X, Y, [(sc_, sh_, R)])) & ok
                if m.any():
                    low[i, j] = max(float(np.nanmin(ex[m])), 0.0)   # the least excess: never under a source cell (no hole where a
                    #                                                 piece straddles two surfaces; the median dug 8-10 cm there)
        have = np.argwhere(np.isfinite(low))
        if not len(have):
            out.append(b); continue
        for i in range(kx):
            for j in range(ky):
                if not np.isfinite(low[i, j]):                   # a piece with no upper cell of its own (the outer 3 cm): its neighbour's
                    k = have[np.argmin(np.abs(have[:, 0] - i) * 10 + np.abs(have[:, 1] - j))]
                    low[i, j] = low[k[0], k[1]]
                sc_, sh_ = subs[i, j]
                dz = low[i, j] * R[2, 2] / 2                     # vertical lowering -> along the box's own up axis
                if sh_[2] - dz < 2e-3:
                    continue                                      # nothing left of it above its bottom
                out.append(dict(b, center=(sc_ - R[:, 2] * dz).tolist(), half=[float(sh_[0]), float(sh_[1]), float(sh_[2] - dz)]))
        st["risers rebuilt to follow a slope"] = st.get("risers rebuilt to follow a slope", 0) + 1
    return out


def slope_report(app, lo=SLOPE_LO, hi=SLOPE_HI, tol=SLOPE_TOL, walk_top=None):
    """sloped walkable cells of the course's source raster (slope lo..hi deg, eroded one cell so only face interiors count, and not
    under a wall box) and how many of them have |physics - source| > tol, physics = max(physics raster, solid box tops with their
    full rotation). -> dict(cells, over, share, max_over, max_under)"""
    from scipy.ndimage import binary_erosion
    ensure(app)
    # prebuilt courses (ours_v4 = NIST r3): app.grid is the built surface, so the check is against the CAD design raster
    src = np.asarray(getattr(app, "design_grid", None) if getattr(app, "design_grid", None) is not None else app.grid, float)
    xs = app.x0 + app.res * np.arange(src.shape[0]); ys = app.y0 + app.res * np.arange(src.shape[1])
    gx, gy = np.gradient(src, app.res); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    m = binary_erosion((sl > lo) & (sl < hi), iterations=1)
    walls = box_list([b for b in app.boxes if not b.get("mass")])
    if walls:
        m &= ~cover(xs, ys, walls, 0.0)
    prims = getattr(app, "src_prims", None) or []               # CAD solids (4x4s, treads, station parts) stand on the raster: not slope
    if prims:
        m &= ~cover(xs, ys, box_list(prims), 0.0)
    if getattr(app, "dir", None) is not None and pathlib.Path(app.dir).name == "ours":
        import phys_floor as PF                                   # the brace wedge the physics removes on purpose (ensure())
        for bx0, bx1, by0, by1 in PF.BRACE_FIX:
            m &= ~((xs[:, None] >= bx0 - 0.04) & (xs[:, None] <= bx1 + 0.04) & (ys[None] >= by0 - 0.04) & (ys[None] <= by1 + 0.04))
    if walk_top is not None:
        m &= src < walk_top
    built = np.maximum(np.asarray(app.phys_grid, float), top_surface(xs, ys, box_list(app.solid_boxes)))
    d = (built - src)[m]
    over = int((np.abs(d) > tol).sum())
    return dict(cells=int(m.sum()), over=over, share=(over / max(int(m.sum()), 1)), above=int((d > tol).sum()), below=int((d < -tol).sum()),
                max_over=float(d.max()) if d.size else 0.0, max_under=float(-d.min()) if d.size else 0.0, tol=tol)


def slope_gate(app, share=SLOPE_SHARE):
    """(passes, report): at most `share` of the sloped walkable cells more than SLOPE_TOL from the source (the edge share)"""
    r = slope_report(app)
    return r["share"] <= share, r


def solidify(grid, x0, y0, res, boxes=(), prims=(), beams=(), stats=None, slope_tops=False):
    """grid [ix, iy] (cell i at x0 + res i), boxes: collision boxes already there (dicts; kept, they hide faces), prims: source
    primitives drawn in the raster [(c, half, quat)] or dicts (+ label), beams: 4x4 centre lines drawn in the raster.
    -> (physics grid, new boxes [dict center, half, quat, label]) ; every new box keeps its full rotation.
    slope_tops (default off = the build of 2026-11-30, unchanged for existing callers): riser tops follow a sloped upper surface
    (_slope_tops; eval course ours_v3, 2026-12-04)."""
    st = stats if stats is not None else {}
    g = np.asarray(grid, float).copy()
    nx, ny = g.shape
    XX, YY = np.meshgrid(x0 + res * np.arange(nx), y0 + res * np.arange(ny), indexing="ij")
    new = []
    for p in prims:
        if isinstance(p, dict):
            new.append(dict(p, center=[float(v) for v in p["center"]], half=[abs(float(v)) for v in p["half"]],
                            quat=[float(v) for v in p["quat"]], label=p.get("label", "solid")))     # other keys kept (src, mat)
        else:
            new.append(dict(center=[float(v) for v in p[0]], half=[abs(float(v)) for v in p[1]], quat=[float(v) for v in p[2]], label="solid"))
    for bm in beams:
        new.append(beam_box(bm, g, x0, y0, res))
    if new:
        tup = [(b["center"], b["half"], b["quat"]) for b in new]
        cut, top = SP.footprint(XX, YY, tup, tops=True)
        cut &= g <= top + 0.03                                  # raster above every solid over it is raster-only: kept for the risers
        g = SP.refill(g, cut)
    keep = [(b["center"], b["half"], b["quat"]) for b in list(boxes) + new if not b.get("mass")]
    # raster-only steps -> riser boxes (local frame: solid_prims' raster has one origin for x and y, cell i at origin + res (i + .5))
    ox, oy = x0 - res / 2, y0 - res / 2
    for _pass in range(2):
        tup = keep + [(b["center"], b["half"], b["quat"]) for b in new if b.get("label") == "riser"]
        cov = SP.footprint(XX, YY, tup, grow=0.0) if tup else None
        g_src = SP.deantialias(g.astype(np.float64))
        rp, g = SP.raster_risers(g.astype(np.float64), res=res, origin=0.0, stats=st, covered=cov)
        for c, hh, q in rp:
            b = dict(center=[c[0] + ox, c[1] + oy, c[2]], half=list(hh), quat=list(q), label="riser")
            new.append(_trim_riser(b, g_src, x0, y0, res, st))
    if slope_tops:
        new = _slope_tops(new, np.asarray(grid, float), x0, y0, res, st)
    # last resort: a face still outside every solid gets a box over its upper cell (the ramp to the lower cell inside it)
    allb = box_list([b for b in list(boxes) if not b.get("mass")] + new)
    fx, fy = uncovered_faces(g, x0, y0, res, allb)
    cells = {(i + int(g[i + 1, j] > g[i, j]), j) for i, j in zip(*np.nonzero(fx))} | \
            {(i, j + int(g[i, j + 1] > g[i, j])) for i, j in zip(*np.nonzero(fy))}
    for i, j in sorted(cells):
        zt = float(g[i, j]); zb = float(min(g[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].min(), zt - 0.04)) - 0.05
        new.append(dict(center=[x0 + res * i, y0 + res * j, (zt + zb) / 2], half=[0.75 * res, 0.75 * res, (zt - zb) / 2],
                        quat=[1.0, 0.0, 0.0, 0.0], label="cell"))
    for b in new:                                               # a flat source part (a 0-thick slab) still needs a positive size
        b["half"] = [max(float(v), 1e-3) for v in b["half"]]
    st["cell boxes"] = st.get("cell boxes", 0) + len(cells)
    st["solid boxes"] = st.get("solid boxes", 0) + len(new)
    return g, new


# ---- eval courses (eval/apparatus.Apparatus, eval/ladder.Course) ---------------------------------------------------------------
def _key(app):
    h = hashlib.sha256(VERSION.encode())
    h.update(np.ascontiguousarray(app.grid, np.float64).tobytes()); h.update(json.dumps([app.x0, app.y0, app.res]).encode())
    h.update(json.dumps([[b["center"], b["half"], b["quat"], bool(b.get("mass"))] for b in app.boxes], default=float).encode())
    h.update(json.dumps(_beams_of(app), default=float).encode())
    h.update(json.dumps([[list(map(float, p["center"])), list(map(float, p["half"])), list(map(float, p["quat"]))] for p in (getattr(app, "src_prims", None) or [])]).encode())
    for f in (SP.__file__, __file__):
        h.update(pathlib.Path(f).read_bytes())
    if getattr(app, "slope_tops", False):
        h.update(SLOPE_TOPS_VERSION.encode())
    return h.hexdigest()[:20]


def _beams_of(app):
    """4x4 centre lines drawn in the raster: apparatus route 'beams', ladder 'beam_lines' that are not already boxes"""
    r = getattr(app, "route", {}) or {}
    if getattr(app, "src_prims", None) is not None:             # tile courses: the in-raster beams come as source boxes
        return []
    lines = r.get("beam_lines") if r.get("beam_lines") is not None else r.get("beams")
    return [dict(a=b["a"], b=b["b"], top=b.get("top")) for b in (lines or []) if not b.get("slanted")]


def ensure(app):
    """app.phys_grid and app.solid_boxes (cached under eval/out/solid_cache by the course's content); app.grid is left as the scan"""
    if app is None or getattr(app, "phys_grid", None) is not None:
        return app
    k = _key(app)
    slope = bool(getattr(app, "slope_tops", False))            # Apparatus("ours_v3"): riser tops follow slopes; its own cache folder
    p = (CACHE / "slope_tops" if slope else CACHE) / ("%s.npz" % k)
    if p.exists():
        z = np.load(p)
        app.phys_grid = z["grid"]; app.solid_boxes = json.loads(str(z["boxes"])); app.solid_stats = json.loads(str(z["stats"]))
        return app
    st = {}
    src = app.grid
    if getattr(app, "dir", None) is not None and getattr(app, "name", "") == "ours":
        # our apparatus: a diagonal brace rasterised as a solid wedge, open in reality (eval/phys_floor.py BRACE_FIX, 2026-11-12)
        import phys_floor as PF
        src = app.grid.astype(float).copy()
        XX, YY = np.meshgrid(app.x0 + app.res * np.arange(app.nx), app.y0 + app.res * np.arange(app.ny), indexing="ij")
        for bx0, bx1, by0, by1 in PF.BRACE_FIX:
            mk = (XX >= bx0) & (XX <= bx1) & (YY >= by0) & (YY <= by1)
            if mk.any():
                src[mk] = PF._ring_median(src, mk, XX, YY, bx0, bx1, by0, by1)
                st["brace wedge cells set to the floor"] = int(mk.sum())
    g, new = solidify(src, app.x0, app.y0, app.res, app.boxes, getattr(app, "src_prims", None) or [], _beams_of(app), st,
                      slope_tops=slope)
    app.phys_grid, app.solid_boxes, app.solid_stats = g, new, st
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp%d_%s.npz" % (os.getpid(), os.urandom(4).hex())      # containers share pid 1
    np.savez_compressed(tmp, grid=g, boxes=json.dumps(new), stats=json.dumps(st, default=float))
    os.replace(tmp, p)
    return app


def course_report(app):
    """(uncovered faces, fidelity cells, fidelity share, solid boxes) of a course after ensure()"""
    ensure(app)
    allb = box_list([b for b in app.boxes if not b.get("mass")] + app.solid_boxes)
    n = audit(app.phys_grid, app.x0, app.y0, app.res, allb)
    fb, fs = fidelity(app.grid, app.phys_grid, app.x0, app.y0, app.res, box_list([b for b in app.boxes if not b.get("mass")]),
                      allb)
    return n, fb, fs, len(app.solid_boxes)


def seal_seams(grid, x0, y0, res, boxes, block=100, margin=20, stats=None):
    """steps the paste of courses side by side makes (a stepping-stone pit's rim against the next tile, a lane's edge): the
    canvas's uncovered faces, block by block (block cells, with a margin of context), get riser boxes (solidify), then one box per
    face still left. grid is changed in place; -> new boxes (riser / cell)"""
    st = stats if stats is not None else {}
    allb = box_list([b for b in boxes if not b.get("mass")])
    fx, fy = uncovered_faces(grid, x0, y0, res, allb)
    hit = np.zeros(grid.shape, bool)
    hit[:-1] |= fx; hit[1:] |= fx; hit[:, :-1] |= fy; hit[:, 1:] |= fy
    nx, ny = grid.shape
    out = []
    for bi in range(0, nx, block):
        for bj in range(0, ny, block):
            if not hit[bi:bi + block, bj:bj + block].any():
                continue
            i0, j0 = max(bi - margin, 0), max(bj - margin, 0)
            i1, j1 = min(bi + block + margin, nx), min(bj + block + margin, ny)
            sx0, sy0 = x0 + res * i0, y0 + res * j0
            near = [b for b in boxes if not b.get("mass") and sx0 - 1.0 <= b["center"][0] <= x0 + res * i1 + 1.0
                    and sy0 - 1.0 <= b["center"][1] <= y0 + res * j1 + 1.0]
            sub_st = {}
            g, new = solidify(grid[i0:i1, j0:j1], sx0, sy0, res, boxes=near, stats=sub_st)
            ii, jj = slice(bi - i0, min(bi + block, nx) - i0), slice(bj - j0, min(bj + block, ny) - j0)
            grid[bi:bi + block, bj:bj + block] = g[ii, jj]
            xa, xb = x0 + res * (bi - 0.5), x0 + res * (min(bi + block, nx) - 0.5)
            ya, yb = y0 + res * (bj - 0.5), y0 + res * (min(bj + block, ny) - 0.5)
            for b in new:                                   # this block's pieces (the margin's belong to the next block)
                if b["label"] == "riser" or (xa <= b["center"][0] < xb and ya <= b["center"][1] < yb):
                    out.append(b)
            st["seam blocks"] = st.get("seam blocks", 0) + 1
    allb = box_list([b for b in boxes if not b.get("mass")] + out)       # last resort over the whole canvas
    fx, fy = uncovered_faces(grid, x0, y0, res, allb)
    cells = {(i + int(grid[i + 1, j] > grid[i, j]), j) for i, j in zip(*np.nonzero(fx))} | \
            {(i, j + int(grid[i, j + 1] > grid[i, j])) for i, j in zip(*np.nonzero(fy))}
    for i, j in sorted(cells):
        zt = float(grid[i, j]); zb = float(min(grid[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].min(), zt - 0.04)) - 0.05
        out.append(dict(center=[x0 + res * i, y0 + res * j, (zt + zb) / 2], half=[0.75 * res, 0.75 * res, (zt - zb) / 2],
                        quat=[1.0, 0.0, 0.0, 0.0], label="cell"))
    st["seam boxes"] = len(out)
    return out
