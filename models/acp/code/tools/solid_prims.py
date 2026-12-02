"""Every obstacle of a terrain-park tile as solid boxes; the physics raster keeps only smooth ground (2026-11-30).

User, 2026-11-30, after a harvest render showed stair nosings as a zigzag of 4 cm raster steps: "we dont want any sim artifacts",
"fix it". Until then import_extended_v5.stamp_tile made solid boxes of the tile's boxes but (a) flattened the physics raster under an
in-raster box only where the raster height equalled the box top within 3 cm, so the edge cells of rotated treads stayed raster
columns (the zigzag), and (b) put meshes (wedges, paving slabs, ring-sector steps, cylinders, rocks, plants) into the physics raster
as height columns or AABB blocks. Here:

  boxes        -> the box itself (centre, half extents, quaternion), as before
  box_shape 1  -> a cylinder: union of K boxes about its axis (radius error < 2.5 % / 8 boxes, < 8 % / 4 boxes)
  convex mesh whose non-vertical faces are planar rectangles (wedges, ramps, slabs, tilted slabs, boxes)
               -> one box per top face: the face is the box's top, the box reaches below the mesh bottom. Exact above ground for
                  roof wedges (ridge) and for faces whose sloping edges meet vertical faces; where a face's upper horizontal edge
                  meets a vertical face, the box face there leans by the slope angle: overhang = height x tan(slope), reported
  16-gon prisms (cylinders, tyres, poles) -> union of K boxes about the prism axis
  icospheres (rocks, plants) -> up to 3 layers of a K-box disc following the ellipsoid
  ring sectors (curved steps) -> one box per piece of arc with <= 1 cm sagitta
  anything else -> its oriented bounding box (counted as "obb_fallback" in the stats)

Small things below MIN_SOLID_H (3 cm: gravel-sized rocks) stay in the physics raster: their raster face is below the solid audit's
4 cm threshold. Every other footprint (grown GROW) is cut out of the physics raster and refilled from the ground around it, so a
solid and a raster column never double up and no raster face is left at a solid's edge.
"""
import math
import numpy as np

MIN_SOLID_H = 0.03
SOLID_WEDGE = __import__("os").environ.get("SOLID_WEDGE", "1") == "1"   # 2026-11-30: sloped extruded meshes -> _profile_solid
LEAN_MAX = 0.01       # a converted mesh's box face may lean out at most this far past a vertical mesh face
GROW = 0.03            # footprint growth when cutting the physics raster (a 2 cm cell partly under a box carries its height)


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_quat(R):
    """rotation matrix -> quaternion wxyz"""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); return (q / np.linalg.norm(q)).tolist()


def _frame(axes):
    """columns = box axes (right-handed)"""
    R = np.stack(axes, 1)
    if np.linalg.det(R) < 0:
        R[:, 1] = -R[:, 1]
    return R


def box(c, half, R):
    return (np.asarray(c, float).tolist(), np.abs(np.asarray(half, float)).tolist(), R_quat(R))


def disc_boxes(c, axis, r, half_len, K):
    """union of K boxes about `axis` (unit) through c: rectangle k rotated k*pi/K, half sizes (r cos(pi/2K), r sin(pi/2K))"""
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    e1 = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    b = math.pi / (2 * K); out = []
    for k in range(K):
        ph = k * math.pi / K
        u = math.cos(ph) * e1 + math.sin(ph) * e2; v = np.cross(a, u)
        out.append(box(c, (r * math.cos(b), r * math.sin(b), half_len), _frame([u, v, a])))
    return out


def _planar_faces(v):
    """convex hull of v -> list of (unit normal, offset, vertex indices) of its merged planar faces"""
    from scipy.spatial import ConvexHull
    h = ConvexHull(v)
    faces = []
    for eq in h.equations:
        n, d = eq[:3], eq[3]
        for f in faces:
            if np.dot(f[0], n) > 0.9999 and abs(f[1] - d) < 1e-4:
                break
        else:
            on = np.where(np.abs(v @ n + d) < 1e-4)[0]
            faces.append((n, d, on))
    return faces


def _rect_in_plane(P, n):
    """oriented min-area rectangle of points P lying in the plane with normal n: (centre, u, v, hu, hv, area ratio hull/rect)"""
    from scipy.spatial import ConvexHull
    if abs(n[2]) < 0.999:
        v0 = np.cross(n, [0, 0, 1.0]); v0 /= np.linalg.norm(v0)       # horizontal in-plane axis
    else:
        v0 = np.array([1.0, 0, 0])
    u0 = np.cross(v0, n)
    q = np.stack([(P - P.mean(0)) @ u0, (P - P.mean(0)) @ v0], 1)
    try:
        hull = ConvexHull(q); hq = q[hull.vertices]; harea = hull.volume
    except Exception:
        return None
    best = None
    cands = [0.0] if abs(n[2]) < 0.999 else [math.atan2(*(hq[(k + 1) % len(hq)] - hq[k])[::-1]) for k in range(len(hq))]
    for ang in cands:                                        # tilted faces keep the horizontal axis (side faces stay vertical)
        ca, sa = math.cos(ang), math.sin(ang)
        a1 = hq @ [ca, sa]; a2 = hq @ [-sa, ca]
        area = (a1.max() - a1.min()) * (a2.max() - a2.min())
        if best is None or area < best[0]:
            best = (area, ang, a1.min(), a1.max(), a2.min(), a2.max())
    area, ang, l1, h1, l2, h2 = best
    ca, sa = math.cos(ang), math.sin(ang)
    u = ca * u0 + sa * v0; v = -sa * u0 + ca * v0
    c = P.mean(0) + u * (l1 + h1) / 2 + v * (l2 + h2) / 2
    return c, u, v, (h1 - l1) / 2, (h2 - l2) / 2, harea / max(area, 1e-12)


def mesh_boxes(v, label, stats):
    """solid boxes of one mesh (vertices in tile coordinates)"""
    v = np.asarray(v, float); zmin, zmax = v[:, 2].min(), v[:, 2].max()
    n = len(v)
    if n == 112:                                             # ring sector (curved step): two arcs of 28 points, bottom and top
        return _ring_sector(v, stats)
    if n in (42, 162):                                       # icosphere: rock, plant
        return _ellipsoid(v, stats)
    if n == 34:                                              # 16-gon prism (cylinder, tyre, pole): caps of 16 + 2 centres
        return _ngon_prism(v, stats)
    try:
        faces = _planar_faces(v)
    except Exception:
        faces = []
    tops = [f for f in faces if f[0][2] > 0.02]
    sides_ok = all(abs(f[0][2]) < 0.02 or f[0][2] < -0.999 or f[0][2] > 0.02 for f in faces) and \
        not any(-0.999 <= f[0][2] <= -0.02 for f in faces)     # no undersides other than the flat bottom
    out, ok = [], bool(tops) and sides_ok
    if SOLID_WEDGE and ok and any(f[0][2] < math.cos(math.radians(1.0)) for f in tops):
        pb = _profile_solid(v, tops, zmin, stats)          # extruded sloped shapes (wedges, ramps, trapezoids): exact, no lean
        if pb:
            return pb
    for nrm, d, idx in tops:
        r = _rect_in_plane(v[idx], nrm)
        if r is None or r[5] < 0.97:
            ok = False; break
        c, u, vv, hu, hv, _ = r
        tz = float(max(v[idx][:, 2]) - zmin) / nrm[2] + 0.05      # thick enough to reach below the mesh bottom under the face
        R = _frame([u, vv, nrm])
        out.append(box(c - nrm * tz / 2, (hu, hv, tz / 2), R))
        # lean of the box faces normal to u where the face's upper edge meets a vertical mesh face (not a ridge)
        # a top face whose upper horizontal edge meets a vertical face (a right wedge's back): the box face there leans out by
        # height x tan(slope). Over LEAN_MAX the mesh is not converted: it stays in the raster (its sloped top is exact there) and
        # its vertical faces get riser boxes (raster_risers)
        slope = math.acos(min(1.0, nrm[2]))
        up = v[idx][:, 2].max(); hi = v[np.abs(v[:, 2] - up) < 1e-4]
        vertical_below = any(np.min(np.linalg.norm(v[:, :2] - p[:2], axis=1) + np.where(v[:, 2] < up - 1e-3, 0, 9)) < 1e-3 for p in hi)
        if vertical_below and slope > 1e-3:
            lean = (up - zmin) * math.tan(slope)
            stats["max_lean_m"] = max(stats.get("max_lean_m", 0.0), lean)
            if lean > LEAN_MAX:
                if SOLID_WEDGE:
                    wb = _profile_solid(v, tops, zmin, stats)
                    if wb:
                        return wb
                stats["left in raster (lean)"] = stats.get("left in raster (lean)", 0) + 1
                return None
    if ok:
        stats["convex_faces"] = stats.get("convex_faces", 0) + 1
        return out
    stats["obb_fallback"] = stats.get("obb_fallback", 0) + 1
    return [_obb(v)]




def _profile_solid(v, tops, zmin, stats):
    """An extruded convex shape (right wedge, ramp with a plateau: every top face's normal in one vertical plane) as solid boxes with
    no lean (2026-11-30; user: "EVERY object ... is solid collision geometry"; before, these stayed in the raster with riser boxes).
    Per sloped top face: a slab of thickness ts under it, shortened at its high end by ts tan(slope) so its lower corner stays inside
    the shape's footprint; a vertical column at that end up to the face's high edge (ts sin(slope) + 5 mm wide); columns under the
    slab, each at most ts / sin(slope) long with the top at the slab's underside at the column's high end (inside the shape and
    overlapping the slab: no void). Per flat top face: one box from the floor. Footprint across the slope from the vertices."""
    sl = [(n, idx) for n, d, idx in tops if math.acos(min(1.0, n[2])) > math.radians(1.0)]
    if not sl:
        return None
    n0 = max(sl, key=lambda f: math.acos(min(1.0, f[0][2])))[0]
    hz = np.array([n0[0], n0[1]]); nh = float(np.linalg.norm(hz))
    E = np.array([-hz[0] / nh, -hz[1] / nh, 0.0]); Z = np.array([0.0, 0.0, 1.0]); W = np.cross(Z, E)
    for n, d, idx in tops:                                       # extruded along W: no top normal has a W component
        if abs(float(np.dot(n, W))) > 0.02:
            return None
    wv = v @ W
    w0, w1 = float(wv.min()), float(wv.max())
    if np.any((np.abs(wv - w0) > 0.01) & (np.abs(wv - w1) > 0.01)):
        return None                                              # not a straight extrusion (no rectangular footprint)
    wc, wh = (w0 + w1) / 2, (w1 - w0) / 2
    P = lambda e, w, z: e * E + w * W + z * Z
    out = []
    for n, d, idx in tops:
        fv = v[idx]; fe = fv @ E
        fa, fb = float(fe.min()), float(fe.max())
        th = math.acos(min(1.0, float(n[2])))
        if th <= math.radians(1.0):
            zt = float(fv[:, 2].max())
            if zt - zmin > 0.003 and fb - fa > 1e-3:
                out.append(box(P((fa + fb) / 2, wc, (zmin + zt) / 2), ((fb - fa) / 2, wh, (zt - zmin) / 2), _frame([E, W, Z])))
            continue
        st_, ct, tt = math.sin(th), math.cos(th), math.tan(th)
        up = float(np.dot(n, E)) < 0                             # normal tilted against E: the face rises along +E
        zl, zh = float(fv[:, 2].min()), float(fv[:, 2].max())
        el, eh = (fa, fb) if up else (fb, fa)                    # low and high end along E
        sgn = 1.0 if up else -1.0
        zf = lambda e: zl + abs(e - el) * tt
        ts = float(np.clip(0.01 / st_, 0.015, 0.15))
        au = sgn * E * ct + Z * st_; an = np.cross(au, W) if up else np.cross(W, au)
        if an[2] < 0:
            an = -an
        L = (fb - fa) / ct; dlt = ts * tt
        T = P(el, wc, zl)
        out.append(box(T + au * (L - dlt) / 2 - an * ts / 2, ((L - dlt) / 2, wh, ts / 2), _frame([au, W, an])))
        bt = min(ts * st_ + 0.005, fb - fa)
        out.append(box(P(eh - sgn * bt / 2, wc, (zmin + zh) / 2), (bt / 2, wh, (zh - zmin) / 2), _frame([E, W, Z])))
        s_max = 0.9 * ts / st_
        span = (fb - fa) - bt
        m = max(1, int(math.ceil(span / s_max)))
        for j in range(m):
            a_, b_ = el + sgn * span * j / m, el + sgn * span * (j + 1) / m          # b_ is the column's high end
            top = zf(b_) - ts / ct
            if top <= zmin + 0.005:
                continue
            out.append(box(P((a_ + b_) / 2, wc, (zmin + top) / 2), (abs(b_ - a_) / 2, wh, (top - zmin) / 2), _frame([E, W, Z])))
    stats["profile shapes solid (right wedges, ramps)"] = stats.get("profile shapes solid (right wedges, ramps)", 0) + 1
    stats["profile shape boxes"] = stats.get("profile shape boxes", 0) + len(out)
    return out


def _obb(v):
    """bounding box upright, min-area in xy"""
    r = _rect_in_plane(np.c_[v[:, :2], np.zeros(len(v))], np.array([0, 0, 1.0]))
    c, u, vv, hu, hv, _ = r
    zc, hz = (v[:, 2].max() + v[:, 2].min()) / 2, (v[:, 2].max() - v[:, 2].min()) / 2
    return box([c[0], c[1], zc], (hu, hv, hz), _frame([u, vv, np.array([0, 0, 1.0])]))


def _ngon_prism(v, stats):
    faces = _planar_faces(v)
    caps = sorted(faces, key=lambda f: -len(f[2]))[:2]
    a = caps[0][0]
    c0 = v[caps[0][2]].mean(0); c1 = v[caps[1][2]].mean(0)
    r = float(np.max(np.linalg.norm((v[caps[0][2]] - c0) - np.outer((v[caps[0][2]] - c0) @ a, a), axis=1)))
    L = float(abs((c1 - c0) @ a))
    K = 4 if r < 0.1 else 8
    stats["cylinders"] = stats.get("cylinders", 0) + 1
    return disc_boxes((c0 + c1) / 2, a, r * math.cos(math.pi / 16), L / 2, K)


def _ellipsoid(v, stats):
    c = (v.max(0) + v.min(0)) / 2
    X = v - c
    w, E = np.linalg.eigh(X.T @ X)
    # keep a vertical axis if one is close (rocks / plants are upright ellipsoids)
    k = int(np.argmax(np.abs(E[2])))
    ax = E[:, k] if abs(E[2, k]) > 0.95 else np.array([0, 0, 1.0])
    if ax[2] < 0:
        ax = -ax
    hz = float(np.max(np.abs(X @ ax))); rxy = float(np.max(np.linalg.norm(X - np.outer(X @ ax, ax), axis=1)))
    nl = 1 if 2 * hz < 0.10 else (2 if 2 * hz < 0.25 else 3)
    out = []
    for j in range(nl):                                       # layer j from z0 to z1 (above the bottom); radius of the ellipsoid at its upper end
        z0, z1 = -hz + 2 * hz * j / nl, -hz + 2 * hz * (j + 1) / nl
        zm = (z0 + z1) / 2                                    # radius of the ellipsoid at the layer's mid height
        rr = rxy * math.sqrt(max(0.0, 1 - (zm / hz) ** 2)) if hz > 0 else rxy
        if rr < 0.01:
            continue
        out += disc_boxes(c + ax * (z0 + z1) / 2, ax, rr, (z1 - z0) / 2, 3 if rr < 0.08 else 4)
    stats["ellipsoids"] = stats.get("ellipsoids", 0) + 1
    return out


def _circle_fit(p):
    A = np.c_[2 * p, np.ones(len(p))]; b = (p ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    return s[:2], math.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)


def _ring_sector(v, stats):
    z0, z1 = v[:, 2].min(), v[:, 2].max()
    bot = v[np.abs(v[:, 2] - z0) < 1e-4][:, :2]
    cen, r_a = _circle_fit(bot[:28])
    rad = np.linalg.norm(bot - cen, axis=1); r_in, r_out = float(rad.min()), float(rad.max())
    ang = np.unwrap(np.arctan2(bot[:, 1] - cen[1], bot[:, 0] - cen[0]))
    a0, a1 = float(ang.min()), float(ang.max())
    if a1 - a0 > math.pi * 1.9:                                # wrapped: recompute about the mean direction
        m = math.atan2(np.sin(ang).mean(), np.cos(ang).mean()); d = np.angle(np.exp(1j * (ang - m))); a0, a1 = m + d.min(), m + d.max()
    nseg = max(1, int(math.ceil((a1 - a0) / (2 * math.acos(max(0.0, 1 - 0.01 / max(r_out, 0.02)))))))   # outer arc sagitta <= 1 cm
    out = []
    for s in range(nseg):
        b0 = a0 + (a1 - a0) * s / nseg; b1 = a0 + (a1 - a0) * (s + 1) / nseg; m = (b0 + b1) / 2; hd = (b1 - b0) / 2
        u = np.array([math.cos(m), math.sin(m), 0.0]); w = np.array([-math.sin(m), math.cos(m), 0.0])
        ri, ro = r_in, r_out * math.cos(hd)                    # stays inside the outer arc; tangential half width at the inner arc
        ht = r_out * math.sin(hd)
        cc = np.r_[cen + u[:2] * (ri + ro) / 2, (z0 + z1) / 2]
        out.append(box(cc, ((ro - ri) / 2, ht, (z1 - z0) / 2), _frame([u, w, np.array([0, 0, 1.0])])))
    stats["ring_sectors"] = stats.get("ring_sectors", 0) + 1
    return out


def footprint(XX, YY, prims, grow=GROW, zfloor=None, tops=False):
    """mask of grid cells (XX, YY) under any of the boxes [(c, half, quat)], grown by `grow`; only boxes that reach above zfloor.
    tops=True: also the highest box top over each cell (a box's highest corner: conservative for tilted boxes)"""
    m = np.zeros(XX.shape, bool); top = np.full(XX.shape, -np.inf, np.float32)
    for c, hh, q in prims:
        R = quat_R(q); c = np.asarray(c); hh = np.asarray(hh)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hh @ R.T + c
        if zfloor is not None and corners[:, 2].max() <= zfloor + 0.005:
            continue
        x0, x1, y0, y1 = corners[:, 0].min() - grow, corners[:, 0].max() + grow, corners[:, 1].min() - grow, corners[:, 1].max() + grow
        sel = (XX[:, 0] >= x0) & (XX[:, 0] <= x1)
        sj = (YY[0] >= y0) & (YY[0] <= y1)
        if not sel.any() or not sj.any():
            continue
        xs, ys = XX[np.ix_(sel, sj)], YY[np.ix_(sel, sj)]
        # point inside the box's xy projection (convex polygon of its 8 corners) grown by `grow`: test against the box axes
        # projected to xy (exact for upright boxes; conservative for tilted ones: projected half extents)
        d = np.stack([xs - c[0], ys - c[1]], -1)
        inside = np.ones(xs.shape, bool)
        for k in range(3):
            ax = R[:2, k]; la = np.linalg.norm(ax)
            if la < 1e-6:
                continue
            ext = np.abs(R[:2, :].T @ (ax / la)) @ hh                 # half extent of the projection along this xy direction
            inside &= np.abs(d @ (ax / la)) <= ext + grow
        m[np.ix_(sel, sj)] |= inside
        if tops:
            tv = top[np.ix_(sel, sj)]; tv[inside] = np.maximum(tv[inside], corners[:, 2].max()); top[np.ix_(sel, sj)] = tv
    return (m, top) if tops else m


def ground_mask(h, cut, face=0.03):
    """cells outside `cut` connected without a step to the largest such region (the tile's ground, smooth terrain included)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nx, ny = h.shape
    dx, dy = step_faces(h, face)
    okx = ~dx & ~cut[1:] & ~cut[:-1]; oky = ~dy & ~cut[:, 1:] & ~cut[:, :-1]
    idx = np.arange(nx * ny).reshape(nx, ny)
    a = np.r_[idx[:-1][okx], idx[:, :-1][oky]]; b = np.r_[idx[1:][okx], idx[:, 1:][oky]]
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(nx * ny, nx * ny)), directed=False)
    lab = lab.reshape(nx, ny); cnt = np.bincount(lab[~cut].ravel()) if (~cut).any() else None
    return (lab == int(np.argmax(cnt))) & ~cut if cnt is not None else ~cut


def refill(h, cut, source=None):
    """cells in `cut` take the height of the nearest cell of `source` (default: every cell outside the cut)"""
    if not cut.any() or cut.all():
        return h
    from scipy.ndimage import distance_transform_edt
    src = ~cut if source is None or not source.any() else source
    _, (ii, jj) = distance_transform_edt(~src, return_indices=True)
    out = h.copy(); out[cut] = h[ii[cut], jj[cut]]
    return out


# ---- raster-only steps (no box or mesh in the source: real_stairs' bowed, wedge and sloping treads, curbs) -> riser boxes ----------
# terrain-park draws some obstacles only into the floor raster (make_real_stairs.py: "Only rectangles: bowed, wedge and sloping treads
# stay raster-only"). For every face left in the 2 cm physics raster (adjacent cells more than FACE_2CM apart): the upper surface's
# drop edge is traced (cell-edge chains, Douglas-Peucker at TOL), and along each straight piece a riser box goes in: outer face on the
# edge (vertical), RISER_W deep into the upper surface, top following the upper surface along the edge, bottom below the lower one.
# The raster's upper cells within ERODE of the edge are lowered to the lower side, so the height field's one-cell ramp lies inside the
# riser box after the 4 cm max-pool (ramp within ERODE +- 7.1 cm of the edge: ERODE 8 cm, RISER_W 16 cm). The tread surfaces stay
# raster (planar or smooth: exact in a height field).
FACE_2CM, TOL, RISER_W, ERODE = 0.03, 0.025, 0.16, 0.08
# TOL: a straight edge's 2 cm cell staircase deviates up to ~2 cm
# raster_risers (2026-12-01, phantom risers): no box reaches more than REACH past its source edge; a tall box on a sloped edge is split
# into upright boxes whose tops stay within SEG_RISE of the edge (segments at least SEG_MIN long: wall-slot budget)
REACH, SEG_RISE, SEG_MIN, TOP_T = 0.03, 0.03, 0.04, 0.30


def _dp(P, tol, i0=0):
    """Douglas-Peucker: indices of the kept points of polyline P"""
    if len(P) < 3:
        return [i0, i0 + len(P) - 1] if len(P) > 1 else [i0]
    a, b = P[0], P[-1]; ab = b - a; L = np.linalg.norm(ab)
    d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / L if L > 1e-9 else np.linalg.norm(P - a, axis=1)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return [i0, i0 + len(P) - 1]
    return _dp(P[:k + 1], tol, i0)[:-1] + _dp(P[k:], tol, i0 + k)


def _chains(edges):
    """oriented edges (tail corner, head corner) -> chains of corners following tail -> head"""
    import collections as _c
    out_of = _c.defaultdict(list)
    for e, (a, b) in enumerate(edges):
        out_of[a].append(e)
    indeg = _c.Counter(b for a, b in edges)
    used = np.zeros(len(edges), bool); chains = []
    order = [e for e, (a, b) in enumerate(edges) if indeg[a] != 1 or len(out_of[a]) != 1] + list(range(len(edges)))
    for e0 in order:
        if used[e0]:
            continue
        used[e0] = True; ch = [edges[e0][0], edges[e0][1]]; cur = edges[e0][1]
        while True:
            nxt = [e for e in out_of[cur] if not used[e]]
            if len(out_of[cur]) != 1 or not nxt:
                break
            used[nxt[0]] = True; cur = edges[nxt[0]][1]; ch.append(cur)
        chains.append(ch)
    return chains


def step_faces(h, thr, ratio=2.0):
    """(fx, fy): adjacent-cell differences that are STEPS: larger than thr and at least `ratio` times the differences next to them
    along the same axis and of the same sign (a steep but continuous bank, whose differences are alike, is smooth terrain, not a
    step; the two walls of a one-cell ridge or groove have opposite signs and are both steps)"""
    out = []
    for ax in (0, 1):
        d = np.diff(h, axis=ax)
        z = np.zeros_like(d.take([0], axis=ax))
        prev = np.concatenate([z, d.take(range(0, d.shape[ax] - 1), axis=ax)], axis=ax)
        nxt = np.concatenate([d.take(range(1, d.shape[ax]), axis=ax), z], axis=ax)
        nb = np.maximum(np.where(np.sign(prev) == np.sign(d), np.abs(prev), 0), np.where(np.sign(nxt) == np.sign(d), np.abs(nxt), 0))
        out.append((np.abs(d) > thr) & (np.abs(d) >= ratio * nb))
    return out[0], out[1]


def deantialias(h, thr=FACE_2CM):
    """a step drawn over two cells (the source rasters anti-alias some edges: 0 -> 0.149 -> 0.29) becomes a one-cell step: the
    middle cell takes the nearer of its two neighbours, if the cells beyond are flat (a steep continuous bank is left alone)"""
    h = h.copy()
    for ax in (0, 1):
        H = np.moveaxis(h, ax, 0)
        a, b, c = H[1:-3], H[2:-2], H[3:-1]; a0, c1 = H[:-4], H[4:]
        dl, dr = b - a, c - b; tot = dl + dr
        m = (np.sign(dl) == np.sign(dr)) & (np.abs(dl) > 0.01) & (np.abs(dr) > 0.01) & (np.abs(tot) > thr) & \
            (np.abs(a - a0) < 0.25 * np.abs(tot)) & (np.abs(c1 - c) < 0.25 * np.abs(tot))
        b[m] = np.where(np.abs(dl) < np.abs(dr), a, c)[m]
        g = (b < a - thr) & (b < c - thr)                          # a one-cell groove between two raised things: the 4 cm max-pool
        b[g] = np.minimum(a, c)[g]                                 # fills it anyway; filled here so both edges read as one step
        r = (b > a + thr) & (b > c + thr)                          # a one-cell (2 cm) sliver standing up (a wedge tread's tip at a
        b[r] = np.maximum(a, c)[r]                                 # spiral's post): too thin for a riser box; dropped
    return h


def riser_past_source(prims, src_log):
    """how far each logged riser box reaches past its source staircase along the edge (m): list of (prim index, past). The box's
    8 corners projected on the edge direction against the span of its source points (the measure of the button-3 audit fitsrc.py)."""
    import itertools
    out = []
    for e in src_log:
        i, S = e[0], e[1]
        c_, h_, q_ = prims[i]
        if True:
            w, x_, y_, z_ = q_
            R = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w), 2 * (x_ * z_ + y_ * w)], [2 * (x_ * y_ + z_ * w), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w)],
                          [2 * (x_ * z_ - y_ * w), 2 * (y_ * z_ + x_ * w), 1 - 2 * (x_ * x_ + y_ * y_)]])
        C = np.array([np.asarray(c_) + R @ (np.array(sg) * np.asarray(h_)) for sg in itertools.product((-1, 1), repeat=3)])
        S = np.asarray(S); p, q = (np.asarray(e[2]), np.asarray(e[3])) if len(e) > 3 else (S[0], S[-1])   # the fitted edge direction (as fitsrc.py)
        u = q - p; L = np.linalg.norm(u)
        if L < 1e-9:
            continue
        u = u / L
        s_src, s_box = (S - p) @ u, (C[:, :2] - p) @ u
        out.append((i, max(float(s_box.max() - s_src.max()), float(s_src.min() - s_box.min()))))
    return out


def raster_risers(hp, res=0.02, origin=-4.0, face=FACE_2CM, stats=None, covered=None):
    """riser boxes for every step face of hp (2 cm tile raster, cell i centred at origin + res (i + 0.5)) and the lowered raster"""
    nx, ny = hp.shape
    hp = deantialias(hp, face)
    dx, dy = step_faces(hp, face)
    if covered is not None:                                       # faces inside solids already placed are hidden: leave them
        dx &= ~(covered[1:] & covered[:-1]); dy &= ~(covered[:, 1:] & covered[:, :-1])
    if not dx.any() and not dy.any():
        return [], hp
    edges = []                                                    # oriented: the upper side on the left
    I, J = np.nonzero(dx)
    for i, j in zip(I, J):
        e = ((i + 1, j), (i + 1, j + 1))
        edges.append(e if hp[i, j] > hp[i + 1, j] else e[::-1])
    I, J = np.nonzero(dy)
    for i, j in zip(I, J):
        e = ((i, j + 1), (i + 1, j + 1))
        edges.append(e if hp[i, j + 1] > hp[i, j] else e[::-1])
    def at(P):
        P = np.asarray(P)
        return (np.clip(np.floor((P[..., 0] - origin) / res).astype(int), 0, nx - 1), np.clip(np.floor((P[..., 1] - origin) / res).astype(int), 0, ny - 1))
    prims, out = [], hp.copy()
    src_log = stats.get("_riser_src") if stats is not None else None   # optional: (prim index, source staircase points) per riser box
    if src_log is None and stats is not None and stats.get("_riser_past_check"):
        src_log = []                                                  # exact reach check only (counted below)
    X, Y = np.meshgrid(origin + res * (np.arange(nx) + 0.5), origin + res * (np.arange(ny) + 0.5), indexing="ij")
    for ch in _chains(edges):
        C_ = origin + res * np.array(ch, float)
        # each piece refitted to its staircase corners by least squares (the corners straddle the true edge)
        ks = _dp(C_, TOL)
        pieces = []
        for k0, k1 in zip(ks[:-1], ks[1:]):
            S = C_[k0:k1 + 1]; p, q = C_[k0], C_[k1]
            if len(S) >= 3:
                m0 = S.mean(0); w_, V_ = np.linalg.eigh((S - m0).T @ (S - m0)); dvec = V_[:, 1]
                p = m0 + dvec * ((p - m0) @ dvec); q = m0 + dvec * ((q - m0) @ dvec)
            pieces.append((p, q, S))
        for p, q, S_src in pieces:
            L = float(np.linalg.norm(q - p))
            if L < 1e-6:
                continue
            u = (q - p) / L; n = np.array([-u[1], u[0]])                 # left of travel = the upper side
            mid = (p + q) / 2
            zt = hp[at(np.array([p + u * min(0.01, L / 2) + n * 0.03, q - u * min(0.01, L / 2) + n * 0.03]))]
            zlo = float(hp[at(np.array([p - n * 0.03, mid - n * 0.03, q - n * 0.03]))].min())
            zp, zq = float(zt[0]), float(zt[1]); zm = (zp + zq) / 2; zb = zlo - 0.05
            if zm - zlo <= face / 2:
                continue
            ang = math.atan2(zq - zp, L)
            hz0 = (zm - zb) / 2
            if 2 * hz0 * abs(math.sin(ang)) <= REACH + 1e-6:
                # flat or low enough: one box along the piece, tilted to its slope, its end extension shortened by its sweep
                # 2 hz |sin| so the footprint stays within the source cells + REACH
                u3 = np.array([u[0] * math.cos(ang), u[1] * math.cos(ang), math.sin(ang)]); n3 = np.array([n[0], n[1], 0.0])
                z3 = np.cross(u3, n3)
                if z3[2] < 0:
                    n3 = -n3; z3 = -z3
                c = np.r_[mid + n * RISER_W / 2, zm] - z3 * hz0
                prims.append(box(c, ((L / 2 + REACH - 2 * hz0 * abs(math.sin(ang))) / math.cos(ang), RISER_W / 2, hz0), _frame([u3, n3, z3])))   # +<=3 cm: closes the wedge gaps at bends
                if src_log is not None:
                    src_log.append((len(prims) - 1, S_src, p, q))
            else:
                # 2026-12-01 (docs/FINDINGS.md "Phantom obstacle at button 3"): a tall box tilted to a sloped edge swept 2 hz |sin| past
                # its cells (72 deg at a valve lever: 0.24 m onto open ramp; tall stringer / spiral edges <= 30 deg: up to 1.6 m, some
                # on routes). Now every box stays within the piece + REACH: (a) an upper slab TOP_T thick, tilted to the slope and
                # shortened by its sweep 2 hz_u |sin|; (b) at both ends upright caps over the shortened span, full height, top at the
                # highest edge point they cover (split so the top stays within SEG_RISE of the edge); (c) below the slab upright boxes
                # whose tops stay under the edge (segments of rise <= TOP_T). Short steep edges (no room for the slab): upright
                # pieces at local heights.
                n3h = np.array([n[0], n[1], 0.0]); u3h = np.array([u[0], u[1], 0.0]); zz = np.array([0.0, 0.0, 1.0])
                if np.cross(u3h, n3h)[2] < 0:
                    n3h = -n3h
                zat = lambda s_: zp + (zq - zp) * (s_ + L / 2) / L        # edge height at s_ (m from mid, along u), linear
                nb0 = len(prims)

                def upright(s0, s1, ztop, zbot):                          # one upright box over [s0, s1] (m from mid along u)
                    hz_ = max((ztop - zbot) / 2, 1e-3)
                    cm = mid + u * (s0 + s1) / 2
                    prims.append(box(np.r_[cm + n * RISER_W / 2, ztop - hz_], ((s1 - s0) / 2, RISER_W / 2, hz_), _frame([u3h, n3h, zz])))

                def stack(s0, s1, off, zbot):                             # upright pieces over [s0, s1], tops = highest edge point - off
                    k = max(1, int(math.ceil(abs(zat(s1) - zat(s0)) / SEG_RISE)))
                    k = min(k, max(1, int(math.ceil((s1 - s0) / SEG_MIN))))
                    for a_ in range(k):
                        t0, t1 = s0 + (s1 - s0) * a_ / k, s0 + (s1 - s0) * (a_ + 1) / k
                        upright(t0 - (REACH / 2 if a_ else 0.0), t1 + (REACH / 2 if a_ < k - 1 else 0.0), max(zat(t0), zat(t1)) - off, zbot)
                Tt = min(2 * hz0, TOP_T); hzu = Tt / 2
                sw = 2 * hzu * abs(math.sin(ang))                          # the slab's sweep along the edge
                ext = L / 2 + REACH                                         # every box within [-ext, ext]
                if ext - sw >= L / 4:
                    a_cos = ext - sw
                    u3 = np.array([u[0] * math.cos(ang), u[1] * math.cos(ang), math.sin(ang)]); n3 = np.array([n[0], n[1], 0.0])
                    z3 = np.cross(u3, n3)
                    if z3[2] < 0:
                        n3 = -n3; z3 = -z3
                    c = np.r_[mid + n * RISER_W / 2, zm] - z3 * hzu
                    prims.append(box(c, (a_cos / math.cos(ang), RISER_W / 2, hzu), _frame([u3, n3, z3])))
                    g = sw + 0.01
                    stack(-ext, -ext + g, 0.0, zb)                          # caps, full height
                    stack(ext - g, ext, 0.0, zb)
                    if 2 * hz0 > Tt + 1e-6:                                  # below the slab: tops <= edge, >= slab bottom
                        sl = abs(zq - zp) / L
                        seg = min(2 * ext, max(SEG_MIN, Tt / max(sl, 1e-6)))
                        kk = max(1, int(math.ceil(2 * ext / seg)))
                        for a_ in range(kk):
                            t0, t1 = -ext + 2 * ext * a_ / kk, -ext + 2 * ext * (a_ + 1) / kk
                            zt_ = max(zat(t0), zat(t1)) - Tt
                            if zt_ > zb + 1e-3:
                                upright(t0, t1, zt_, zb)
                else:
                    stack(-ext + REACH / 2, ext - REACH / 2, 0.0, zb)
                if src_log is not None:
                    for k_ in range(nb0, len(prims)):
                        src_log.append((k_, S_src, p, q))
                if stats is not None:
                    stats["raster risers split upright (sloped tall edges)"] = stats.get("raster risers split upright (sloped tall edges)", 0) + 1
            # upper cells within ERODE of the piece: the height mirrored across the edge (the lower side)
            s_ = (X - p[0]) * u[0] + (Y - p[1]) * u[1]; t_ = (X - p[0]) * n[0] + (Y - p[1]) * n[1]
            sel = (s_ >= -0.03) & (s_ <= L + 0.03) & (t_ > -0.03) & (t_ <= ERODE)   # upper cells just past the fitted edge too & (hp > zlo + face / 2)
            if sel.any():
                Q = np.stack([X[sel] - n[0] * (2 * np.maximum(t_[sel], 0) + 0.04), Y[sel] - n[1] * (2 * np.maximum(t_[sel], 0) + 0.04)], -1)
                out[sel] = np.minimum(out[sel], hp[at(Q)])
    if stats is not None:
        stats["raster risers"] = stats.get("raster risers", 0) + len(prims)
        if src_log is not None and stats.get("_riser_past_check"):   # exact reach of every riser box past its source cells
            pst = [x for _, x in riser_past_source(prims, src_log)]
            stats["riser boxes past source > 3 cm"] = stats.get("riser boxes past source > 3 cm", 0) + sum(1 for x in pst if x > REACH + 1e-6)
            stats["max_riser_past_source_m"] = round(max([stats.get("max_riser_past_source_m", 0.0)] + pst), 4)
            src_log.clear()
    return prims, out
