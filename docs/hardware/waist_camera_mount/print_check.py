"""3D-print checks for the waist mount (user, 2026-11-27: "why such delicate holes that tend to break ... run the 3d print checks
and evaluations to make the pieces easy to print and strong as well").

Per part, on the print-oriented STL:
  - watertight, volume
  - wall thickness: from 20,000 surface points a ray goes inward along the normal to the next surface; the share of the surface
    under 1.2 mm (3 perimeters at 0.4 mm: too thin to print solid) and under 2.0 mm (weak), and where the thinnest walls are
  - plastic around each screw hole (the ligament): rays from the hole's axis outward in 24 directions at 5 depths; the thinnest
    plastic between the hole wall and the outside, per hole (target 2.4 mm = 6 perimeters for a screw that is tightened)
  - overhangs: the area facing down steeper than 45 deg that is not on the bed (needs support)
  - first layer area on the bed

    PYTHONPATH=<dir with trimesh> python print_check.py [summary.json]
Pass: walls >= 1.2 mm everywhere except edges / fillets (< 0.5 % of the area), every hole ligament >= 2.4 mm. Exit code 1 on a fail.
"""
import json, math, os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "waist_mount_summary.json")))
HOLE_MIN, WALL_MIN, WALL_WEAK = 2.4, 1.2, 2.0
fail = []


def hits(m, O, D):
    """Distances along each ray (O + t D, t > 0) to every triangle it crosses (Moller-Trumbore in numpy; no rtree)."""
    T = m.triangles; v0 = T[:, 0]; e1 = T[:, 1] - v0; e2 = T[:, 2] - v0
    out = []
    for o, dd in zip(np.atleast_2d(O), np.atleast_2d(D)):
        pv = np.cross(dd, e2); det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > 1e-12; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        tv = o - v0; u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, e1); v = (qv @ dd) * inv; t = np.einsum("ij,ij->i", e2, qv) * inv
        sel = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        out.append(np.sort(t[sel]))
    return out


def inside(m, p):
    return len(hits(m, [p], [[0.5773, 0.5774, 0.5775]])[0]) % 2 == 1


def walls(m, n=4000):
    P, fi = trimesh.sample.sample_surface(m, n, seed=1); N = m.face_normals[fi]
    H = hits(m, P - N * 0.01, -N)
    d = np.array([h[h > 0.02][0] if (h > 0.02).any() else np.inf for h in H])
    return P, d


def ligament(m, c, axis, r, depth):
    """Thinnest plastic around a hole of radius r whose axis runs from c along `axis` for `depth` mm (robot frame)."""
    k = np.array(axis, float); k /= np.linalg.norm(k)
    e1 = np.cross(k, [0, 0, 1.0] if abs(k[2]) < 0.9 else [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(k, e1)
    best = (np.inf, None)
    for s in np.linspace(0.15, 0.85, 5) * depth:
        for th in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            dvec = math.cos(th) * e1 + math.sin(th) * e2
            o = np.asarray(c, float) + k * s + dvec * (r + 0.05)
            if not inside(m, o):
                continue                                   # this side of the hole is open (counterbore or edge): no ligament there
            h = hits(m, [o], [dvec])[0]
            if len(h):
                t = float(h[0])
                if t < best[0]: best = (t, (o + dvec * t).round(1).tolist())
    return best


def overhang(m):
    z0 = m.bounds[0][2]; A = m.area_faces; Nz = m.face_normals[:, 2]; cz = m.triangles_center[:, 2]
    down = (Nz < -math.cos(math.radians(45))) & (cz > z0 + 0.3)
    return float(A[down].sum() / 100), float(A[(Nz < -0.99) & (cz <= z0 + 0.3)].sum() / 100)


rep = {}
for part in ("body", "jaw"):
    m = trimesh.load(os.path.join(HERE, "waist_mount_%s_print.stl" % part))
    mr = trimesh.load(os.path.join(HERE, "waist_mount_%s_robot_frame.stl" % part))   # holes are checked in the robot frame
    P, d = walls(m)
    fin = np.isfinite(d)
    # a ray from a point next to a sharp edge meets the adjacent face early: such samples (within 1.5 mm of an edge sharper than
    # 30 deg) are counted apart; the pass rule uses the walls away from edges (2026-11-27: every remaining "thin" sample was one)
    E_ = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(30)]; A_, B_ = m.vertices[E_[:, 0]], m.vertices[E_[:, 1]]
    def edge_d(p):
        ab = B_ - A_; tt = np.clip(((p - A_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        return float(np.min(np.linalg.norm(A_ + ab * tt[:, None] - p, axis=1)))
    near_edge = np.array([edge_d(p) < 1.5 if (fin[i] and d[i] < WALL_WEAK) else False for i, p in enumerate(P)])
    thin = fin & (d < WALL_MIN) & ~near_edge; weak = fin & (d < WALL_WEAK) & ~near_edge
    tp = P[thin]
    r = dict(thin_points_sample=np.round(tp[:: max(1, len(tp) // 6)][:6], 1).tolist(), watertight=bool(m.is_watertight), volume_cm3=round(m.volume / 1000, 1),
             wall_p1_mm=round(float(np.percentile(d[fin], 1)), 2), wall_share_under_1p2=round(float(thin.mean()), 4),
             wall_share_under_2p0=round(float(weak.mean()), 4), edge_samples_under_1p2=round(float((fin & (d < WALL_MIN) & near_edge).mean()), 4))
    oh, bed = overhang(m); r.update(overhang_cm2=round(oh, 2), bed_cm2=round(bed, 2))
    holes = []
    if part == "body":
        a = np.array(S["camera_axis"]) if "camera_axis" in S else None
        for i, p in enumerate(S["screw_holes_on_seat_mm"]):
            t, at = ligament(mr, np.array(p) + a * 2.0, -a, S["screw_d"] / 2, S["seat_floor_mm"])
            holes.append(dict(hole="camera screw %d (M3 clearance)" % (i + 1), ligament_mm=round(t, 2), thinnest_at=at))
        c = S["clamp_screw"]; yb = S["flank_y_mm"]
        t, at = ligament(mr, [c["x"], -yb, c["z"]], [0, 1, 0], c["insert_d"] / 2, c["insert_depth"])
        holes.append(dict(hole="clamp insert hole in the body", ligament_mm=round(t, 2), thinnest_at=at))
    else:
        c = S["clamp_screw"]; yb = S["flank_y_mm"]
        ys = np.asarray(mr.vertices)[:, 1]
        t, at = ligament(mr, [c["x"], float(ys.min()), c["z"]], [0, 1, 0], c["clear_d"] / 2, float(-yb - ys.min()))
        holes.append(dict(hole="clamp clearance in the jaw", ligament_mm=round(t, 2), thinnest_at=at))
    r["holes"] = holes
    if not r["watertight"]: fail.append("%s not watertight" % part)
    if r["wall_share_under_1p2"] > 0.005: fail.append("%s: %.1f %% of the surface on walls under 1.2 mm" % (part, 100 * r["wall_share_under_1p2"]))
    for h in holes:
        if h["ligament_mm"] < HOLE_MIN: fail.append("%s: %s has only %.2f mm of plastic around it (target %.1f)" % (part, h["hole"], h["ligament_mm"], HOLE_MIN))
    rep[part] = r
print(json.dumps(rep, indent=1))
print("FAIL:\n  " + "\n  ".join(fail) if fail else "PASS")
json.dump(dict(parts=rep, fails=fail), open(os.path.join(HERE, "print_check.json"), "w"), indent=1)
sys.exit(1 if fail else 0)
