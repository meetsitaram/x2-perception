"""3D-print checks for the v2 waist mount (body + left and right jaws), the rules of print_check.py with v2's targets (2026-12-05):
walls >= 1.6 mm away from edges, >= 1.5 mm of plastic round each heat-set insert, >= 2.4 mm round the other screw holes; overhangs
steeper than 45 deg off the bed (support), bed area; for the jaws also the angle between the tooth's bending stress (along the
finger, the insertion direction) and the layers (0 = along the layers).

    PYTHONPATH=<trimesh> python print_check_v2.py        -> print_check_v2.json; exit code 1 on a fail
"""
import json, math, os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "waist_mount_summary_v2.json")))
INSERT_MIN, HOLE_MIN, WALL_MIN, WALL_WEAK = 1.5, 2.4, 1.6, 2.0
src = open(os.path.join(HERE, "print_check.py")).read()                     # hits / inside / walls / ligament / overhang from v1's check
exec(src[src.index("def hits("):src.index("rep = {}")])
fail, rep = [], {}
W = math.radians(S["slot"]["wall_angle_deg"])
for part in ("body", "jaw_left", "jaw_right"):
    m = trimesh.load(os.path.join(HERE, "waist_mount_%s_v2_print.stl" % part))
    mr = trimesh.load(os.path.join(HERE, "waist_mount_%s_v2_robot_frame.stl" % part))
    P, d = walls(m, 6000); fin = np.isfinite(d)
    E_ = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(30)]; A_, B_ = m.vertices[E_[:, 0]], m.vertices[E_[:, 1]]
    def edge_d(p):
        ab = B_ - A_; tt = np.clip(((p - A_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        return float(np.min(np.linalg.norm(A_ + ab * tt[:, None] - p, axis=1)))
    near_edge = np.array([edge_d(p) < 1.5 if (fin[i] and d[i] < WALL_WEAK) else False for i, p in enumerate(P)])
    thin = fin & (d < WALL_MIN) & ~near_edge; weak = fin & (d < WALL_WEAK) & ~near_edge
    r = dict(watertight=bool(m.is_watertight), volume_cm3=round(m.volume / 1000, 2), size_mm=(m.bounds[1] - m.bounds[0]).round(1).tolist(),
             wall_p1_mm=round(float(np.percentile(d[fin], 1)), 2), wall_share_under_1p6=round(float(thin.mean()), 4),
             wall_share_under_2p0=round(float(weak.mean()), 4), thin_points_sample=np.round(P[thin][:6], 1).tolist())
    oh, bed = overhang(m); r.update(overhang_cm2=round(oh, 2), bed_cm2=round(bed, 2))
    holes = []
    if part == "body":
        a = np.array(S["camera_axis"])
        for i, p in enumerate(S["screw_holes_on_seat_mm"]):
            t, at = ligament(mr, np.array(p) + a * 2.0, -a, S["screw_d"] / 2, S["seat_floor_mm"])
            holes.append(dict(hole="camera screw %d (M3 clearance)" % (i + 1), ligament_mm=round(t, 2), min=HOLE_MIN, thinnest_at=at))
        for k, sc in enumerate(S["jaw_screws"]):
            t, at = ligament(mr, sc["flank_point"], sc["axis_into_body"], S["jaw"]["insert_d"] / 2, S["jaw"]["insert_depth"])
            holes.append(dict(hole="insert %d (%s jaw)" % (k + 1, sc["side"]), ligament_mm=round(t, 2), min=INSERT_MIN, thinnest_at=at))
    else:
        side = part.split("_")[1]
        for k, sc in enumerate([s for s in S["jaw_screws"] if s["side"] == side]):
            t, at = ligament(mr, sc["jaw_face_point"], -np.array(sc["axis_into_body"]), S["jaw"]["clear_d"] / 2, S["jaw"]["under_head"])
            holes.append(dict(hole="clearance %d under the head (%s jaw)" % (k + 1, side), ligament_mm=round(t, 2), min=HOLE_MIN, thinnest_at=at))
        # the tooth bends along the finger (rho, the radial direction along the wall): its angle to the layer plane in print
        Rp = np.array(S["parts"][part]["print_rotation"]); sg = 1 if side == "left" else -1
        e = np.array([math.cos(W), sg * math.sin(W), 0.0]); nn = np.array([-math.sin(W), sg * math.cos(W), 0.0])
        r["tooth_stress_to_layers_deg"] = round(math.degrees(math.asin(min(1.0, abs((Rp @ e)[2])))), 1)
        r["clamp_pull_to_layers_deg"] = round(math.degrees(math.asin(min(1.0, abs((Rp @ nn)[2])))), 1)
        r["clamp_note"] = "the screw heads press the jaw onto the body: compression across the layers (no peel)"
    r["holes"] = holes
    if not r["watertight"]: fail.append("%s not watertight" % part)
    if r["wall_share_under_1p6"] > 0.005: fail.append("%s: %.1f %% of the surface on walls under 1.6 mm" % (part, 100 * r["wall_share_under_1p6"]))
    for h in holes:
        if h["ligament_mm"] < h["min"]: fail.append("%s: %s has %.2f mm of plastic round it (target %.1f)" % (part, h["hole"], h["ligament_mm"], h["min"]))
    rep[part] = r
print(json.dumps(rep, indent=1)); print("FAIL:\n  " + "\n  ".join(fail) if fail else "PASS")
json.dump(dict(parts=rep, fails=fail), open(os.path.join(HERE, "print_check_v2.json"), "w"), indent=1)
sys.exit(1 if fail else 0)
