"""Print orientation study for the waist mount parts (user, 2026-11-27: "did you evaluate if this can be printed easily - proper
supports etc?"). For each part, 26 candidate orientations (the part's faces, edges and corners down) plus the one in use:
  bed      area on the bed (cm2): first-layer grip
  support  area facing down steeper than 45 deg off the bed (cm2), and support volume (cm3, area x height above the bed): what
           needs support and how much material/time it costs; also how much of it is inside holes / pockets (hard to remove)
  height   (mm)
  layers   angle between each screw's pull and the layer plane: a screw that pulls straight across the layers (90 deg) splits
           them; along the layers (0 deg) is strongest
    PYTHONPATH=<trimesh> python print_orient.py      -> print_orient.json, the best orientation per part
"""
import itertools, json, math, os
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(os.path.join(HERE, "waist_mount_summary.json")))
a = np.array(S["camera_axis"])
LOADS = {"body": {"camera screws (pull along the screw)": a, "clamp screw": np.array([0, 1.0, 0])},
         "jaw": {"clamp screw": np.array([0, 1.0, 0])}}
dirs = [np.array(v, float) / np.linalg.norm(v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]


def rot_to_down(v):
    """Rotation taking direction v (part frame) to -z."""
    t = np.array([0, 0, -1.0]); c = np.cross(v, t); s = np.linalg.norm(c); dd = float(np.dot(v, t))
    if s < 1e-9: return np.eye(3) if dd > 0 else np.diag([1.0, -1.0, -1.0])
    k = c / s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); ang = math.atan2(s, dd)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def score(m, R):
    V = m.vertices @ R.T; F = m.faces; T = V[F]; z0 = V[:, 2].min()
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(n, axis=1) / 2; n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    cz = T[:, :, 2].mean(1)
    bed = (n[:, 2] < -0.985) & (cz < z0 + 0.2)
    sup = (n[:, 2] < -math.cos(math.radians(45))) & ~bed
    return dict(bed_cm2=round(float(A[bed].sum() / 100), 2), support_cm2=round(float(A[sup].sum() / 100), 2),
                support_cm3=round(float((A[sup] * (cz[sup] - z0)).sum() / 1000), 2), height_mm=round(float(V[:, 2].max() - z0), 1))


out = {}
for part in ("body", "jaw"):
    m = trimesh.load(os.path.join(HERE, "waist_mount_%s_robot_frame.stl" % part))
    rows = []
    cur = {"body": np.array([0, 0, 1.0]), "jaw": np.array([0, 0, -1.0])}[part]   # in use: body upside down (top on the bed), jaw as it sits
    for v in dirs + [cur]:
        R = rot_to_down(v); r = score(m, R); r["down_in_robot_frame"] = v.round(2).tolist(); r["in_use"] = bool(np.allclose(v, cur))
        r["layer_angle_deg"] = {k: round(float(math.degrees(math.asin(min(1.0, abs(np.dot(R @ L, [0, 0, 1.0])))))), 0) for k, L in LOADS[part].items()}
        # score: bed grip, little support, screws pulling along the layers
        worst = max(r["layer_angle_deg"].values())
        r["score"] = round(min(r["bed_cm2"], 6.0) * 1.0 - r["support_cm3"] * 2.0 - r["support_cm2"] * 0.5 - worst / 30.0, 2)
        rows.append(r)
    rows.sort(key=lambda e: -e["score"])
    out[part] = dict(best=rows[0], in_use=next(r for r in rows if r["in_use"]), top5=rows[:5])
    print(part, "best:", json.dumps(rows[0])); print(part, "in use:", json.dumps(out[part]["in_use"]))
json.dump(out, open(os.path.join(HERE, "print_orient.json"), "w"), indent=1)
