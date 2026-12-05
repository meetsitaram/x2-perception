"""Along the failing leg: per 5 cm station, the solids (top above ground) crossing a 0.30 m wide strip; prints blocked stretches.
   python corridor.py ROUTE_NAME WP_FROM WP_TO"""
import os, sys, re, numpy as np
sys.path.insert(0, os.environ["REPO"] + "/eval")
import ladder as L
from ladder import quat_mat
name, a_, b_ = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = re.match(r"(.*)_(L\d+_v\d+)_r(\d+)$", name); c = L.tile(name, m.group(1), m.group(1) + "_" + m.group(2), route=int(m.group(3)))
P = [c.spawn[:2]] + [(w['x'], w['y']) for w in c.waypoints]
a, b = np.array(P[a_ + 1 if a_ >= 0 else 0], float), np.array(P[b_ + 1], float)
d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]])
prims = [(np.array(x["center"]), np.array(x["half"]), quat_mat(x["quat"]), x.get("label")) for x in c.boxes + getattr(c, "src_prims", [])]
out = []
for s in np.arange(0, np.linalg.norm(b - a) + 1e-6, 0.05):
    tops = []
    for off in np.linspace(-0.15, 0.15, 7):
        p = a + s * d + off * nrm; g = c.height(*p)
        for C, H, R, lab in prims:
            q = R.T @ (np.array([p[0], p[1], C[2]]) - C)
            top = C[2] + abs(R[2]) @ H
            if np.all(np.abs(q[:2]) <= H[:2]) and top > g + 0.03:
                tops.append(round(float(top - g), 2))
    out.append((round(s, 2), max(tops) if tops else 0.0))
print(name, "leg", np.round(a, 2).tolist(), "->", np.round(b, 2).tolist())
print(" ".join(f"{s}:{h}" for s, h in out))
