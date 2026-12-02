"""CPU check of solid_prims._profile_solid (2026-11-30): right wedges and ramps with a plateau (extended_v5 wedge / wedge_field
meshes that used to stay in the raster) become boxes that fill the shape (100 % of interior samples) and do not reach more than
6 mm outside it.    python tools/solid_prims_profile_test.py"""
import math, os, sys

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_objects as A  # noqa: E402
import solid_prims as SP  # noqa: E402


def check(v, name):
    st = {}
    bx = SP.mesh_boxes(v, "wedge", st)
    assert bx is not None, (name, st)
    B = A.as_boxes([dict(center=b[0], half=b[1], quat=b[2]) for b in bx])
    g = np.random.default_rng(0).random((20000, 3)) * (v.max(0) - v.min(0)) + v.min(0)
    inn = Delaunay(v).find_simplex(g) >= 0
    h = ConvexHull(v)
    far = (g @ h.equations[:, :3].T + h.equations[:, 3]).max(1) > 0.006
    cov, leak = A.covered(g[inn], B, grow=0.0).mean(), A.covered(g[far], B, grow=0.0).mean()
    assert cov == 1.0 and leak == 0.0, (name, cov, leak)
    print(f"{name}: {len(bx)} boxes, interior covered {cov:.4f}, outside > 6 mm covered {leak:.4f}")


check(np.array([[0.668, -0.515, 0], [0.668, 0.467, 0], [0.668, 0.467, 0.07], [0.668, -0.162, 0.07], [-0.309, -0.515, 0], [-0.309, 0.467, 0],
                [-0.309, 0.467, 0.07], [-0.309, -0.162, 0.07]], float), "wedge_field ramp + plateau")
check(np.array([[-2.504, -0.7, 0], [-0.625, -0.7, 0], [-1.364, -0.7, 0.189], [-1.764, -0.7, 0.189], [-2.504, 0.7, 0], [-0.625, 0.7, 0],
                [-1.364, 0.7, 0.189], [-1.764, 0.7, 0.189]], float), "wedge_field trapezoid (up, plateau, down)")
for th_deg, L, Wd, yaw in ((9.5, 0.9, 1.2, 2.0), (12, 1.2, 0.35, 0.7), (25, 0.6, 0.5, -1.0)):
    th = math.radians(th_deg); H = L * math.tan(th)
    loc = np.array([[0, -Wd / 2, 0], [0, Wd / 2, 0], [L, -Wd / 2, 0], [L, Wd / 2, 0], [L, -Wd / 2, H], [L, Wd / 2, H]])
    c, s = math.cos(yaw), math.sin(yaw)
    check(loc @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + np.array([1.0, 2.0, 0.0]), f"right wedge {th_deg} deg")
print("solid_prims_profile_test: all checks pass")
