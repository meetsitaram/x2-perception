"""slab19W unit test (CPU): wedge19.face_cost on a synthetic NIST-like wedge rastered at 4 cm (the training scan raster) with bilinear
lookup (zones._height). Cases: sole points walking up the 15 deg panel (no face), toward the back face (15 cm) low / high, toward the
2.4 cm lip, a side face reached by ROTATING the foot (turn in place), a foot that does not move. Prints one line per case and WEDGE19_OK.
    python -m acp.wedge19_test"""
import math
import os

os.environ.setdefault("ACP_WEDGE", "1")
import torch  # noqa: E402

from acp import wedge19 as WG  # noqa: E402

RES = 0.04
# wedge: x 0..0.60 rises at 15 deg from 2.4 cm (lip, on the floor at 0) to 0.024 + 0.6 tan15 = 0.185; back face at x 0.60 down to 0.
# y 0..0.61; side faces at y 0 and y 0.61.
xs = torch.arange(-1.0, 1.6, RES); ys = torch.arange(-1.0, 1.6, RES)
X, Y = torch.meshgrid(xs, ys, indexing="ij")
G = torch.where((X >= 0) & (X < 0.60) & (Y >= 0) & (Y <= 0.61), 0.024 + X * math.tan(math.radians(15)), torch.zeros_like(X))


def hfn(x, y, clip):
    fi, fj = (x - xs[0]) / RES, (y - ys[0]) / RES
    i0, j0 = fi.floor().long(), fj.floor().long()
    ax, ay = fi - i0, fj - j0
    nx, ny = G.shape

    def at(i, j):
        return G[i.clamp(0, nx - 1), j.clamp(0, ny - 1)]
    return at(i0, j0) * (1 - ax) * (1 - ay) + at(i0 + 1, j0) * ax * (1 - ay) + at(i0, j0 + 1) * (1 - ax) * ay + at(i0 + 1, j0 + 1) * ax * ay


pts = WG.outline("cpu")


def foot(x, y, yaw, z):
    c, s = math.cos(yaw), math.sin(yaw)
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    P = torch.tensor([x, y, z])
    return (P[None] + pts @ R.T)[None]                                     # (1, K, 3)


def case(name, now, prev, lo, hi):
    c, face, hb, _ = WG.face_cost(now, prev, torch.zeros(1, dtype=torch.long), hfn, torch.ones(1, dtype=torch.bool))
    ok = lo - 1e-6 <= float(c[0]) <= hi + 1e-6
    print("%-62s cost %.3f face %d hi %d  %s" % (name, float(c[0]), int(face[0]), int(hb[0]), "ok" if ok else "FAIL (want %.2f..%.2f)" % (lo, hi)))
    return ok


Z = 0.073                                                                  # ankle height over the sole (SOLE_Z)
v = 0.6 * 0.02                                                             # 0.6 m/s per 20 ms step
res = []
gz = lambda x: 0.024 + x * math.tan(math.radians(15))   # noqa: E731
# 1. foot in the air sliding up the panel 3 cm over it (no face: the panel is 15 deg)
x0 = 0.10
res.append(case("up the 15 deg panel, sole 3 cm over it", foot(x0, 0.30, 0.0, gz(x0 + 0.15) + 0.03 + Z), foot(x0 - v, 0.30, 0.0, gz(x0 + 0.15) + 0.03 + Z), 0.0, 0.0))
# 2. walking -x (from x 0.95 toward the back face at 0.60, top 0.185): toe 6 cm in front, sole 2 cm over the top -> need +10 (rise >= 12 cm)
xh = 0.60 + 0.06 + 0.148
res.append(case("toward the 18 cm back face, sole 2 cm over its top", foot(xh, 0.30, math.pi, 0.185 + 0.02 + Z), foot(xh + v, 0.30, math.pi, 0.185 + 0.02 + Z), 0.6, 0.9))
res.append(case("toward the 18 cm back face, sole 12 cm over its top", foot(xh, 0.30, math.pi, 0.185 + 0.12 + Z), foot(xh + v, 0.30, math.pi, 0.185 + 0.12 + Z), 0.0, 0.0))
# 3. walking +x toward the 2.4 cm lip at x 0 from the floor: sole 1 cm over the floor -> need lip + 6 cm
xl = -0.06 - 0.148
res.append(case("toward the 2.4 cm lip, sole 1 cm over the floor", foot(xl, 0.30, 0.0, 0.01 + Z), foot(xl - v, 0.30, 0.0, 0.01 + Z), 0.4, 0.9))
res.append(case("toward the 2.4 cm lip, sole 11 cm over the floor", foot(xl, 0.30, 0.0, 0.11 + Z), foot(xl - v, 0.30, 0.0, 0.11 + Z), 0.0, 0.0))
# 4. turn in place beside the side face (y 0): foot on the floor side at y -0.12 parallel to the face, rotating 6 deg / step about the
#    ankle so the toe swings toward the face; sole 1 cm over the floor; the face there is ~0.024 + 0.3 tan15 = 10 cm -> need +6
a0, a1 = math.radians(20), math.radians(14)
res.append(case("turn in place: toe rotating toward a 10 cm side face, 1 cm up", foot(0.20, -0.12, a0, 0.01 + Z), foot(0.20, -0.12, a1, 0.01 + Z), 0.3, 1.0))
# 5. the same foot not moving
res.append(case("same foot, not moving (stance / hover)", foot(0.20, -0.12, a0, 0.01 + Z), foot(0.20, -0.12, a0, 0.01 + Z), 0.0, 0.0))
# 6. walking along the side face (parallel, outside, 2 cm away): no face in the direction of travel
res.append(case("walking along the side face outside it (parallel)", foot(0.20, -0.09, 0.0, 0.01 + Z), foot(0.20 - v, -0.09, 0.0, 0.01 + Z), 0.0, 0.0))
# 7. stepping down off the back face (moving +x over x 0.60 from the top): drops are not faces
xd = 0.60 - 0.148 - 0.02
res.append(case("stepping off the back face (a drop)", foot(xd, 0.30, 0.0, 0.185 + 0.01 + Z), foot(xd - v, 0.30, 0.0, 0.185 + 0.01 + Z), 0.0, 0.0))
print("WEDGE19_OK" if all(res) else "WEDGE19_FAIL")
