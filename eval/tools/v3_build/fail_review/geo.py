"""Geometry check for one failed route: waypoints vs solids, ground profile along the failing leg, robot at the failure.
   python geo.py ROUTE_NAME TRAJ.npz   (REPO, PA_TERRAIN_DIR set)"""
import os, sys, re, math, numpy as np
REPO = os.environ["REPO"]; sys.path.insert(0, REPO + "/eval")
import ladder as L
from ladder import quat_mat
name, trajf = sys.argv[1], sys.argv[2]
m = re.match(r"(.*)_(L\d+_v\d+)_r(\d+)$", name); ttype, tile, rt = m.group(1), m.group(1) + "_" + m.group(2), int(m.group(3))
c = L.tile(name, ttype, tile, route=rt)
prims = [(np.array(b["center"]), np.array(b["half"]), quat_mat(b["quat"]), b.get("label")) for b in c.boxes] + \
        [(np.array(b["center"]), np.array(b["half"]), quat_mat(b["quat"]), b.get("label")) for b in getattr(c, "src_prims", [])]
def gh(x, y):
    i, j = int(round((x - c.x0) / c.res)), int(round((y - c.y0) / c.res))
    return c.grid[min(max(i, 0), c.nx - 1), min(max(j, 0), c.ny - 1)]
def near(x, y, z0):
    """nearest solid side within the robot's height band: 2D distance from (x,y) to the box footprint (negative = inside), its top"""
    best = (9, None, None)
    for C, H, R, lab in prims:
        p = R.T @ (np.array([x, y, C[2]]) - C)
        top = C[2] + abs(R[2]) @ H
        if top < z0 + 0.03: continue                   # below the ground under the point: not an obstacle
        q = np.abs(p[:2]) - H[:2]
        d = np.linalg.norm(np.maximum(q, 0)) + min(max(q[0], q[1]), 0)
        if d < best[0]: best = (d, lab, top - z0)
    return best
print(f"{name}: level {c.route['level']} tile {tile} route {rt}; spawn {np.round(c.spawn,2).tolist()} ground {gh(*c.spawn[:2]):.3f}")
for k, w in enumerate(c.waypoints):
    z0 = gh(w['x'], w['y']); d, lab, hh = near(w['x'], w['y'], z0)
    print(f"wp{k:2d} ({w['x']:+.2f},{w['y']:+.2f}) ground {z0:+.3f} hold {w['hold_s']} {('head %s' % w['heading_deg']) if w['heading_deg'] is not None else ''}"
          f" | nearest solid above ground: {d:+.2f} m ({lab}, {hh if hh is None else round(hh,3)} m above)")
T = np.load(trajf); t, q, wpi = T["t"], T["qpos"], T["wp"]
k = int(wpi[-1]); print(f"traj end t {t[-1]:.2f}, heading to wp{k}, root ({q[-1,0]:+.2f},{q[-1,1]:+.2f},{q[-1,2]:.2f})")
for tt in np.arange(max(0, t[-1] - 4), t[-1] + 0.01, 0.5):
    i = int(np.searchsorted(t, tt)); i = min(i, len(t) - 1); w = q[i, 3:7]
    yaw = math.degrees(math.atan2(2 * (w[0] * w[3] + w[1] * w[2]), 1 - 2 * (w[2] ** 2 + w[3] ** 2)))
    x, y = q[i, 0], q[i, 1]; d, lab, hh = near(x, y, gh(x, y))
    print(f"  t {t[i]:5.2f} root ({x:+.2f},{y:+.2f},{q[i,2]:.2f}) yaw {yaw:+4.0f} ground {gh(x,y):+.3f} cmd {np.round(T['cmd'][i],2).tolist()} wp{int(wpi[i])} nearest solid {d:+.2f} ({lab})")
# ground profile along the leg being walked (prev wp -> target wp), every 5 cm, print where it changes by > 3 cm
P = [c.spawn[:2]] + [(w['x'], w['y']) for w in c.waypoints]
a, b = np.array(P[max(k, 0)]), np.array(P[min(k + 1, len(P) - 1)])
n = max(2, int(np.linalg.norm(b - a) / 0.05)); prev = None; out = []
for s in np.linspace(0, 1, n):
    p = a + s * (b - a); z = gh(*p)
    if prev is None or abs(z - prev) > 0.03: out.append(f"{s*np.linalg.norm(b-a):.2f}m:{z:+.3f}")
    prev = z
print("leg", np.round(a, 2).tolist(), "->", np.round(b, 2).tolist(), "ground steps:", " ".join(out))
h0 = q[0, 2] - c.height(q[0, 0], q[0, 1])
print(f"h0 (spawn stand height used by the reach rule) {h0:.3f}; spawn ground {c.height(q[0,0], q[0,1]):.3f}; at end: dz vs target wp ground {q[-1,2]-c.height(c.waypoints[min(k,len(c.waypoints)-1)]['x'], c.waypoints[min(k,len(c.waypoints)-1)]['y'])-h0:+.3f} (Z_TOL 0.30)")
