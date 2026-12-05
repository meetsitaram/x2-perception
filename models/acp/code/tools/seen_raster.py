"""Scan raster from the physics objects (coordinator, 2026-12-01; user: "make sure such discrepancies don't creep up into training or
evals and result in sim to real gap").

The scan raster (cfg "hmap", what the height scans, labels and planner read) was stamped from the source meshes and rasters while the
physics uses the physics raster ("hmap_phys") plus solid boxes (goal tiles' tile_walls): the two disagreed on 2-5 % of route points in
most extended families (phantom 8 cm bumps on beam fields, a 5 cm higher street-front yard, stair edges a step off). This rebuilds the
scan raster from the physics itself, one source: seen = max(physics raster, every tile wall box's top at each cell centre). Boxes whose
bottom is above OVERHEAD_Z = 1.2 m (door headers, overhangs) are left out: the robot walks under them, a height map of the ground does not
show them as a step.

  python tools/seen_raster.py GOAL_TILES.json PHYS.npz OUT.npz
"""
import json, sys, numpy as np

OVERHEAD_Z = 1.2          # m: a box with its bottom this high is overhead (door headers ~2 m); elevated treads and landings (bottom ~0.5 m) are not


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_top_at(c, h, R, X, Y):
    """Top of box (centre c, half h, rotation R) along vertical lines at (X, Y); -inf where the line misses it (same slab test as
    gear_sonic/supermimic/terrain.py Terrain._height, full rotation)."""
    dx, dy = X - c[0], Y - c[1]
    lo = np.full(X.shape, -1e9); hi = np.full(X.shape, 1e9)
    for k in range(3):
        a = R[0, k] * dx + R[1, k] * dy - R[2, k] * c[2]
        d = R[2, k]
        if abs(d) < 1e-9:
            out = np.abs(a) > h[k]; lo[out] = 1e9; hi[out] = -1e9
            continue
        t1, t2 = (-h[k] - a) / d, (h[k] - a) / d
        lo = np.maximum(lo, np.minimum(t1, t2)); hi = np.minimum(hi, np.maximum(t1, t2))
    return np.where(lo <= hi, hi, -np.inf)


def build(gt_path, phys_path, out_path):
    g = json.load(open(gt_path))
    z = np.load(phys_path); x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
    G = np.maximum(np.nan_to_num(z["grid"]), 0.0).astype(np.float32); out = G.copy()
    seen, n_box, n_over = set(), 0, 0
    for W in g.get("tile_walls", {}).values():
        for w in W:
            key = tuple(round(float(v), 4) for v in w)
            if key in seen:
                continue
            seen.add(key)
            c, h, q = np.array(w[0:3], float), np.maximum(np.array(w[3:6], float), 0.005), np.array(w[6:10], float)
            R = quat_R(q)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T + c
            if corners[:, 2].min() > OVERHEAD_Z:
                n_over += 1
                continue
            i0 = max(int(np.floor((corners[:, 0].min() - x0) / res)), 0); i1 = min(int(np.ceil((corners[:, 0].max() - x0) / res)), G.shape[0] - 1)
            j0 = max(int(np.floor((corners[:, 1].min() - y0) / res)), 0); j1 = min(int(np.ceil((corners[:, 1].max() - y0) / res)), G.shape[1] - 1)
            if i1 < i0 or j1 < j0:
                continue
            I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            top = box_top_at(c, h, R, x0 + I * res, y0 + J * res)
            out[i0:i1 + 1, j0:j1 + 1] = np.maximum(out[i0:i1 + 1, j0:j1 + 1], top.astype(np.float32))
            n_box += 1
    np.savez_compressed(out_path, grid=out, x0=np.float64(x0), y0=np.float64(y0), res=np.float64(res))
    print(f"seen raster {out_path}: physics raster + {n_box} wall boxes ({n_over} overhead left out); cells raised {(out > G + 1e-4).sum()}")


if __name__ == "__main__":
    build(*sys.argv[1:4])
