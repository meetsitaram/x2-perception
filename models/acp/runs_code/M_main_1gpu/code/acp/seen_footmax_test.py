"""Test of ACP_SEEN_FOOTMAX (seen height = max over the 10 cm map cell; gear_sonic/supermimic/terrain.py SEEN_GROW, acp/route_seen.py
seen copy). Case from docs/FINDINGS.md "How the fine-tune fails at apparatus button 3": a 2 cm thick, 0.37 m high diagonal board.
    python -m acp.seen_footmax_test [--bench]      (--bench: cost of Terrain.height seen vs not, on the GPU when one is free)
"""
import math
import sys
import time

import numpy as np
import torch

import gear_sonic.supermimic.terrain as TM
from acp import route_seen as RS

DEV = torch.device("cpu")
RES = 0.04


def board(yaw=0.6, cx=0.0, cy=0.0):
    return dict(center=[cx, cy, 0.185], half=[0.01, 0.6, 0.185], yaw=yaw)


def make(boxes, grow):
    """Terrain with one clip whose route patch holds `boxes` over a flat physics raster, as acp/route_seen.for_dataset builds it."""
    TM.SEEN_GROW = grow
    phys = np.zeros((100, 100), np.float32)                                  # 4 m x 4 m, x0 = y0 = -2
    grid = (-2.0, -2.0, RES)
    spawn, route = [-1.5, 0.0, 0.0, 0.0], [[1.5, 0.0, 0.0, 0.0, 1.0]]
    so = []
    flat, off, i0, j0, nx, ny = RS.build([(spawn, route, boxes)], phys, grid, DEV, seen_grow=grow, seen_out=so)
    T = TM.Terrain(["c"], {"c": []}, DEV, "", world_slots=True)
    T.set_route_seen(flat, off, i0, j0, nx, ny, [0], grid, flat_seen=so[0] if so else None)
    return T


def map_grid(n=17, m=11):
    xs = -0.8 + 0.1 * np.arange(n); ys = 0.1 * (np.arange(m) - (m - 1) / 2)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack((X.ravel(), Y.ravel()), -1)


def board_hits(T, seen, poses=300, seed=0):
    """share of map points whose 10 cm cell certainly touches the board (distance <= 1 cm + 5 cm, within its length) that read >= 0.3 m"""
    rng = np.random.default_rng(seed)
    g = map_grid()
    b = board()
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    hit, tot, per_pose = 0, 0, []
    for _ in range(poses):
        px, py, th = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-math.pi, math.pi)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        W = g @ R.T + np.array([px + 0.4, py])
        u = c * W[:, 0] + s * W[:, 1]; v = -s * W[:, 0] + c * W[:, 1]
        must = (np.abs(u) <= 0.01 + 0.05 - 0.01) & (np.abs(v) <= 0.55)
        if not must.any():
            continue
        h = T.height(torch.tensor(W[None, :, 0], dtype=torch.float32), torch.tensor(W[None, :, 1], dtype=torch.float32),
                     torch.zeros(1, dtype=torch.long), seen=seen)[0].numpy()
        ok = h[must] >= 0.3
        hit += int(ok.sum()); tot += int(must.sum()); per_pose.append(bool(ok.any()))
    return hit / max(tot, 1), float(np.mean(per_pose))


def main():
    # 1. the board is seen at every map point whose cell touches it, in every pose (before: centre sampling, often missed)
    T0 = make([board()], 0.0)
    old_pts, old_pose = board_hits(T0, seen=True)                          # footmax off: seen == old behaviour
    T1 = make([board()], 0.05)
    new_pts, new_pose = board_hits(T1, seen=True)
    print(f"board: share of touching map points that see it  old {old_pts:.2f}  new {new_pts:.2f}; poses seeing it old {old_pose:.2f} new {new_pose:.2f}")
    assert new_pts == 1.0 and new_pose == 1.0, (new_pts, new_pose)
    assert old_pts < 0.9, old_pts
    # 2. non-seen queries (feet, rewards) are unchanged by the switch
    q = torch.tensor(np.random.default_rng(1).uniform(-1, 1, (1, 4000, 2)), dtype=torch.float32)
    c0 = torch.zeros(1, dtype=torch.long)
    assert torch.equal(T0.height(q[..., 0], q[..., 1], c0), T1.height(q[..., 0], q[..., 1], c0)), "non-seen heights changed"
    # 3. seen never above the highest physics within the query footprint (+-5 cm) plus one raster cell (the audit's bound)
    hs = T1.height(q[..., 0], q[..., 1], c0, seen=True)[0]
    TP = TM.Terrain(["c"], {"c": [board()]}, DEV, "", world_slots=True)
    hi = TP.height(q[..., 0], q[..., 1], c0, grow=0.05 + RES)[0]
    assert float((hs - hi).max()) <= 0.03, float((hs - hi).max())
    assert bool((hs >= T1.height(q[..., 0], q[..., 1], c0)[0] - 1e-6).all()), "seen below the centre value"
    # 4. overhead rule kept: a header (bottom 2 m above the floor) stays out of the seen copy
    hdr = dict(center=[0.0, 0.0, 2.1], half=[0.3, 0.6, 0.1], yaw=0.0)
    Th = make([hdr], 0.05)
    assert float(Th.height(q[..., 0], q[..., 1], c0, seen=True).max()) < 0.01, "overhead box in the seen map"
    # 5. tilted box (20 deg pitch): grown top within the true top over the footprint
    tb = dict(center=[0.0, 0.0, 0.1], half=[0.3, 0.3, 0.05], quat=[math.cos(0.175), 0.0, math.sin(0.175), 0.0])
    Tt = TM.Terrain(["c"], {"c": [tb]}, DEV, "", world_slots=True)
    TM.SEEN_GROW = 0.05
    hs = Tt.height(q[..., 0], q[..., 1], c0, seen=True)[0]
    hm = torch.stack([Tt.height(q[..., 0] + dx, q[..., 1] + dy, c0)[0] for dx in np.linspace(-0.07, 0.07, 8) for dy in np.linspace(-0.07, 0.07, 8)]).amax(0)
    print(f"tilted box: seen above the true top within 7 cm by at most {float((hs - hm).max()) * 100:.1f} cm")
    assert float((hs - hm).max()) <= 0.03, float((hs - hm).max())             # never much above the physics near the point
    assert bool((hs >= Tt.height(q[..., 0], q[..., 1], c0)[0] - 1e-6).all())  # never below the point itself
    print("seen_footmax_test ok")
    if "--bench" in sys.argv:
        bench()


def bench():
    dev = torch.device("cuda") if torch.cuda.is_available() else DEV
    rng = np.random.default_rng(0)
    K, B, N = 27, 12000 if dev.type == "cuda" else 1024, 187
    boxes = [dict(center=[float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)), 0.1], half=[0.1, 0.4, 0.1], yaw=float(rng.uniform(-3, 3))) for _ in range(K)]
    phys = np.zeros((200, 200), np.float32); grid = (-4.0, -4.0, RES)
    so = []
    flat, off, i0, j0, nx, ny = RS.build([([-3, 0, 0, 0], [[3, 0, 0, 0, 1]], boxes)], phys, grid, dev, seen_grow=0.05, seen_out=so)
    out = {}
    for tilt in (False, True):
        bx = [dict(b, quat=[math.cos(0.05), math.sin(0.05), 0, 0]) for b in boxes] if tilt else boxes
        T = TM.Terrain(["c"] * 1, {"c": bx}, dev, "", world_slots=True)
        T.set_route_seen(flat, off, i0, j0, nx, ny, [0], grid, flat_seen=so[0])
        wx = torch.rand(B, N, device=dev) * 6 - 3; wy = torch.rand(B, N, device=dev) * 6 - 3; c = torch.zeros(B, dtype=torch.long, device=dev)
        for seen in (False, True):
            for _ in range(3):
                T.height(wx, wy, c, seen=seen)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                T.height(wx, wy, c, seen=seen)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            out[(tilt, seen)] = (time.perf_counter() - t0) / 20
        print(f"bench {dev.type} K {K} B {B} N {N} {'tilted' if tilt else 'yaw'} boxes: {out[(tilt, False)] * 1e3:.2f} ms -> seen {out[(tilt, True)] * 1e3:.2f} ms "
              f"(+{100 * (out[(tilt, True)] / out[(tilt, False)] - 1):.1f} %)")


if __name__ == "__main__":
    main()
