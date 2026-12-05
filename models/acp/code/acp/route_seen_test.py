"""Tests for the per-route seen maps (acp/route_seen.py, cfg "route_seen_maps"; 2026-12-01).

  python -m acp.route_seen_test [GOAL_TILES.json SCAN.npz PHYS.npz] [--n 300] [--speed]

1. patch lookup == exact per-route Terrain.height over physics raster + walls + boxes (overhead ones out, route_seen.overhead), at random points (inside the
   patch: the exact height at the point's cell centre, with the crack fill computed from the exact heights at the 4 neighbour centres
   and half a cell either side, max with the boxes at the point itself, as Terrain.height reads a raster; outside the patch: the global raster + boxes).
2. key off: Terrain.height and the zone heights are bit-identical to the committed terrain.py (HEAD) on the same inputs.
3. zones (acp/zones.py) bilinear heights read the patches (test_zones).
4. --speed: height call time at 12,000 envs x 187 points with and without patches (all goal tiles).
"""
import argparse, importlib.util, os, subprocess, sys, tempfile, time
import json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, os.path.join(CODE, "tools"))
from gear_sonic.supermimic.terrain import Terrain
from acp.route_seen import overhead, route_z
import audit_seen_phys as A

D = "/home/stickbot/acp_local_data"
DEFAULT = (f"{D}/goals/goal_tiles_v5u.json", f"{D}/clips/hmap_ext_v5u_40mm.npz", f"{D}/clips/hmap_ext_v5u_phys_40mm.npz")


def test_lookup(gt, SC, PH, n, seed=0):
    dev = A.DEV
    rng = np.random.default_rng(seed)
    tiles = gt["tiles"]
    pick = sorted(set(rng.choice(len(tiles), min(n, len(tiles)), replace=False).tolist())
                  | {k for k, t in enumerate(tiles) if t["name"] == "ext5c_stairs_L8_v0_r23"})
    sub = [tiles[k] for k in pick]
    TG, flat = A.global_patches(sub, gt.get("tile_walls", {}), PH, SC, 373)
    P = TG.patch
    x0, y0, res = PH[:3]
    bad, tot, n_in, n_out, n_fill = 0, 0, 0, 0, 0
    for c, t in enumerate(sub):
        pts0 = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]])
        walls = A.wall_rows(gt["tile_walls"].get((t.get("info") or {}).get("tile_id"), []), 373, pts0)
        allb = walls + list(t["boxes"])
        keep = [b for b, o in zip(allb, overhead(allb, PH[3], PH[:3], dev, route=route_z([t["spawn"][:3]] + [w[:3] for w in t["route"]]))) if not o]
        Tx = Terrain(["t"], {"t": keep}, dev, "", world_slots=True) if keep else None
        Tb = Terrain(["t"], {"t": list(t["boxes"])}, dev, "", world_slots=True)
        i0, j0, nx, ny = (int(P[k][c]) for k in ("i0", "j0", "nx", "ny"))
        lo = np.array([x0 + (i0 - 20) * res, y0 + (j0 - 20) * res]); hi = np.array([x0 + (i0 + nx + 20) * res, y0 + (j0 + ny + 20) * res])
        Q = torch.as_tensor(lo + rng.random((4000, 2)) * (hi - lo), dtype=torch.float32, device=dev)
        clip0 = torch.zeros(1, dtype=torch.long, device=dev)
        got = TG.height(Q[None, :, 0], Q[None, :, 1], torch.tensor([c], device=dev))[0]
        i = torch.round((Q[:, 0] - x0) / res).long(); j = torch.round((Q[:, 1] - y0) / res).long()       # Terrain's own rounding
        ins = (i >= i0) & (i < i0 + nx) & (j >= j0) & (j < j0 + ny)
        cx = torch.as_tensor(x0 + i.cpu().numpy() * res, dtype=torch.float32, device=dev)              # the cell centres, as built
        cy = torch.as_tensor(y0 + j.cpu().numpy() * res, dtype=torch.float32, device=dev)
        G = torch.as_tensor(PH[3], device=dev)

        def exact(a, b):                         # exact cell value at the neighbour (i+a, j+b), the cell itself where that leaves the patch
            ii, jj = i + a, j + b
            out_ = (ii < i0) | (ii >= i0 + nx) | (jj < j0) | (jj >= j0 + ny)
            ii, jj = torch.where(out_, i, ii), torch.where(out_, j, jj)
            cx = torch.as_tensor(x0 + ii.cpu().numpy() * res, dtype=torch.float32, device=dev)   # the cell centres, as built
            cy = torch.as_tensor(y0 + jj.cpu().numpy() * res, dtype=torch.float32, device=dev)
            ex = Tx.height(cx[None], cy[None], clip0)[0] if Tx is not None else torch.zeros_like(cx)
            okg = (ii >= 0) & (ii < G.shape[0]) & (jj >= 0) & (jj < G.shape[1])
            return torch.maximum(torch.where(okg, G[ii.clamp(0, G.shape[0] - 1), jj.clamp(0, G.shape[1] - 1)], torch.zeros_like(cx)), ex)
        e = {(a, b): exact(a, b) for a, b in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))}
        e0 = e[(0, 0)]

        def half(axis):                          # exact height half a cell either side of the cell centre, at least the cell's own
            cx, cy = x0 + i.cpu().numpy() * res, y0 + j.cpu().numpy() * res
            hs = []
            for sgn in (-0.5, 0.5):
                px, py = (cx + sgn * res, cy) if axis == 0 else (cx, cy + sgn * res)
                hs.append(Tx.height(torch.as_tensor(px[None], dtype=torch.float32, device=dev),
                                    torch.as_tensor(py[None], dtype=torch.float32, device=dev), clip0)[0] if Tx is not None else torch.zeros_like(e0))
            return torch.maximum(torch.minimum(hs[0], hs[1]), e0)
        cellv = e0.clone()
        for axis, (u, w) in ((0, ((-1, 0), (1, 0))), (1, ((0, -1), (0, 1)))):
            f = torch.minimum(e[u], e[w])
            fill = (f > e0) & (half(axis) >= f - 0.01) & (Tx is not None)
            cellv = torch.where(fill, torch.maximum(cellv, f), cellv)
        n_fill += int((ins & (cellv > e[(0, 0)])).sum())
        okg = (i >= 0) & (i < G.shape[0]) & (j >= 0) & (j < G.shape[1])
        S = torch.as_tensor(SC[3], device=dev)
        sc = torch.where(okg, S[i.clamp(0, S.shape[0] - 1), j.clamp(0, S.shape[1] - 1)], torch.zeros_like(e[(0, 0)]))
        bx = Tb.height(Q[None, :, 0], Q[None, :, 1], clip0)[0]
        ref = torch.maximum(bx, torch.where(ins, cellv, sc))
        bad += int((got != ref).sum()); tot += len(Q); n_in += int(ins.sum()); n_out += int((~ins).sum())
    print(f"[test 1] patch lookup vs exact per-route Terrain.height: {len(sub)} routes, {tot} random points ({n_in} in patches, "
          f"{n_out} outside -> global raster; {n_fill} on crack-filled cells): {bad} differ  {'PASS' if bad == 0 else 'FAIL'}")
    return bad == 0


def test_bit_identical(gt, SC, seed=1):
    """key off: new terrain.py vs HEAD terrain.py on the same boxes, raster and points"""
    dev = A.DEV
    src = subprocess.run(["git", "show", "HEAD:./gear_sonic/supermimic/terrain.py"], cwd=CODE, capture_output=True, text=True, check=True).stdout
    tmp = tempfile.NamedTemporaryFile("w", suffix="_terrain_head.py", delete=False); tmp.write(src); tmp.close()
    spec = importlib.util.spec_from_file_location("terrain_head", tmp.name); old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old); os.unlink(tmp.name)
    rng = np.random.default_rng(seed)
    tiles = [gt["tiles"][k] for k in rng.choice(len(gt["tiles"]), 400, replace=False)]
    props = {t["name"]: t["boxes"] for t in tiles}
    names = list(props)
    ok = True
    # tilted (rot path) and yaw-only data (yaw path)
    for label, pr in (("tile boxes", props), ("yaw-only boxes", {k: [dict(center=b["center"], half=b["half"], yaw=0.3) for b in v] for k, v in props.items()}),
                      ("tilted boxes", {k: [dict(center=b["center"], half=b["half"], quat=[0.995, 0.0, 0.0998, 0.0]) for b in v] for k, v in props.items()})):
        Tn = Terrain(names, pr, dev, DEFAULT[1]); To = old.Terrain(names, pr, dev, DEFAULT[1])
        c = torch.as_tensor(rng.integers(0, len(names), 3000), device=dev)
        base = torch.tensor([[t["spawn"][0], t["spawn"][1]] for t in tiles], device=dev)[c]
        wx = base[:, :1] + torch.randn(3000, 187, device=dev) * 2; wy = base[:, 1:] + torch.randn(3000, 187, device=dev) * 2
        same = torch.equal(Tn.height(wx, wy, c), To.height(wx, wy, c))
        pts = torch.stack((wx[:, :18], wy[:, :18], torch.rand(3000, 18, device=dev) * 0.5), -1)
        same &= torch.equal(Tn.penetration(pts, c), To.penetration(pts, c))
        p = torch.cat((base, torch.full((3000, 1), 0.7, device=dev)), -1); R = torch.eye(3, device=dev).expand(3000, 3, 3)
        same &= torch.equal(Tn.scan(p, R, c), To.scan(p, R, c))
        print(f"[test 2] key off, {label} ({'rot' if Tn.rot is not None else 'yaw'} path): height / penetration / scan bit-identical "
              f"to HEAD: {'PASS' if same else 'FAIL'}")
        ok &= same
    return ok


def test_zones(gt, SC, PH, seed=2):
    """acp/zones.py Zones._height with patches: (a) patches holding the global raster's own values give exactly the old (no patch)
    result; (b) with the real patches, at cell centres the bilinear height is max(boxes, the patch cell) = Terrain.height."""
    from acp.zones import Zones
    dev = A.DEV
    rng = np.random.default_rng(seed)
    sub = [gt["tiles"][k] for k in rng.choice(len(gt["tiles"]), 60, replace=False)]
    TG, flat = A.global_patches(sub, gt.get("tile_walls", {}), PH, SC, 373)
    Z = Zones.__new__(Zones); Z.env = type("E", (), {"terrain": TG})()
    P = TG.patch
    c = torch.as_tensor(rng.integers(0, len(sub), 2000), device=dev)
    i0, j0, nx, ny = (P[k][c].float() for k in ("i0", "j0", "nx", "ny"))
    x0, y0, res = PH[:3]
    fi = i0[:, None] - 5 + torch.rand(2000, 50, device=dev) * (nx[:, None] + 10)       # inside and around the patches
    fj = j0[:, None] - 5 + torch.rand(2000, 50, device=dev) * (ny[:, None] + 10)
    wx, wy = x0 + fi * res, y0 + fj * res
    # (a) patches = the global raster
    G = TG.raster["t"]
    cells = []
    for p in range(len(sub)):
        I = torch.arange(int(P["i0"][p]), int(P["i0"][p] + P["nx"][p]), device=dev); J = torch.arange(int(P["j0"][p]), int(P["j0"][p] + P["ny"][p]), device=dev)
        ok = (I[:, None] >= 0) & (I[:, None] < G.shape[0]) & (J[None] >= 0) & (J[None] < G.shape[1])
        cells.append(torch.where(ok, G[I.clamp(0, G.shape[0] - 1)][:, J.clamp(0, G.shape[1] - 1)], torch.zeros((), device=dev)).reshape(-1))
    real = P["flat"]
    P["flat"] = torch.cat(cells)
    a_new = Z._height(wx, wy, c)
    TG.patch = None
    a_old = Z._height(wx, wy, c)
    TG.patch = P; P["flat"] = real
    ok_a = torch.allclose(a_new, a_old, atol=1e-6)
    # (b) cell centres
    ci, cj = torch.round(fi), torch.round(fj)
    cx, cy = x0 + ci * res, y0 + cj * res
    b_z = Z._height(cx, cy, c)
    b_t = TG.height(cx, cy, c)
    ok_b = torch.allclose(b_z, b_t, atol=5e-3)        # fp32 cell index ~1e-4 off an integer leaves a ~1e-4 bilinear weight on a step
    print(f"[test 4] zones bilinear heights with patches: (a) patch = global raster -> old path: max diff "
          f"{float((a_new - a_old).abs().max()):.2e} {'PASS' if ok_a else 'FAIL'}; (b) at cell centres = Terrain.height: max diff "
          f"{float((b_z - b_t).abs().max()):.2e} {'PASS' if ok_b else 'FAIL'}")
    return ok_a and ok_b


def test_speed(gt, SC, PH):
    dev = A.DEV
    TG, flat = A.global_patches(gt["tiles"], gt.get("tile_walls", {}), PH, SC, 373)
    patch = TG.patch
    mb = flat.numel() * flat.element_size() / 2 ** 20
    C = len(gt["tiles"]); B, N = 12000, 187
    c = torch.randint(0, C, (B,), device=dev)
    sp = torch.tensor([t["spawn"][:2] for t in gt["tiles"]], device=dev)[c]
    wx = sp[:, :1] + torch.randn(B, N, device=dev); wy = sp[:, 1:] + torch.randn(B, N, device=dev)
    out = {}
    for label, pt in (("without patches", None), ("with patches", patch)):
        TG.patch = pt
        for _ in range(3):
            TG.height(wx, wy, c)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            TG.height(wx, wy, c)
        torch.cuda.synchronize(); out[label] = (time.time() - t0) / 20 * 1000
    TG.patch = patch
    print(f"[test 3] {torch.cuda.get_device_name()}: height at {B} envs x {N} points, K = {TG.K} boxes: "
          f"{out['without patches']:.2f} ms without, {out['with patches']:.2f} ms with patches; patches {C} routes, "
          f"{flat.numel() / 1e6:.1f} M cells, {mb:.0f} MB {flat.dtype}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--speed", action="store_true")
    a = ap.parse_args()
    g, s, p = a.files or DEFAULT
    gt = json.load(open(g)); SC, PH = A.load(s), A.load(p)
    ok = test_lookup(gt, SC, PH, a.n) & test_bit_identical(gt, SC) & test_zones(gt, SC, PH)
    if a.speed:
        test_speed(gt, SC, PH)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
