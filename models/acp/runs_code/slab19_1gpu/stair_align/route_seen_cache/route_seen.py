"""Per-route seen maps (coordinator 2026-12-01; user: "make sure such discrepancies don't creep up into training or evals and result in
sim to real gap"). What the policy reads as ground height must be what the physics stands on. The global scan raster (cfg "hmap") was
stamped separately from the solids, and one global raster rebuilt from all wall boxes cannot be right either (goal tiles overlap with
different solid sets). So each goal tile gets its own local patch of the global grid's cells:

    patch = max(physics raster ("hmap_phys"), tops of the route's slotted walls (Dataset.goal_walls), tops of the tile's boxes)

over the bounding box of spawn + route +- MARGIN m, each box's top taken at the cell centres with Terrain's own slab test (a Terrain is
built per tile from the same boxes and queried at the centres, so the numbers are Terrain.height's), then cracks narrower than a cell
(hair gaps between abutting boxes, checked on the exact physics half a cell either side) filled (fill_cracks). Boxes whose bottom is above
OVERHEAD_Z above the ground under them (door headers; overhead()) are left out: the robot walks under them. Stored flat (row-major, per-patch offset) in one tensor, fp32
(fp16 with cfg "route_seen_fp16"): 0.77 GB fp32 for goal_tiles_v5u where a padded (P, 314, 288) tensor would take 2.06 GB.

Dataset (cfg "route_seen_maps": true) calls build() and Terrain.set_route_seen(); goal tiles read their own patch, reference clips with
"props_as_walls" read their route's patch; outside a patch the global raster as before.
"""
import math
import numpy as np
import torch

MARGIN, OVERHEAD_Z = 2.5, 1.2


def quat_R(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_bottom(b):
    """lowest corner z of a box dict (centre, half, quat or yaw)"""
    from gear_sonic.supermimic.terrain import box_quat
    h = np.asarray(b["half"], float); R = quat_R(box_quat(b))
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T
    return float(b["center"][2]) + float(c[:, 2].min())


def route_z(route_xyz, step=0.1):
    """(m, 3) polyline (spawn + waypoints: x, y, floor z) sampled every `step` m, for overhead()'s route floor"""
    P = np.asarray(route_xyz, float)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def overhead(boxes, phys, grid, device, clear=OVERHEAD_Z, route=None):
    """[bool] per box: overhead = the feet stand under it. A box whose bottom is more than `clear` above the median ground under its
    footprint (physics raster + the boxes whose bottom is lower than its own) is overhead: door headers (bottom ~2 m over the floor). An
    absolute "bottom above 1.2 m" test also dropped the elevated tread plates of the high stairs (nosed_stairs_L9: 3.7 cm plates with
    bottoms at 1.28-1.5 m resting on their risers) and the top treads of goal_stairs L8 (bottom 1.26 m); those have ground right under
    them and stay. route (m, 3: x, y, floor z, from route_z): the ground under the box is at least the route's floor at the route point
    nearest the box, so a handrail beside a flight (bottom 1.79 m over the floor below the flight, at the robot's hip on the flight;
    ext_stairs_L5_v2) is seen. Boxes with bottom <= clear are never overhead (unchanged)."""
    from gear_sonic.supermimic.terrain import Terrain, box_quat
    x0, y0, res = grid
    bot = [box_bottom(b) for b in boxes]
    out = [False] * len(boxes)
    for k, b in enumerate(boxes):
        if bot[k] <= clear:
            continue
        h = np.asarray(b["half"], float); R = quat_R(box_quat(b))
        cr = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T + np.asarray(b["center"], float)
        I = np.arange(math.floor((cr[:, 0].min() - x0) / res), math.ceil((cr[:, 0].max() - x0) / res) + 1)
        J = np.arange(math.floor((cr[:, 1].min() - y0) / res), math.ceil((cr[:, 1].max() - y0) / res) + 1)
        X, Y = np.meshgrid(x0 + I * res, y0 + J * res, indexing="ij")
        # footprint cell centres + the box centre (a box thinner than a cell still has one footprint point)
        wx = torch.as_tensor(np.append(X.reshape(-1), float(b["center"][0]))[None], dtype=torch.float32, device=device)
        wy = torch.as_tensor(np.append(Y.reshape(-1), float(b["center"][1]))[None], dtype=torch.float32, device=device)
        c0 = torch.zeros(1, dtype=torch.long, device=device)
        foot = Terrain(["t"], {"t": [b]}, device, "", world_slots=True).height(wx, wy, c0)[0] > 0
        below = [o for i, o in enumerate(boxes) if i != k and bot[i] < bot[k]]   # anything starting lower supports it (overlaps too)
        ii = np.append(I[:, None].repeat(len(J), 1).reshape(-1), round((float(b["center"][0]) - x0) / res)).astype(int)
        jj = np.append(J[None, :].repeat(len(I), 0).reshape(-1), round((float(b["center"][1]) - y0) / res)).astype(int)
        ok = (ii >= 0) & (ii < phys.shape[0]) & (jj >= 0) & (jj < phys.shape[1])
        g = torch.as_tensor(np.where(ok, phys[ii.clip(0, phys.shape[0] - 1), jj.clip(0, phys.shape[1] - 1)], 0.0), dtype=torch.float32, device=device)
        if below:
            g = torch.maximum(g, Terrain(["t"], {"t": below}, device, "", world_slots=True).height(wx, wy, c0)[0])
        under = float(g[foot].median()) if bool(foot.any()) else float(g[-1])   # median: a nosing's overhang past its riser is not a gap
        if route is not None and len(route):
            under = max(under, float(route[np.argmin(((route[:, :2] - np.asarray(b["center"][:2], float)) ** 2).sum(1)), 2]))
        out[k] = bot[k] - under > clear
    return out


def walls_as_boxes(W):
    """(n, 10) wall rows (centre, half, quat wxyz; park rows at z -50 dropped) -> box dicts"""
    W = np.asarray(W, dtype=np.float64)
    return [dict(center=list(w[0:3]), half=list(w[3:6]), quat=list(w[6:10])) for w in W if w[2] > -40.0]


def patch_window(spawn, route, grid, shape, margin=MARGIN):
    """global cell window (i0, j0, nx, ny) of spawn + route +- margin"""
    x0, y0, res = grid
    P = np.array([spawn[:2]] + [w[:2] for w in route], dtype=np.float64)
    lo, hi = P.min(0) - margin, P.max(0) + margin
    i0, j0 = int(math.floor((lo[0] - x0) / res)), int(math.floor((lo[1] - y0) / res))
    i1, j1 = int(math.ceil((hi[0] - x0) / res)), int(math.ceil((hi[1] - y0) / res))
    return i0, j0, i1 - i0 + 1, j1 - j0 + 1


def tile_patch(boxes, phys, grid, win, device, overhead_z=OVERHEAD_Z, route=None, seen_grow=0.0):
    """(nx, ny) float32 patch: max(physics raster cells, Terrain.height of the boxes at the cell centres); overhead boxes (overhead()) out"""
    from gear_sonic.supermimic.terrain import Terrain
    x0, y0, res = grid
    i0, j0, nx, ny = win
    I = np.arange(i0, i0 + nx); J = np.arange(j0, j0 + ny)
    G = phys
    base = np.zeros((nx, ny), np.float32)
    ii, jj = I[(I >= 0) & (I < G.shape[0])], J[(J >= 0) & (J < G.shape[1])]
    if len(ii) and len(jj):
        base[ii[0] - i0:ii[-1] - i0 + 1, jj[0] - j0:jj[-1] - j0 + 1] = G[ii[0]:ii[-1] + 1, jj[0]:jj[-1] + 1]
    keep = [b for b, o in zip(boxes, overhead(boxes, phys, grid, device, overhead_z, route)) if not o]
    if seen_grow > 0:                                                  # ACP_SEEN_FOOTMAX: (patch, seen copy); seen = max over the map cell
        base_t = torch.as_tensor(base, device=device)
        base_s = torch.nn.functional.max_pool2d(base_t[None, None], 3, stride=1, padding=1)[0, 0]   # physics raster over 3 x 3 cells
        if not keep:
            return base_t, base_s
    if not keep:
        return torch.as_tensor(base, device=device)
    T = Terrain(["t"], {"t": keep}, device, "", world_slots=True)
    X, Y = np.meshgrid(x0 + I * res, y0 + J * res, indexing="ij")
    wx = torch.as_tensor(X.reshape(1, -1), dtype=torch.float32, device=device)
    wy = torch.as_tensor(Y.reshape(1, -1), dtype=torch.float32, device=device)
    c0 = torch.zeros(1, dtype=torch.long, device=device)
    top = T.height(wx, wy, c0).view(nx, ny)
    v = torch.maximum(torch.as_tensor(base, device=device), top)

    def half(cells, axis):                                             # exact heights half a cell either side of cell centres
        ci, cj = cells[:, 0].cpu().numpy(), cells[:, 1].cpu().numpy()
        cx, cy = x0 + (i0 + ci) * res, y0 + (j0 + cj) * res
        hs = []
        for sgn in (-0.5, 0.5):
            px, py = (cx + sgn * res, cy) if axis == 0 else (cx, cy + sgn * res)
            hs.append(T.height(torch.as_tensor(px[None], dtype=torch.float32, device=device),
                               torch.as_tensor(py[None], dtype=torch.float32, device=device), c0)[0])
        return torch.maximum(torch.stack(hs, 1), v[cells[:, 0], cells[:, 1]][:, None])
    if seen_grow > 0:                                                  # same overhead rule (keep) and crack fill on the seen copy
        # boxes grown by seen_grow + half a cell: a query reads its nearest cell, up to half a cell from the query point
        vs = torch.maximum(base_s, T.height(wx, wy, c0, grow=seen_grow + 0.5 * res).view(nx, ny))
        return fill_cracks(v, half), fill_cracks(vs, half)
    return fill_cracks(v, half)


def fill_cracks(v, half=None):
    """(nx, ny) patch -> cracks narrower than a cell filled. The solid sets have hair gaps between abutting boxes (stair risers, treads); a
    cell centre falling into one read 0 m between two 1.2 m treads (ext5c_stairs_L8_v6_r5) while every point a cell away stood on a box.
    A cell lower than both of its neighbours along x (or both along y) is raised to the lower of the two, but only where the exact physics
    is that high at both points half a cell to either side along that axis (half(cells, axis) -> (n, 2) heights): the gap is then narrower
    than a cell and cannot take a foot. A wider groove (a real 4-8 cm slot beside a stair, ext5_real_stairs_L9_v5) stays. Not the
    diagonals: those are the inside corner of every L-shaped step. Patch borders: the missing neighbour counts as the cell itself."""
    q = torch.nn.functional.pad(v[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    n = lambda a, b: q[1 + a:q.shape[0] - 1 + a, 1 + b:q.shape[1] - 1 + b]
    out = v.clone()
    for axis, f in ((0, torch.minimum(n(-1, 0), n(1, 0))), (1, torch.minimum(n(0, -1), n(0, 1)))):
        cand = (f > v).nonzero()
        if not len(cand) or half is None:
            continue
        h = half(cand, axis)                                          # (n, 2) exact heights at -res/2, +res/2 along the axis
        fv = f[cand[:, 0], cand[:, 1]]
        ok = h.amin(1) >= fv - 0.01
        c = cand[ok]
        out[c[:, 0], c[:, 1]] = torch.maximum(out[c[:, 0], c[:, 1]], fv[ok])
    return out


def build(tiles, phys, grid, device, fp16=False, margin=MARGIN, seen_grow=0.0, seen_out=None):
    """tiles: list of (spawn, route, box dicts). Returns flat, off, i0, j0, nx, ny (one entry per tile, in order). seen_grow > 0
    (ACP_SEEN_FOOTMAX): the footprint-max copy (same layout) is appended to the list seen_out as one flat tensor."""
    out, off, I0, J0, NX, NY, n = [], [], [], [], [], [], 0
    outs = []
    for spawn, route, boxes in tiles:
        win = patch_window(spawn, route, grid, phys.shape, margin)
        p = (tile_patch(boxes, phys, grid, win, device, route=route_z([spawn[:3]] + [w[:3] for w in route]), seen_grow=seen_grow))
        if seen_grow > 0:
            p, ps = p
            outs.append(ps.reshape(-1).to(torch.float16 if fp16 else torch.float32))
        out.append(p.reshape(-1).to(torch.float16 if fp16 else torch.float32))
        off.append(n); n += p.numel()
        I0.append(win[0]); J0.append(win[1]); NX.append(win[2]); NY.append(win[3])
    flat = torch.cat(out) if out else torch.zeros(1, device=device)
    if seen_grow > 0 and seen_out is not None:
        seen_out.append(torch.cat(outs) if outs else torch.zeros(1, device=device))
    return flat, off, I0, J0, NX, NY


# ---- cache (2026-12-07, coordinator: every launch rebuilt the 9,134 patches in ~24 min on each of 8 ranks while the GPUs idled).
# ACP_ROUTE_SEEN_CACHE (default 1; 0 = off, build as before). Key = sha256 over everything build() reads: every tile's spawn, route and
# box list (walls from Dataset.goal_walls included, i.e. wall_slots), the physics raster bytes + grid, fp16, SEEN_GROW, MARGIN,
# OVERHEAD_Z and the source of this file and gear_sonic/supermimic/terrain.py (Terrain's slab test). File = beside the goal tiles:
# <goal file>.routeseen_<key16>.pt, written to a temp name then os.replace (atomic). Rank 0 (env RANK, torchrun) builds on a miss; other
# ranks wait for the file (CACHE_WAIT s) and load it, building themselves only if it never appears. A write failure (read-only directory)
# only means no cache.
import os as _os
CACHE = _os.environ.get("ACP_ROUTE_SEEN_CACHE", "1") == "1"
CACHE_WAIT = float(_os.environ.get("ACP_ROUTE_SEEN_CACHE_WAIT", "5400"))


def cache_key(tiles, raster_phys, grid, fp16, seen_grow):
    import hashlib
    import json
    h = hashlib.sha256()
    h.update(json.dumps([[list(map(float, sp)), [list(map(float, w)) for w in rt], bx] for sp, rt, bx in tiles],
                        sort_keys=True, default=float).encode())
    g = np.ascontiguousarray(np.asarray(raster_phys["grid"].cpu() if torch.is_tensor(raster_phys["grid"]) else raster_phys["grid"]))
    h.update(str((g.shape, str(g.dtype), [float(x) for x in grid], fp16, float(seen_grow), MARGIN, OVERHEAD_Z)).encode())
    h.update(g.tobytes())
    here = _os.path.dirname(_os.path.abspath(__file__))
    for f in (_os.path.join(here, "route_seen.py"), _os.path.join(here, "..", "gear_sonic", "supermimic", "terrain.py")):
        h.update(open(f, "rb").read())
    return h.hexdigest()


def cache_path(cfg, tiles, raster_phys, grid, fp16, seen_grow):
    g = (cfg.get("goal_tiles") or {}).get("file")
    if not g:
        return None
    return g + ".routeseen_" + cache_key(tiles, raster_phys, grid, fp16, seen_grow)[:16] + ".pt"


def _build_cpu(tiles, phys, grid, device, fp16, seen_grow):
    so = []
    flat, off, i0, j0, nx, ny = build(tiles, phys, grid, device, fp16=fp16, seen_grow=seen_grow, seen_out=so)
    return flat, off, i0, j0, nx, ny, (so[0] if so else None)


def load_or_build(path, make):
    import time
    rank = int(_os.environ.get("RANK", "0") or 0)

    def _load():
        d = torch.load(path, map_location="cpu", weights_only=False)
        print(f"[data] route_seen cache hit: {_os.path.basename(path)}", flush=True)
        return d["flat"], d["off"], d["i0"], d["j0"], d["nx"], d["ny"], d["flat_seen"]
    if _os.path.exists(path):
        return _load()
    if rank != 0:
        t0 = time.time()
        while time.time() - t0 < CACHE_WAIT:
            if _os.path.exists(path):
                return _load()
            time.sleep(10)
        print(f"[data] route_seen cache: waited {CACHE_WAIT:.0f} s for rank 0, building here", flush=True)
        return make()
    out = make()
    flat, off, i0, j0, nx, ny, fs = out
    try:
        tmp = f"{path}.tmp{_os.getpid()}"
        torch.save(dict(flat=flat.cpu(), off=off, i0=i0, j0=j0, nx=nx, ny=ny, flat_seen=fs.cpu() if fs is not None else None), tmp)
        _os.replace(tmp, path)
        print(f"[data] route_seen cache written: {_os.path.basename(path)}", flush=True)
    except OSError as e:
        print(f"[data] route_seen cache not written ({e}); continuing without", flush=True)
    return out


def for_dataset(ds, cfg, raster_phys):
    """Dataset hook (cfg "route_seen_maps"): one patch per goal tile from its slotted walls (ds.goal_walls) and its boxes (the clip's
    Terrain props); props_as_walls clips -> their route's patch. Sets ds.terrain's patches; returns a short summary dict."""
    import time
    t0 = time.time()
    m, T = ds.motion, ds.terrain
    gt = cfg.get("_goal_tiles")
    if not gt or raster_phys is None:
        raise RuntimeError("cfg \"route_seen_maps\" needs goal tiles and a physics raster (\"hmap_phys\")")
    if T.raster is not None:
        r = T.raster
        assert (r["x0"], r["y0"], r["res"]) == (raster_phys["x0"], raster_phys["y0"], raster_phys["res"]), "scan and physics rasters differ in grid"
    grid = (raster_phys["x0"], raster_phys["y0"], raster_phys["res"])
    by = {f"s{len(cfg['sets']) - 1}/{t['name']}": t for t in gt["tiles"]}
    idx = {n: c for c, n in enumerate(m.names)}
    tiles, clip_of_patch = [], []
    for n, t in by.items():
        c = idx.get(n)
        if c is None:
            continue
        walls = walls_as_boxes(ds.goal_walls[c].cpu().numpy()) if getattr(ds, "wall_slots", 0) else []
        tiles.append((t["spawn"], t["route"], walls + list(t["boxes"])))
        clip_of_patch.append(c)
    from gear_sonic.supermimic.terrain import SEEN_GROW
    so = []
    fp16 = bool(cfg.get("route_seen_fp16", False))
    cpath = cache_path(cfg, tiles, raster_phys, grid, fp16, SEEN_GROW) if CACHE else None
    got = load_or_build(cpath, lambda: _build_cpu(tiles, raster_phys["grid"], grid, ds.device, fp16, SEEN_GROW)) if cpath else None
    if got is not None:
        flat, off, i0, j0, nx, ny, fs = got
        flat = flat.to(ds.device)
        if fs is not None:
            so.append(fs.to(ds.device))
    else:
        flat, off, i0, j0, nx, ny = build(tiles, raster_phys["grid"], grid, ds.device, fp16=fp16, seen_grow=SEEN_GROW, seen_out=so)
    patch_of = torch.full((len(m.names),), -1, dtype=torch.long)
    for p, c in enumerate(clip_of_patch):
        patch_of[c] = p
    tile_patch_of = {m.names[c].split("/", 1)[1]: p for p, c in enumerate(clip_of_patch)}
    n_ref = 0
    for n, r in (cfg.get("_clip_route") or {}).items():
        if n in idx and r in tile_patch_of:
            patch_of[idx[n]] = tile_patch_of[r]; n_ref += 1
    T.set_route_seen(flat, off, i0, j0, nx, ny, patch_of, grid, flat_seen=so[0] if so else None)
    s = dict(seen_footmax=bool(so), patches=len(tiles), ref_clips=n_ref, cells=int(flat.numel()), mb=round(flat.numel() * flat.element_size() / 2 ** 20, 1),
             s=round(time.time() - t0, 1))
    print(f"[data] route_seen_maps: {s['patches']} route patches, {s['ref_clips']} props_as_walls clips on their route's patch, "
          f"{s['cells'] / 1e6:.1f} M cells, {s['mb']} MB ({flat.dtype}), built in {s['s']} s", flush=True)
    return s
