"""Wall-cover reverse check (2026-12-07, docs/FINDINGS.md X24; user: "We cannot let [the robot] hit that board in any way").

For every goal tile of a data cfg: build its per-route seen patch as training does (acp/route_seen.tile_patch, the map the policy and the
slab19 wall-proximity term read), once as before (ACP_SEEN_TALL_WALLS off) and once with tall walls stamped (on). Then:
  (1) reverse check: every wall box (route_seen.tall_walls: top > 0.45 m and bottom < 1.2 m over the floor, raised rails included, not walked on) with cells
      inside the patch must show in it: max patch cell over the cells its footprint overlaps >= its top - TOL (5 cm). A miss = a wall the
      map-reading terms cannot see.
  (2) reward-hacking table for the wall-proximity term: along the route centreline (every 0.1 m, feet 0.10 m to each side, pelvis on
      the line), the term's per-second cost per body with the old radii (all bodies 1 at <= 0.05 m, 0 at 0.29 m) on the old map and with
      the proposed radii (feet 0.17 / 0.33 m, pelvis 0.25 / 0.41 m) on the new map; compared with standing at the spawn. A route whose
      unavoidable centreline cost is above the spawn's pays the robot for not walking it.
Usage: python tools/wall_cover_check.py --data <cfg.json> --out <dir> [--fams a,b] [--tiles-max N]
Writes <out>/wall_cover.json (per tile), <out>/wall_cover.md (summary) and <out>/DONE (or FAILED).
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
TOL = 0.05
W_WALL, WALL_H = 30.0, 0.45
OLD = dict(feet=(0.05, 0.29), pelvis=(0.05, 0.29))
NEW = dict(feet=(0.17, 0.33), pelvis=(0.25, 0.41))


def wall_bins(b, grid, win):
    """the wall's cells, binned along its long horizontal axis: [(ci, cj, required height)] per bin of one cell length. Cells = centres
    inside the box grown by half a cell (the cells its footprint overlaps); required = its exact top there (a tilted box's slab top)."""
    from acp.route_seen import box_corners, quat_R
    from gear_sonic.supermimic.terrain import Terrain, box_quat
    x0, y0, res = grid
    i0, j0, nx, ny = win
    cr = box_corners(b)
    ia = max(int(math.floor((cr[:, 0].min() - x0) / res)) - 1, i0); ib = min(int(math.ceil((cr[:, 0].max() - x0) / res)) + 1, i0 + nx - 1)
    ja = max(int(math.floor((cr[:, 1].min() - y0) / res)) - 1, j0); jb = min(int(math.ceil((cr[:, 1].max() - y0) / res)) + 1, j0 + ny - 1)
    if ib < ia or jb < ja:
        return []
    I, J = np.meshgrid(np.arange(ia, ib + 1), np.arange(ja, jb + 1), indexing="ij")
    X, Y = (x0 + I * res).reshape(-1), (y0 + J * res).reshape(-1)
    T = Terrain(["t"], {"t": [b]}, "cpu", "", world_slots=True)
    req = T.height(torch.as_tensor(X[None], dtype=torch.float32), torch.as_tensor(Y[None], dtype=torch.float32),
                   torch.zeros(1, dtype=torch.long), grow=0.5 * res)[0].numpy()
    m = req > 0
    if not m.any():
        return []
    R = quat_R(box_quat(b)); h = np.asarray(b["half"], float)
    ax = R[:2, 0] if h[0] >= h[1] else R[:2, 1]
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    s_ = (X[m] - b["center"][0]) * ax[0] + (Y[m] - b["center"][1]) * ax[1]
    k = np.floor(s_ / res).astype(int)
    ci, cj, rq = I.reshape(-1)[m] - i0, J.reshape(-1)[m] - j0, req[m]
    return [(ci[k == v], cj[k == v], rq[k == v]) for v in np.unique(k)]


def bilinear(P, grid, win, x, y):
    x0, y0, res = grid
    i0, j0, nx, ny = win
    fi, fj = (x - x0) / res - i0, (y - y0) / res - j0
    a, b = np.floor(fi).astype(int), np.floor(fj).astype(int)
    ax, ay = fi - a, fj - b
    at = lambda i, j: P[np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)]
    return at(a, b) * (1 - ax) * (1 - ay) + at(a + 1, b) * ax * (1 - ay) + at(a, b + 1) * (1 - ax) * ay + at(a + 1, b + 1) * ax * ay


def wall_cost(P, grid, win, cx, cy, ref, r0, r1):
    """slab19 step_d's probe (8 directions, radii 0.05 .. r1 every 4 cm): 1 at rmin <= r0, 0 at r1"""
    ang = np.arange(8) * math.pi / 4
    rad = np.arange(0.05, r1 + 1e-6, 0.04)
    px = cx[:, None, None] + rad[None, :, None] * np.cos(ang)[None, None]
    py = cy[:, None, None] + rad[None, :, None] * np.sin(ang)[None, None]
    hh = bilinear(P, grid, win, px, py)
    tall = (hh > ref[:, None, None] + WALL_H).any(-1)
    rmin = np.where(tall, rad[None], 9.0).min(-1)
    return np.clip((r1 - rmin) / (r1 - r0), 0.0, 1.0)


def route_costs(P, grid, win, pts, radii):
    """per point: cost per second (W_WALL x sum over left foot, right foot, pelvis) with the pelvis on the route line"""
    seg = []
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b[:2] - a[:2])))
        n = max(int(L / 0.1), 1)
        for k in range(n):
            s = k / n
            seg.append(np.r_[a[:3] + s * (b[:3] - a[:3]), math.atan2(b[1] - a[1], b[0] - a[0]) if L > 1e-3 else 0.0])
    seg.append(np.r_[pts[-1][:3], seg[-1][3] if seg else 0.0])
    Q = np.array(seg)
    nx_, ny_ = -np.sin(Q[:, 3]), np.cos(Q[:, 3])
    c = np.zeros(len(Q))
    for s in (-0.10, 0.10):
        c += wall_cost(P, grid, win, Q[:, 0] + s * nx_, Q[:, 1] + s * ny_, Q[:, 2], *radii["feet"])
    c += wall_cost(P, grid, win, Q[:, 0], Q[:, 1], Q[:, 2], *radii["pelvis"])
    return W_WALL * c


def gate_check(data_cfg, fams=None, log=None):
    """launch gate (acp/realism_gate.py wall_cover): the patches as this training builds them (ACP_SEEN_TALL_WALLS as set) for every
    goal tile of the trained families; returns (number of tall walls checked, [misses]). A miss = a wall bin with no cell >= top - TOL."""
    import acp.route_seen as RS
    import audit_seen_phys as AS
    c = json.load(open(data_cfg)); d = c["dir"]
    J = lambda f: f if os.path.isabs(f) else os.path.join(d, f)
    g = c["goal_tiles"]; gt = json.load(open(J(g["file"] if isinstance(g, dict) else g)))
    PH = AS.load(J(c["hmap_phys"])); grid, phys = PH[:3], PH[3]
    slots = int(c.get("wall_slots", 0)); TW = gt.get("tile_walls", {})
    nw, misses, t0 = 0, [], time.time()
    tiles = [t for t in gt["tiles"] if not fams or t["family"] in fams]
    for n, t in enumerate(tiles):
        pts = np.array([t["spawn"][:3]] + [w[:3] for w in t["route"]], dtype=float)
        boxes = AS.wall_rows(TW.get((t.get("info") or {}).get("tile_id"), []), slots, pts[:, :2]) + list(t["boxes"])
        win = RS.patch_window(t["spawn"], t["route"], grid, phys.shape)
        rz = RS.route_z([t["spawn"][:3]] + [w[:3] for w in t["route"]])
        wl = []
        P = RS.tile_patch(boxes, phys, grid, win, "cpu", route=rz, wall_out=wl).cpu().numpy()
        label = wl[0].cpu().numpy() if wl else np.zeros_like(P)
        keep = [b for b, o in zip(boxes, RS.overhead(boxes, phys, grid, "cpu", RS.OVERHEAD_Z, rz)) if not o]
        for k, fl, top in RS.tall_walls(keep, phys, grid, ctx=RS.LAST_CTX):
            bins = wall_bins(keep[k], grid, win)
            if not bins:
                continue
            nw += 1
            bad = [bn for bn in bins if not (P[bn[0], bn[1]] >= bn[2] - TOL).any() or not (label[bn[0], bn[1]] >= bn[2] - TOL).any()]
            if bad:
                misses.append("%s (%s): box centre %s half %s, top %.2f m over the floor, %d of %d cells along it not in the map" % (
                    t["name"], t["family"], [round(float(v), 3) for v in keep[k]["center"]], [round(float(v), 3) for v in keep[k]["half"]],
                    top - fl, len(bad), len(bins)))
        if log and n % 50 == 0:
            log("wall_cover %d / %d tiles, %.0f s" % (n + 1, len(tiles), time.time() - t0))
    return nw, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fams", default=""); ap.add_argument("--tiles-max", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import acp.route_seen as RS
    import audit_seen_phys as AS
    c = json.load(open(a.data)); d = c["dir"]
    J = lambda f: f if os.path.isabs(f) else os.path.join(d, f)
    g = c["goal_tiles"]; gt = json.load(open(J(g["file"] if isinstance(g, dict) else g)))
    PH = AS.load(J(c["hmap_phys"]))
    grid, phys = PH[:3], PH[3]
    slots = int(c.get("wall_slots", 0))
    TW = gt.get("tile_walls", {})
    fams = set(x for x in a.fams.split(",") if x)
    rows, t0 = [], time.time()
    tiles = [t for t in gt["tiles"] if not fams or t["family"] in fams]
    if a.tiles_max:
        tiles = tiles[:a.tiles_max]
    for n, t in enumerate(tiles):
        pts = np.array([t["spawn"][:3]] + [w[:3] for w in t["route"]], dtype=float)
        boxes = AS.wall_rows(TW.get((t.get("info") or {}).get("tile_id"), []), slots, pts[:, :2]) + list(t["boxes"])
        win = RS.patch_window(t["spawn"], t["route"], grid, phys.shape)
        rz = RS.route_z([t["spawn"][:3]] + [w[:3] for w in t["route"]])
        patches = {}
        wl = []
        for on in (0, 1):
            RS.TALL_WALLS = bool(on)
            patches[on] = RS.tile_patch(boxes, phys, grid, win, "cpu", route=rz, wall_out=wl if on else None).cpu().numpy()
        label = wl[0].cpu().numpy() if wl else np.zeros_like(patches[1])
        # walls the overhead rule keeps (an overhead box is left out of the map on purpose)
        keep_mask = RS.overhead(boxes, phys, grid, "cpu", RS.OVERHEAD_Z, rz)
        keep = [b for b, o in zip(boxes, keep_mask) if not o]
        miss = {0: [], 1: []}
        nw = 0
        for k, fl, top in RS.tall_walls(keep, phys, grid, ctx=RS.LAST_CTX):
            bins = wall_bins(keep[k], grid, win)
            if not bins:
                continue
            nw += 1
            for on in (0, 1):
                bad = [bn for bn in bins if not (patches[on][bn[0], bn[1]] >= bn[2] - TOL).any()
                       or (on and not (label[bn[0], bn[1]] >= bn[2] - TOL).any())]
                if bad:
                    b = keep[k]
                    miss[on].append(dict(center=[round(float(v), 3) for v in b["center"]], half=[round(float(v), 3) for v in b["half"]],
                                         top=round(top - fl, 3), bins_missing="%d/%d" % (len(bad), len(bins)),
                                         seen_in_missing=round(float(max(patches[on][bn[0], bn[1]].max() for bn in bad)) - fl, 3)))
        if t["family"] == "ext_app_nist" and os.environ.get("EVAL_CLASS_ROWS") and not hasattr(main, "_agree"):
            ec = json.load(open(os.environ["EVAL_CLASS_ROWS"]))
            nwall = len(AS.wall_rows(TW.get((t.get("info") or {}).get("tile_id"), []), slots, pts[:, :2]))
            kid = {id(b): k for k, b in enumerate(keep)}
            why = {}
            trk = set(k for k, _, _ in RS.tall_walls(keep, phys, grid, ctx=RS.LAST_CTX, why=why))
            tr = set(i for i in range(nwall) if kid.get(id(boxes[i])) in trk)
            ag = {}
            for k in range(nwall):
                if not wall_bins(boxes[k], grid, win):
                    continue                                          # outside this tile's map
                key = (ec.get(str(k), "?"), "wall" if k in tr else "not")
                if key in (("walk", "wall"), ("under", "wall"), ("wall", "not")):
                    print("  disagree", key, why.get(kid.get(id(boxes[k])), "not a candidate / outside"), k, [round(float(v), 2) for v in boxes[k]["center"]], [round(float(v), 3) for v in boxes[k]["half"]], flush=True)
                ag[key] = ag.get(key, 0) + 1
            main._agree = ag
            print("NIST agreement (eval class, training rule):", sorted(ag.items()), flush=True)
            json.dump({"%s|%s" % k: v for k, v in ag.items()}, open(os.path.join(a.out, "nist_agreement.json"), "w"))
        co = route_costs(patches[0], grid, win, pts, OLD); cn = route_costs(patches[1], grid, win, pts, NEW)
        rows.append(dict(tile=t["name"], fam=t["family"], level=t.get("level"), walls=nw, miss_old=miss[0], miss_new=miss[1],
                         cost_old=dict(spawn=round(float(co[0]), 2), mean=round(float(co.mean()), 2), max=round(float(co.max()), 2),
                                       share=round(float((co > 0).mean()), 3)),
                         cost_new=dict(spawn=round(float(cn[0]), 2), mean=round(float(cn.mean()), 2), max=round(float(cn.max()), 2),
                                       share=round(float((cn > 0).mean()), 3))))
        if n % 20 == 0:
            print("%d / %d tiles, %.0f s" % (n + 1, len(tiles), time.time() - t0), flush=True)
    json.dump(rows, open(os.path.join(a.out, "wall_cover.json"), "w"))
    fam = {}
    for r in rows:
        f = fam.setdefault(r["fam"], dict(tiles=0, walls=0, miss_old=0, miss_new=0, tiles_miss_old=0, tiles_miss_new=0, mean_old=[], mean_new=[],
                                          max_new=0.0, walk_over_spawn_new=0, walk_over_spawn_old=0))
        f["tiles"] += 1; f["walls"] += r["walls"]
        f["miss_old"] += len(r["miss_old"]); f["miss_new"] += len(r["miss_new"])
        f["tiles_miss_old"] += bool(r["miss_old"]); f["tiles_miss_new"] += bool(r["miss_new"])
        f["mean_old"].append(r["cost_old"]["mean"]); f["mean_new"].append(r["cost_new"]["mean"])
        f["max_new"] = max(f["max_new"], r["cost_new"]["max"])
        f["walk_over_spawn_new"] += r["cost_new"]["mean"] > r["cost_new"]["spawn"] + 1e-6
        f["walk_over_spawn_old"] += r["cost_old"]["mean"] > r["cost_old"]["spawn"] + 1e-6
    L = ["# Wall-cover reverse check and wall-term route costs (%s, %d tiles, %.0f s)" % (a.data, len(rows), time.time() - t0), "",
         "walls = tall wall boxes with cells in the route patch; miss = max patch cell over its footprint < top - 5 cm. Costs: wall term per "
         "second (30 x bodies) on the route centreline, mean over the route; walk>spawn = tiles whose route mean is above standing at the spawn.", "",
         "| family | tiles | walls | misses before (tiles) | misses after (tiles) | route cost/s before | after (proposed radii) | max after | walk>spawn before / after |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, f in sorted(fam.items()):
        L.append("| %s | %d | %d | %d (%d) | %d (%d) | %.2f | %.2f | %.1f | %d / %d |" % (k, f["tiles"], f["walls"], f["miss_old"], f["tiles_miss_old"], f["miss_new"],
                 f["tiles_miss_new"], np.mean(f["mean_old"]), np.mean(f["mean_new"]), f["max_new"], f["walk_over_spawn_old"], f["walk_over_spawn_new"]))
    L += ["", "## Misses after the fix (all)"] + ["- %s: %s" % (r["tile"], m) for r in rows for m in r["miss_new"]][:200]
    L += ["", "## Misses before the fix (first 300)"] + ["- %s: %s" % (r["tile"], m) for r in rows for m in r["miss_old"]][:300]
    open(os.path.join(a.out, "wall_cover.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:len(fam) + 8]))
    return sum(len(r["miss_new"]) for r in rows)


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1]
    try:
        m = main()
        open(os.path.join(out, "DONE"), "w").write("misses_after %d\n" % m)
    except Exception:
        traceback.print_exc()
        os.makedirs(out, exist_ok=True); open(os.path.join(out, "FAILED"), "w").write(traceback.format_exc())
        sys.exit(1)
