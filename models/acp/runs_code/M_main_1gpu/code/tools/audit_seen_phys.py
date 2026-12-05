"""Seen vs physical ground height on every goal route and every reference clip (coordinator 2026-12-01; user: "make sure such
discrepancies don't creep up into training or evals and result in sim to real gap").

seen     = what the policy reads (Terrain.height): scan raster cfg "hmap" + the clip's props boxes; with route_seen_maps the route's patch
           (acp/route_seen.py) instead of the scan raster for goal tiles and props_as_walls clips.
physical = what the feet stand on: physics raster "hmap_phys" + the clip's props boxes + its wall slots (goal tiles: their tile_walls;
           props_as_walls clips: their route's tile_walls, as acp/data.py loads them); boxes more than 1.2 m above the ground under them
           (door headers; acp.route_seen.overhead) are left out of both: the feet stand under them.
Points: goal routes every 0.1 m along spawn -> waypoints and 0.3 / 0.6 m to both sides; reference clips every 0.1 m of root travel and
0.3 / 0.6 m to both sides. With ACP_SEEN_FOOTMAX=1 (seen = max over the 10 cm map cell) the upper bound is the highest physics within
SEEN_GROW + one cell of the point (the query's footprint plus edge placement); the lower bound is unchanged. A point is off when seen is outside the physical heights within one cell (+-res: the 4 cm grid places an edge
to within a cell; the point's own cell centre, where a raster samples, is one of the physical heights) by more than TOL; points whose physical height is 1.2 m or more above the route's floor (route waypoints' z; clips: root z - standing root height) are
not counted (inside a wall, a rail).

  python tools/audit_seen_phys.py DATA_CFG.json [--route-seen] [--clips] [--routes] [--out OUT.json] [--root-map FROM=TO]
  (old form, routes only:  python tools/audit_seen_phys.py GOAL_TILES.json SCAN.npz PHYS.npz [OUT.json])
"""
import argparse, json, math, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gear_sonic.supermimic.terrain import Terrain, SEEN_GROW   # SEEN_GROW: ACP_SEEN_FOOTMAX (seen = max over the 10 cm map cell)
from acp.route_seen import route_z

TOL, STAND_MAX, PHYS_CLEAR = 0.03, 1.2, 1.8   # m; PHYS_CLEAR: the physical side leaves out only boxes the robot (1.3 m) can walk under
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(f):
    z = np.load(f)
    return float(z["x0"]), float(z["y0"]), float(z["res"]), np.maximum(np.nan_to_num(z["grid"]), 0).astype(np.float32)


def ras(R, p):
    x0, y0, res, G = R
    i = np.round((p[:, 0] - x0) / res).astype(int); j = np.round((p[:, 1] - y0) / res).astype(int)
    ok = (i >= 0) & (i < G.shape[0]) & (j >= 0) & (j < G.shape[1])
    return np.where(ok, G[i.clip(0, G.shape[0] - 1), j.clip(0, G.shape[1] - 1)], 0)


def side_points(pts, step=0.1):
    """points every `step` along the polyline pts (n, 3: x, y, floor z) and 0.3 / 0.6 m to both sides -> (m, 2) points, (m,) floor z"""
    P, Z = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.linalg.norm(b[:2] - a[:2])
        if L < 1e-6:
            continue
        n = max(1, int(L / step)); d = (b[:2] - a[:2]) / L; nr = np.array([-d[1], d[0]])
        for k in range(n):
            c = a + (b - a) * k / n
            P += [c[:2] + o * nr for o in (-0.6, -0.3, 0.0, 0.3, 0.6)]; Z += [c[2]] * 5
    if not P:
        return np.asarray(pts, float)[:, :2], np.asarray(pts, float)[:, 2]
    return np.array(P), np.array(Z)


def thin_path(xy, step=0.1):
    """root xy path (T, 2) thinned to one point per `step` of travel"""
    keep, last = [0], xy[0]
    for k in range(1, len(xy)):
        if np.linalg.norm(xy[k, :2] - last[:2]) >= step:
            keep.append(k); last = xy[k]
    if keep[-1] != len(xy) - 1:
        keep.append(len(xy) - 1)
    return xy[keep]


def wall_rows(rows, slots, P=None):
    """tile_walls rows -> box dicts, slotted and clamped as acp/data.py does (nearest the polyline P first when over `slots`)"""
    if not rows:
        return []
    W = torch.tensor(rows, dtype=torch.float32)
    if slots and len(W) > slots:
        from acp.data import wall_order
        W = W[wall_order(W, torch.as_tensor(P, dtype=torch.float32))[:slots]]
    W[:, 3:6] = W[:, 3:6].clamp(min=0.005)
    return [dict(center=w[0:3].tolist(), half=w[3:6].tolist(), quat=w[6:10].tolist()) for w in W]


def _th(T, c, Q, seen=False, grow=None):
    q = torch.as_tensor(Q, dtype=torch.float32, device=T.device)
    return T.height(q[None, :, 0], q[None, :, 1], torch.tensor([c], device=T.device), seen=seen, grow=grow)[0].cpu().numpy()


def judge(seen, ph, zref, hi_fp=None):
    """seen (n,), ph (10, n) physical heights within one cell, zref (n,) floor height of the route / clip there -> (counted mask, off
    mask, worst m). Points whose physical height is STAND_MAX or more above zref (inside a wall, a rail) are not counted."""
    lo, hi = ph.min(0), ph.max(0)
    if hi_fp is not None:                                     # ACP_SEEN_FOOTMAX: seen may reach the highest physics in the cell footprint
        hi = np.maximum(hi, hi_fp)
    stand = ph[4] < zref + STAND_MAX
    err = np.maximum(lo - seen, seen - hi)
    off = stand & (err > TOL)
    return stand, off, float(err[off].max()) if off.any() else 0.0


def audit_one(P, zref, boxes, walls, SC, PH, patch=None, route=None):
    """seen / physical on points P for one clip: boxes = its Terrain props, walls = its wall slots, patch = (T_global, clip) or None"""
    res = PH[2]
    offs = [np.array([a, b]) * res for a in (-1, 0, 1) for b in (-1, 0, 1)]
    from acp.route_seen import overhead
    stand_on = [b for b, o in zip(boxes + walls, overhead(boxes + walls, PH[3], PH[:3], DEV, PHYS_CLEAR, route)) if not o]   # headers: the feet stand under them
    T = Terrain(["b", "p"], {"b": boxes, "p": stand_on}, DEV, "", world_slots=True)
    fm = SEEN_GROW > 0                                           # seen as training reads it (seen=True: footprint max when on)
    if patch is not None:
        seen = _th(patch[0], patch[1], P, seen=fm)
    else:
        seen = np.maximum(ras(SC, P), _th(T, 0, P, seen=fm)) if SC is not None else _th(T, 0, P, seen=fm)
    ctr = np.stack([PH[0] + np.round((P[:, 0] - PH[0]) / res) * res, PH[1] + np.round((P[:, 1] - PH[1]) / res) * res], -1)
    ph = np.stack([np.maximum(ras(PH, Q), _th(T, 1, Q)) for Q in [P + o for o in offs] + [ctr]])   # + the point's own cell centre
    hi_fp = None
    if fm:
        # footprint of a seen query: the 10 cm map cell (+-SEEN_GROW) plus one raster cell (edge placement, the 3 x 3 pooled raster):
        # the highest physics there = boxes grown by FP in their horizontal axes, raster max over the cells within FP
        FP = SEEN_GROW + res
        k = int(round(FP / res))
        ras_max = np.max(np.stack([ras(PH, P + np.array([a, b]) * res) for a in range(-k, k + 1) for b in range(-k, k + 1)]), 0)
        hi_fp = np.maximum(ras_max, _th(T, 1, P, grow=FP))
    return judge(seen, ph, zref, hi_fp)


def global_patches(tiles, TW, PH, SC, slots, extra_props=None):
    """one Terrain with every goal tile as a clip (props = its boxes, raster = scan) and the route patches set, as Dataset does"""
    from acp.route_seen import build, walls_as_boxes
    grid = PH[:3]
    spec = []
    for t in tiles:
        P = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]])
        spec.append((t["spawn"], t["route"], wall_rows(TW.get((t.get("info") or {}).get("tile_id"), []), slots, P) + list(t["boxes"])))
    so = []
    flat, off, i0, j0, nx, ny = build(spec, PH[3], grid, DEV, seen_grow=SEEN_GROW, seen_out=so)
    names = [t["name"] for t in tiles]
    T = Terrain(names, {t["name"]: t["boxes"] for t in tiles}, DEV, "", world_slots=True)
    if SC is not None:
        T.raster = dict(x0=SC[0], y0=SC[1], res=SC[2], grid=SC[3], t=torch.as_tensor(SC[3], device=DEV))
    T.set_route_seen(flat, off, i0, j0, nx, ny, list(range(len(tiles))), grid, flat_seen=so[0] if so else None)
    return T, flat


def audit_routes(gt, SC, PH, slots=373, route_seen=False):
    TW = gt.get("tile_walls", {})
    TG = global_patches(gt["tiles"], TW, PH, SC, slots)[0] if route_seen else None
    fam, rows = {}, []
    for c, t in enumerate(gt["tiles"]):
        pts = np.array([t["spawn"][:3]] + [w[:3] for w in t["route"]], dtype=float)
        walls = wall_rows(TW.get((t.get("info") or {}).get("tile_id"), []), slots, pts[:, :2])
        P, Z = side_points(pts)
        stand, off, worst = audit_one(P, Z, list(t["boxes"]), walls, SC, PH, (TG, c) if TG is not None else None, route_z(pts))
        r = dict(tile=t["name"], fam=t["family"], n=int(stand.sum()), off=int(off.sum()), worst=worst)
        rows.append(r); f = fam.setdefault(t["family"], [0, 0, 0, 0]); f[0] += 1; f[1] += r["off"]; f[2] += r["off"] > 0; f[3] += r["n"]
    return fam, rows


def audit_clips(cfg_path, route_seen=False, root_map=None):
    """every reference clip of a data cfg (acp.data.load_sets, filters and shifts included): seen vs physical along its root path"""
    from acp.data import load_sets
    cfg_txt = open(cfg_path).read()
    if root_map:
        cfg_txt = cfg_txt.replace(root_map[0], root_map[1])
    tmp = cfg_path + ".audit_tmp.json"
    open(tmp, "w").write(cfg_txt)
    try:
        clips, props, set_of, cfg = load_sets(tmp)
    finally:
        os.remove(tmp)
    d = cfg["dir"]
    SC = load(os.path.join(d, cfg["hmap"])) if cfg.get("hmap") else None
    PH = load(os.path.join(d, cfg["hmap_phys"])) if cfg.get("hmap_phys") else SC
    gt = cfg.get("_goal_tiles") or {}
    slots = int(cfg.get("wall_slots", 0))
    cw, cr = cfg.get("_clip_walls") or {}, cfg.get("_clip_route") or {}
    TG, tidx = None, {}
    if route_seen and gt:
        TG = global_patches(gt["tiles"], gt.get("tile_walls", {}), PH, SC, slots)[0]
        tidx = {t["name"]: c for c, t in enumerate(gt["tiles"])}
    sets, rows = {}, []
    goal_pre = f"s{len(cfg['sets']) - 1}/" if gt else None
    root_h = float(gt.get("stand_root_h", 0.67))
    tby = {t["name"]: t for t in gt.get("tiles", [])}
    for nm, c in clips.items():
        if goal_pre and nm.startswith(goal_pre):
            continue                                                   # goal tiles (audited as routes)
        xyz = np.asarray(c["root_trans_offset"]).astype(float) - np.array([0.0, 0.0, root_h])   # floor reference: root - standing root height
        P, Z = side_points(thin_path(xyz)) if len(xyz) > 1 else (xyz[:, :2], xyz[:, 2])
        walls = []
        if nm in cw:
            w_, path = cw[nm]
            rows_ = [list(b["center"]) + list(b["half"]) + list(b["quat"]) for b in w_]
            walls = wall_rows(rows_, slots, np.asarray(path)[::5])
        patch = (TG, tidx[cr[nm]]) if (TG is not None and nm in cr and cr[nm] in tidx) else None
        rt = tby.get(cr.get(nm))
        stand, off, worst = audit_one(P, Z, list(props.get(nm, [])), walls, SC, PH, patch,
                                      route_z([rt["spawn"][:3]] + [w[:3] for w in rt["route"]]) if rt else None)
        sname = os.path.basename(cfg["sets"][set_of[nm]]["pkl"]).replace(".pkl", "")
        fam = cfg["sets"][set_of[nm]].get("include_family")
        sname += ("@" + fam[0]) if fam else ""
        r = dict(clip=nm, set=sname, n=int(stand.sum()), off=int(off.sum()), worst=worst, props=len(props.get(nm, [])), walls=len(walls))
        rows.append(r); f = sets.setdefault(sname, [0, 0, 0, 0]); f[0] += 1; f[1] += r["off"]; f[2] += r["off"] > 0; f[3] += r["n"]
    return sets, rows


def summary(rows, key="tile"):
    """(units off, points off, points, worst m, worst unit) over rows; a unit is off when any point is off"""
    off_rows = [r for r in rows if r["off"] > 0]
    w = max(rows, key=lambda r: r["worst"]) if rows else None
    return dict(units=len(rows), units_off=len(off_rows), points_off=sum(r["off"] for r in rows), points=sum(r["n"] for r in rows),
                units_over_10cm=sum(1 for r in rows if r["worst"] > 0.10), worst_m=round(w["worst"], 3) if w else 0.0,
                worst=(w[key] if w and w["worst"] > 0 else ""))


def _print(title, groups, rows, key):
    print(f"== {title}: {json.dumps(summary(rows, key))}")
    print("group                                routes  points-off  with-off")
    for f, (n, o, ro, pts) in sorted(groups.items()):
        if o:
            print(f"{f[:36]:36s} {n:6d}  {o:6d} of {pts:7d}  {ro}")
    for r in sorted(rows, key=lambda r: -r["worst"])[:5]:
        if r["off"]:
            print("  worst", r[key], r["off"], "points, max %.0f cm" % (100 * r["worst"]))


def main():
    if len(sys.argv) >= 4 and sys.argv[1].endswith(".json") and sys.argv[2].endswith(".npz"):
        fam, rows = audit_routes(json.load(open(sys.argv[1])), load(sys.argv[2]), load(sys.argv[3]))
        if len(sys.argv) > 4:
            json.dump(rows, open(sys.argv[4], "w"))
        _print("routes", fam, rows, "tile"); return
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg"); ap.add_argument("--route-seen", action="store_true")
    ap.add_argument("--routes", action="store_true"); ap.add_argument("--clips", action="store_true")
    ap.add_argument("--out", default=""); ap.add_argument("--root-map", default="")
    a = ap.parse_args()
    rm = a.root_map.split("=", 1) if a.root_map else None
    out = {}
    if a.routes or not a.clips:
        c = json.loads(open(a.cfg).read().replace(*rm) if rm else open(a.cfg).read())
        g = c["goal_tiles"]["file"] if isinstance(c.get("goal_tiles"), dict) else c.get("goal_tiles")
        fam, rows = audit_routes(json.load(open(g)), load(os.path.join(c["dir"], c["hmap"])), load(os.path.join(c["dir"], c["hmap_phys"])),
                                 int(c.get("wall_slots", 0)), a.route_seen)
        _print("routes" + (" (route_seen_maps)" if a.route_seen else ""), fam, rows, "tile")
        out["routes"] = dict(summary=summary(rows, "tile"), rows=rows)
    if a.clips or not a.routes:
        sets, rows = audit_clips(a.cfg, a.route_seen, rm)
        _print("reference clips" + (" (route_seen_maps)" if a.route_seen else ""), sets, rows, "clip")
        out["clips"] = dict(summary=summary(rows, "clip"), rows=rows, sets=sets)
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
