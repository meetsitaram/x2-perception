"""Station audit and fix (eval monitor, 2026-12-04; user: "check them and fix the routes.. so we know it is not a training unable
to master this route problem"). Every station (stand / turn in place / hold) of the ACP training goal file and of the eval route
plans: ground slope over the robot's footprint, distance to the tile edge, edge-blend band.

Slope at a spot: the steepest 0.10 m-baseline gradient (foot scale, central difference +-0.05 m, bilinear heights) over a disc of
0.30 m diameter (radius DISC_R), from the PHYSICS surface (training: the 4 cm phys raster + the route tile's solids, as
eval/tools/build_ramp_stand.py builds it; eval: the course grid ladder.tile builds, 2 cm). Gradients over EDGE_DEG (a riser, a block
side, a solid's face; a jump steeper than EDGE_DEG within 2.5 cm of the baseline, and points within EDGE_DIL of one) are not ground slope: counted as 'edge' instead. Edge-blend band: terrain-park extended_v5 `slopes` tiles
fade their height to 0 between 3.0 and 3.9 m from the tile centre (make_slopes.py EDGE), i.e. the last 1.0 m of the 8 m tile.

Unfair station: in the band, or slope > UNFAIR_DEG where the disc has no step edge or its plane fit is over 15 deg too (next to a
step the 4 cm raster smears the riser into 20-25 deg "slope" on stairs, beams and wedges: reported, not moved). The training
apparatus copies (ext_app_*) are not moved for slope: their stations are the apparatus's own (15 deg ramps; 21 deg is the slab joint). Fix: the nearest spot along the route within MOVE_MAX (arc length) with slope
<= TARGET_DEG, out of the band, no edge within CLEAR_R, (eval) wall clearance >= TURN_CLEAR and no new check_routes problem; same
heading target, same hold. None -> the station is dropped (the pass waypoint stays; an end station becomes a plain end point).

    python3 eval/tools/station_audit.py train <goal.json> <phys.npz> <scan.npz> <out_dir> [--fix <new_goal.json>]
    python3 eval/tools/station_audit.py eval <plan.json> <out_dir> [--fix <new_plan.json>]     (PA_TERRAIN_DIR = extended_v5)
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.ndimage import map_coordinates

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
DISC_R, BASE, EDGE_DEG, EDGE_DIL = 0.15, 0.10, 40.0, 0.045
UNFAIR_DEG, TARGET_DEG, MOVE_MAX, CLEAR_R, TURN_CLEAR = 20.0, 12.0, 1.0, 0.30, 0.30
BAND_IN = 3.0            # |local x| or |local y| beyond this: blend band (tile half 4.0, blend 3.0 -> 3.9, flat 0 beyond)
TURN_DEG = 20.0
EVAL_RES = None         # --res4: eval stations judged on a 4 cm raster like training's (2026-12-05)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def disc_pts(x, y, r=DISC_R, ds=0.02):
    a = np.arange(-r, r + 1e-9, ds)
    X, Y = np.meshgrid(a, a, indexing="ij")
    m = X ** 2 + Y ** 2 <= r * r + 1e-9
    return x + X[m], y + Y[m]


def slope_at(hf, x, y):
    """(steepest ground slope deg, edge seen, plane-fit slope deg) over the footprint disc; hf(xs, ys) -> heights"""
    xs, ys = disc_pts(x, y)
    o = np.linspace(-BASE / 2, BASE / 2, 5)                 # 5 heights along each axis over the 0.10 m baseline
    Hx = np.stack([hf(xs + d, ys) for d in o]); Hy = np.stack([hf(xs, ys + d) for d in o])
    step = np.tan(np.radians(EDGE_DEG)) * (o[1] - o[0])     # a jump steeper than EDGE_DEG within 2.5 cm: a step edge, not ground
    jump = (np.abs(np.diff(Hx, axis=0)) > step).any(0) | (np.abs(np.diff(Hy, axis=0)) > step).any(0)
    gx, gy = (Hx[-1] - Hx[0]) / BASE, (Hy[-1] - Hy[0]) / BASE
    s = np.degrees(np.arctan(np.hypot(gx, gy)))
    edge = bool(jump.any())
    if edge:                                                 # and every point within EDGE_DIL of one (the raster smears a step over a cell)
        J = np.c_[xs[jump], ys[jump]]
        jump = jump | (((xs[:, None] - J[None, :, 0]) ** 2 + (ys[:, None] - J[None, :, 1]) ** 2).min(1) <= EDGE_DIL ** 2)
    g = s[~jump]
    z = hf(xs, ys)
    A = np.c_[xs - x, ys - y, np.ones(len(xs))]
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    return (float(g.max()) if len(g) else 0.0), edge, math.degrees(math.atan(math.hypot(c[0], c[1])))


def clear_bump(hf, x, y, r=CLEAR_R):
    """largest height of the ground within r above the footprint plane (an obstacle next to the turn spot), m"""
    xs, ys = disc_pts(x, y, r, 0.03)
    z = hf(xs, ys)
    m = (xs - x) ** 2 + (ys - y) ** 2 <= DISC_R ** 2
    A = np.c_[xs - x, ys - y, np.ones(len(xs))]
    c, *_ = np.linalg.lstsq(A[m], z[m], rcond=None)
    return float((z - A @ c).max())


def arc(pts):
    P = np.asarray(pts, float)
    return P, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def at_s(P, cum, s):
    k = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(P) - 2))
    u = (s - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
    return P[k] + u * (P[k + 1] - P[k]), k


STAIR_TYPES = ("stairs", "nosed_stairs", "real_stairs", "ext_stairs", "ext_nosed_stairs", "ext_real_stairs", "nosed_stairs_sup", "ext_captured_stairs")   # 2026-12-05: + captured garage / home stairs, eval nosed copies with supports
TREAD = False            # --tread: a station on a stair tread mid-flight is unfair too (coordinator 2026-12-04, from the 36,000 failure review)
TREAD_MOVE = 2.0         # m along the route to the nearest landing / floor


def is_tread(hf, x, y):
    """on a stair tread mid-flight: a step edge within 0.25 m, and ground both 5-30 cm higher and 5-30 cm lower within 0.5 m"""
    xs, ys = disc_pts(x, y, 0.25, 0.02)
    o = np.linspace(-0.0125, 0.0125, 2)
    if not ((np.abs(hf(xs + 0.0125, ys) - hf(xs - 0.0125, ys)) > 0.03).any() or (np.abs(hf(xs, ys + 0.0125) - hf(xs, ys - 0.0125)) > 0.03).any()):
        return False
    z = float(hf(np.array([x]), np.array([y]))[0])
    X, Y = disc_pts(x, y, 0.5, 0.04)
    H = hf(X, Y)
    up, dn = H - z, z - H                                     # a riser is 5-30 cm: walls and handrails (higher) are not a next step
    return bool(((up > 0.05) & (up <= 0.30)).any() and ((dn > 0.05) & (dn <= 0.30)).any())


def find_spot(P, cum, s0, lo, hi, ok, mm=MOVE_MAX):
    """nearest arc position to s0 within [lo, hi] and mm where ok(x, y) holds: (s, xy, leg) or None"""
    cands = sorted(np.arange(max(lo, s0 - mm), min(hi, s0 + mm) + 1e-9, 0.04), key=lambda s: abs(s - s0))
    for s in cands:
        q, k = at_s(P, cum, s)
        if ok(float(q[0]), float(q[1])):
            return float(s), q, k
    return None


# ----------------------------------------------------------------------------------------------------------------- training
def train(goal, phys, scan, out, fix=None):
    import solid_course as SC
    G = json.load(open(goal))
    Z = np.load(phys)
    PG, x0, y0, res = Z["grid"].astype(np.float64), float(Z["x0"]), float(Z["y0"]), float(Z["res"])
    walls_of = {k: np.asarray(v, float).reshape(-1, 10) for k, v in G["tile_walls"].items()}
    cache = {}

    def surf(tid, app):
        """height function: phys raster (+ the route tile's solids' exact tops, not for the apparatus) around the query"""
        key = (tid, app)
        if key in cache:
            return cache[key]
        W = None if app else walls_of.get(tid)
        boxes = [(w[:3], w[3:6], SC.quat_R(w[6:10])) for w in W] if W is not None and len(W) else []
        win = {}

        def hf(xs, ys):
            xs, ys = np.asarray(xs, float), np.asarray(ys, float)
            i0 = int(math.floor((xs.min() - x0) / res)) - 2; i1 = int(math.ceil((xs.max() - x0) / res)) + 2
            j0 = int(math.floor((ys.min() - y0) / res)) - 2; j1 = int(math.ceil((ys.max() - y0) / res)) + 2
            kk = (i0 // 25, j0 // 25, i1 // 25 + 1, j1 // 25 + 1)
            if kk not in win:
                a0, b0, a1, b1 = kk[0] * 25, kk[1] * 25, kk[2] * 25 + 25, kk[3] * 25 + 25
                a0, b0 = max(a0, 0), max(b0, 0); a1, b1 = min(a1, PG.shape[0] - 1), min(b1, PG.shape[1] - 1)
                sub = PG[a0:a1 + 1, b0:b1 + 1].copy()
                if boxes:
                    gx, gy = x0 + res * np.arange(a0, a1 + 1), y0 + res * np.arange(b0, b1 + 1)
                    near = [b for b in boxes if gx[0] - 1 < b[0][0] < gx[-1] + 1 and gy[0] - 1 < b[0][1] < gy[-1] + 1]
                    if near:
                        sub = np.maximum(sub, SC.top_surface(gx, gy, near))
                if len(win) > 64:
                    win.clear()
                win[kk] = (a0, b0, sub)
            a0, b0, sub = win[kk]
            return map_coordinates(sub, [(xs - x0) / res - a0, (ys - y0) / res - b0], order=1, mode="nearest")
        if len(cache) > 8:
            cache.clear()
        cache[key] = hf
        return hf

    rows, newtiles = [], []
    cnt = collections.defaultdict(collections.Counter)
    for t in G["tiles"]:
        info = t.get("info") or {}
        fam, tid = t["family"], info.get("tile_id")
        app = fam.startswith("ext_app")
        in_raster = fam.startswith("ext_")
        route = [list(w) for w in t["route"]]
        pts = [t["spawn"][:2]] + [w[:2] for w in route]
        groups, k = [], 0                     # station groups: consecutive station wps at one spot
        while k < len(route):
            if route[k][4] >= 0.5:
                j = k
                while j + 1 < len(route) and route[j + 1][4] >= 0.5 and math.dist(route[j + 1][:2], route[k][:2]) < 0.02:
                    j += 1
                groups.append((k, j)); k = j + 1
            else:
                k += 1
        if not groups or not in_raster:
            cnt[fam]["stations"] += len(groups); cnt[fam]["not in raster (prop families)"] += len(groups) if not in_raster else 0
            newtiles.append(t); continue
        hf = surf(tid, app)
        slopes_tile = str(tid).startswith("slopes_") and info.get("source", "extended_v5") == "extended_v5"
        if not app and tid:
            P_ = np.array(pts, float)
            if str(info.get("source", "")).startswith("extended_v1"):
                cy = 8 * round((P_[:, 1].mean() - 4) / 8) + 4
            else:
                cy = 8 * round((P_[:, 1].mean() - 0.049) / 8) + 0.049
            cx = 8 * round((P_[:, 0].mean() - 4) / 8) + 4
        else:
            cx = cy = None
        # arc positions of the route points (spawn = point 0, route wp k = point k + 1)
        P, cum = arc(pts)
        changed, drop, moves = False, [], []
        for gi, (a, b) in enumerate(groups):
            x, y = route[a][:2]
            prev = next((q for q in reversed(pts[:a + 1]) if math.dist(q, (x, y)) > 0.05), pts[0])
            inc = math.atan2(y - prev[1], x - prev[0])
            turn = abs(math.degrees(wrap(route[a][3] - inc))) > TURN_DEG
            sl, edge, fit = slope_e(x, y)
            d_edge = (4.0 - max(abs(x - cx), abs(y - cy))) if cx is not None else None
            band = bool(slopes_tile and d_edge is not None and d_edge < 4.0 - BAND_IN)
            end = b == len(route) - 1
            r = dict(tile=t["name"], family=fam, tid=tid, wp=a, n_hold=b - a + 1, x=round(x, 3), y=round(y, 3), slope=round(sl, 1),
                     fit=round(fit, 1), edge=edge, d_edge=None if d_edge is None else round(d_edge, 2), band=band, turn=turn, end=end)
            c = cnt[fam]
            c["stations"] += 1; c["turn stations"] += turn; c["in blend band"] += band; c["edge in disc"] += edge
            c["> 15 deg"] += sl > 15; c["> 20 deg"] += sl > 20; c["> 25 deg"] += sl > 25
            tread = bool(fam in STAIR_TYPES and is_tread(hf, x, y))
            c["on stair tread"] += tread; r["tread"] = tread
            unfair = bool(band or (sl > UNFAIR_DEG and (not edge or fit > 15.0) and not app) or (TREAD and tread))
            r["unfair"] = unfair
            c["unfair"] += unfair
            if unfair and fix is not None:
                s0 = cum[a + 1]
                lo = (cum[groups[gi - 1][1] + 1] + 0.3) if gi > 0 else 0.5
                hi = s0 if end else (cum[groups[gi + 1][0] + 1] - 0.3 if gi + 1 < len(groups) else cum[-1] - 0.3)

                def ok(px, py):
                    if slopes_tile and cx is not None and max(abs(px - cx), abs(py - cy)) > BAND_IN:
                        return False
                    s_, e_, _ = slope_e(px, py)
                    return (s_ <= TARGET_DEG and not e_ and clear_bump(hf, px, py) <= 0.05
                            and not (TREAD and fam in STAIR_TYPES and is_tread(hf, px, py)))
                f = find_spot(P, cum, s0, lo, hi, ok, TREAD_MOVE if (TREAD and tread) else MOVE_MAX)
                if f is None and end:            # the last waypoint is always a station in training (env.py: station | last): cut the
                    f = find_spot(P, cum, s0, lo, hi, ok, 99.0)   # route back to the nearest fair spot instead
                    c["end cut back > 1 m"] += f is not None
                    c["end kept unfair (no fair spot)"] += f is None
                r["fix"] = None if f is None else dict(s_shift=round(f[0] - s0, 2), x=round(float(f[1][0]), 3), y=round(float(f[1][1]), 3),
                                                        slope=round(slope_e(*f[1])[0], 1))
                moves.append((a, b, f, end))
                changed = True
            rows.append(r)
        if changed:
            newtiles.append(rebuild_train(t, route, pts, P, cum, moves, hf, cnt[fam]))
        else:
            newtiles.append(t)
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out / "train_stations.json", "w"))
    json.dump({k: dict(v) for k, v in cnt.items()}, open(out / "train_counts.json", "w"), indent=1)
    if fix:
        G2 = dict(G, tiles=newtiles)
        G2["note"] = G["note"] + (" | v3 (eval monitor 2026-12-04, eval/tools/station_audit.py): stations in the slopes tiles' edge-blend band"
                                  " (last 1.0 m of the 8 m tile) or on > 20 deg ground moved along the route to the nearest spot <= 12 deg"
                                  " out of the band within 1.0 m (same heading target, same hold), else dropped; user 2026-12-04")
        json.dump(G2, open(fix, "w"))
    return cnt


def rebuild_train(t, route, pts, P, cum, moves, hf, c):
    """route with each moved station group re-inserted at its new arc position (or dropped)"""
    rm = set()
    ins = []                                   # (s, [wps]) to insert
    tail_cut = None
    for a, b, f, end in moves:
        grp = route[a:b + 1]
        x, y = route[a][:2]
        rm.update(range(a, b + 1))
        k_ = a + 1                              # point index in pts
        corner = (not end) and k_ + 1 < len(pts) and abs(wrap(math.atan2(pts[k_ + 1][1] - y, pts[k_ + 1][0] - x)
                                                              - math.atan2(y - pts[k_ - 1][1], x - pts[k_ - 1][0]))) > math.radians(3)
        pv = pts[k_ - 1]
        if end and f is None:                  # training always stands at the last waypoint: leave this one as it was
            continue
        if corner and math.dist(pv, (x, y)) > 0.02:      # keep the geometry: a pass point
            ins.append((cum[k_], [[x, y, route[a][2], math.atan2(y - pv[1], x - pv[0]), 0.0]]))
        if f is None:
            c["dropped"] += 1
            continue
        c["moved"] += 1
        s, q, _ = f
        z = float(hf(np.array([q[0]]), np.array([q[1]]))[0])
        ins.append((s + 1e-6, [[float(q[0]), float(q[1]), z, w[3], 1.0] for w in grp]))
        if end:
            tail_cut = s
    out = [(cum[k + 1], w) for k, w in enumerate(route) if k not in rm]
    for s, ws in ins:
        out += [(s, w) for w in ws]
    out.sort(key=lambda e: e[0])
    if tail_cut is not None:
        out = [e for e in out if e[0] <= tail_cut + 1e-5]
    new = [w for _, w in out]
    return dict(t, route=new, info=dict(t.get("info") or {}, station_fix="v3 2026-12-04"))


# ----------------------------------------------------------------------------------------------------------------- eval
def eval_plans(plan, out, fix=None):
    import ladder as L
    import check_routes as CR
    J = json.load(open(plan))
    rows, newc = [], []
    cnt = collections.defaultdict(collections.Counter)
    for c in J["courses"]:
        ttype, tid, ri = c[:3]
        name = "tp_%s_%s_r%d" % (ttype, tid, ri)
        co = L.tile(name, ttype, tid, ri)
        g = co.grid

        def hf(xs, ys, co=co):
            return map_coordinates(co.grid, [(np.asarray(xs) - co.x0) / co.res, (np.asarray(ys) - co.y0) / co.res], order=1, mode="nearest")
        slope_e = lambda x_, y_: slope_at(hf, x_, y_)
        if EVAL_RES:      # --res4 (2026-12-05, eval monitor): ONE station measure for training and eval = training's 4 cm physics raster.
            # The eval course grid (2 cm) is resampled to 4 cm at both cell phases; the verdict takes the worse phase (the 4 cm
            # training raster's alignment to a face is arbitrary). Treads and bumps are read on phase 0 of the same 4 cm raster.
            k_ = int(round(EVAL_RES / co.res))
            hfs = [(lambda xs, ys, G=co.grid[o::k_, o::k_], X0=co.x0 + o * co.res, Y0=co.y0 + o * co.res, R=co.res * k_:
                    map_coordinates(G, [(np.asarray(xs) - X0) / R, (np.asarray(ys) - Y0) / R], order=1, mode="nearest")) for o in range(k_)]
            hf = hfs[0]

            def slope_e(x_, y_, hfs=hfs):
                r_ = [slope_at(h_, x_, y_) for h_ in hfs]
                return max(v[0] for v in r_), all(v[1] for v in r_), max(v[2] for v in r_)   # an edge exempts only if every alignment sees it
        W = co.waypoints
        P, cum = arc(co.path())
        slopes_tile = ttype == "slopes"
        sts = [k for k, w in enumerate(W) if (w.get("hold_s") or 0) > 0]
        base_blk = None
        moves = []
        for gi, k in enumerate(sts):
            w = W[k]
            x, y = w["x"], w["y"]
            sl, edge, fit = slope_e(x, y)
            d_edge = 4.0 - max(abs(x), abs(y))
            band = slopes_tile and d_edge < 4.0 - BAND_IN
            turn = w.get("heading_deg") is not None
            end = k == len(W) - 1
            cc = cnt[ttype]
            cc["stations"] += 1; cc["turn stations"] += turn; cc["in blend band"] += band; cc["edge in disc"] += edge
            cc["> 15 deg"] += sl > 15; cc["> 20 deg"] += sl > 20; cc["> 25 deg"] += sl > 25
            tread = bool(ttype in STAIR_TYPES and is_tread(hf, x, y))
            cc["on stair tread"] += tread
            unfair = bool(band or (sl > UNFAIR_DEG and (not edge or fit > 15.0)) or (TREAD and tread))
            r = dict(tread=tread, route=name, wp=k, turn=turn, end=end, x=round(x, 3), y=round(y, 3), slope=round(sl, 1), fit=round(fit, 1), edge=edge,
                     d_edge=round(d_edge, 2), band=bool(band), unfair=unfair, name=w["name"])
            if unfair and fix is not None:
                if base_blk is None:
                    base_blk = {(b[1], b[2]) for b in CR.check(co)[1]}
                s0 = cum[k + 1]
                lo = cum[sts[gi - 1] + 1] + 0.3 if gi > 0 else 0.5
                hi = s0 if end else (cum[sts[gi + 1] + 1] - 0.3 if gi + 1 < len(sts) else cum[-1] - 0.3)
                g0 = float(co.height_patch(x, y, 0.10, np.max))
                c0 = co.wall_clearance(x, y, g0 + 0.03, g0 + 1.5)

                def ok(px, py):
                    if slopes_tile and max(abs(px), abs(py)) > BAND_IN:
                        return False
                    s_, e_, _ = slope_e(px, py)
                    if s_ > TARGET_DEG or e_ or clear_bump(hf, px, py) > 0.05:
                        return False
                    if TREAD and ttype in STAIR_TYPES and is_tread(hf, px, py):
                        return False
                    gz = float(co.height_patch(px, py, 0.10, np.max))
                    return co.wall_clearance(px, py, gz + 0.03, gz + 1.5) >= min(TURN_CLEAR, c0)
                f = find_spot(P, cum, s0, lo, hi, ok, TREAD_MOVE if (TREAD and tread) else MOVE_MAX)
                r["fix"] = None if f is None else dict(s_shift=round(f[0] - s0, 2), x=round(float(f[1][0]), 3), y=round(float(f[1][1]), 3),
                                                        slope=round(slope_e(*f[1])[0], 1))
                moves.append((k, f, end))
            rows.append(r)
            cc["unfair"] += unfair
        if moves:
            nw = rebuild_eval(W, P, cum, moves, cnt[ttype])
            co2 = L.Course(co.name, co.grid, co.x0, co.y0, co.res, [dict(b) for b in co.boxes], co.spawn, nw, co.sections[0], pad=False)
            co2.route.update({k: v for k, v in co.route.items() if k not in ("name", "sections")})
            blk = {(b[1], b[2]) for b in CR.check(co2)[1]}
            new_blk = {b for b in blk if b[1] not in {x[1] for x in base_blk}}
            if new_blk:
                cnt[ttype]["fix refused: new check_routes problem"] += 1
                rows[-1]["refused"] = sorted(map(str, new_blk))
                newc.append(list(c))
                continue
            newc.append([ttype, tid, ri, dict(waypoints=[{k: v for k, v in w.items() if k != "section"} for w in nw],
                                              fix="station_audit 2026-12-04" + (" res4" if EVAL_RES else ""), moves=[r_["fix"] for r_ in rows if r_["route"] == name and "fix" in r_])])
        else:
            newc.append(list(c))
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(plan).stem
    json.dump(rows, open(out / ("eval_stations_%s.json" % stem), "w"), indent=0)
    json.dump({k: dict(v) for k, v in cnt.items()}, open(out / ("eval_counts_%s.json" % stem), "w"), indent=1)
    if fix:
        json.dump(dict(J, courses=newc, note=J.get("note", "") + " | station fix (eval/tools/station_audit.py, 2026-12-04): courses with a 4th"
                       " element carry their fixed waypoint list (ladder.tile override)"), open(fix, "w"), indent=0)
    return cnt


def rebuild_eval(W, P, cum, moves, c):
    W = [dict(w) for w in W]
    out = [(cum[k + 1], w) for k, w in enumerate(W)]
    cut = None
    for k, f, end in moves:
        w = W[k]
        dup = (not end) and k > 0 and math.dist((W[k - 1]["x"], W[k - 1]["y"]), (w["x"], w["y"])) < 0.02   # a turn spot appended
        out = [e for e in out if e[1] is not w]
        if not dup and not (f is not None and end):          # keep the route point as a pass point (an end without a spot: plain end)
            out.append((cum[k + 1], dict(w, hold_s=0.0, heading_deg=None, tol=None, name="(%.2f, %.2f)" % (w["x"], w["y"]))))
        if f is None:
            c["dropped"] += 1
            continue
        c["moved"] += 1
        s, q, _ = f
        out.append((s + 1e-6, dict(w, x=float(q[0]), y=float(q[1]), name=w["name"] + " (moved %.2f m)" % (s - cum[k + 1]))))
        if end:
            cut = s
    out.sort(key=lambda e: e[0])
    if cut is not None:
        out = [e for e in out if e[0] <= cut + 1e-5]
    return [w for _, w in out]


if __name__ == "__main__":
    a = sys.argv[1:]
    fx = a[a.index("--fix") + 1] if "--fix" in a else None
    if "--res4" in a:
        EVAL_RES = 0.04; a.remove("--res4")
    if "--tread" in a:
        TREAD = True; a.remove("--tread")
    a = [x for i, x in enumerate(a) if x != "--fix" and (i == 0 or a[i - 1] != "--fix")]
    if a[0] == "train":
        cn = train(a[1], a[2], a[3], a[4], fx)
    else:
        cn = eval_plans(a[1], a[2], fx)
    keys = ["stations", "turn stations", "on stair tread", "in blend band", "> 15 deg", "> 20 deg", "> 25 deg", "edge in disc", "unfair", "moved", "dropped"]
    print("family | " + " | ".join(keys))
    for f, v in sorted(cn.items()):
        print(f, "|", " | ".join(str(v.get(k, 0)) for k in keys), "|", {k: x for k, x in v.items() if k not in keys})
