"""Item 6 of the v3 build (eval monitor, 2026-12-05; user 2026-12-04 ~10:50 pm PT: "wedges and 4x4s are important for the challenge.
lets add more similar routes with similar challenges to the training run", corrected ~10:55 pm PT: no beam-pile routes, "in place
turns right next to a beam - that is needed to be learned"). About doubles the routes of ext_wedge_field, ext_wedges,
ext_single_beams, ext_beam_fields on their existing tiles, modelled on the 36,000 failure review:
  beside   turn-in-place stop with flat footing 0.05-0.30 m from a raised edge (beam / wedge face, >= 5 cm), both sides, 90-180 deg
  onslope  (wedge families) turn stop on a gentle wedge face: plane over a 0.15 m disc 5-15 deg, residual <= 1.5 cm, 60-180 deg
  corner   (beam families) a route corner (60-110 deg) with flat footing 0.10-0.25 m from a raised beam, then a new 1-2 m leg
  cross    straight / curved crossings through the obstacle area at random angles (waypoints <= 1.5 m apart)
  away     a copy whose start faces 90-180 deg away from the first leg (a turn before the first obstacle)
Checks: inside the tile (+-3.6 m), the importer's "wall on the line" rule, stations and start on flat footing (or the onslope plane),
no station inside a solid of the tile, held-out separation from every eval-plan route of the same tile (> 85 % of the path within
0.20 m, or the same end within 0.3 m and > 60 % within 0.2 m, refused). The station audit (--tread) runs on the result afterwards.
Heights from the scan raster (beams and wedges are low: stand = scan there).

    python build_wb.py IN_GOAL SCAN.npz OUT_GOAL
"""
import collections
import json
import math
import sys

import numpy as np

IN, SCAN, OUTF = sys.argv[1:4]
FAMS = {"ext_wedge_field": "wedge_field", "ext_wedges": "wedges", "ext_single_beams": "single_beams", "ext_beam_fields": "beam_fields"}
E5 = "/home/stickbot/Projects/terrain-park/terrains/extended_v5"
PLANS = ["/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/models/acp_depth/routes_plan_20261201.json",
         "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/models/acp_depth/routes_plan_20261202_4x4_stairs.json",
         "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/M_main_watch/routes_plan_20261203_gaitall_extra.json"]
rng = np.random.default_rng(20261205)
G = json.load(open(IN))
Z = np.load(SCAN); S = Z["grid"]; gx0, gy0, RES = float(Z["x0"]), float(Z["y0"]), float(Z["res"])
X0, TL, YB5 = 40.0, 8.0, 100.04918045759202                 # importer constants; y_base of the v5 rows (build log)
ROW5 = {"wedge_field": {0: 8, 1: 9, 2: 10}}                  # importer ROWS: stepping stones 0-4, nosed 5-7, wedge_field 8-10


def ij(x, y):
    return int(round((x - gx0) / RES)), int(round((y - gy0) / RES))


def h(x, y):
    i, j = ij(x, y); return float(S[i, j])


def patch(x, y, r):
    i, j = ij(x, y); n = int(math.ceil(r / RES))
    P = S[i - n:i + n + 1, j - n:j + n + 1]
    o = np.arange(-n, n + 1) * RES; D = np.hypot(*np.meshgrid(o, o, indexing="ij"))
    return P, D


def flat(x, y, r=0.12, tol=0.02):
    P, D = patch(x, y, r); v = P[D <= r]
    return float(v.max() - v.min()) <= tol


def raised(x, y, lo=0.05, hi=0.30, dz=0.05):
    """(distance to the nearest cell >= dz above the footing within hi, its direction) or None"""
    P, D = patch(x, y, hi + 0.04); z0 = h(x, y)
    m = (P >= z0 + dz) & (D <= hi) & (D >= lo)
    if not m.any() or ((P >= z0 + dz) & (D < lo)).any():
        return None
    n = (P.shape[0] - 1) // 2; ii, jj = np.nonzero(m); k = np.argmin(D[m])
    return float(D[m][k]), math.atan2((jj[k] - n) * RES, (ii[k] - n) * RES), float(P[m].max() - z0)


def plane(x, y, r=0.15):
    P, D = patch(x, y, r); n = (P.shape[0] - 1) // 2
    ii, jj = np.nonzero(D <= r); A = np.c_[(ii - n) * RES, (jj - n) * RES, np.ones(len(ii))]; b = P[ii, jj]
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return math.degrees(math.atan(math.hypot(c[0], c[1]))), float(np.abs(A @ c - b).max())


def blocked(pts):
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(math.dist(a, b) / 0.02)); k = np.arange(n + 1) / n
        ii = np.clip(np.round((a[0] + (b[0] - a[0]) * k - gx0) / RES).astype(int), 0, S.shape[0] - 1)
        jj = np.clip(np.round((a[1] + (b[1] - a[1]) * k - gy0) / RES).astype(int), 0, S.shape[1] - 1)
        hs = S[ii, jj]
        if float(hs.max()) > max(float(hs[0]), float(hs[-1])) + 0.6 and float(np.diff(hs).max()) >= 0.45:
            return True
    return False


def dense(P, step=0.05):
    P = np.asarray(P, float)
    return np.concatenate([P[:1]] + [P[k] + (P[k + 1] - P[k]) * (np.arange(1, m + 1) / m)[:, None]
                                     for k in range(len(P) - 1) for m in [max(1, int(math.ceil(np.linalg.norm(P[k + 1] - P[k]) / step)))]])


def path_dist(Sm, Q):
    d = np.full(len(Sm), np.inf)
    for a, b in zip(Q[:-1], Q[1:]):
        t = np.clip((Sm - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(a + t[:, None] * (b - a) - Sm, axis=1))
    return d


def in_solid(W, P):
    if not len(W):
        return False
    for w in W:
        c, hh, q = np.array(w[:3]), np.array(w[3:6]), w[6:10]
        wq, xq, yq, zq = q
        R = np.array([[1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * wq), 2 * (xq * zq + yq * wq)],
                      [2 * (xq * yq + zq * wq), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * wq)],
                      [2 * (xq * zq - yq * wq), 2 * (yq * zq + xq * wq), 1 - 2 * (xq * xq + yq * yq)]])
        L = (P - c) @ R
        if np.all(np.abs(L) <= hh, axis=1).any():
            return True
    return False


wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
# ---- tiles, centres, eval routes (held out)
by = collections.defaultdict(list)
for t in G["tiles"]:
    if t["family"] in FAMS and (t.get("info") or {}).get("tile_id"):
        by[t["info"]["tile_id"]].append(t)


def centre(tid, ts):
    typ = FAMS[ts[0]["family"]]; L = int(tid.split("_L")[1].split("_")[0]); v = int(tid.rsplit("_v", 1)[1])
    cx = X0 + TL * (L % 10) + TL / 2
    if typ in ROW5:
        return cx, YB5 + TL * ROW5[typ][v] + TL / 2
    return cx, TL * math.floor(ts[0]["spawn"][1] / TL) + TL / 2


ev = collections.defaultdict(list)
srcj = {typ: {t["tile_id"]: t for t in json.load(open(f"{E5}/{typ}.json"))["tiles"]} for typ in set(FAMS.values())}
for pf in PLANS:
    for c in json.load(open(pf))["courses"]:
        if c[0] in srcj and c[1] in srcj[c[0]]:
            r = srcj[c[0]][c[1]]["routes"][int(c[2])]
            ev[c[1]].append(np.array([r["start"][:2]] + [w[:2] if isinstance(w, (list, tuple)) else [w["x"], w["y"]] for w in r["waypoints"]], float))
rep = collections.defaultdict(collections.Counter)
new = []
for tid, ts in sorted(by.items()):
    fam = ts[0]["family"]; cx, cy = centre(tid, ts)
    allp = np.array([p for t in ts for p in [t["spawn"][:2]] + [w[:2] for w in t["route"]]])
    if np.abs(allp - [cx, cy]).max() > 4.05:
        rep[fam]["tile centre doubtful: skipped"] += 1; continue
    W = G["tile_walls"].get(tid, [])
    evw = [e + [cx, cy] for e in ev.get(tid, [])]
    base = [t for t in ts if not t["name"].endswith(("_tip", "_bt", "_mt")) and "_wb" not in t["name"]]
    want = len(ts)
    kinds = ["beside", "beside", "cross", "away"] + (["onslope", "cross"] if fam in ("ext_wedge_field", "ext_wedges") else ["corner", "beside"])
    made, tries, side_next = 0, 0, 1
    while made < want and tries < want * 40:
        tries += 1
        kind = kinds[tries % len(kinds)]; src = base[int(rng.integers(len(base)))] if base else ts[int(rng.integers(len(ts)))]
        pts = [list(src["spawn"][:2])] + [list(w[:2]) for w in src["route"]]
        flags = [0.0] + [w[4] for w in src["route"]]; hds = [src["spawn"][3]] + [w[3] for w in src["route"]]
        route = None; sp_h = None
        if kind in ("beside", "onslope", "corner"):
            Sd = []
            for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
                m = max(1, int(math.dist(a, b) / 0.04))
                Sd += [(k, a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, math.atan2(b[1] - a[1], b[0] - a[0])) for u in np.arange(m) / m]
            if not Sd:
                continue
            order = rng.permutation(len(Sd))
            hit = None
            for q in order[:400]:
                k, x, y, hd = Sd[q]
                if np.abs(np.array([x, y]) - [cx, cy]).max() > 3.4 or math.dist((x, y), pts[0]) < 0.6:
                    continue
                if kind == "onslope":
                    sl, res_ = plane(x, y)
                    if 5.0 <= sl <= 15.0 and res_ <= 0.015 and not raised(x, y, 0.0, 0.18, 0.04):
                        hit = (k, x, y, hd, None); break
                    continue
                if not flat(x, y):
                    continue
                lo, hi = (0.05, 0.30) if kind == "beside" else (0.10, 0.25)
                rr = raised(x, y, lo, hi, 0.05 if kind == "beside" else 0.12)
                if rr is None:
                    continue
                side = 1 if wrap(rr[1] - hd) > 0 else -1
                if kind == "beside" and side != side_next:
                    continue
                hit = (k, x, y, hd, rr); break
            if hit is None:
                rep[fam]["no spot: " + kind] += 1; continue
            k, x, y, hd, rr = hit
            mag = math.radians(rng.uniform(90 if kind != "onslope" else 60, 180)) * rng.choice((-1, 1))
            if kind == "corner":
                ang = hd + math.radians(rng.uniform(60, 110)) * rng.choice((-1, 1)); Lg = rng.uniform(1.0, 2.0)
                d = (x + Lg * math.cos(ang), y + Lg * math.sin(ang))
                if np.abs(np.array(d) - [cx, cy]).max() > 3.4 or not flat(*d, r=0.15):
                    rep[fam]["corner: end off tile / not flat"] += 1; continue
                P2 = pts[:k + 1] + [[x, y], list(d)]; F2 = flags[:k + 1] + [0.0, 1.0]
                route = [[p[0], p[1], 0.0, 0.0, f] for p, f in zip(P2[1:], F2[1:])]
            else:
                route = [[p[0], p[1], 0.0, hds[j + 1], flags[j + 1]] for j, p in enumerate(pts[1:])]
                route[k:k] = [[x, y, 0.0, hd, 0.0], [x, y, 0.0, wrap(hd + mag), 1.0]]
            if kind == "beside":
                side_next = -side_next
        elif kind == "away":
            route = [[p[0], p[1], 0.0, hds[j + 1], flags[j + 1]] for j, p in enumerate(pts[1:])]
            h0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
            sp_h = wrap(h0 + math.radians(rng.uniform(90, 180)) * rng.choice((-1, 1)))
            pts = pts[:1]
        else:  # cross
            th = rng.uniform(-math.pi, math.pi); u = np.array([math.cos(th), math.sin(th)]); nrm = np.array([-u[1], u[0]])
            off = rng.uniform(-1.5, 1.5); half = rng.uniform(2.4, 3.2)
            a = np.array([cx, cy]) + nrm * off - u * half; b = np.array([cx, cy]) + nrm * off + u * half
            bend = rng.uniform(-1.2, 1.2) if rng.random() < 0.5 else 0.0
            m = np.array([cx, cy]) + nrm * (off + bend)
            n = max(2, int(math.ceil(2 * half / 1.5)))
            P2 = [((1 - s) ** 2) * a + 2 * (1 - s) * s * m + s * s * b for s in np.linspace(0, 1, n + 1)]
            if np.abs(np.array(P2) - [cx, cy]).max() > 3.5:
                rep[fam]["cross: off tile"] += 1; continue
            if not (flat(*P2[0], r=0.2) and flat(*P2[-1], r=0.15)):
                rep[fam]["cross: start / end not flat"] += 1; continue
            pts = [list(P2[0])]
            route = [[p[0], p[1], 0.0, 0.0, 1.0 if q == len(P2) - 1 else 0.0] for q, p in enumerate(P2[1:], 1)]
        # heights, headings
        sp = [pts[0][0], pts[0][1], h(*pts[0][:2]), 0.0]
        prev = sp[:2]
        for w in route:
            w[2] = h(w[0], w[1])
            if w[4] < 0.5 or kind == "cross" or kind == "corner":
                if math.dist(prev, w[:2]) > 1e-3 and not (w[4] > 0.5 and kind in ("beside", "onslope") and math.dist(prev, w[:2]) < 1e-3):
                    w[3] = math.atan2(w[1] - prev[1], w[0] - prev[0])
            prev = w[:2]
        sp[3] = sp_h if sp_h is not None else math.atan2(route[0][1] - sp[1], route[0][0] - sp[0])
        P = [sp[:2]] + [w[:2] for w in route]
        # checks
        if np.abs(np.array(P) - [cx, cy]).max() > 3.6:
            rep[fam]["refused: off tile"] += 1; continue
        if blocked(P):
            rep[fam]["refused: wall on the line"] += 1; continue
        st = np.array([[w[0], w[1], w[2] + 0.10] for w in route if w[4] > 0.5] + [[sp[0], sp[1], sp[2] + 0.10]])
        if in_solid(W, st):
            rep[fam]["refused: station / start inside a solid"] += 1; continue
        if not flat(sp[0], sp[1], r=0.20, tol=0.03):
            rep[fam]["refused: start not flat"] += 1; continue
        Sm = dense(P)
        ho = False
        for e in evw:
            d = path_dist(Sm, e)
            if (d < 0.20).mean() > 0.85 or (math.dist(P[-1], e[-1]) < 0.3 and (d < 0.2).mean() > 0.6):
                ho = True; break
        if ho:
            rep[fam]["refused: held-out overlap"] += 1; continue
        made += 1
        nm = "%s_wb%d_%s" % (src["name"], made, kind)
        new.append(dict(src, name=nm, spawn=sp, route=route, info=dict(src.get("info") or {}, kind="wb_" + kind,
                                                                       wb_note="item 6, 2026-12-05 (build_wb.py)")))
        rep[fam]["added " + kind] += 1
    rep[fam]["tiles"] += 1; rep[fam]["routes before"] += len(ts)
    if made < want:
        rep[fam]["tiles short of double"] += 1
names = {t["name"] for t in G["tiles"]}
assert not any(t["name"] in names for t in new) and len({t["name"] for t in new}) == len(new)
G["tiles"] = G["tiles"] + new
G["note"] += " | item 6 (2026-12-05, build_wb.py): + wedge / 4x4 routes (beside / onslope / corner / cross / away) on ext_wedge_field, ext_wedges, ext_single_beams, ext_beam_fields"
json.dump(G, open(OUTF, "w"))
for f, c in rep.items():
    print(f, dict(c), "added", sum(v for k, v in c.items() if k.startswith("added")))
print("TOTAL new", len(new), "tiles", len(G["tiles"]))
