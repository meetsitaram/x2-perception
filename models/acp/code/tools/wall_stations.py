"""Goal tiles for the s3_ft1 restart (2026-12-01, user: "yes" to stations 0.25-0.35 m from walls / posts in ~5 % of goal routes, and
"i like the beam pile. Add beam pile back in the same restart").

Why: apparatus failures concentrate at button 3, which stands next to a tall wall (docs/FINDINGS.md "2026-12-01 Release perfect-map
score 42 -> 26": 6 stalls within 0.25 m of the station, 6 falls just before it); training routes rarely end that close to a wall.

What (one output file, nothing in the source files changes):
  1. base = the running goal tiles (v5u), in their order, so every existing goal clip keeps its index (the planner pool archive and
     the route-adaptive table are keyed by clip index; the stage-3 levels are carried by family name).
  2. + the ext_beam_pile routes of an import identical to v5u except SKIP_FAMILIES (v5v: same rasters, same tile_walls, the 5,683
     other routes identical; checked here again), appended at the end; "ext_beam_pile" appended to the family list.
  3. + wall-station variants, appended: a copy of a route whose final station moves to a point 0.25-0.35 m (footprint distance) from
     a tall box of the same tile (top >= floor + TALL_M, bottom <= floor + 0.15: a wall or post), facing it (+- 0.35 rad, as the
     apparatus buttons face their wall); the old last waypoint becomes a pass-through point. Same family, level, tile, walls.
     The new leg and the stand area are checked on the rasters: phys floor at the station within 3 cm of the route's floor, scan
     raster flat (<= floor + 4 cm) along the leg (0.15 m each side) and within 0.2 m of the station, the leg >= 0.24 m from every
     tall box and >= 0.15 m from the tile's route boxes. Number per (family, level) pool: share s_f of the pool's draw weight
     (turn routes count ACP_GOAL_TURN_REPEAT times), s_f = min(SHARE_CAP, SHARE * n_families / n_families_with_candidates), so the
     goal routes drawn overall are about SHARE wall-station routes (families draw equally).

    python tools/wall_stations.py --base goal_tiles_v5u.json --beam goal_tiles_v5v.json --hmap <scan.npz> --phys <phys.npz> --out <json>
"""
import argparse
import collections
import copy
import json
import math
import os

import numpy as np

SHARE = float(os.environ.get("WST_SHARE", "0.05"))
SHARE_CAP = float(os.environ.get("WST_SHARE_CAP", "0.15"))
D_LO, D_HI = 0.25, 0.35
TALL_M = 0.5
REACH_M = 2.0                      # the station moves at most this far from the old last waypoint
SUFFIX = "_wst"
HEAD_JIT = float(os.environ.get("WST_HEAD_JIT", "0.1"))   # station heading: squared up to the structure +- this (rad)
CONT_P = float(os.environ.get("WST_CONT_P", "0.5"))      # share of wall-station routes that go on: turn in place away, leg to the open side


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def foot_dist(W, P):
    """footprint distance (m) of points P (k, 2) to boxes W (n, 10); same convention as acp/data.py wall_order. (n, k)"""
    if len(W) == 0:
        return np.full((0, len(P)), np.inf)
    R = np.stack([quat_R(w[6:10]) for w in W])
    d = np.concatenate((P[None, :, :2] - W[:, None, :2], np.zeros((len(W), len(P), 1))), -1)
    loc = np.einsum("nji,nkj->nki", R, d)
    out = np.clip(np.abs(loc) - W[:, None, 3:6], 0, None)
    return np.linalg.norm(out[..., :2], axis=-1)


def z_extent(W):
    R = np.stack([quat_R(w[6:10]) for w in W])
    return np.einsum("ni,ni->n", np.abs(R[:, 2, :]), W[:, 3:6])        # half height of the (rotated) box


def boxes_arr(boxes):
    """tile "boxes" (center, half, yaw or quat) -> (n, 10)"""
    out = []
    for b in boxes or []:
        q = b.get("quat") or [math.cos(b.get("yaw", 0.0) / 2), 0.0, 0.0, math.sin(b.get("yaw", 0.0) / 2)]
        out.append(list(b["center"]) + list(b["half"]) + list(q))
    return np.asarray(out, dtype=np.float64).reshape(-1, 10)


class Raster:
    def __init__(self, path):
        z = np.load(path)
        self.g, self.x0, self.y0, self.res = z["grid"], float(z["x0"]), float(z["y0"]), float(z["res"])

    def __call__(self, P):
        i = np.round((P[:, 0] - self.x0) / self.res).astype(int)
        j = np.round((P[:, 1] - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.g.shape[0]) & (j >= 0) & (j < self.g.shape[1])
        h = np.full(len(P), np.nan)
        h[ok] = self.g[i[ok], j[ok]]
        return h


def disc(c, r, step=0.04):
    a = np.arange(-r, r + 1e-9, step)
    X, Y = np.meshgrid(a, a, indexing="ij")
    m = X ** 2 + Y ** 2 <= r * r
    return np.stack((c[0] + X[m], c[1] + Y[m]), -1)


def band(a, b, half=0.15, step=0.04):
    L = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(L / step)) + 1)
    t = np.linspace(0, 1, n)[:, None]
    u = (b - a) / max(L, 1e-9)
    nrm = np.array([-u[1], u[0]])
    pts = [a + t * (b - a) + nrm * o for o in np.arange(-half, half + 1e-9, step)]
    return np.concatenate(pts)


def candidate(tile, walls, scan, phys, rng, tries=24):
    """A wall-station variant of tile (dict) or None. walls: (n, 10) tall boxes of the tile's storage."""
    route = tile["route"]
    last = np.asarray(route[-1], dtype=np.float64)
    fz = last[2]
    if len(walls) == 0:
        return None
    ext = z_extent(walls)
    top, bot = walls[:, 2] + ext, walls[:, 2] - ext
    tall = walls[(top >= fz + TALL_M) & (bot <= fz + 0.15)]
    if len(tall) == 0:
        return None
    d_last = foot_dist(tall, last[None, :2])[:, 0]
    near = np.where(d_last <= REACH_M)[0]
    if len(near) == 0:
        return None
    rb = boxes_arr(tile.get("boxes"))
    for _ in range(tries):
        w = tall[rng.choice(near)]
        # nearest footprint point q of box w to the last waypoint, then step out along (last - q) to distance d
        R = quat_R(w[6:10])
        loc = R.T @ np.array([last[0] - w[0], last[1] - w[1], 0.0])
        ql = np.clip(loc, -w[3:6], w[3:6]); ql[2] = 0.0
        q = w[:2] + (R @ ql)[:2]
        u = last[:2] - q
        if np.linalg.norm(u) < 1e-6:
            continue
        u = u / np.linalg.norm(u)
        a = rng.uniform(-0.6, 0.6)                              # approach not always square to the face
        u = np.array([u[0] * math.cos(a) - u[1] * math.sin(a), u[0] * math.sin(a) + u[1] * math.cos(a)])
        d = rng.uniform(D_LO, D_HI)
        # search along the ray from q for the point at footprint distance d to w (rotated ray: not exactly d at q + d u)
        P = None
        for s in np.arange(0.05, 1.2, 0.01):
            x = q + u * s
            if foot_dist(w[None], x[None])[0, 0] >= d:
                P = x
                break
        if P is None:
            continue
        dw = foot_dist(tall, P[None])[:, 0]
        if not (D_LO <= dw.min() <= D_HI):                       # nearest tall box at 0.25-0.35 m (may be another one)
            continue
        if np.linalg.norm(P - last[:2]) > REACH_M or np.linalg.norm(P - last[:2]) < 0.05:
            continue
        hp = phys(P[None])[0]
        if not np.isfinite(hp) or abs(hp - fz) > 0.03:
            continue
        stand = scan(disc(P, 0.2))
        if not np.all(np.isfinite(stand)) or np.abs(stand - fz).max() > 0.03:
            continue
        leg = band(last[:2], P)
        hl = scan(leg)
        if not np.all(np.isfinite(hl)) or (hl - fz).max() > 0.04 or (hl - fz).min() < -0.04:
            continue
        legc = band(last[:2], P, half=0.0, step=0.02)
        if foot_dist(tall, legc).min() < 0.24:
            continue
        if len(rb) and foot_dist(rb, np.concatenate((legc, disc(P, 0.2)))).min() < 0.15:
            continue
        # face the structure squarely (coordinator / user 2026-12-01: at each competition station the robot turns toward the counter /
        # tall structure and presses the button): heading = towards the nearest footprint point of the nearest tall box, +- 0.1 rad
        jn = int(np.argmin(dw)); wn_ = tall[jn]; Rn = quat_R(wn_[6:10])
        lp = Rn.T @ np.array([P[0] - wn_[0], P[1] - wn_[1], 0.0]); qp = np.clip(lp, -wn_[3:6], wn_[3:6]); qp[2] = 0.0
        qn = wn_[:2] + (Rn @ qp)[:2]
        g = qn - P
        h_face = math.atan2(g[1], g[0])
        head = (h_face + rng.uniform(-HEAD_JIT, HEAD_JIT) + math.pi) % (2 * math.pi) - math.pi
        t = copy.deepcopy(tile)
        rt = [list(map(float, wp)) for wp in t["route"]]
        lg = P - last[:2]
        rt[-1][3] = math.atan2(lg[1], lg[0]); rt[-1][4] = 0.0        # old end: pass-through, heading along the new leg
        rt.append([float(P[0]), float(P[1]), float(fz), float(head), 1.0])
        cont = None
        if rng.uniform() < CONT_P:
            # leaving the station: an in-place turn away from the structure (same spot, a station with the new heading: the data's
            # turn-in-place convention), then a leg to the open side, never sweeping into the structure
            for _k in range(12):
                ha = h_face + math.pi + rng.uniform(-0.6, 0.6)
                L2 = rng.uniform(0.8, 1.2)
                Q = P + L2 * np.array([math.cos(ha), math.sin(ha)])
                hq = phys(Q[None])[0]
                if not np.isfinite(hq) or abs(hq - fz) > 0.03:
                    continue
                h2 = scan(np.concatenate((band(P, Q), disc(Q, 0.2))))
                if not np.all(np.isfinite(h2)) or np.abs(h2 - fz).max() > 0.04:
                    continue
                lc = band(P, Q, half=0.0, step=0.02)
                dd = foot_dist(tall, lc)
                if dd.min() < 0.24 or np.any(np.diff(dd.min(0)) < -1e-6):  # the leg moves away from every tall box, never closer
                    continue
                if len(rb) and foot_dist(rb, np.concatenate((lc, disc(Q, 0.2)))).min() < 0.15:
                    continue
                cont = (Q, ha)
                break
        if cont is not None:
            Q, ha = cont
            ha = (ha + math.pi) % (2 * math.pi) - math.pi
            rt.append([float(P[0]), float(P[1]), float(fz), float(ha), 1.0])
            rt.append([float(Q[0]), float(Q[1]), float(fz), float(ha), 1.0])
        t["route"] = rt
        t["name"] = tile["name"] + SUFFIX
        t.setdefault("info", {})["wall_station"] = dict(dist=float(dw.min()), from_route=tile["name"], leg=float(np.linalg.norm(lg)),
                                                     station_index=len(t["route"]) - (3 if cont is not None else 1),
                                                     face_heading=float(h_face), heading_err=float(abs(math.remainder(head - h_face, 2 * math.pi))),
                                                     leaves=cont is not None)
        return t
    return None


def build(base, beam, scan, phys, seed=20261201, turn_repeat=4, solid_ok=None):
    rng = np.random.default_rng(seed)
    out = dict(base)
    tiles = list(base["tiles"])
    names = {t["name"] for t in tiles}
    rep = collections.OrderedDict()
    # 2. beam pile, appended (same rasters / walls as base, checked)
    if beam is not None:
        assert beam["tile_walls"] == base["tile_walls"], "beam-pile import has other tile_walls than the base"
        others = [t for t in beam["tiles"] if t["family"] != "ext_beam_pile"]
        assert others == base["tiles"], "beam-pile import differs from the base outside ext_beam_pile"
        bp = [t for t in beam["tiles"] if t["family"] == "ext_beam_pile"]
        assert not (names & {t["name"] for t in bp})
        tiles += bp
        out["families"] = list(base["families"]) + ["ext_beam_pile"]
        rep["beam_pile_routes"] = len(bp)
    fams = out["families"]
    tw = base["tile_walls"]

    def walls_of(t):
        return np.asarray(tw.get((t.get("info") or {}).get("tile_id"), []), dtype=np.float64).reshape(-1, 10)

    def is_turn(t):
        r = t["route"]
        return any(abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3 and b[4] > 0.5 for a, b in zip(r[:-1], r[1:]))
    # 3. wall stations: candidates per (family, level)
    pools = collections.defaultdict(list)
    for t in tiles:
        pools[(t["family"], int(t["level"]))].append(t)
    cands = {}
    for k, ts in pools.items():
        order = rng.permutation(len(ts))
        cands[k] = [ts[i] for i in order]
    elig = set()
    found = collections.defaultdict(list)
    for k, ts in sorted(cands.items()):
        for t in ts:
            if len(found[k]) >= 160:                             # enough candidates per pool
                break
            v = candidate(t, walls_of(t), scan, phys, rng)
            if v is not None and solid_ok is not None and not solid_ok(v):   # the realism gate's solid audit on the new route
                rep["refused_by_solid_audit"] = rep.get("refused_by_solid_audit", 0) + 1
                v = None
            if v is not None:
                found[k].append(v)
        if found[k]:
            elig.add(k[0])
    def is_w(t):
        return t["name"].endswith(SUFFIX)

    def select(s_f):
        added, per_fam = [], collections.Counter()
        for k, ts in sorted(pools.items()):
            if k[0] not in elig or not found[k]:
                continue
            wsum = sum(turn_repeat if is_turn(t) else 1 for t in ts)
            tgt, got, n = s_f / (1 - s_f) * wsum, 0.0, 0      # by draw weight: a variant that leaves by a turn counts turn_repeat times
            for v in found[k]:
                wv = turn_repeat if is_turn(v) else 1
                if abs(got + wv - tgt) >= abs(got - tgt):      # take it only if it brings the pool closer to its target weight
                    continue
                added.append(v); got += wv; n += 1
            per_fam[k[0]] += n
        return added, per_fam

    def share(extra):
        by = collections.defaultdict(lambda: [0.0, 0.0])
        for t in tiles + extra:
            w = turn_repeat if is_turn(t) else 1
            by[(t["family"], int(t["level"]))][0] += w
            if is_w(t):
                by[(t["family"], int(t["level"]))][1] += w
        return float(np.mean([float(np.mean([v[1] / v[0] for (ff, _), v in by.items() if ff == f])) for f in fams]))
    # pools short of candidates fall below their target: raise the per-family share (at most SHARE_CAP) until ~SHARE overall
    s_f = min(SHARE_CAP, SHARE * len(fams) / max(1, len(elig)))
    for _ in range(8):
        added, per_fam = select(s_f)
        sh = share(added)
        if sh >= SHARE - 0.002 or s_f >= SHARE_CAP:
            break
        s_f = min(SHARE_CAP, s_f * SHARE / max(sh, 1e-3))
    tiles += added
    out["tiles"] = tiles
    fam_share = {"all": share([])}
    rep.update(families_with_candidates=sorted(elig), share_per_eligible_family=round(s_f, 4), wall_station_routes=len(added),
               per_family=dict(per_fam), expected_share_of_drawn_goal_routes=round(fam_share["all"], 4),
               dist_m=dict(min=round(min(t["info"]["wall_station"]["dist"] for t in added), 3) if added else None,
                           max=round(max(t["info"]["wall_station"]["dist"] for t in added), 3) if added else None),
               leaving_by_turn=sum(1 for t in added if t["info"]["wall_station"]["leaves"]),
               heading_err_max_rad=round(max(t["info"]["wall_station"]["heading_err"] for t in added), 3) if added else None,
               tiles_total=len(tiles))
    out["note"] = base["note"] + (" | v5v_ft (2026-12-01, tools/wall_stations.py): v5u in order + ext_beam_pile routes appended + "
                                  f"{len(added)} wall-station routes (final station {D_LO}-{D_HI} m from a tall box, ~{SHARE:.0%} of goal draws) appended")
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--beam", default="")
    ap.add_argument("--hmap", required=True); ap.add_argument("--phys", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split-beam", action="store_true", help="--base already holds ext_beam_pile (v5w): its other routes are the base, "
                    "in order, and the beam-pile routes are appended after them (clip indices of the other routes as in v5u)")
    a = ap.parse_args()
    base = json.load(open(a.base)); beam = json.load(open(a.beam)) if a.beam else None
    if a.split_beam:
        beam = base
        base = dict(base, tiles=[t for t in base["tiles"] if t["family"] != "ext_beam_pile"],
                    families=[f for f in base["families"] if f != "ext_beam_pile"])
    import audit_solid as AS                                    # the realism gate's solid audit, per new route (no height-field obstacle)
    pz = np.load(a.phys)
    PH = dict(grid=np.nan_to_num(np.maximum(pz["grid"], 0.0)), x0=float(pz["x0"]), y0=float(pz["y0"]), res=float(pz["res"]))
    ws = int(os.environ.get("WST_WALL_SLOTS", "373"))

    def solid_ok(v):
        r = AS.audit_files(dict(tiles=[v], tile_walls=base["tile_walls"]), PH, wall_slots=ws)
        return all(x["raster_only_tiles"] == 0 for x in r.values())
    out, rep = build(base, beam, Raster(a.hmap), Raster(a.phys), turn_repeat=int(os.environ.get("ACP_GOAL_TURN_REPEAT", "4")), solid_ok=solid_ok)
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
    json.dump(rep, open(a.out + ".report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
