"""Rail-side and angled stair starts as real routes (USER_TODO 2026-12-07, approved 2026-12-07). CPU, numpy. Ours, not the paper's.

For every goal tile of the stair families whose route crosses a flight (acp/stair_align.py find_flights on the training scan, the
slab19SA build: flight axis u, centre line c, half-width hw, noses), new routes start at the foot (up) / top (down) of that flight:

  level 0  base     centred (l = 0) and square (yaw = travel axis)
  level 1  +1       side 0.50-0.65 x hw, square   OR   centred, yaw 6-12 deg off the axis
  level 2  +2       side 0.65-0.80 x hw, square   OR   centred, yaw 12-23 deg off the axis
  level 3  +3       side 0.65-0.80 x hw AND yaw 12-23 deg AND mid-flight nudges (a waypoint jog of 6-10 cm on the flight, and
                    info.nudges: right-stick pulses b 0.14-0.30 rad/s for 0.2-0.6 s at the listed waypoints, slab19SA pulse ranges,
                    for a pad driver to replay)
Route: spawn (d 0.45-0.90 m before the first nose in the travel direction, pelvis) -> straight line back to the centre line at the
flight's last nose + 0.35 m (the side start steers back slowly: <= ~14 deg) with waypoints at the first nose and mid-flight -> the source
route's own waypoints after the flight (stations kept). Waypoint heading psi = the flight's travel axis on the flight.
Every start is checked on the PHYSICS raster + tile boxes + tile walls (what the feet stand on): the foot box (+-0.15 m across, -0.20..
+0.25 m along the spawn yaw) within 3 cm of the spawn floor and no drop > 10 cm within 0.10 m of it
(open edges: block-stair tiers, NIST platform side, garage landing); nothing > 10 cm above the path within 0.20-0.25 m either side of the whole
new flight line (rails, walls, posts); the yaw within the level's range; the first waypoint's bearing within 25 deg of the axis.
Tags: info.start_level (0-3), info.start_kind, info.start_frac (signed l / hw), info.start_yaw_deg, info.flight, info.ss_source.
"level" (the env's curriculum level 0-9) = 0-2 / 3-5 / 6-7 / 8-9 for start levels 0 / 1 / 2 / 3, so the existing curriculum promotes
through them without code changes.

    python build_stair_starts.py SRC_DATA_CFG.json OUT_DIR [PER_LEVEL=24]
writes OUT_DIR/goal_tiles_ss.json (source tiles + new routes), OUT_DIR/ss_routes.json (new routes only), OUT_DIR/cfg/<cfg>_ss.json,
OUT_DIR/ss_summary.json; prints per family and level the count and the rejections by reason.
"""
import collections
import copy
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stair_align as SA  # noqa: E402  (the slab19SA build's geometry, numpy only at import)

FAMS = ["garage_up", "garage_down", "nist_stairs", "slab19_stairs", "slab19_stairs_down"]
LV_CURR = {0: (0, 2), 1: (3, 5), 2: (6, 7), 3: (8, 9)}
EXIT_M = 0.35


class Raster:
    def __init__(self, path):
        z = np.load(path)
        self.g, self.x0, self.y0, self.r = np.nan_to_num(z["grid"]), float(z["x0"]), float(z["y0"]), float(z["res"])

    def __call__(self, xs, ys):
        i = np.clip(np.round((np.asarray(xs) - self.x0) / self.r).astype(int), 0, self.g.shape[0] - 1)
        j = np.clip(np.round((np.asarray(ys) - self.y0) / self.r).astype(int), 0, self.g.shape[1] - 1)
        return self.g[i, j]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def first_flight(h, t, walls):
    fl = SA.tile_flights(h, t, walls)
    if not fl:
        return None, None
    pts = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]], float)
    P, _ = SA._poly(pts)
    best = None
    for f in fl:                                              # the flight the route reaches first
        u, c = np.array(f["u"]), np.array(f["c"]); n = np.array([-u[1], u[0]])
        s, l = (P - c) @ u, (P - c) @ n
        on = np.nonzero((np.abs(l) <= f["hw"]) & (s >= f["s0"] - 0.02) & (s <= f["s1"] + 0.02))[0]
        if len(on) and (best is None or on[0] < best[1]):
            best = (f, int(on[0]))
    if best is None:
        return None, None
    f, k = best
    u, c = np.array(f["u"]), np.array(f["c"])
    up = float((P[min(k + 20, len(P) - 1)] - P[k]) @ u) > 0       # travel direction on the flight
    return f, up


def exit_index(t, f, up):
    """index of the first source waypoint past the flight's far end + EXIT_M (travel direction), or None"""
    u, c = np.array(f["u"]), np.array(f["c"])
    for i, w in enumerate(t["route"]):
        s = float((np.array(w[:2]) - c) @ u)
        if (up and s > f["s1"] + EXIT_M + 0.05) or ((not up) and s < f["s0"] - EXIT_M - 0.05):
            return i
    return None


def make(t, f, up, hp, rng, level, kind):
    u, c = np.array(f["u"]), np.array(f["c"]); n = np.array([-u[1], u[0]])
    tv = u if up else -u                                   # travel axis
    psi_ax = math.atan2(tv[1], tv[0])
    s_first, s_last = (f["s0"], f["s1"]) if up else (f["s1"], f["s0"])
    sg = 1.0 if up else -1.0
    hw = f["hw"]
    frac = 0.0; yaw = 0.0
    if kind in ("side", "side_angle_nudge"):
        lo, hi = (0.50, 0.65) if level == 1 else (0.65, 0.80)
        frac = float(rng.uniform(lo, hi)) * float(rng.choice([-1.0, 1.0]))
    if kind in ("angle", "side_angle_nudge"):
        lo, hi = (6.0, 12.0) if level == 1 else (12.0, 23.0)
        yaw = float(rng.uniform(lo, hi)) * float(rng.choice([-1.0, 1.0]))
    d = float(rng.uniform(0.45, 0.90))
    l0 = frac * hw
    sp = c + (s_first - sg * d) * u + l0 * n
    end = c + (s_last + sg * EXIT_M) * u                    # back on the centre line past the last nose
    L = float(np.linalg.norm(end - sp))
    lat = lambda q: float((q - c) @ n)                      # noqa: E731
    wps = []
    a_first = (d) / L if L > 0 else 0.0
    mids = [a_first, 0.5 * (a_first + 1.0), 1.0]
    nud = []
    for j, a in enumerate(mids):
        q = sp + a * (end - sp)
        if kind == "side_angle_nudge" and j == 1:            # mid-flight jog
            jog = float(rng.uniform(0.06, 0.10)) * float(rng.choice([-1.0, 1.0]))
            band = max(0.0, hw - 0.27)
            lq = lat(q)
            jog = float(np.clip(lq + jog, -band, band) - lq)
            q = q + jog * n
            nud.append(dict(wp=j, jog_m=round(jog, 3), b_rad_s=round(float(rng.uniform(0.14, 0.30)) * (1 if jog > 0 else -1) * (1 if up else -1), 3),
                            dur_s=round(float(rng.uniform(0.2, 0.6)), 2)))
        wps.append([float(q[0]), float(q[1]), 0.0, psi_ax, 0.0])
    ex = exit_index(t, f, up)
    tail = [list(map(float, w)) for w in t["route"][ex:]] if ex is not None else []
    if not tail:
        wps[-1][4] = 1.0                                     # end on a station
    route = wps + tail
    for w in route[:len(wps)]:
        w[2] = float(hp(np.array([w[0]]), np.array([w[1]]))[0])
    z0 = float(hp(np.array([sp[0]]), np.array([sp[1]]))[0])
    spawn = [float(sp[0]), float(sp[1]), z0, wrap(psi_ax + math.radians(yaw))]
    return dict(spawn=spawn, route=route, frac=frac, yaw=yaw, d=d, end=end, nudges=nud)


def check(r, f, up, hp, level, kind):
    """None if the start is valid, else the reason"""
    u = np.array(f["u"]); n = np.array([-u[1], u[0]])
    sp = np.array(r["spawn"][:2]); z0 = r["spawn"][2]; yw = r["spawn"][3]
    e = np.array([math.cos(yw), math.sin(yw)]); e2 = np.array([-e[1], e[0]])
    foot = np.array([sp + a * e2 + b * e for a in np.linspace(-0.15, 0.15, 7) for b in np.linspace(-0.20, 0.25, 10)])
    if np.abs(hp(foot[:, 0], foot[:, 1]) - z0).max() > 0.03:
        return "foot_not_flat"
    grow = np.array([sp + a * e2 + b * e for a in np.linspace(-0.25, 0.25, 11) for b in np.linspace(-0.30, 0.35, 14)])
    if (hp(grow[:, 0], grow[:, 1]) < z0 - 0.10).any():
        return "drop_edge"                                   # an open edge / drop within 0.10 m of the foot box
    ring = np.array([sp + 0.30 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)])
    if (hp(ring[:, 0], ring[:, 1]) > z0 + 0.25).any():
        return "wall_near_spawn"                             # a riser ahead is fine (< 25 cm), a wall / rail / post is not
    pts = [sp] + [np.array(w[:2]) for w in r["route"][:3]]
    for a, b in zip(pts[:-1], pts[1:]):
        for t_ in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.05))):
            q = a + t_ * (b - a)
            zq = float(hp(np.array([q[0]]), np.array([q[1]]))[0])
            near = np.array([q + s_ * dd * n for s_ in (-1, 1) for dd in (0.10, 0.15, 0.20)])
            far = np.array([q + s_ * dd * n for s_ in (-1, 1) for dd in (0.25,)])
            if np.abs(hp(near[:, 0], near[:, 1]) - zq).max() > 0.05:
                return "path_edge"
            if (hp(far[:, 0], far[:, 1]) > zq + 0.10).any():
                return "path_rail"
    tv = u if up else -u
    ax = math.atan2(tv[1], tv[0])
    dyaw = abs(math.degrees(wrap(yw - ax)))
    rng_ = {0: (0, 0.5), 1: (0, 12.01), 2: (0, 23.01), 3: (11.99, 23.01)}[level]
    if not rng_[0] <= dyaw <= rng_[1]:
        return "yaw_range"
    w0 = np.array(r["route"][0][:2]); br = math.degrees(abs(wrap(math.atan2(*(w0 - sp)[::-1]) - ax)))
    if br > 25:
        return "bearing"
    return None


def main():
    src_cfg, out = sys.argv[1], sys.argv[2]
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    os.makedirs(os.path.join(out, "cfg"), exist_ok=True)
    cfg = json.load(open(src_cfg))
    gt = json.load(open(cfg["goal_tiles"]["file"]))
    scan = SA.Scan(cfg["hmap"]); phys = Raster(cfg["hmap_phys"])
    tw = gt.get("tile_walls") or {}
    rng = np.random.default_rng(20261207)
    new, summ = [], {}
    kinds = {0: ["centre"], 1: ["side", "angle"], 2: ["side", "angle"], 3: ["side_angle_nudge"]}
    for fam in FAMS:
        src = []
        for t in gt["tiles"]:
            if t["family"] != fam or "curved" in str((t.get("info") or {}).get("variant", "")):
                continue
            W = tw.get((t.get("info") or {}).get("tile_id"))
            f, up = first_flight(scan, t, W)
            if f is None:
                continue
            if (fam in ("garage_up", "slab19_stairs") and not up) or (fam in ("garage_down", "slab19_stairs_down") and up):
                continue                                      # the family's own direction (nist_stairs: both)
            # physics height function with the tile's boxes and walls
            pts = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]], float)
            lo_, hi_ = pts.min(0) - 3.0, pts.max(0) + 3.0
            hp = SA._patch(phys, list(t.get("boxes") or []) + SA._walls_as_boxes(W), lo_, hi_)
            src.append((t, f, up, hp))
        rej = collections.Counter(); cnt = collections.Counter()
        print(f"{fam}: {len(src)} source routes with a flight", flush=True)
        if not src:
            continue
        for level in range(4):
            for k in range(per):
                kind = kinds[level][k % len(kinds[level])]
                for attempt in range(40):
                    t, f, up, hp = src[int(rng.integers(len(src)))]
                    r = make(t, f, up, hp, rng, level, kind)
                    why = check(r, f, up, hp, level, kind)
                    if why is None:
                        break
                    rej[why] += 1
                else:
                    rej["gave_up"] += 1
                    continue
                lc = LV_CURR[level]
                nt = dict(name=f"{t['name']}_ss{level}_{k:02d}", family=fam, level=int(lc[0] + (k % (lc[1] - lc[0] + 1))),
                          spawn=r["spawn"], route=r["route"], v_max=t["v_max"], boxes=copy.deepcopy(t.get("boxes") or []))
                info = copy.deepcopy(t.get("info") or {})
                info.update(start_level=level, start_kind=kind, start_frac=round(r["frac"], 3), start_yaw_deg=round(r["yaw"], 1),
                            start_d_m=round(r["d"], 3), nudges=r["nudges"], ss_source=t["name"], ss_dir="up" if up else "down",
                            flight=dict(u=f["u"], c=f["c"], hw=round(f["hw"], 3), s0=f["s0"], s1=f["s1"], noses=f.get("noses"), n=f["n"]))
                nt["info"] = info
                new.append(nt); cnt[level] += 1
        summ[fam] = dict(sources=len(src), per_level={str(k): v for k, v in sorted(cnt.items())}, rejected=dict(rej))
        print(f"   per level {dict(sorted(cnt.items()))}  rejected {dict(rej)}", flush=True)
    g2 = copy.deepcopy(gt)
    g2["tiles"] = gt["tiles"] + new
    g2["note"] = gt.get("note", "") + " | ss (2026-12-07, build_stair_starts.py): + rail-side / angled stair starts, info.start_level 0-3"
    p_all = os.path.join(out, "goal_tiles_ss.json")
    json.dump(g2, open(p_all, "w"))
    json.dump(dict(source=cfg["goal_tiles"]["file"], tiles=new), open(os.path.join(out, "ss_routes.json"), "w"))
    c2 = copy.deepcopy(cfg); c2["goal_tiles"] = {"file": p_all}
    c2["note"] = cfg.get("note", "") + " | ss: goal tiles + rail-side / angled stair starts (dev/stair_starts)"
    nm = os.path.basename(src_cfg).replace(".json", "_ss.json")
    json.dump(c2, open(os.path.join(out, "cfg", nm), "w"), indent=1)
    json.dump(summ, open(os.path.join(out, "ss_summary.json"), "w"), indent=1)
    print("SS_OK", len(new), "routes ->", p_all, flush=True)


if __name__ == "__main__":
    main()
