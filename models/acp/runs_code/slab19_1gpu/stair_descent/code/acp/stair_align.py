"""Stair alignment (slab19SA, 2026-12-07; user after the real garage stairs with S4 + slab19D_8gpu 36,000: "when it goes straight up,
it's clean, but when I had to make minor turn corrections to keep it straight and not bump into side rails, quality degrades";
"we will need some reward to keep the orientation straight on stairs without giving explicit turn correction commands"). Ours, not
the paper's. All behind ACP_STAIR_ALIGN=1; unset = no tensor, no term, no G key (flags-off hash identical).

Geometry (per goal tile, CPU numpy, find_flights): the flight is found on the training scan raster (cfg "hmap", the same raster the
route checks use) along the tile's own route (spawn + waypoints): risers = height jumps of 10-32 cm on the route, >= 3 of the same sign
<= 0.8 m apart = one flight (a tile can have several, the garage has two in the eval course). For each riser the nose line is traced at
lateral offsets every 5 cm across the tread (edge = the first cell at mid-rise height, only where both sides are the riser's own levels,
so rails / walls / posts are not edges), a line is fitted per riser (PCA) and the nose direction is the count-weighted mean: the flight
axis u is perpendicular to it, pointing up. Width: from each tread midpoint, lateral march (2 cm) until the scan leaves the tread level
by > 5 cm (rail, wall, drop, open side), the flight = the intersection over treads; centre line = its middle, hw = half its width.
Two passes (the second uses the fitted axis). Same code for every family: slab19_stairs(_down) (block stairs), nist_stairs and the NIST
flight of nist_curved (NIST r3 open risers; the route crosses only its stairs as a run of >= 3 risers, wedge lips / 4x4s are < 10 cm or
alternate in sign), garage_up / garage_down (captured flight). tools/build_stair_flights.py writes the table for audit; the env
computes the same table at start (deterministic, seconds) from the cfg it trains on.

Term (per control step, goal envs of ACP_STAIR_ALIGN_FAMS whose clip has a flight):
  zone   pelvis on the flight or within ZONE_M (1 m) of its first / last nose along the axis, |lateral| <= hw + 0.5 m.
  gate   a walk: not within the arrival disc of a station waypoint, pad phase WALK (stop / turn / side / back: off), the intent (route
         direction: the waypoint for route envs, the route look-ahead point for pad envs; not the robot's yaw, so the robot cannot turn the
         term off by turning) within G_TURN (25 deg) of the flight axis (up or down: the nearer one to the intent); an operator pulse
         |b| >= B_TURN (0.35 rad) = a real turn: off; a smaller pulse: the yaw part off while the stick is out (the operator is obeyed), the
         lateral part stays.
  yaw    e = pelvis yaw - desired heading (axis + delta toward the centre line, see K_DES); cost clamp((|e| - DB) / (FULL - DB), 0, 1), DB 4 deg, FULL 15 deg; W_YAW per s.
  lat    band = max(LAT_MIN, hw - CLEAR) (CLEAR 0.30 m: foot outer edge ~0.2 m + 0.1 m; bands: NIST 0.07, garage 0.17, block stairs 0.28 m); cost clamp((|l| - band) / LAT_FULL, 0, 1);
         W_LAT per s.
  head   ACP_STAIR_ALIGN_HEAD=1: inside the gated zone, turn_head (next_terms 3a, 15 / s for facing the target) measures its error to
         the flight axis instead of to the target, so it no longer pays for keeping a heading the operator's hold left off-axis.
Diagnostics (weight 0): dbg_sa_zone (gated zone steps), dbg_sa_eabs (|e| rad, to the desired heading), dbg_sa_axabs (|yaw - axis| rad), dbg_sa_e4 / dbg_sa_e15 (beyond 4 / 15 deg), dbg_sa_lat
(|lateral| m), dbg_sa_latx (beyond the band, m): ratios to dbg_sa_zone give the per-zone-step values.
"""
from __future__ import annotations

import math
import os

import numpy as np

ON = os.environ.get("ACP_STAIR_ALIGN", "0") == "1"
FAMS = [x for x in os.environ.get("ACP_STAIR_ALIGN_FAMS",
                                  "slab19_stairs,slab19_stairs_down,garage_up,garage_down,nist_stairs,nist_curved").split(",") if x]
W_YAW = float(os.environ.get("ACP_STAIR_ALIGN_W_YAW", "12.0"))
W_LAT = float(os.environ.get("ACP_STAIR_ALIGN_W_LAT", "12.0"))
DB = math.radians(float(os.environ.get("ACP_STAIR_ALIGN_DB_DEG", "4.0")))
FULL = math.radians(float(os.environ.get("ACP_STAIR_ALIGN_FULL_DEG", "15.0")))
CLEAR = float(os.environ.get("ACP_STAIR_ALIGN_CLEAR", "0.30"))
LAT_MIN = float(os.environ.get("ACP_STAIR_ALIGN_LAT_MIN", "0.05"))
LAT_FULL = float(os.environ.get("ACP_STAIR_ALIGN_LAT_FULL", "0.10"))
ZONE_M = float(os.environ.get("ACP_STAIR_ALIGN_ZONE", "1.0"))
ZONE_LAT = 0.5
G_TURN = math.radians(float(os.environ.get("ACP_STAIR_ALIGN_GTURN_DEG", "25.0")))
B_TURN = float(os.environ.get("ACP_STAIR_ALIGN_BTURN", "0.35"))
HEAD = os.environ.get("ACP_STAIR_ALIGN_HEAD", "1") == "1"
# desired heading (user 2026-12-07: "if the walk starts from a side close to the wall or rails, can it slowly steer away from them instead of
# sticking to that straight and getting bumped into them?"): the yaw error is measured to axis + delta, delta = -sign(lt) x clamp(K x
# (|lt| - C0), 0, DMAX), lt = lateral offset to the left of the direction of travel: off-centre, the wanted heading points back to the centre
# line (K 40 deg/m: 0.20 m off -> 6 deg, max 10 deg; back to the centre in ~1-2 m of travel); within C0 (5 cm) of the centre it is the axis.
K_DES = math.radians(float(os.environ.get("ACP_STAIR_ALIGN_K_DEG_M", "40.0")))
C0_DES = float(os.environ.get("ACP_STAIR_ALIGN_C0", "0.05"))
DMAX_DES = math.radians(float(os.environ.get("ACP_STAIR_ALIGN_DMAX_DEG", "10.0")))
# rail-side starts: a share SIDE_P of the goal resets of a clip with a flight move the spawn sideways to U(0.5, a) x hw of the flight's
# centre line, either side where the floor allows (a <= 0.8: the largest fraction whose spot and path from the spawn are on the spawn's
# level within 3 cm over +-0.15 m sideways and with nothing > 10 cm higher 0.20-0.25 m to either side, tile walls / rails included). Angled starts: the paper's reset yaw
# U(+-0.4 rad) (Table S2, on in every stage-3 run) already turns every goal spawn by up to 23 deg.
SIDE_P = float(os.environ.get("ACP_STAIR_ALIGN_SIDE_P", "0.0"))
# landing overhang on closed-riser flights (slab19SA, user 2026-12-07 "Hold, add the fix": phase 2's garage descents land with the toe
# ~20 cm over the next lower edge and roll off; P2 36,750 46 roll-offs in 20 / 20 episodes, D 36,000 0). ACP_STAIR_OVER=1: once per
# landing (its 2nd contact step: a foot that rolls off leaves the tread before slab19's 5-step settle; probe_over.py) on OVER_FAMS, the foot's sole (real foot: heel rear -0.085, toe front +0.150 m in
# the ankle frame, +-0.065 across) along the flight's up axis: the tread = the one under its uphill end (last nose <= that end - 1 cm,
# with the end at the tread's top within 3 cm); overhang = that tread's lower edge (nose) - the sole's downhill end; cost
# clamp((overhang - OVER0) / (OVER1 - OVER0), 0, 1) x OVER_W per landing (toe over the lower edge going down, heel over it going up).
# The same test drops the landing from the planner labels (phase2 reason "over", ACP_P2_LABEL).
OVER_ON = ON and os.environ.get("ACP_STAIR_OVER", "0") == "1"
OVER_W = float(os.environ.get("ACP_STAIR_OVER_W", "40.0"))
OVER0, OVER1 = float(os.environ.get("ACP_STAIR_OVER0", "0.02")), float(os.environ.get("ACP_STAIR_OVER1", "0.08"))
OVER_FAMS = [x for x in os.environ.get("ACP_STAIR_OVER_FAMS", "garage_up,garage_down,slab19_stairs,slab19_stairs_down").split(",") if x]
SOLE_X, SOLE_Y, SOLE_Z_ = (-0.085, 0.150), 0.065, -0.073
MAXN = 12
SIDE_LO, SIDE_HI = 0.5, 0.8
NF = 3
TERMS = ("stair_yaw", "stair_lat")
DBG = ("dbg_sa_zone", "dbg_sa_eabs", "dbg_sa_axabs", "dbg_sa_e4", "dbg_sa_e15", "dbg_sa_lat", "dbg_sa_latx")

R_LO, R_HI, R_GAP, R_MIN = 0.10, 0.32, 0.8, 3


def over_cost(ov):
    return ((ov - OVER0) / (OVER1 - OVER0)).clamp(0.0, 1.0)


def weights():
    w = dict(stair_yaw=-W_YAW, stair_lat=-W_LAT)
    w.update({k: 0.0 for k in DBG})
    return w


# ---------------------------------------------------------------- geometry (numpy)
def _poly(pts, step=0.01):
    P, D = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        n = max(1, int(math.ceil(L / step)))
        t = np.arange(n) / n
        P.append(a[None] + t[:, None] * (b - a)[None]); D.append(np.repeat(((b - a) / L)[None], n, 0))
    P.append(np.asarray(pts[-1], float)[None]); D.append(D[-1][-1:] if D else np.array([[1.0, 0.0]]))
    return np.concatenate(P), np.concatenate(D)


def _risers(h, P, D):
    z = h(P[:, 0], P[:, 1])
    dz = np.diff(z)
    idx = np.nonzero(np.abs(dz) > 0.04)[0]
    out, i = [], 0
    while i < len(idx):                                   # merge jumps within 6 cm of path into one riser
        j = i
        while j + 1 < len(idx) and idx[j + 1] - idx[j] <= 6:
            j += 1
        a, b = idx[i], idx[j] + 1
        lo, hi = z[max(a - 3, 0)], z[min(b + 3, len(z) - 1)]
        tot = float(hi - lo)
        if R_LO <= abs(tot) <= R_HI:
            k = (a + b) // 2
            out.append(dict(k=int(k), p=P[k].copy(), d=D[k].copy(), dz=tot, z_lo=float(min(lo, hi)), z_hi=float(max(lo, hi))))
        i = j + 1
    return out


def _runs(R, step=0.01):
    runs, cur = [], []
    for r in R:
        if cur and (np.sign(r["dz"]) != np.sign(cur[-1]["dz"]) or (r["k"] - cur[-1]["k"]) * step > R_GAP):
            runs.append(cur); cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return [c for c in runs if len(c) >= R_MIN]


def _lat_extent(h, q, n, zt, tol=0.05, lim=2.0, step=0.02):
    out = []
    for sg in (-1.0, 1.0):
        d = step
        while d <= lim:
            x = q + sg * d * n
            if abs(float(h(np.array([x[0]]), np.array([x[1]]))[0]) - zt) > tol:
                break
            d += step
        out.append(sg * (d - step))
    return out


def _fit(h, run, u0):
    u = u0 / np.linalg.norm(u0)
    n = np.array([-u[1], u[0]])
    O = run[0]["p"]
    # width from the tread midpoints (between consecutive risers, measured on the route)
    lo, hi = -9.0, 9.0
    for a, b in zip(run[:-1], run[1:]):
        q = 0.5 * (a["p"] + b["p"])
        zt = float(h(np.array([q[0]]), np.array([q[1]]))[0])
        e0, e1 = _lat_extent(h, q, n, zt)
        lq = float((q - O) @ n)
        lo, hi = max(lo, lq + e0), min(hi, lq + e1)
    if hi - lo < 0.2:
        return None
    dirs, wts, S = [], [], []
    for r in run:
        mid = 0.5 * (r["z_lo"] + r["z_hi"])
        lr = float((r["p"] - O) @ n)
        pts = []
        for l in np.arange(lo + 0.05, hi - 0.05 + 1e-9, 0.05):
            b = r["p"] + (l - lr) * n
            t = np.arange(-0.11, 0.1101, 0.01)
            X = b[None] + t[:, None] * u[None]
            z = h(X[:, 0], X[:, 1])
            if abs(z[0] - r["z_lo"]) > 0.03 or abs(z[-1] - r["z_hi"]) > 0.03:
                continue
            c = np.nonzero((z[:-1] < mid) & (z[1:] >= mid))[0]
            if len(c) != 1:
                continue
            pts.append(X[c[0]] + 0.005 * u)
        if len(pts) >= 3:
            A = np.array(pts)
            m = A.mean(0)
            w, V = np.linalg.eigh(np.cov((A - m).T))
            t_ = V[:, -1]
            if t_ @ n < 0:
                t_ = -t_
            dirs.append(t_); wts.append(len(pts)); S.append(float((m - O) @ u))
        else:
            S.append(float((r["p"] - O) @ u))
    if not dirs:
        return None
    t = (np.array(dirs) * np.array(wts)[:, None]).sum(0)
    t /= np.linalg.norm(t)
    u1 = np.array([t[1], -t[0]])
    if u1 @ u < 0:
        u1 = -u1
    ang = [math.degrees(math.acos(min(1.0, abs(float(d_ @ t))))) for d_ in dirs]
    return dict(u=u1, O=O, n=n, lo=lo, hi=hi, S=S, ang_sd=float(np.sqrt(np.mean(np.square(ang)))), npts=int(sum(wts)))


def find_flights(h, pts):
    """h(xs, ys) -> heights (numpy, vectorised); pts = route polyline [(x, y), ...] (spawn first). Returns a list of flights:
    dict(u (up axis, unit), c (a point on the centre line), s0 / s1 (first / last nose along u from c), hw, n (risers), rise, ang_sd)."""
    P, D = _poly(pts)
    out = []
    for run in _runs(_risers(h, P, D)):
        sg = 1.0 if run[0]["dz"] > 0 else -1.0
        u0 = sg * np.mean([r["d"] for r in run], 0)
        f = _fit(h, run, u0)
        if f is None:
            continue
        f2 = _fit(h, run, f["u"])                         # second pass with the fitted axis
        f = f2 or f
        u, n, O = f["u"], np.array([-f["u"][1], f["u"][0]]), f["O"]
        # recompute width in the final frame (n may have flipped sign relative to the pass frame)
        lo, hi = f["lo"], f["hi"]
        lc = 0.5 * (lo + hi)
        c = O + lc * f["n"]
        S = [float(s) for s in f["S"]]
        o_ = np.argsort(S)
        out.append(dict(u=[float(u[0]), float(u[1])], c=[float(c[0]), float(c[1])], s0=min(S), s1=max(S), hw=float(0.5 * (hi - lo)),
                        n=len(run), rise=float(np.mean([abs(r["dz"]) for r in run])), ang_sd=round(f["ang_sd"], 2),
                        npts=f["npts"], noses=[round(S[i], 3) for i in o_], tops=[round(run[i]["z_hi"], 3) for i in o_]))
    return out


class Scan:
    """the cfg's scan raster (npz grid, x0, y0, res), nearest cell (as tools/build_slab19D.py)."""

    def __init__(self, path):
        z = np.load(path)
        self.g, self.x0, self.y0, self.r = z["grid"], float(z["x0"]), float(z["y0"]), float(z["res"])

    def __call__(self, xs, ys):
        i = np.clip(((np.asarray(xs) - self.x0) / self.r).astype(int), 0, self.g.shape[0] - 1)
        j = np.clip(((np.asarray(ys) - self.y0) / self.r).astype(int), 0, self.g.shape[1] - 1)
        return self.g[i, j]


def with_boxes(h, boxes):
    """the scan plus a tile's "boxes" (props: center, half, yaw; the slab19 block stairs are props, not in the scan raster)."""
    if not boxes:
        return h
    B = [(np.array(b["center"], float), np.array(b["half"], float), float(b.get("yaw", 0.0))) for b in boxes]

    def hb(xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        z = np.asarray(h(xs, ys), float).copy()
        for c, hf, yw in B:
            dx, dy = xs - c[0], ys - c[1]
            lx, ly = math.cos(yw) * dx + math.sin(yw) * dy, -math.sin(yw) * dx + math.cos(yw) * dy
            ins = (np.abs(lx) <= hf[0]) & (np.abs(ly) <= hf[1])
            z = np.where(ins, np.maximum(z, c[2] + hf[2]), z)
        return z
    return hb


def _walls_as_boxes(W):
    out = []
    for w in W or []:
        qw, qx, qy, qz = w[6:10]
        out.append(dict(center=w[0:3], half=w[3:6], yaw=math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
    return out


def side_room(h, f, spawn):
    """largest fractions (neg side, pos side) of hw in [SIDE_LO, SIDE_HI] to which the spawn can move sideways (0 = not allowed)."""
    u = np.array(f["u"]); n = np.array([-u[1], u[0]]); c = np.array(f["c"]); sp = np.array(spawn[:2], float)
    z0 = float(h(np.array([sp[0]]), np.array([sp[1]]))[0])
    l0 = float((sp - c) @ n)
    out = []
    for sg in (-1.0, 1.0):
        best = 0.0
        for fr in np.arange(SIDE_LO, SIDE_HI + 1e-9, 0.05):
            P = sp + (sg * fr * f["hw"] - l0) * n
            seg = sp[None] + np.linspace(0, 1, 30)[:, None] * (P - sp)[None]
            near = np.concatenate([P[None] + a * n[None] + b * u[None] for a in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
                                   for b in (-0.05, 0.0, 0.05)] + [seg])            # the feet's spot (along the axis: as the spawn)
            far = np.concatenate([P[None] + a * n[None] for a in (-0.25, -0.20, 0.20, 0.25)])   # sideways clearance (rails, walls)
            if np.abs(h(near[:, 0], near[:, 1]) - z0).max() > 0.03 or (h(far[:, 0], far[:, 1]) > z0 + 0.10).any():
                break
            best = float(fr)
        out.append(best)
    return out


def _patch(h, boxes, lo, hi, res=0.02):
    """the scan plus boxes, rasterised once on a res grid over [lo, hi] (nearest cell); outside: the scan alone."""
    if not boxes:
        return h
    xs = np.arange(lo[0], hi[0] + res, res); ys = np.arange(lo[1], hi[1] + res, res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    G = with_boxes(h, boxes)(X.ravel(), Y.ravel()).reshape(X.shape)

    def hp(qx, qy):
        qx, qy = np.asarray(qx, float), np.asarray(qy, float)
        i = np.round((qx - lo[0]) / res).astype(int); j = np.round((qy - lo[1]) / res).astype(int)
        ins = (i >= 0) & (i < G.shape[0]) & (j >= 0) & (j < G.shape[1])
        out = np.asarray(h(qx, qy), float).copy()
        out[ins] = G[i[ins], j[ins]]
        return out
    return hp


def tile_flights(h, t, walls=None):
    pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
    P_ = np.array(pts, float); lo_, hi_ = P_.min(0) - 3.0, P_.max(0) + 3.0
    W_ = [b for b in _walls_as_boxes(walls) if lo_[0] - max(b["half"][:2]) <= b["center"][0] <= hi_[0] + max(b["half"][:2])
          and lo_[1] - max(b["half"][:2]) <= b["center"][1] <= hi_[1] + max(b["half"][:2])]
    h = _patch(h, list(t.get("boxes") or []) + W_, lo_, hi_)
    fl = find_flights(h, pts)
    if fl:                                               # the flight the spawn belongs to (nearest centre along its axis) + side room
        sp = np.array(t["spawn"][:2], float)
        k = int(np.argmin([max(0.0, f["s0"] - float((sp - np.array(f["c"])) @ np.array(f["u"]))) +
                           max(0.0, float((sp - np.array(f["c"])) @ np.array(f["u"])) - f["s1"]) for f in fl]))
        fl[k]["side"] = side_room(h, fl[k], t["spawn"])
    return fl


def table(cfg, fams=None):
    """{tile name: [flights]} for the goal tiles of the listed families (cfg = data cfg with "_goal_tiles" or "goal_tiles")."""
    import json
    gt = cfg.get("_goal_tiles") or json.load(open(cfg["goal_tiles"]["file"]))
    hp = cfg["hmap"] if os.path.isabs(cfg["hmap"]) else os.path.join(cfg["dir"], cfg["hmap"])
    h = Scan(hp)
    fams = FAMS if fams is None else fams
    tw = gt.get("tile_walls") or {}
    return {t["name"]: tile_flights(h, t, tw.get((t.get("info") or {}).get("tile_id"))) for t in gt["tiles"] if t["family"] in fams}


# ---------------------------------------------------------------- runtime (torch)
def _wrap(a):
    import torch
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class StairAlign:
    def __init__(self, env, N, dev):
        import torch
        d = env.data
        tab = table(d.cfg)
        names = list(env.motion.names)
        si = len(d.cfg["sets"]) - 1
        C = len(names)
        self.on = torch.zeros(C, NF, dtype=torch.bool, device=dev)
        self.u = torch.zeros(C, NF, 2, device=dev); self.c = torch.zeros(C, NF, 2, device=dev)
        self.s0 = torch.zeros(C, NF, device=dev); self.s1 = torch.zeros(C, NF, device=dev); self.hw = torch.ones(C, NF, device=dev)
        self.sk = torch.full((C,), -1, dtype=torch.long, device=dev); self.sroom = torch.zeros(C, 2, device=dev)
        self.nos = torch.full((C, NF, MAXN), 1e9, device=dev); self.tops = torch.zeros(C, NF, MAXN, device=dev)
        pre = f"s{si}/"
        nt = nf = 0
        for c, nm in enumerate(names):
            if not nm.startswith(pre):
                continue
            fl = tab.get(nm[len(pre):])
            if not fl:
                continue
            nt += 1
            for k, f in enumerate(fl[:NF]):
                self.on[c, k] = True; nf += 1
                self.u[c, k] = torch.tensor(f["u"], device=dev); self.c[c, k] = torch.tensor(f["c"], device=dev)
                self.s0[c, k], self.s1[c, k], self.hw[c, k] = f["s0"], f["s1"], f["hw"]
                nn_ = min(len(f.get("noses", [])), MAXN)
                if nn_ and "tops" in f:
                    self.nos[c, k, :nn_] = torch.tensor(f["noses"][:nn_], device=dev); self.tops[c, k, :nn_] = torch.tensor(f["tops"][:nn_], device=dev)
                if "side" in f:
                    self.sk[c] = k; self.sroom[c] = torch.tensor(f["side"], device=dev)
        miss = sum(1 for v in tab.values() if not v)
        ns = int((self.sroom.max(-1).values > 0).sum())
        print(f"[stair_align] side starts: SIDE_P {SIDE_P}, {ns} clips with room on a side; desired heading K {math.degrees(K_DES):.0f} deg/m "
              f"C0 {C0_DES} DMAX {math.degrees(DMAX_DES):.0f} deg", flush=True)
        print(f"[stair_align] {nt} clips with {nf} flights; {miss} tiles of {FAMS} without a flight; W_YAW {W_YAW} W_LAT {W_LAT} "
              f"DB {math.degrees(DB):.1f} FULL {math.degrees(FULL):.1f} deg CLEAR {CLEAR} head {HEAD}", flush=True)
        self.zone = torch.zeros(N, dtype=torch.bool, device=dev)
        self.e = torch.zeros_like(self.zone, dtype=torch.float32); self.lat = torch.zeros_like(self.e); self.band = torch.zeros_like(self.e)

    def overhang(self, P, R, clip):
        """P (n, 3) ankle origins, R (n, 3, 3), clip (n,) -> (overhang m (n,), judged (n,) bool) of a foot standing on a flight's tread."""
        import torch
        dev = P.device
        cx = torch.tensor([SOLE_X[0], SOLE_X[0], SOLE_X[1], SOLE_X[1]], device=dev)
        cy = torch.tensor([-SOLE_Y, SOLE_Y, -SOLE_Y, SOLE_Y], device=dev)
        loc = torch.stack((cx, cy, torch.full_like(cx, SOLE_Z_)), -1)                   # (4, 3)
        W_ = P[:, None, :] + torch.einsum("nij,kj->nki", R, loc)                         # (n, 4, 3)
        on, u, c, hw = self.on[clip], self.u[clip], self.c[clip], self.hw[clip]       # (n, NF, ...)
        d = W_[:, None, :, :2] - c[:, :, None, :]                                        # (n, NF, 4, 2)
        s = (d * u[:, :, None, :]).sum(-1)
        l = d[..., 1] * u[:, :, None, 0] - d[..., 0] * u[:, :, None, 1]
        inl = on & (l.abs().amax(-1) <= hw + 0.05)
        smax, imax = s.max(-1); smin = s.min(-1).values                                 # (n, NF)
        zup = W_[..., 2].gather(1, imax)                                                  # uphill end's height (n, NF)
        nos, tops = self.nos[clip], self.tops[clip]                                       # (n, NF, MAXN)
        below = nos <= (smax - 0.01)[..., None]
        j = (below.long().cumsum(-1) * below).argmax(-1, keepdim=True)                    # last nose below the uphill end
        has = below.any(-1)
        nj = nos.gather(-1, j).squeeze(-1); tj = tops.gather(-1, j).squeeze(-1)
        ok = inl & has & ((zup - tj).abs() <= 0.03)
        ov = torch.where(ok, nj - smin, torch.full_like(smin, -1.0))
        k = ov.argmax(-1, keepdim=True)
        return ov.gather(1, k).squeeze(1), ok.any(-1)

    def side_shift(self, p, clip, gsel, gen):
        """reset: move a share SIDE_P of the goal spawns of clips with side room sideways (p (n, 3) in place, clip (n,), gsel (n,))."""
        import torch
        k = self.sk[clip]; room = self.sroom[clip]
        n = len(clip)
        r = torch.rand(n, 3, device=p.device, generator=gen)
        neg_ok, pos_ok = room[:, 0] > 0, room[:, 1] > 0
        side = torch.where(neg_ok & pos_ok, torch.where(r[:, 1] < 0.5, -1.0, 1.0), torch.where(pos_ok, 1.0, -1.0))
        a = torch.where(side > 0, room[:, 1], room[:, 0])
        do = gsel & (k >= 0) & (neg_ok | pos_ok) & (r[:, 0] < SIDE_P)
        kk = k.clamp(min=0)
        u = self.u[clip, kk]; c = self.c[clip, kk]; hw = self.hw[clip, kk]
        nv = torch.stack((-u[:, 1], u[:, 0]), -1)
        l0 = ((p[:, :2] - c) * nv).sum(-1)
        tgt = side * (SIDE_LO + r[:, 2] * (a - SIDE_LO).clamp(min=0)) * hw
        p[:, :2] += torch.where(do.unsqueeze(-1), (tgt - l0).unsqueeze(-1) * nv, torch.zeros_like(p[:, :2]))
        self.n_side = int(do.sum())
        return p

    def step(self, cid, pxy, psi, intent, gate, pulse_b):
        """cid (N,), pelvis xy (N, 2), yaw (N,), intent (N, 2) world direction of the route, gate (N,) bool (walk command, not at a
        station), pulse_b (N,) |operator pulse bearing| (0 = none). Returns dict of (N,) tensors."""
        import torch
        on, u, c = self.on[cid], self.u[cid], self.c[cid]
        d = pxy[:, None, :] - c
        s = (d * u).sum(-1)
        l = d[..., 1] * u[..., 0] - d[..., 0] * u[..., 1]
        hw = self.hw[cid]
        inz = on & (s >= self.s0[cid] - ZONE_M) & (s <= self.s1[cid] + ZONE_M) & (l.abs() <= hw + ZONE_LAT)
        k = torch.where(inz, -l.abs(), torch.full_like(l, -1e9)).argmax(-1, keepdim=True)
        zone = inz.any(-1)
        uk = u.gather(1, k.unsqueeze(-1).expand(-1, 1, 2)).squeeze(1)
        lk = l.gather(1, k).squeeze(1); hwk = hw.gather(1, k).squeeze(1)
        th = torch.atan2(uk[:, 1], uk[:, 0])
        ti = torch.atan2(intent[:, 1], intent[:, 0])
        ax = torch.where(torch.cos(ti - th) >= 0, th, th + math.pi)
        g_int = _wrap(ti - ax).abs() <= G_TURN
        turn = pulse_b >= B_TURN
        act = zone & gate & g_int & ~turn
        small = (pulse_b > 1e-6) & ~turn
        lt = torch.where(torch.cos(ax - th) >= 0, lk, -lk)                   # lateral to the left of the direction of travel
        dl = -torch.sign(lt) * (K_DES * (lt.abs() - C0_DES)).clamp(0.0, DMAX_DES)  # desired heading: back toward the centre line
        e = _wrap(psi - ax - dl)
        cy = ((e.abs() - DB) / (FULL - DB)).clamp(0.0, 1.0) * (act & ~small).float()
        band = (hwk - CLEAR).clamp(min=LAT_MIN)
        cl = ((lk.abs() - band) / LAT_FULL).clamp(0.0, 1.0) * act.float()
        self.zone, self.e, self.lat, self.band = act, e, lk, band
        af = act.float()
        return dict(yaw=cy, lat=cl, act=act, head=act & ~small, e=e, l=lk, lt=lt, band=band, ax=ax, des=ax + dl,
                    dbg=dict(dbg_sa_zone=af, dbg_sa_eabs=e.abs() * af, dbg_sa_axabs=_wrap(psi - ax).abs() * af, dbg_sa_e4=(e.abs() > DB).float() * af,
                             dbg_sa_e15=(e.abs() > FULL).float() * af, dbg_sa_lat=lk.abs() * af,
                             dbg_sa_latx=(lk.abs() - band).clamp(min=0.0) * af))
