"""Wedge face arcs on NIST r3 (ours_v4): which wedge rules the data needs (slab19W, 2026-12-07).

Inputs: episode dirs, each either wedge_eps.py output (jobs/*.json + traj/*.npz) or an apparatus harness part dir (results.json +
traj/<seed>.npz). Every trajectory is replayed (mj_fwdPosition, SUB substeps) only while the pelvis is in the wedge window.

Terrain truth: a 1 cm ray-cast grid of the wedge field (top z and geom id). Wedge panels = the tilted solid boxes; uphill u = -normal_xy.
A face = a height jump > JUMP between neighbouring cells. Its type from the HIGH cell's wedge panel (the panel whose footprint + 4 cm holds
it) and the face direction n (high -> low): back n.u > 0.7, lip n.u < -0.7 (the low end), side otherwise; no panel = other.

Per swing (50 Hz load, analyze_D.stance_walk):
  crossings  toe-front path (up and down) and heel-rear path (down): a jump > JUMP in the ground under the point between two samples
             (segment sampled at 5 mm) = one crossing: type, up / down, local face height, clearance = point z - higher top.
  bumps      foot vs solid contacts with |n_z| < 0.6 (a face, not a top), runs < 30 ms apart = one; type of the nearest face cell (<= 6 cm),
             phase swing / stance; stance bumps count the turn-in-place scuffs.
Per landing (touchdown + 0.10 s): sole box (heel rear -> toe front, +-8 cm) on 5 x 9 points: share on the dominant top geom; straddle (a
  second tilted panel >= 15 %); toe / heel / sole-centre distance to the nearest face cell; foot tilt vs the panel normal (deg).
Stance loading on tilted panels: share of stance frames whose solid contacts are toe-sphere only / heel only.
Failures (episode not success): end xy, reason, bumps in the last 3 s by type.

    PY wedge_arcs.py --runs DIR[,DIR...] --tags T[,T...] --out PNG --md MD [--workers 8]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scorer_D"))
import analyze as A  # noqa: E402,F401  (env defaults, sys.path)
import analyze_D as AD  # noqa: E402

X0, X1, Y0, Y1 = 3.30, 6.50, -0.40, 2.85      # replay window (pelvis)
GX0, GX1, GY0, GY1 = 3.40, 6.40, -0.30, 2.75  # grid window
RES, JUMP, SUB, WALL = 0.01, 0.015, 4, 0.35   # WALL: tops above 35 cm = the field walls / blocks, not wedge faces
_G = {}


def grid():
    if _G:
        return _G
    import mujoco
    S = AD.scene(dict(family="nist", geom="nist"))
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[0] = -50.0
    mujoco.mj_forward(m, d)
    xs = np.arange(GX0, GX1, RES)
    ys = np.arange(GY0, GY1, RES)
    Z = np.zeros((len(xs), len(ys)), np.float32)
    G = -np.ones((len(xs), len(ys)), np.int32)
    gid = np.array([-1], np.int32)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            dist = mujoco.mj_ray(m, d, np.array([x, y, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
            Z[i, j] = 2.0 - dist if dist >= 0 else 0.0
            G[i, j] = gid[0]
    # tilted panels
    pan = {}
    for g in range(m.ngeom):
        if g not in S["solid"]:
            continue
        nz = d.geom_xmat[g].reshape(3, 3)[:, 2]
        p = d.geom_xpos[g]
        if 0.1 < abs(math.hypot(nz[0], nz[1])) < 0.6 and GX0 < p[0] < GX1 and GY0 < p[1] < GY1:
            u = -nz[:2] / np.linalg.norm(nz[:2])
            pan[g] = dict(c=p[:2].copy(), R=d.geom_xmat[g].reshape(3, 3).copy(), size=m.geom_size[g].copy(), u=u, n=nz.copy())
    # panel of each cell (footprint + 4 cm)
    P = -np.ones_like(G)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    for g, q in pan.items():
        rel = np.stack([XX - q["c"][0], YY - q["c"][1]], -1)
        a0 = q["R"][:2, 0] / np.linalg.norm(q["R"][:2, 0])
        a1 = q["R"][:2, 1] / np.linalg.norm(q["R"][:2, 1])
        h0 = q["size"][0] * np.linalg.norm(q["R"][:2, 0]) + 0.04
        h1 = q["size"][1] * np.linalg.norm(q["R"][:2, 1]) + 0.04
        inside = (np.abs(rel @ a0) <= h0) & (np.abs(rel @ a1) <= h1)
        P[inside & (P < 0)] = g
    # face cells: type per (cell, neighbour) jump; FT[i,j] = type code of the strongest jump at the cell (0 none, 1 back, 2 side, 3 lip, 4 other)
    FT = np.zeros_like(G, np.int8)
    FH = np.zeros_like(Z)
    for di, dj in ((1, 0), (0, 1)):
        a = Z[:-di or None, :-dj or None] if False else Z[: Z.shape[0] - di, : Z.shape[1] - dj]
        b = Z[di:, dj:]
        jmp = b - a
        for (ii, jj) in zip(*np.nonzero(np.abs(jmp) > JUMP)):
            hi = (ii + di, jj + dj) if jmp[ii, jj] > 0 else (ii, jj)
            lo = (ii, jj) if jmp[ii, jj] > 0 else (ii + di, jj + dj)
            t = ftype(P[hi], pan, np.array([lo[0] - hi[0], lo[1] - hi[1]], float))
            if Z[hi] > WALL:
                t = 5
            h = abs(float(jmp[ii, jj]))
            for c in (hi, lo):
                if h > FH[c]:
                    FH[c], FT[c] = h, t
    _G.update(xs=xs, ys=ys, Z=Z, G=G, P=P, FT=FT, FH=FH, pan=pan)
    return _G


def ftype(p, pan, n):
    if p < 0:
        return 4
    c = float(n @ pan[p]["u"])
    return 1 if c > 0.7 else (3 if c < -0.7 else 2)


TYPES = {1: "back", 2: "side", 3: "lip", 4: "other", 5: "wall"}


def cell(x, y):
    g = _G
    i = int(round((x - GX0) / RES))
    j = int(round((y - GY0) / RES))
    if 0 <= i < len(g["xs"]) and 0 <= j < len(g["ys"]):
        return i, j
    return None


def zat(x, y):
    c = cell(x, y)
    return None if c is None else float(_G["Z"][c])


def face_near(x, y, r=0.06):
    c = cell(x, y)
    if c is None:
        return 0, 9.0
    k = int(r / RES)
    i0, j0 = max(c[0] - k, 0), max(c[1] - k, 0)
    sub = _G["FT"][i0:c[0] + k + 1, j0:c[1] + k + 1]
    nz = np.argwhere(sub > 0)
    if len(nz) == 0:
        return 0, 9.0
    dd = np.hypot(nz[:, 0] + i0 - c[0], nz[:, 1] + j0 - c[1]) * RES
    a = int(np.argmin(dd))
    return int(sub[tuple(nz[a])]), float(dd[a])


def crossings(P, Zp, T, kind):
    """P (n,2) point path, Zp (n,) point z; crossings of faces between consecutive samples"""
    out = []
    for k in range(len(P) - 1):
        a, b = P[k], P[k + 1]
        L = float(np.linalg.norm(b - a))
        ns = max(2, int(L / 0.005) + 1)
        zs, cs = [], []
        for s in np.linspace(0, 1, ns):
            q = a + s * (b - a)
            c = cell(*q)
            if c is None:
                zs = None
                break
            zs.append(float(_G["Z"][c]))
            cs.append(c)
        if zs is None:
            continue
        dz = np.diff(zs)
        m = int(np.argmax(np.abs(dz)))
        if abs(dz[m]) <= JUMP:
            continue
        hi = cs[m + 1] if dz[m] > 0 else cs[m]
        lo = cs[m] if dz[m] > 0 else cs[m + 1]
        n = np.array([lo[0] - hi[0], lo[1] - hi[1]], float)
        n /= max(np.linalg.norm(n), 1e-9)
        t = ftype(_G["P"][hi], _G["pan"], n)
        top = max(zs[m], zs[m + 1])
        if top > WALL:
            continue
        out.append(dict(t=float(T[k]), type=TYPES[t], up=bool(dz[m] > 0), h=float(abs(dz[m])), clear=float(Zp[k + 1] - top),
                        kind=kind, x=float(b[0]), y=float(b[1])))
    return out


def sole_points(toe, heel):
    ax = toe - heel
    L = np.linalg.norm(ax)
    if L < 1e-3:
        return None
    ax /= L
    lat = np.array([-ax[1], ax[0]])
    return [heel + a * (toe - heel) + w * lat for a in np.linspace(0, 1, 9) for w in np.linspace(-0.08, 0.08, 5)]


def landing(F, i, k, Rm):
    toe, heel = F[i]["toe"][k], F[i]["heel"][k]
    pts = sole_points(toe, heel)
    if pts is None:
        return None
    gs = []
    for p in pts:
        c = cell(*p)
        if c is None:
            return None
        gs.append(int(_G["G"][c]))
    cnt = collections.Counter(gs)
    g0, n0 = cnt.most_common(1)[0]
    pan = _G["pan"]
    tilted = [g for g in cnt if g in pan and cnt[g] >= 0.15 * len(gs)]
    on_wedge = any(g in pan for g in cnt) or any(face_near(*p, 0.03)[0] for p in (toe, heel))
    if not on_wedge:
        return None
    dist = min(face_near(*p, 0.10)[1] for p in (toe, heel, 0.5 * (toe + heel)))
    ft = face_near(*min((toe, heel), key=lambda p: face_near(*p, 0.10)[1]), 0.10)[0]
    tilt = None
    if g0 in pan:
        fz = Rm[k][:, 2]
        tilt = math.degrees(math.acos(float(np.clip(fz @ pan[g0]["n"], -1, 1))))
    return dict(share=n0 / len(gs), straddle=len(tilted) >= 2, mixed=len([g for g in cnt if cnt[g] >= 0.15 * len(gs)]) >= 2,
                edge_d=float(dist), edge_type=TYPES.get(ft, "none"), panel=bool(g0 in pan), tilt=tilt)


def replay(src, sub=SUB):
    import mujoco
    S = AD.scene(dict(family="nist", geom="nist"))
    m, d, feet = S["m"], S["d"], S["feet"]
    z = np.load(src)
    t, Q, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
    nq = min(m.nq, Q.shape[1])
    inw = (Q[:, 0] > X0) & (Q[:, 0] < X1) & (Q[:, 1] > Y0) & (Q[:, 1] < Y1)
    if not inw.any():
        return None
    k0, k1 = int(np.argmax(inw)), len(inw) - int(np.argmax(inw[::-1]))
    k0, k1 = max(k0 - 25, 0), min(k1 + 25, len(t) - 1)
    T, F, Rm = [], {i: collections.defaultdict(list) for i in range(2)}, {0: [], 1: []}
    con = []
    toeg = {g: i for i in range(2) for g in [S["toe"][i]]}
    heelg = {g: i for i in range(2) for g in S["heel"][i]}
    for k in range(k0, k1):
        for s in range(sub):
            a = s / sub
            q = (1 - a) * Q[k, :nq] + a * Q[k + 1, :nq]
            q[3:7] /= np.linalg.norm(q[3:7])
            d.qpos[:nq] = q
            mujoco.mj_fwdPosition(m, d)
            tt = t[k] + a * (t[k + 1] - t[k])
            T.append(tt)
            for i in range(2):
                Rf = d.xmat[feet[i]].reshape(3, 3)
                ax = Rf[:, 0]
                tc = d.geom_xpos[S["toe"][i]]
                hc = np.array([d.geom_xpos[g] for g in S["heel"][i]])
                F[i]["toe"].append(tc[:2] + 0.02 * ax[:2]); F[i]["toe_z"].append(tc[2] - 0.02)
                F[i]["heel"].append(hc[:, :2].mean(0) - 0.02 * ax[:2]); F[i]["heel_z"].append(float(hc[:, 2].min() - 0.02))
                Rm[i].append(Rf.copy())
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if g1 in S["solid"] and g2 in S["fgeom"]:
                    fg, sg = g2, g1
                elif g2 in S["solid"] and g1 in S["fgeom"]:
                    fg, sg = g1, g2
                else:
                    continue
                part = "toe" if fg in toeg else ("heel" if fg in heelg else "mid")
                con.append((tt, S["fgeom"][fg], part, float(abs(c.frame[2])), float(c.pos[0]), float(c.pos[1]), float(c.pos[2])))
    T = np.array(T)
    for i in range(2):
        for key in F[i]:
            F[i][key] = np.array(F[i][key])
    cmd = z["cmd"][k0:k1 + 1].astype(float) if "cmd" in z.files else np.zeros((k1 + 1 - k0, 3))
    turn = (np.abs(cmd[:, 2]) > 0.2) & (np.linalg.norm(cmd[:, :2], axis=1) < 0.15)   # commanded in-place turn (eval route driver)
    return dict(t=t[k0:k1 + 1], load=load[k0:k1 + 1], T=T, F=F, Rm=Rm, con=con, Q=Q, turn=turn)


def episode(job):
    src, meta = job
    grid()
    try:
        rp = replay(src)
    except Exception as e:  # noqa: BLE001
        return dict(meta, error=repr(e))
    if rp is None:
        return dict(meta, inwin=False)
    T, F, Rm, con = rp["T"], rp["F"], rp["Rm"], rp["con"]
    tt50, tr50 = rp["t"], rp["turn"]
    isturn = lambda tq: bool(tr50[min(int(np.searchsorted(tt50, tq)), len(tr50) - 1)])  # noqa: E731
    out = dict(meta, inwin=True, cross=[], bumps=[], land=[], load=dict(toe_only=0, heel_only=0, both=0),
               turn_s=float(tr50.sum() * np.median(np.diff(tt50))) if len(tt50) > 1 else 0.0)
    for i in range(2):
        sw, st = AD.stance_walk(rp["load"][:, i], rp["t"])
        for lo, td in sw:
            a = int(np.searchsorted(T, lo))
            b = int(np.searchsorted(T, td if td is not None else T[-1]))
            if b - a < 2:
                continue
            for c in crossings(F[i]["toe"][a:b], F[i]["toe_z"][a:b], T[a:b], "toe"):
                c["foot"] = i
                c["turn"] = isturn(c["t"])
                out["cross"].append(c)
            for c in crossings(F[i]["heel"][a:b], F[i]["heel_z"][a:b], T[a:b], "heel"):
                if not c["up"]:
                    c["foot"] = i
                    out["cross"].append(c)
            if td is not None:
                kk = min(int(np.searchsorted(T, td + 0.10)), len(T) - 1)
                L = landing(F, i, kk, Rm[i])
                if L is not None:
                    L["t"] = float(td)
                    L["turn"] = isturn(td)
                    out["land"].append(L)
        # stance loading on tilted panels
        stance = np.zeros(len(T), bool)
        for s0, s1 in st:
            stance[(T >= s0 + 0.05) & (T <= s1 - 0.05)] = True
        byt = collections.defaultdict(set)
        for (tt, fi, part, nz, x, y, zc) in con:
            if fi == i and nz > 0.6:
                byt[tt].add(part)
        for kk in np.nonzero(stance)[0][::SUB]:
            c = cell(*F[i]["toe"][kk])
            h = cell(*F[i]["heel"][kk])
            if c is None or h is None or (_G["P"][c] < 0 and _G["P"][h] < 0):
                continue
            parts = byt.get(T[kk], set())
            if not parts:
                continue
            key = "toe_only" if parts == {"toe"} else ("heel_only" if parts == {"heel"} else "both")
            out["load"][key] += 1
        # bumps: side contacts, runs < 30 ms = one
        swing_mask = ~stance
        last = -1.0
        for (tt, fi, part, nz, x, y, zc) in con:
            if fi != i or nz >= 0.6:
                continue
            if tt - last < 0.03:
                last = tt
                continue
            last = tt
            ty, dd = face_near(x, y, 0.06)
            kk = min(int(np.searchsorted(T, tt)), len(T) - 1)
            out["bumps"].append(dict(t=float(tt), foot=i, part=part, type=TYPES.get(ty, "none"), phase="swing" if swing_mask[kk] else "stance",
                                     x=x, y=y, turn=isturn(tt)))
    out["t_end"] = float(rp["t"][-1])
    return out


def jobs_of(run, tag):
    run = pathlib.Path(run)
    J = []
    if (run / "jobs").exists():
        for f in sorted(glob.glob(str(run / "jobs" / "*.json"))):
            r = json.load(open(f))
            if r["route"][:3] in ("sn_", "ns_", "dg_"):
                continue   # 2026-12-07: these start outside the field walls (y -0.05 / 2.47): no valid route
            ok = r["waypoints_reached"] == r["of"]
            J.append((str(run / "traj" / (r["job"] + ".npz")), dict(tag=tag, ep=r["route"], success=bool(ok), reason=str(r["reason"]))))
    else:
        for part in sorted(p for p in glob.glob(str(run / "part_*")) if os.path.isdir(p)):
            res = json.load(open(pathlib.Path(part) / "results.json"))
            for r in res:
                f = pathlib.Path(part) / "traj" / ("%s.npz" % r["seed"])
                if f.exists():
                    J.append((str(f), dict(tag=tag, src=str(f), ep="%s/%s" % (pathlib.Path(part).name, r["seed"]),
                                           success=str(r.get("headline_success", r.get("success"))) == "True", reason=str(r["reason"]))))
    return J


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def summarise(E):
    s = collections.OrderedDict()
    eps = [e for e in E if e.get("inwin")]
    s["episodes"] = len(eps)
    s["fail"] = sum(not e["success"] for e in eps)
    C = [c for e in eps for c in e["cross"]]
    for key, sel in (("back_up_toe", lambda c: c["type"] == "back" and c["up"] and c["kind"] == "toe"),
                     ("back_down_heel", lambda c: c["type"] == "back" and not c["up"] and c["kind"] == "heel"),
                     ("side_up_toe_hi", lambda c: c["type"] == "side" and c["up"] and c["kind"] == "toe" and c["h"] >= 0.12),
                     ("side_up_toe_lo", lambda c: c["type"] == "side" and c["up"] and c["kind"] == "toe" and c["h"] < 0.12),
                     ("side_down_heel", lambda c: c["type"] == "side" and not c["up"] and c["kind"] == "heel"),
                     ("lip_up_toe", lambda c: c["type"] == "lip" and c["up"] and c["kind"] == "toe"),
                     ("lip_down_heel", lambda c: c["type"] == "lip" and not c["up"] and c["kind"] == "heel")):
        v = [c for c in C if sel(c)]
        cl = np.array([c["clear"] for c in v])
        h = np.array([c["h"] for c in v])
        s[key] = dict(n=len(v), h_p50=q(h, 50), clear_p10=q(cl, 10), clear_p50=q(cl, 50), under_0=float(np.mean(cl < 0)) if len(v) else None,
                      under_6=float(np.mean(cl < 0.06)) if len(v) else None, under_10=float(np.mean(cl < 0.10)) if len(v) else None)
    Bm = [b for e in eps for b in e["bumps"]]
    s["bumps_per_ep"] = {"%s/%s" % (ty, ph): round(sum(b["type"] == ty and b["phase"] == ph for b in Bm) / max(len(eps), 1), 2)
                         for ty in ("back", "side", "lip", "other", "wall", "none") for ph in ("swing", "stance")}
    s["bumps_fail_last3s"] = collections.Counter("%s/%s" % (b["type"], b["phase"]) for e in eps if not e["success"]
                                                 for b in e["bumps"] if b["t"] > e["t_end"] - 3.0)
    ts = sum(e.get("turn_s", 0.0) for e in eps)
    s["turn_s_per_ep"] = round(ts / max(len(eps), 1), 2)
    s["bumps_per_turn_s"] = {ty: round(sum(b["type"] == ty and b.get("turn") for b in Bm) / max(ts, 1e-6), 2) for ty in ("back", "side", "lip", "wall", "none")}
    Lt = [l for e in eps for l in e["land"] if l.get("turn")]
    if Lt:
        s["turn_landings"] = dict(n=len(Lt), per_turn_s=round(len(Lt) / max(ts, 1e-6), 2), share_lt75=float(np.mean([l["share"] < 0.75 for l in Lt])),
                                  straddle=float(np.mean([l["straddle"] for l in Lt])), edge_lt3=float(np.mean([l["edge_d"] < 0.03 for l in Lt])),
                                  tilt_gt8=float(np.mean([(l["tilt"] or 0) > 8 for l in Lt])))
    Ct = [c for e in eps for c in e["cross"] if c.get("turn")]
    s["turn_crossings"] = dict(collections.Counter("%s/%s" % (c["type"], "up" if c["up"] else "dn") for c in Ct))
    s["turn_cross_clear_p50"] = q(np.array([c["clear"] for c in Ct]), 50)
    L = [l for e in eps for l in e["land"]]
    if L:
        sh = np.array([l["share"] for l in L])
        ed = np.array([l["edge_d"] for l in L])
        tl = np.array([l["tilt"] for l in L if l["tilt"] is not None])
        s["landings"] = dict(n=len(L), share_lt75=float(np.mean(sh < 0.75)), straddle=float(np.mean([l["straddle"] for l in L])),
                             mixed=float(np.mean([l["mixed"] for l in L])), edge_lt3=float(np.mean(ed < 0.03)),
                             edge_lt3_by=dict(collections.Counter(l["edge_type"] for l in L if l["edge_d"] < 0.03)),
                             on_panel=float(np.mean([l["panel"] for l in L])), tilt_p50=q(tl, 50), tilt_p90=q(tl, 90),
                             tilt_gt8=float(np.mean(tl > 8)) if len(tl) else None)
    ld = collections.Counter()
    for e in eps:
        ld.update(e["load"])
    tot = max(sum(ld.values()), 1)
    s["stance_load"] = {k: round(v / tot, 3) for k, v in ld.items()}
    s["fail_end"] = [(e["ep"], e["reason"][:30]) for e in eps if not e["success"]][:40]
    return s


def draw(png, E, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = grid()
    fig, axs = plt.subplots(1, len(tags), figsize=(7 * len(tags), 7))
    axs = np.atleast_1d(axs)
    cols = {1: "tab:red", 2: "tab:blue", 3: "tab:green", 4: "0.6", 5: "k"}
    for ax, tag in zip(axs, tags):
        ax.imshow(g["Z"].T, origin="lower", extent=(GX0, GX1, GY0, GY1), cmap="Greys", vmin=0, vmax=0.25)
        for code, c in cols.items():
            ii, jj = np.nonzero(g["FT"] == code)
            ax.scatter(g["xs"][ii], g["ys"][jj], s=0.3, c=c)
        eps = [e for e in E if e.get("tag") == tag and e.get("inwin")]
        for e in eps:
            for c in e["cross"]:
                if c["type"] in ("back", "side"):
                    ax.scatter(c["x"], c["y"], s=10, marker="^" if c["up"] else "v",
                               c="red" if c["clear"] < 0.06 else ("orange" if c["clear"] < 0.10 else "lime"), edgecolors="none")
            for b in e["bumps"]:
                ax.scatter(b["x"], b["y"], s=14, marker="x", c="magenta" if b["phase"] == "stance" else "black", linewidths=0.6)
        ax.set_title("%s: faces red back / blue side / green lip; crossings red <6 cm, orange <10, green ok; x bumps (magenta stance)" % tag,
                     fontsize=7)
        ax.set_xlim(GX0, GX1)
        ax.set_ylim(GY0, GY1)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tags", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    runs = a.runs.split(",")
    tags = a.tags.split(",") if a.tags else [pathlib.Path(r).name for r in runs]
    J = [j for r, t in zip(runs, tags) for j in jobs_of(r, t)]
    print("%d episodes" % len(J), flush=True)
    grid()
    with Pool(a.workers, maxtasksperchild=8) as pool:
        E = list(pool.imap_unordered(episode, J))
    json.dump(E, open(a.md.replace(".md", "_eps.json"), "w"), default=float)
    S = {t: summarise([e for e in E if e.get("tag") == t]) for t in dict.fromkeys(tags)}
    json.dump(S, open(a.md.replace(".md", ".json"), "w"), default=float, indent=1)
    g = grid()
    with open(a.md, "w") as f:
        f.write("# Wedge face arcs (wedge_arcs.py)\n\nface cells: back %d, side %d, lip %d, other %d (1 cm grid); panels %d\n\n" % tuple(
            [int((g["FT"] == c).sum()) for c in (1, 2, 3, 4)] + [len(g["pan"])]))
        f.write("walls (tops > %.2f m): %d cells\n\n" % (WALL, int((g["FT"] == 5).sum())))
        for t, s in S.items():
            f.write("## %s\n```\n%s\n```\n" % (t, json.dumps(s, indent=1, default=float)))
    draw(a.out, E, list(dict.fromkeys(tags)))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
