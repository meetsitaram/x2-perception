"""slab19D broad eval, stage 2: per-swing and per-episode measures for every family (2026-12-06).

Works on sim_D.py's episodes (stairs_up, stairs_down, log1, log2, garage_up, garage_down, nist) and on broad.py's (family "slab":
the single 19 cm slab, family (a)). Replays every trajectory (qpos at 50 Hz, SUB x interpolated) in the same scene with
mj_fwdPosition, as analyze.py does, with analyze.py's foot points: toe = front / bottom of the toe sphere, heel = rear / bottom of the
rear contact spheres, sole low = lowest contact sphere, sole middle = midpoint of toe front and heel rear (xy).
Edges are lines (point o, unit u from the low side to the high side, band half-length, z_lo, z_hi): block courses from sim_D.edges,
the slab from its rise (face x 0, far edge x 1.0), the garage from its raster. Stance from the 50 Hz load (harness 40 / 10 N).

Per swing (lift-off -> touchdown) of a foot:
  up over an edge    lift-off on the edge's lower tread (sole within 3 cm), toe front in front of the face (< 0.8 m), then the
                     toe enters the 10 cm zone or the foot lands on the upper tread. Toe rule (as broad_analyze.py): planned
                     step-ups only (the cleaned planner target of that foot at lift-off valid and >= z_hi - 5 cm); lift-off
                     inside the zone -> judged at the face line (toe bottom >= top + 10 cm when the toe front reaches the face),
                     otherwise the zone rule (toe bottom >= top + 10 cm anywhere in the zone before touchdown).
                     4x4s: every crossing swing (lands on the top or with the heel past the far side) whose toe front
                     crosses the face line: toe height over the top at the face line; misses at +10 cm and +6 cm. Swings whose
                     toe reaches the face line but land in front of it are face bumps (counted apart).
  down over an edge  lift-off on the upper tread, the heel rear then reaches edge + 3 cm, foot pointing downhill (a foot pointing
                     uphill = a backward step off the edge, counted apart as back_off). Heel rule: heel bottom >= top + 10 cm
                     while the heel rear is 3 cm before .. 10 cm past the edge. Landing (on the lower tread): heel rear past the
                     edge; toe overhang = toe front past the NEXT lower edge (stairs; > 0 = over the drop). Top support: toe
                     front past the edge in the last stance on the top (median of the 0.2 s before lift-off).
  face / lip         foot vs solid_* contacts in the swing within 6 cm of the edge line (4x4: anywhere over the 4x4 +-6 cm),
                     counted if the contact normal is > 0.3 horizontal or the contact lies between the treads; runs < 30 ms apart =
                     one contact; face if its lowest point is under top - 5 mm, else lip.
  4x4 top            touchdowns with the sole at the 4x4's top (+-3 cm): sole middle offset from the 4x4's centre line; off the
                     top = |offset| > half the 4x4's width (4.45 cm).
Roll-off (fault): a stance foot whose toe and heel both end the stance > 6 cm lower than they began it (median of the first / last 0.1 s: slid
  or rolled over an edge without unloading), or a "swing" that lands > 6 cm lower with the sole never 2 cm over its lift-off
  height and the ankle moved < 10 cm (a brief unload while sliding off).
Side effects: moved with zero goal (before goal-on, stick centred / prestand: a lift-off or the pelvis > 5 cm in xy); time to goal
  (goal-on -> the family's end state, success only); steps away (a touchdown > 5 cm behind its lift-off along the goal direction:
  the course direction for stick families, pelvis -> current waypoint for routes); backward lean (torso_link pitch, + forward,
  frames after goal-on: share < -5 deg, p10).

    PY analyze_D.py RUN_DIR OUT_PREFIX [--workers 8]            -> OUT_PREFIX.json (per family: all + episodes), OUT_PREFIX_swings.json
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
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402  (env defaults, sys.path, block_step_test)
import broad_analyze as BA  # noqa: E402

B = A.B
HOME = pathlib.Path.home()
ON, OFF = 40.0, 10.0
GATE, CLEAR, HEEL_PAST, HEEL_CLEAR, HEEL_BEFORE = 0.10, 0.10, 0.10, 0.10, 0.03
# slab19E (2026-12-07): NIST r3 stairs (ours_v4 frame, open risers; eval/out/nist_v4_app_20261206/tools/stairs_v4.py, checked against
# r3_walls.json): tread fronts (noses), tops; floor = tread 0. Per settled stance on the floor before the flight or on treads 1-4:
# the foot's front-most point (toe front going up; heel rear if it faces down) minus the NEXT tread's nose x (> 0 = under that tread).
N_FRONT = [8.525, 8.760, 8.995, 9.238, 9.478]; N_TOP = [0.201, 0.404, 0.608, 0.811, 1.014]; N_YLO, N_YHI = 0.01, 0.92


def nist_nose(F, T, st):
    out = []
    dtf = T[1] - T[0] if len(T) > 1 else 0.002
    for i in range(2):
        f = F[i]
        for s0, s1 in st[i]:
            a = int(np.searchsorted(T, s0 + 0.10)); b = min(int(np.searchsorted(T, s0 + 0.20)), len(T) - 1)
            if s1 - s0 < 0.15 or b <= a:
                continue
            z = float(np.median(f["low"][a:b])); tx = float(np.median(f["toe"][a:b, 0])); hx = float(np.median(f["heel"][a:b, 0]))
            ty = float(np.median(f["toe"][a:b, 1]))
            if not (N_YLO - 0.05 <= ty <= N_YHI + 0.05):
                continue
            fx = max(tx, hx)
            for k in range(5):
                z0 = 0.0 if k == 0 else N_TOP[k - 1]; lo = N_FRONT[0] - 0.45 if k == 0 else N_FRONT[k - 1] - 0.02
                if abs(z - z0) < 0.03 and lo <= fx <= N_FRONT[k] + 0.12:
                    out.append(dict(foot=i, tread=k, past_cm=round(100 * (fx - N_FRONT[k]), 1), toe_first=bool(tx >= hx)))
                    break
    return out
_SC = {}


def scene(r):
    import mujoco
    import x2 as X
    import sim_D as SD
    key = (r["family"], r["geom"], r.get("rise"))
    if key in _SC:
        return _SC[key]
    _SC.clear()
    fam = r["family"]
    if fam == "slab":
        B.RISE, B.WIDTH = r["rise"], r["width"]
        co = B.course("single", -2.0)
    elif fam in SD.FAM and SD.FAM[fam]["kind"] == "block":
        co = SD.course(r["geom"], [-2.0, 0.0, 0.0])
    elif fam == "nist":
        pass  # ours_v4 (NIST r3): no PA_APPARATUS_DIR override (2026-12-06)
        co = SD.nist_app()
    else:
        os.environ["PA_TERRAIN_DIR"] = str(HOME / "Projects/terrain-park/terrains/extended_v5_train")
        co = SD.garage_course(r["geom"])
    x = X.build(co)
    m = x.model
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    fgeom = {g: i for i, b in enumerate(feet) for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])}
    c1 = [[g for g in fgeom if fgeom[g] == i and m.geom_contype[g] == 1] for i in range(2)]
    toe = [[g for g in c1[i] if abs(m.geom_pos[g][1]) < 1e-6 and m.geom_pos[g][0] > 0.13 and m.geom_pos[g][2] < -0.04][0] for i in range(2)]
    heel = [[g for g in c1[i] if abs(m.geom_pos[g][0] + 0.065) < 1e-4] for i in range(2)]
    solid = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("solid_")}
    _SC[key] = dict(m=m, d=mujoco.MjData(m), feet=feet, fgeom=fgeom, c1=c1, toe=toe, heel=heel, solid=solid,
                    torso=m.body("torso_link").id)
    return _SC[key]


def replay(r, run, sub):
    import mujoco
    S = scene(r)
    m, d, feet = S["m"], S["d"], S["feet"]
    z = np.load(str(pathlib.Path(run) / "traj" / (r["job"] + ".npz")))
    t, Q, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
    wp = z["wp"] if "wp" in z.files else None
    nq = min(m.nq, Q.shape[1])
    T, F = [], {i: collections.defaultdict(list) for i in range(2)}
    pitch = np.zeros(len(t))
    con = [[] for _ in range(2)]
    for k in range(len(t) - 1):
        for s in range(sub):
            a = s / sub
            q = (1 - a) * Q[k, :nq] + a * Q[k + 1, :nq]
            q[3:7] /= np.linalg.norm(q[3:7])
            d.qpos[:nq] = q
            mujoco.mj_fwdPosition(m, d)
            tt = t[k] + a * (t[k + 1] - t[k])
            T.append(tt)
            if s == 0:
                pitch[k] = math.degrees(math.asin(float(np.clip(-d.xmat[S["torso"]][6], -1, 1))))
            for i in range(2):
                ax = d.xmat[feet[i]].reshape(3, 3)[:, 0]
                tc = d.geom_xpos[S["toe"][i]]
                hc = np.array([d.geom_xpos[g] for g in S["heel"][i]])
                f = F[i]
                toe = tc[:2] + 0.02 * ax[:2]
                hr = hc[:, :2].mean(0) - 0.02 * ax[:2]
                f["toe"].append(toe); f["toe_z"].append(tc[2] - 0.02)
                f["heel"].append(hr); f["heel_z"].append(float(hc[:, 2].min() - 0.02))
                f["low"].append(min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in S["c1"][i]))
                f["ank"].append(d.xpos[feet[i]][:2].copy())
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if g1 in S["solid"] and g2 in S["fgeom"]:
                    fg = g2
                elif g2 in S["solid"] and g1 in S["fgeom"]:
                    fg = g1
                else:
                    continue
                n = c.frame[:3]
                con[S["fgeom"][fg]].append((tt, float(n[0]), float(n[1]), float(n[2]), float(c.pos[0]), float(c.pos[1]), float(c.pos[2])))
    pitch[-1] = pitch[-2] if len(t) > 1 else 0.0
    T = np.array(T)
    for i in range(2):
        for key in F[i]:
            F[i][key] = np.array(F[i][key])
        con[i] = np.array(con[i]).reshape(-1, 7)
    return t, Q, load, wp, T, F, pitch, con


def stance_walk(load_i, t):
    """swings (lo, td or None) and stances (t0, t1) from the 50 Hz load, stance assumed at t = 0"""
    on, sw, st, lo, s0 = True, [], [], None, float(t[0])
    for k in range(len(t)):
        if on and load_i[k] < OFF:
            on, lo = False, float(t[k])
            st.append((s0, lo))
        elif not on and load_i[k] > ON:
            on, s0 = True, float(t[k])
            sw.append((lo, s0))
            lo = None
    if lo is not None:
        sw.append((lo, None))
    else:
        st.append((s0, float(t[-1])))
    return sw, st


def _sd(p, E):
    o, u = np.asarray(E["o"]), np.asarray(E["u"])
    tv = np.array([-u[1], u[0]])
    return (p - o) @ u, (p - o) @ tv


def _runs(cs):
    runs = []
    for e in cs:
        if runs and e[0] - runs[-1][-1][0] < 0.03:
            runs[-1].append(e)
        else:
            runs.append([e])
    return runs


def contacts_near(con_i, t0, t1, E, s_lo, s_hi):
    """face / lip contact counts within [t0, t1] whose point lies s_lo..s_hi along u from the edge line, inside the band"""
    if not len(con_i):
        return 0, 0
    c = con_i[(con_i[:, 0] >= t0) & (con_i[:, 0] <= t1)]
    if not len(c):
        return 0, 0
    s, w = _sd(c[:, 4:6], E)
    nh = np.hypot(c[:, 1], c[:, 2])
    z = c[:, 6]
    keep = (s >= s_lo) & (s <= s_hi) & (np.abs(w) <= E["half"] + 0.05) & ((nh > 0.3) | ((z > E["z_lo"] + 0.01) & (z < E["z_hi"] - 0.005)))
    runs = _runs([tuple(v) for v in c[keep]])
    nface = sum(min(e[6] for e in rn) < E["z_hi"] - 0.005 for rn in runs)
    return int(nface), int(len(runs) - nface)


def plan_at(pz, lo, foot):
    if pz is None or not len(pz["t"]):
        return None, False
    k = min(int(np.searchsorted(pz["t"], lo - 1e-4)), len(pz["t"]) - 1)
    p = pz["p"][k, foot]
    return float(p[2]), bool(p[3] > 0.5)


def episode(args):
    jf, run, sub = args
    r = json.load(open(jf))
    if "family" not in r:                                    # broad.py (family (a), the single slab)
        r.update(family="slab", geom="single", t_goal=r.get("t_down"), goal_dir=[1.0, 0.0], logs=[], t_on=B.T_ON,
                 edges=[dict(o=[0.0, 0.0], u=[1.0, 0.0], half=r["width"] / 2, z_lo=0.0, z_hi=r["rise"], name="face"),
                        dict(o=[B.SINGLE_DEPTH, 0.0], u=[-1.0, 0.0], half=r["width"] / 2, z_lo=0.0, z_hi=r["rise"], name="far edge")])
        r["success"] = (not r["fall"]) and r["t_down"] is not None
    fam, E = r["family"], r["edges"]
    is_log = fam.startswith("log")
    t, Q, load, wp, T, F, pitch, con = replay(r, run, sub)
    pp = pathlib.Path(run) / "plan" / (r["job"] + ".npz")
    pz = np.load(pp) if pp.exists() else None
    T_ON = float(r.get("t_on", B.T_ON))
    dtf = T[1] - T[0] if len(T) > 1 else 0.002
    sws, rolls, tops = [], [], []
    allsw = []
    for i in range(2):
        sw, st = stance_walk(load[:, i], t)
        allsw += [(lo, td, i) for lo, td in sw if lo is not None]
        f = F[i]
        for s0, s1 in st:                                     # roll-off inside one stance
            a, b = int(np.searchsorted(T, s0)), min(int(np.searchsorted(T, s1)), len(T) - 1)
            if b - a < 5:
                continue
            nw = max(int(0.1 / dtf), 1)
            dr = min(float(np.median(f[k_][a:a + nw]) - np.median(f[k_][max(b - nw, a):b + 1])) for k_ in ("toe_z", "heel_z"))
            if dr > 0.06:                                     # toe AND heel ended the stance > 6 cm lower: the loaded foot slid / rolled off
                rolls.append(dict(foot=i, t=round(s0 - T_ON, 2), kind="stance", drop=round(dr, 3)))
    allsw.sort(key=lambda v: (v[0], v[2]))
    nose = nist_nose(F, T, [stance_walk(load[:, i], t)[1] for i in range(2)]) if fam == "nist" else []
    gd = np.asarray(r.get("goal_dir") or [1.0, 0.0])
    wps = np.asarray(r.get("waypoints") or [], float).reshape(-1, 2)
    away = 0
    for lo, td, i in allsw:
        f = F[i]
        a = int(np.searchsorted(T, lo))
        b = min(int(np.searchsorted(T, td)) if td is not None else len(T) - 1, len(T) - 1)
        if b <= a + 1:
            continue
        low, toe, tz, heel, hz = f["low"], f["toe"], f["toe_z"], f["heel"], f["heel_z"]
        if td is not None:
            if len(wps) and wp is not None:                   # route: pelvis -> its current waypoint at lift-off
                k = min(int(np.searchsorted(t, lo)), len(t) - 1)
                w_ = wps[int(np.clip(wp[k], 0, len(wps) - 1))]
                g = w_ - Q[k, :2]
                g = g / max(np.linalg.norm(g), 1e-6)
            else:
                g = gd
            if float((f["ank"][b] - f["ank"][a]) @ g) < -0.05:
                away += 1
            if low[a] - low[b] > 0.06 and float(low[a:b + 1].max()) - low[a] < 0.02 and float(np.linalg.norm(f["ank"][b] - f["ank"][a])) < 0.10:
                rolls.append(dict(foot=i, t=round(lo - T_ON, 2), kind="slid", drop=round(float(low[a] - low[b]), 3)))
            for L_ in r.get("logs") or []:                    # touchdowns on a 4x4's top
                if abs(low[b] - L_["top"]) < 0.03:
                    mid = (toe[b] + heel[b]) / 2
                    off = float((mid - np.asarray(L_["c"])) @ np.asarray(L_["u"]))
                    if abs(off) < L_["w"] / 2 + 0.12:
                        tops.append(dict(foot=i, t=round(td - T_ON, 2), off=round(off, 4), off_top=bool(abs(off) > L_["w"] / 2)))
        rec = None
        # ---- up over an edge ----
        cand = []
        for j, e in enumerate(E):
            s, w = _sd(toe[a], e)
            if abs(low[a] - e["z_lo"]) < 0.03 and abs(w) <= e["half"] and -0.8 < s < 0:
                cand.append((s, j))
        if cand:
            j = max(cand)[1]
            e = E[j]
            s_t, _ = _sd(toe[a:b + 1], e)
            dd = -s_t
            landed_up = td is not None and low[b] >= e["z_hi"] - 0.03
            if (dd <= GATE).any() or landed_up:
                d_lo = float(dd[0])
                zone = (dd >= 0) & (dd <= GATE)
                if d_lo <= GATE:
                    zone &= dd <= d_lo - 0.01
                ztz = tz[a:b + 1]
                deficit = float(max((e["z_hi"] + CLEAR - ztz[zone]).max(), 0.0)) if zone.any() else 0.0
                at = {}
                for c_ in (0.10, 0.05, 0.0):
                    idx = np.nonzero(dd <= c_)[0]
                    at["%.2f" % c_] = round(float(ztz[idx[0]] - e["z_hi"]), 4) if len(idx) and d_lo > c_ else None
                crossed = None
                if is_log:
                    L_ = (r.get("logs") or [])[e.get("log", 0)]
                    nf, nl = contacts_near(con[i], lo, td if td is not None else 1e9, e, -0.06, L_["w"] + 0.06)
                    # a crossing lands on the 4x4's top or with the heel past its far side; otherwise the toe only bumped the face
                    crossed = bool(td is not None and (landed_up or float(_sd(heel[b], e)[0]) > L_["w"]))
                else:
                    nf, nl = contacts_near(con[i], lo, td if td is not None else 1e9, e, -0.06, 0.06)
                pzv, pval = plan_at(pz, lo, i)
                planned = bool(pval and pzv is not None and pzv >= e["z_hi"] - 0.05)
                lo_in = d_lo <= GATE
                if is_log:
                    f0 = at["0.00"]
                    judged = f0 is not None
                    miss = judged and f0 < CLEAR
                elif lo_in:
                    f0 = at["0.00"]
                    judged, miss = f0 is not None, f0 is not None and f0 < CLEAR
                else:
                    judged, miss = bool(zone.any()), bool(zone.any() and deficit > 0)
                rec = dict(kind="up", edge=e["name"], foot=i, t_lo=round(lo - T_ON, 3), d_lo=round(d_lo, 4), landed_up=bool(landed_up),
                           planned=planned, judged=bool(judged), miss=bool(miss), lo_inside=bool(lo_in), toe_at=at,
                           face0=at["0.00"], miss6=bool(is_log and at["0.00"] is not None and at["0.00"] < 0.06), face=nf, lip=nl,
                           crossed=crossed)
        # ---- down over an edge ----
        if rec is None:
            cand = []
            for j, e in enumerate(E):
                s, w = _sd(heel[a], e)
                if abs(low[a] - e["z_hi"]) < 0.03 and abs(w) <= e["half"] and s > 0:
                    cand.append((s, j))
            for s0, j in sorted(cand):
                e = E[j]
                s_h, _ = _sd(heel[a:b + 1], e)
                if not (s_h <= HEEL_BEFORE).any():
                    continue
                if float(_sd(toe[a], e)[0]) > s0:             # foot pointing uphill: a backward step off the edge (heel first), not a step-down
                    rec = dict(kind="back_off", edge=e["name"], foot=i, t_lo=round(lo - T_ON, 3))
                    break
                ee = -s_h
                e_lo = float(ee[0])
                zone = (ee >= -HEEL_BEFORE) & (ee <= HEEL_PAST)
                if e_lo >= -HEEL_BEFORE:
                    zone &= ee >= e_lo + 0.01
                deficit = float(max((e["z_hi"] + HEEL_CLEAR - hz[a:b + 1][zone]).max(), 0.0)) if zone.any() else 0.0
                landed = td is not None and abs(low[b] - e["z_lo"]) < 0.03
                # toe_over_next (fixed 2026-12-07, user): judged on the tread the foot actually stands on, as stair_align/probe_over.py does:
                # the nearest edge at least 1 cm downhill of the heel whose top is within 3 cm of the heel; overhang = toe past that edge.
                # The old rule measured against the edge below the step-off edge, so step-over-step landings on the floor read +20 cm.
                over = None
                if td is not None:
                    sup = []
                    for e2 in E:
                        if not np.allclose(e2["u"], e["u"]):
                            continue
                        s2, w2 = _sd(heel[b], e2)
                        if s2 >= 0.01 and abs(w2) <= e2["half"] + 0.05 and abs(hz[b] - e2["z_hi"]) < 0.03:
                            sup.append((float(s2), e2))
                    if sup:
                        over = -float(_sd(toe[b], min(sup, key=lambda x: x[0])[1])[0])
                k0 = max(a - int(round(0.2 / dtf)), 0)
                s_top, _ = _sd(toe[k0:a + 1], e)
                c_ = con[i]
                ec = 0
                if len(c_):
                    cc = c_[(c_[:, 0] >= lo + 0.05) & (c_[:, 0] <= (td if td is not None else 1e9))]
                    if len(cc):
                        sc, _ = _sd(cc[:, 4:6], e)
                        ec = int(((np.hypot(cc[:, 1], cc[:, 2]) > 0.3) & (np.abs(sc) < 0.06)).any())
                rec = dict(kind="down", edge=e["name"], foot=i, t_lo=round(lo - T_ON, 3), in_zone=bool(zone.any()), heel_fail=bool(zone.any() and deficit > 0),
                           heel_deficit=round(deficit, 4), landed=bool(landed), heel_land=round(float(ee[-1]), 4) if landed else None,
                           toe_over_next=None if over is None else round(over, 4), top_toe_over=round(float(np.median(-s_top)), 4), edge_contacts=ec)
                break
        if rec is not None:
            rec.update(job=r["job"], k=r["seed"], in_stand=lo < T_ON)
            sws.append(rec)
    # side effects
    w = t < T_ON
    lift = False
    for i in range(2):
        on = False
        for v in load[w, i]:
            if v > ON:
                on = True
            elif on and v < OFF:
                lift = True
    move = float(np.linalg.norm(Q[w, :2] - Q[0, :2], axis=1).max()) if w.any() else 0.0
    pg = pitch[t >= T_ON]
    ep = dict(job=r["job"], k=r["seed"], family=fam, geom=r["geom"], success=bool(r["success"]), fall=bool(r["fall"]), reason=r["reason"],
              t_goal=r.get("t_goal"), d_start=r.get("d_start"), yaw=r.get("yaw_deg"), unc_lift=lift, unc_move_m=round(move, 3),
              uncommanded=bool(lift or move > 0.05), away=away, rolls=rolls, n_roll=len(rolls), tops=tops,
              lean_share=float(np.mean(pg < -5.0)) if len(pg) else None, lean_p10=float(np.percentile(pg, 10)) if len(pg) else None,
              sim_s=r.get("sim_s"), wall_s=r.get("wall_s"), wp_reached=r.get("waypoints_reached"),
              # block stairs: a fall off the BACK of the 1.0 m top landing (x 1.78) = walked away from the goal, not a stair fault
              nose=nose,
              fall_back=bool(r["fall"] and fam.startswith("stairs") and float(Q[-1, 0]) > 1.78 - 0.25))
    return ep, sws


def q(v, p):
    v = [a for a in v if a is not None]
    return float(np.percentile(v, p)) if v else None


def agg(eps, sw, rng):
    ks = [e["k"] for e in eps]
    n = len(eps)
    o = dict(episodes=n, success=sum(e["success"] for e in eps), falls=sum(e["fall"] for e in eps))
    o["success_ci"], o["falls_ci"] = BA.wilson(o["success"], n), BA.wilson(o["falls"], n)
    o["fall_back"] = sum(e.get("fall_back", False) for e in eps)
    wr = [e["wp_reached"] for e in eps if e.get("wp_reached") is not None]
    o["wp_p50"], o["wp_max"] = q(wr, 50), (max(wr) if wr else None)
    o["fail_at_wp"] = dict(collections.Counter(str(e["wp_reached"]) for e in eps if not e["success"] and e.get("wp_reached") is not None))
    tg = [e["t_goal"] for e in eps if e["success"]]
    o["t_goal_p50"], o["t_goal_p90"] = q(tg, 50), q(tg, 90)
    o["uncommanded"], o["unc_lift"] = sum(e["uncommanded"] for e in eps), sum(e["unc_lift"] for e in eps)
    o["unc_move_p90"] = q([e["unc_move_m"] for e in eps], 90)
    o["away"], o["away_eps"] = sum(e["away"] for e in eps), sum(e["away"] > 0 for e in eps)
    o["rolls"], o["roll_eps"] = sum(e["n_roll"] for e in eps), sum(e["n_roll"] > 0 for e in eps)
    o["lean_share"] = q([e["lean_share"] for e in eps], 50) if eps else None
    o["lean_share_mean"] = float(np.mean([e["lean_share"] for e in eps if e["lean_share"] is not None])) if eps else None
    o["lean_p10"] = q([e["lean_p10"] for e in eps], 50)
    up = [s for s in sw if s["kind"] == "up"]
    pj = [s for s in up if s["planned"] and s["judged"]]
    o["toe_n"], o["toe_miss"] = len(pj), sum(s["miss"] for s in pj)
    o["toe_share"] = o["toe_miss"] / len(pj) if pj else None
    o["toe_ci_boot"] = BA.boot([(sum(s["miss"] for s in pj if s["k"] == k), sum(1 for s in pj if s["k"] == k)) for k in ks], rng)
    o["toe_ci_wilson"] = BA.wilson(o["toe_miss"], len(pj))
    o["toe_ep_any_miss"] = sum(any(s["miss"] for s in pj if s["k"] == k) for k in ks)
    pu = [s for s in up if s["planned"]]
    o["toe_face_p10"], o["toe_face_p50"] = q([s["face0"] for s in pu], 10), q([s["face0"] for s in pu], 50)
    o["face_per_up"] = sum(s["face"] for s in pu) / len(pu) if pu else None
    o["lip_per_up"] = sum(s["lip"] for s in pu) / len(pu) if pu else None
    # 4x4 crossings: every swing whose toe front crosses the face line
    cx = [s for s in up if s["face0"] is not None and s.get("crossed")]
    bump = [s for s in up if s["face0"] is not None and s.get("crossed") is False]
    o["bumps"], o["bump_eps"] = len(bump), len({s["k"] for s in bump})
    o["bump_face_p50"] = q([s["face0"] for s in bump], 50)
    o["cross_n"] = len(cx)
    o["cross_face_p10"], o["cross_face_p50"] = q([s["face0"] for s in cx], 10), q([s["face0"] for s in cx], 50)
    for nm, key in (("m10", "miss"), ("m6", "miss6")):
        o["cross_%s" % nm] = sum(s[key] for s in cx)
        o["cross_%s_ci" % nm] = BA.wilson(o["cross_%s" % nm], len(cx))
    o["cross_face_per"] = sum(s["face"] for s in cx) / len(cx) if cx else None
    o["cross_lip_per"] = sum(s["lip"] for s in cx) / len(cx) if cx else None
    tops = [tp for e in eps for tp in e["tops"]]
    ao = [abs(tp["off"]) for tp in tops]
    o["top_n"], o["top_off_p50"], o["top_off_p90"] = len(tops), q(ao, 50), q(ao, 90)
    o["top_over4"] = sum(v > 0.04 for v in ao) / len(ao) if ao else None
    o["top_off_top"] = sum(tp["off_top"] for tp in tops) / len(tops) if tops else None
    dn = [s for s in sw if s["kind"] == "down"]
    dz = [s for s in dn if s["in_zone"]]
    o["heel_n"], o["heel_miss"] = len(dz), sum(s["heel_fail"] for s in dz)
    o["heel_share"] = o["heel_miss"] / len(dz) if dz else None
    o["heel_ci_boot"] = BA.boot([(sum(s["heel_fail"] for s in dz if s["k"] == k), sum(1 for s in dz if s["k"] == k)) for k in ks], rng)
    o["heel_ci_wilson"] = BA.wilson(o["heel_miss"], len(dz))
    o["top_toe_p50"], o["top_toe_p90"] = q([s["top_toe_over"] for s in dn], 50), q([s["top_toe_over"] for s in dn], 90)
    hl = [s["heel_land"] for s in dn if s["heel_land"] is not None]
    o["land_heel_p50"], o["land_heel_p90"] = q(hl, 50), q(hl, 90)
    ov = [s["toe_over_next"] for s in dn if s["toe_over_next"] is not None]
    o["over_next_p50"], o["over_next_p90"], o["over_next_n"] = q(ov, 50), q(ov, 90), len(ov)
    o["over_next_share"] = sum(v > 0 for v in ov) / len(ov) if ov else None
    o["land_by_edge"] = {}
    for nm in sorted({s["edge"] for s in dn}):
        v = [s["heel_land"] for s in dn if s["edge"] == nm and s["heel_land"] is not None]
        w_ = [s["toe_over_next"] for s in dn if s["edge"] == nm and s["toe_over_next"] is not None]
        o["land_by_edge"][nm] = dict(n=len(v), heel_p50=q(v, 50), heel_p90=q(v, 90), over_p50=q(w_, 50), over_p90=q(w_, 90))
    o["dn_edge_contacts"] = sum(s["edge_contacts"] for s in dn)
    bo = [s for s in sw if s["kind"] == "back_off"]
    o["back_off"], o["back_off_eps"] = len(bo), len({s["k"] for s in bo})
    o["wall_s"] = float(sum(e["wall_s"] or 0 for e in eps))
    nz = [x["past_cm"] for e in eps for x in e.get("nose", [])]          # slab19E: NIST stairs, foot front minus the next nose (cm)
    if nz:
        o["nose_n"], o["nose_past0_share"], o["nose_past_m2_share"] = len(nz), sum(v > 0 for v in nz) / len(nz), sum(v > -2 for v in nz) / len(nz)
        o["nose_p50_cm"], o["nose_p90_cm"], o["nose_max_cm"] = q(nz, 50), q(nz, 90), max(nz)
        o["nose_eps"] = sum(any(x["past_cm"] > 0 for x in e.get("nose", [])) for e in eps)
    return o


def analyse(run, prefix, workers):
    files = sorted(glob.glob(os.path.join(run, "jobs", "*.json")))
    subs = []
    for f in files:
        fam = (json.load(open(f)).get("family") or "slab")
        subs.append(2 if fam == "nist" else (5 if fam.startswith("garage") else A.SUB))
    order = sorted(range(len(files)), key=lambda i: -subs[i])
    with Pool(workers, maxtasksperchild=4) as pool:
        res = pool.map(episode, [(files[i], run, subs[i]) for i in order], chunksize=1)
    out = dict(families={})
    rng = np.random.default_rng(0)
    for fam in sorted({x[0]["family"] for x in res}):
        eps = [x[0] for x in res if x[0]["family"] == fam]
        sw = [s for x in res if x[0]["family"] == fam for s in x[1]]
        out["families"][fam] = dict(all=agg(eps, sw, rng), episodes=eps)
    json.dump(out, open(prefix + ".json", "w"), indent=1, default=float)
    json.dump([s for x in res for s in x[1]], open(prefix + "_swings.json", "w"), default=float)
    for fam, v in out["families"].items():
        a = v["all"]
        print("%s: success %d/%d falls %d, toe %d/%d, heel %d/%d, rolls %d, away %d, unc %d" % (
            fam, a["success"], a["episodes"], a["falls"], a["toe_miss"], a["toe_n"], a["heel_miss"], a["heel_n"], a["rolls"], a["away"], a["uncommanded"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prefix")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    analyse(a.run, a.prefix, a.workers)


if __name__ == "__main__":
    main()
