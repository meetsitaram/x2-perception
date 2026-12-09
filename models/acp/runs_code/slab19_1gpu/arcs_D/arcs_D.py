"""slab19D side-view arc panels, one per obstacle the slab19D run trains on (eval monitor, 2026-12-06; two-step view 2026-12-06 per
the user's review of the first sheets).

Reads one pair's deterministic slab19D episodes (scorer_D/broad_D.sh or arcs_D/sim_det.sh layout: BASE/TAG/{slab,fam}/det and
BASE/TAG_{slabside,fam}_det_swings.json from analyze_D.py), replays the trajectories with analyze_D.replay (same scenes, same foot
points: toe = front / bottom of the toe collision sphere, heel = rear / bottom of the rear contact spheres) and draws, per obstacle:

  log          one 4x4 (8.9 cm, family log1, 20 episodes, from rest 0.10-1.00 m, yaw +-30): the swing over its face (step 1) and,
               dashed, the same foot's previous swing (the approach step, step 0); black dot = where the toe stood before lift-off
  slab_up      19 cm slab (rise 18-20 cm of broad.py's 17-21 cm draw), step up over the face (from rest 0.02-0.95 m, yaw +-30)
  slab_down    the same episodes, step down over the far edge
  stairs_up    block stairs (19 cm rises, 25 / 28 / 25 cm treads): step 1 over riser 1, then the same foot's next swing over riser 2
               (step 2), drawn as one path (from rest 0.02-0.95 m, yaw +-20)
  stairs_down  the same stairs from the top landing: step 1 down over the top edge, then the same foot's next step down (step 2)
  garage_up    captured garage staircase (18 cm rises, route driver, walking in): step 1 over the bottom riser, step 2 over the next
  garage_down  the same staircase coming down: the second-to-last step (step 1) and the last step onto the floor (step 2)

x = toe front - first face (step-ups) or heel rear - first edge (step-downs); z = toe / heel bottom over the top of the first edge.
Each foot's first landed swing over the first edge is drawn (lead foot thick, trailing thin), with its step 2 in the same colour; a
foot whose step 1 already went to tread 2 (step-over-step) has no step 2. Red x = foot-vs-solid contact near that step's edge. Zones shaded
(step-up: toe within 10 cm before the face; step-down: heel -3 .. +10 cm), floor top + 10 cm (green), ceiling top + 15 cm (orange)
for each edge.

Numbers per step (heights over that step's own top): toe (heel) height when it reaches the face (edge) p10 / p50; rule misses from
analyze_D (step-ups: planned and judged swings, the scorer's rule; 4x4: crossings, toe >= top + 10 cm at the face; step-downs: heel
>= top + 10 cm from -3 to +10 cm); contacts per step (face + lip runs, analyze_D.contacts_near +-6 cm); peak p50 / p90; sole support
at landing p10 / p50 (share of the toe-front..heel-rear length over the tread it landed on); heel past the edge (step-downs);
unsafe = support < 50 % or a roll-off in the stance after it (toe and heel both > 6 cm lower at its end). Short steps = swings that
entered the zone but landed before the face (counted, not drawn).

    PY arcs_D.py --base DIR --tag TAG --label "D 36,000" --out PNG [--md MD --json JSON --workers 8 --cache PKL]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import pickle
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scorer_D"))
import analyze_D as AD  # noqa: E402

GATE, CLEAR, CEIL, HEEL_BEFORE, HEEL_PAST = 0.10, 0.10, 0.15, 0.03, 0.10
VERSION = 3                                                    # 3: + NIST open-stair panel (slab19E, 2026-12-07)
# key, title, family, kind, first-edge selector, two-step panel
PANELS = [
    ("log", "4x4 (8.9 cm): approach step (dashed) and step over", "log1", "up", lambda e: e["name"] == "log 1 face", False),
    ("slab_up", "19 cm slab: step up", "slab", "up", lambda e: e["name"] == "face", False),
    ("slab_down", "19 cm slab: step down", "slab", "down", lambda e: e["name"] == "far edge", False),
    ("stairs_up", "block stairs (19 cm): steps 1 and 2 up", "stairs_up", "up", lambda e: e["name"] == "riser 1", True),
    ("stairs_down", "block stairs (19 cm): steps 1 and 2 down", "stairs_down", "down", lambda e: e["name"] == "riser 3", True),
    ("garage_up", "garage stairs (18 cm): steps 1 and 2 up", "garage_up", "up",
     lambda e: e["name"].startswith("lower") and e["z_lo"] < 0.03, True),
    ("garage_down", "garage stairs (18 cm): last two steps down", "garage_down", "down",
     lambda e: e["name"].startswith("lower") and abs(e["z_lo"] - 0.18) < 0.03, True),
    ("nist_up", "NIST open stairs (20 cm, open risers): steps 1 and 2 up (x 0 = nose)", "nist", "up", lambda e: e["name"] == "nist nose 1", True),
]
PK = {p[0]: p for p in PANELS}


def _ov(a, b, lo, hi):
    a, b = min(a, b), max(a, b)
    return max(0.0, min(b, hi) - max(a, lo)) / max(b - a, 1e-6)


def _par(e, e2):
    return np.allclose(e["u"], e2["u"]) and abs(AD._sd(np.asarray(e2["o"]), e)[1]) <= e["half"] + e2["half"]


def chain(E, e, up):
    """treads beyond edge e along its normal: [(s_from, s_to, height, edge_at_s_to)] in e's frame (up: s > 0; down: s < 0)"""
    out, cur, h = [], 0.0, e["z_hi"] if up else e["z_lo"]
    while len(out) < 12:
        nx = [(float(AD._sd(np.asarray(e2["o"]), e)[0]), e2) for e2 in E if _par(e, e2)
              and abs((e2["z_lo"] if up else e2["z_hi"]) - h) < 0.03]
        nx = [(v, e2) for v, e2 in nx if (v > cur + 0.02 if up else v < cur - 0.02)]
        if not nx:
            out.append((cur, 9.0, h, None) if up else (-9.0, cur, h, None))
            return out
        v, e2 = min(nx, key=lambda t: abs(t[0] - cur))
        out.append((cur, v, h, e2) if up else (v, cur, h, e2))
        cur, h = v, (e2["z_hi"] if up else e2["z_lo"])
    return out


def tread_support(tr, low_b, s_t, s_h):
    for a_, b_, h, _ in tr:
        if abs(low_b - h) < 0.03:
            return _ov(s_t, s_h, a_, b_)
    return None


def norm_job(r):
    if "family" not in r:                                    # broad.py slab episode (as analyze_D.episode)
        B = AD.B
        r.update(family="slab", geom="single", t_goal=r.get("t_down"), goal_dir=[1.0, 0.0], logs=[], t_on=B.T_ON,
                 edges=[dict(o=[0.0, 0.0], u=[1.0, 0.0], half=r["width"] / 2, z_lo=0.0, z_hi=r["rise"], name="face"),
                        dict(o=[B.SINGLE_DEPTH, 0.0], u=[-1.0, 0.0], half=r["width"] / 2, z_lo=0.0, z_hi=r["rise"], name="far edge")])
        r["success"] = (not r["fall"]) and r["t_down"] is not None
    if r.get("family") == "nist" and not r.get("edges"):     # slab19E: the NIST r3 flight (analyze_D N_FRONT / N_TOP, ours_v4 frame)
        r["edges"] = [dict(o=[x, 0.5 * (AD.N_YLO + AD.N_YHI)], u=[1.0, 0.0], half=0.5 * (AD.N_YHI - AD.N_YLO), z_lo=(AD.N_TOP[k - 1] if k else 0.0),
                           z_hi=AD.N_TOP[k], name="nist nose %d" % (k + 1)) for k, x in enumerate(AD.N_FRONT)]
    return r


def swing(ctx, kind, e, lo, td, i, is_log):
    """one swing of foot i judged over edge e; None if it is not a step over e. Coordinates in e's own frame."""
    r, E, T, F, con, sw_all, nw = ctx
    f = F[i]
    a = int(np.searchsorted(T, lo))
    b = min(int(np.searchsorted(T, td)) if td is not None else len(T) - 1, len(T) - 1)
    if b <= a + 1:
        return None
    low, toe, tz, heel, hz = f["low"], f["toe"], f["toe_z"], f["heel"], f["heel_z"]
    s_toe, w_toe = AD._sd(toe[a:b + 1], e)
    s_heel, w_heel = AD._sd(heel[a:b + 1], e)
    land_past = None
    if kind == "up":
        if not (abs(low[a] - e["z_lo"]) < 0.03 and abs(w_toe[0]) <= e["half"] and -0.8 < s_toe[0] < 0):
            return None
        landed = td is not None and low[b] >= e["z_hi"] - 0.03
        if not ((-s_toe <= GATE).any() or landed) or float(s_toe.max()) < -GATE:
            return None
        x, z = s_toe, tz[a:b + 1] - e["z_hi"]
        s_lo, s_hi = -0.06, 0.06
        if is_log:
            w4 = r["logs"][0]["w"]
            s_hi = w4 + 0.06
            on_top = td is not None and low[b] >= e["z_hi"] - 0.03
            landed = td is not None and (on_top or float(s_heel[-1]) > w4)
            sup = _ov(s_toe[-1], s_heel[-1], 0.0, w4) if on_top else _ov(s_toe[-1], s_heel[-1], w4, 9.0)
            skip = False
        else:
            sup = tread_support(chain(E, e, True), low[b], s_toe[-1], s_heel[-1]) if landed else None
            skip = bool(landed and low[b] > e["z_hi"] + 0.06)
    else:
        if not (abs(low[a] - e["z_hi"]) < 0.03 and abs(w_heel[0]) <= e["half"] and s_heel[0] > 0):
            return None
        if not (s_heel <= HEEL_BEFORE).any() or float(s_toe[0]) > float(s_heel[0]):
            return None
        landed = td is not None and low[b] < e["z_lo"] + 0.03
        x, z = -s_heel, hz[a:b + 1] - e["z_hi"]
        s_lo, s_hi = -0.06, 0.06
        sup = tread_support(chain(E, e, False), low[b], s_toe[-1], s_heel[-1]) if landed else None
        land_past = float(-s_heel[-1]) if landed else None
        skip = bool(landed and low[b] < e["z_lo"] - 0.06)
    nf, nl = AD.contacts_near(con[i], lo, td if td is not None else 1e9, e, s_lo, s_hi)
    if not landed:
        return dict(short=True, nface=nf, nlip=nl)
    cx = np.zeros((0, 2))
    c = con[i]
    if len(c):
        c = c[(c[:, 0] >= lo) & (c[:, 0] <= td)]
        if len(c):
            s, w = AD._sd(c[:, 4:6], e)
            nh = np.hypot(c[:, 1], c[:, 2])
            k = (s >= s_lo) & (s <= s_hi) & (np.abs(w) <= e["half"] + 0.05) & ((nh > 0.3) | ((c[:, 6] > e["z_lo"] + 0.01) & (c[:, 6] < e["z_hi"] - 0.005)))
            cx = np.c_[s[k] if kind == "up" else -s[k], c[k, 6] - e["z_hi"]]
    at = None
    if x[0] < 0:
        idx = np.nonzero(x >= 0)[0]
        at = float(z[idx[0]]) if len(idx) else None
    roll = False
    nxt_lo = [l2 for l2, _, i2 in sw_all if i2 == i and l2 > td]
    b2 = min(int(np.searchsorted(T, nxt_lo[0])) if nxt_lo else len(T) - 1, len(T) - 1)
    if b2 - b > 2 * nw:
        dr = min(float(np.median(f[k_][b:b + nw]) - np.median(f[k_][b2 - nw:b2 + 1])) for k_ in ("toe_z", "heel_z"))
        roll = dr > 0.06
    keep = np.arange(0, len(x), max(1, len(x) // 300))
    return dict(short=False, edge=e["name"], foot=i, t_lo=round(lo - float(r.get("t_on", AD.B.T_ON)), 3), x=x[keep], z=z[keep], cx=cx,
                nface=nf, nlip=nl, at=at, peak=float(z.max()), landed=True, support=sup, land_past=land_past, roll=roll, skip=skip)


def episode(args):
    jf, run, sub, panels = args
    r = norm_job(json.load(open(jf)))
    E = r["edges"]
    t, Q, load, wp, T, F, pitch, con = AD.replay(r, run, sub)
    dtf = T[1] - T[0] if len(T) > 1 else 0.002
    sw_all = []
    for i in range(2):
        sw, _ = AD.stance_walk(load[:, i], t)
        sw_all += [(lo, td, i) for lo, td in sw if lo is not None]
    sw_all.sort(key=lambda v: (v[0], v[2]))
    ctx = (r, E, T, F, con, sw_all, max(int(0.1 / dtf), 1))
    base = dict(job=r["job"], k=r.get("seed", r.get("k")), d_start=r.get("d_start"), geom=r.get("geom"), rise=r.get("rise"))
    out, geo = [], {}
    for key, _, fam, kind, sel, two in PANELS:
        if key not in panels:
            continue
        es = [e for e in E if sel(e)]
        if not es:
            continue
        e = es[0]
        up = kind == "up"
        tr = chain(E, e, up)
        e2 = tr[0][3] if (two and tr and tr[0][3] is not None) else None
        off = float(AD._sd(np.asarray(e2["o"]), e)[0]) if e2 is not None else 0.0
        dz2 = (e2["z_hi"] - e["z_hi"]) if e2 is not None else 0.0
        # panel geometry in the plot frame (x, z over the first top): treads and edges
        if up:
            prof = [(-9.0, 0.0, e["z_lo"] - e["z_hi"])] + [(a_, b_, h - e["z_hi"]) for a_, b_, h, _ in tr[:3]]
            edges = [(0.0, 0.0)] + ([(off, dz2)] if e2 is not None else [])
        else:
            prof = [(-9.0, 0.0, 0.0)] + [(-b_, -a_, h - e["z_hi"]) for a_, b_, h, _ in tr[:3]]
            edges = [(0.0, 0.0)] + ([(-off, dz2)] if e2 is not None else [])
        geo[key] = dict(prof=prof, edges=edges, w4=(r["logs"][0]["w"] if fam == "log1" else None))
        got = 0
        feet = set()
        for idx, (lo, td, i) in enumerate(sw_all):
            if i in feet:
                continue
            s1 = swing(ctx, kind, e, lo, td, i, fam == "log1")
            if s1 is None:
                continue
            if s1["short"]:
                out.append(dict(base, panel=key, step=1, short=True, nface=s1["nface"], nlip=s1["nlip"]))
                continue
            feet.add(i)
            got += 1
            out.append(dict(base, **s1, panel=key, step=1, lead=got == 1))
            e2s, off_s, dz2_s = e2, off, dz2                   # step-over-step (step 1 went to tread 2): step 2 is over the edge after tread 2
            if s1["skip"]:
                e2s = tr[1][3] if (two and len(tr) > 1 and tr[1][3] is not None) else None
                if e2s is not None:
                    off_s = float(AD._sd(np.asarray(e2s["o"]), e)[0])
                    dz2_s = e2s["z_hi"] - e["z_hi"]
            if e2s is not None:                                # the same foot's next step over the next edge
                later = [v for v in sw_all[idx + 1:] if v[2] == i][:4]
                for lo2, td2, _ in later:
                    s2 = swing(ctx, kind, e2s, lo2, td2, i, False)
                    if s2 is None:
                        continue
                    if s2["short"]:
                        out.append(dict(base, panel=key, step=2, short=True, nface=s2["nface"], nlip=s2["nlip"]))
                        continue
                    # into the first edge's frame (parallel edges): up x = s1 = s2 + off; down x = -s1 = x2 - off
                    sh = off_s if up else -off_s
                    s2["x"] = s2["x"] + sh
                    s2["z_plot"] = s2["z"] + dz2_s
                    s2["cx"] = s2["cx"] + np.array([sh, dz2_s]) if len(s2["cx"]) else s2["cx"]
                    out.append(dict(base, **s2, panel=key, step=2, lead=got == 1))
                    break
            if fam == "log1":                                  # the approach step of the same foot
                prev = [v for v in sw_all[:idx] if v[2] == i and v[1] is not None and v[1] <= lo]
                if prev:
                    lo0, td0, _ = prev[-1]
                    f = F[i]
                    a0, b0 = int(np.searchsorted(T, lo0)), min(int(np.searchsorted(T, td0)), len(T) - 1)
                    if b0 > a0 + 1:
                        x0 = AD._sd(f["toe"][a0:b0 + 1], e)[0]
                        z0 = f["toe_z"][a0:b0 + 1] - e["z_hi"]
                        kp = np.arange(0, len(x0), max(1, len(x0) // 300))
                        out.append(dict(base, panel=key, step=0, short=False, foot=i, lead=got == 1, x=x0[kp], z=z0[kp]))
            if got == 2:
                break
    fb = bool(r["fall"] and r["family"].startswith("stairs") and float(Q[-1, 0]) > 1.78 - 0.25)   # off the back of the top landing
    return dict(job=r["job"], family=r["family"], success=bool(r["success"]), fall=bool(r["fall"]), fall_back=fb, rise=r.get("rise"),
                geo=geo), out


def collect(base, tag, workers):
    jobs = []
    for sub_, fams in (("slab", {"slab"}), ("fam", {"log1", "stairs_up", "stairs_down", "garage_up", "garage_down", "nist"})):
        run = os.path.join(base, tag, sub_, "det")
        for jf in sorted(glob.glob(os.path.join(run, "jobs", "*.json"))):
            fam = json.load(open(jf)).get("family") or "slab"
            if fam not in fams:
                continue
            panels = [p[0] for p in PANELS if p[2] == fam]
            jobs.append((jf, run, 5 if fam.startswith("garage") else (2 if fam == "nist" else AD.A.SUB), panels))
    jobs.sort(key=lambda j: -j[2])
    with Pool(workers, maxtasksperchild=4) as pool:
        res = pool.map(episode, jobs, chunksize=1)
    rule = {}                                                  # analyze_D's verdicts, matched by job, foot, lift-off time, edge
    for nm in ("slabside", "fam"):
        p = os.path.join(base, "%s_%s_det_swings.json" % (tag, nm))
        if os.path.exists(p):
            for s in json.load(open(p)):
                rule[(s["job"], s["foot"], round(s["t_lo"], 2), s.get("edge"))] = s
    eps, sws = [x[0] for x in res], [s for x in res for s in x[1]]
    for s in sws:
        if s["short"] or s["step"] == 0:
            continue
        s["rule"] = rule.get((s["job"], s["foot"], round(s["t_lo"], 2), s["edge"]))
    return eps, sws


def q(v, p):
    v = [a for a in v if a is not None]
    return float(np.percentile(v, p)) if v else None


def _slab_ok(rise):
    return rise is not None and 0.18 <= rise <= 0.20


def panel_eps(key, eps):
    fam = PK[key][2]
    return [e for e in eps if e["family"] == fam and (fam != "slab" or _slab_ok(e["rise"]))]


def stats(key, step, eps, sws):
    kind = PK[key][3]
    S = [s for s in sws if s["panel"] == key and s["step"] == step and (not key.startswith("slab") or _slab_ok(s["rise"]))]
    SH = [s for s in S if s["short"]]
    S = [s for s in S if not s["short"]]
    E = panel_eps(key, eps)
    o = dict(n_ep=len(E), ep_ok=sum(e["success"] for e in E), ep_fall=sum(e["fall"] for e in E), n=len(S),
             n_ep_sw=len({s["job"] for s in S}), fall_back=sum(e.get("fall_back", False) for e in E),
             short=len(SH), short_c=sum(s["nface"] + s["nlip"] for s in SH))
    o["at_p10"], o["at_p50"] = q([s["at"] for s in S], 10), q([s["at"] for s in S], 50)
    o["at_n"] = sum(s["at"] is not None for s in S)
    o["peak_p50"], o["peak_p90"] = q([s["peak"] for s in S], 50), q([s["peak"] for s in S], 90)
    o["face"], o["lip"] = sum(s["nface"] for s in S), sum(s["nlip"] for s in S)
    o["per_step"] = (o["face"] + o["lip"]) / len(S) if S else None
    o["landed"] = len(S)
    o["skips"] = sum(s.get("skip", False) for s in S)
    o["sup_p10"], o["sup_p50"] = q([s["support"] for s in S], 10), q([s["support"] for s in S], 50)
    o["past_p10"], o["past_p50"] = q([s["land_past"] for s in S], 10), q([s["land_past"] for s in S], 50)
    o["unsafe"] = sum((s["support"] is not None and s["support"] < 0.5) or s["roll"] for s in S)
    o["rolls"] = sum(s["roll"] for s in S)
    R = [s["rule"] for s in S if s.get("rule") is not None]
    if kind == "up":
        J = [r for r in R if r.get("face0") is not None and r.get("crossed")] if key == "log" else [r for r in R if r.get("planned") and r.get("judged")]
        o["miss"], o["judged"] = sum(r["miss"] for r in J), len(J)
    else:
        J = [r for r in R if r.get("in_zone")]
        o["miss"], o["judged"] = sum(r["heel_fail"] for r in J), len(J)
    o["matched"] = len(R)
    return o


def fcm(v):
    return "-" if v is None else "%+.1f" % (100 * v)


def pct(v):
    return "-" if v is None else "%.0f %%" % (100 * v)


def ep_line(o):
    return "%d episodes: %d ok, %d fell%s" % (o["n_ep"], o["ep_ok"], o["ep_fall"],
                                             " (%d off the back of the top landing)" % o["fall_back"] if o["fall_back"] else "")


def step_lines(o, kind, name):
    w = "toe" if kind == "up" else "heel"
    l1 = "%s: %d steps in %d eps%s; short %d (contacts %d)" % (name, o["n"], o["n_ep_sw"],
                                                                ", %d step-over-step (foot to tread 2)" % o["skips"] if o["skips"] else "", o["short"], o["short_c"])
    l2 = "  %s at %s p10/p50 %s/%s cm | misses %d/%d | contacts/step %s (face %d, lip %d)" % (
        w, "face" if kind == "up" else "edge", fcm(o["at_p10"]), fcm(o["at_p50"]), o["miss"], o["judged"],
        "-" if o["per_step"] is None else "%.2f" % o["per_step"], o["face"], o["lip"])
    l3 = "  peak p50/p90 %s/%s cm | support p10/p50 %s/%s%s | unsafe %d/%d" % (
        fcm(o["peak_p50"]), fcm(o["peak_p90"]), pct(o["sup_p10"]), pct(o["sup_p50"]),
        " | heel past %s/%s cm" % (fcm(o["past_p10"]), fcm(o["past_p50"])) if kind == "down" else "", o["unsafe"], o["landed"])
    return [l1, l2, l3]


def draw(ax, key, S, geo, txt):
    import matplotlib.cm as cm
    _, title, fam, kind, _, two = PK[key]
    cmap = cm.get_cmap("viridis")
    g = "#d9d9d9"
    up = kind == "up"
    xl = (-0.9, 0.95 if two else 0.6) if up else (-0.6, 1.0 if two else 0.9)
    prof = geo["prof"] if geo else [(-9.0, 0.0, -0.19), (0.0, 9.0, 0.0)] if up else [(-9.0, 0.0, 0.0), (0.0, 9.0, -0.19)]
    zmin = min(h for a_, b_, h in prof if b_ > xl[0] and a_ < xl[1])
    zmax = max(h for a_, b_, h in prof if b_ > xl[0] and a_ < xl[1])
    ylo = zmin - 0.03
    if key == "log" and geo:
        w4 = geo["w4"]
        ax.fill_between([0, w4], -w4, 0, color=g, zorder=0)
        ax.plot([xl[0], 0, 0, w4, w4, xl[1]], [-w4, -w4, 0, 0, -w4, -w4], color="#1f1f1f", lw=1.5)
        ylo = -w4 - 0.03
    else:
        px, pz = [], []
        for a_, b_, h in prof:
            a_, b_ = max(a_, xl[0]), min(b_, xl[1])
            if b_ <= a_:
                continue
            ax.fill_between([a_, b_], ylo, h, color=g, zorder=0, lw=0)
            px += [a_, b_]
            pz += [h, h]
        ax.plot(px, pz, color="#1f1f1f", lw=1.5)
    eds = geo["edges"] if geo else [(0.0, 0.0)]
    for k, (ex, ez) in enumerate(eds):
        zone = (ex - GATE, ex) if up else (ex - HEEL_BEFORE, ex + HEEL_PAST)
        ax.axvspan(*zone, ymin=0, ymax=1, color="#fdd49e", alpha=0.45, zorder=0, lw=0)
        if len(eds) == 1:
            span = xl
        elif up:
            span = (xl[0], eds[1][0] + 0.05) if k == 0 else (ex - 0.25, xl[1])
        else:
            span = (xl[0], eds[1][0]) if k == 0 else (ex - 0.10, xl[1])
        ax.plot(span, [ez + CLEAR] * 2, color="#1b9e77", lw=0.9, ls="--")
        ax.plot(span, [ez + CEIL] * 2, color="#e6550d", lw=0.9, ls=":")
        if k == len(eds) - 1:
            ax.text(xl[1] - 0.02, ez + CLEAR - 0.022, "floor: top + 10 cm", ha="right", fontsize=7, color="#1b9e77")
            ax.text(xl[1] - 0.02, ez + CEIL + 0.006, "ceiling: top + 15 cm", ha="right", fontsize=7, color="#e6550d")
    gar = key.startswith("garage")
    vs = sorted({s["geom"] for s in S}) if gar else None

    def col(s):
        return cmap(vs.index(s["geom"]) / max(len(vs) - 1, 1)) if gar else cmap(min(max((s["d_start"] or 0.0) / 1.0, 0), 1))
    first_c = True
    ends = {}
    for s in sorted(S, key=lambda s: (-s["lead"], s["step"])):
        c = col(s)
        lw, al = (1.4, 0.85) if s["lead"] else (0.7, 0.5)
        z = s.get("z_plot", s["z"])
        if s["step"] == 0:
            ax.plot(s["x"], z + 0.004, color=c, lw=1.1, alpha=0.95, ls="--", zorder=3)
            continue
        if s["step"] == 2 and (s["job"], s["foot"]) in ends:       # stance between the two swings
            x1, z1 = ends[(s["job"], s["foot"])]
            ax.plot([x1, s["x"][0]], [z1, z[0]], color=c, lw=0.6, alpha=al, ls=":")
        ax.plot(s["x"], z, color=c, lw=lw, alpha=al)
        if s["step"] == 1:
            ends[(s["job"], s["foot"])] = (s["x"][-1], z[-1])
            if key == "log":
                ax.plot(s["x"][0], z[0], "o", color="#1f1f1f", ms=3, zorder=4)
        if (s["support"] is not None and s["support"] < 0.5) or s["roll"]:
            ax.plot(s["x"][-1], z[-1], "s", mfc="none", mec="#b2182b", ms=7, mew=1.3)
        if len(s["cx"]):
            ax.plot(s["cx"][:, 0], s["cx"][:, 1], "x", color="red", ms=6, mew=1.6)
            first_c = False
    ax.set_xlim(*xl)
    ax.set_ylim(ylo, max(0.30, zmax + 0.30))
    ax.set_aspect("equal")
    ax.grid(color="#eeeeee")
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylabel("height over the first top (m)")
    ax.set_xlabel(("toe front - first face (m)" if two else "toe front - face (m)") if up else
                  ("heel rear - first edge (m)" if two else "heel rear - edge (m)"))
    if not S:
        ax.text(0.5, 0.5, "no swings", transform=ax.transAxes, ha="center")
    ax.text(0.0, -0.16, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7.3, family="monospace")
    if gar:
        ax.text(0.01, 0.98, "colour = route start variant\n" + "\n".join(vs), transform=ax.transAxes, va="top", fontsize=6.5)
    return first_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    data = None
    if a.cache and os.path.exists(a.cache):
        data = pickle.load(open(a.cache, "rb"))
        if not (isinstance(data, dict) and data.get("version") == VERSION):
            data = None
    if data is None:
        eps, sws = collect(a.base, a.tag, a.workers)
        data = dict(version=VERSION, eps=eps, sws=sws)
        if a.cache:
            pickle.dump(data, open(a.cache, "wb"))
    eps, sws = data["eps"], data["sws"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    fig, axs = plt.subplots(5, 2, figsize=(17, 37.5))
    order = ["log", None, "slab_up", "slab_down", "stairs_up", "stairs_down", "garage_up", "garage_down", "nist_up", "OFF"]
    allst = {}
    for ax, key in zip(axs.flat, order):
        if key == "OFF":
            ax.axis("off"); continue
        if key is None:
            ax.axis("off")
            ax.text(0.0, 0.97, "%s - side-view swing arcs\nplanner + foothold_clean + tracker, perfect maps,\ndeterministic (mean action), CPU MuJoCo"
                    % a.label, fontsize=12, va="top", transform=ax.transAxes, weight="bold")
            ax.text(0.0, 0.72, "Line = one foot's first landed swing over the first edge (thick = lead foot, thin = trailing).\n"
                    "Stairs: the same foot's next swing (step 2) continues the line (dotted = its stance between).\n"
                    "4x4: dashed = that foot's previous (approach) swing; black dot = toe where it stood before lift-off.\n"
                    "Step-ups: toe front (collision front of the toe sphere, its bottom).\n"
                    "Step-downs: heel rear (collision rear of the sole, its bottom).\n"
                    "Shaded: zones (step-up: 10 cm before each face; step-down: -3..+10 cm at each edge).\n"
                    "Green dashed: that edge's top + 10 cm; orange dotted: top + 15 cm.\n"
                    "Red x: foot-vs-solid contact near the edge. Red square: unsafe landing (< 50 % support or roll-off).\n"
                    "Colour: start distance from rest (block families); garage: start variant.\n"
                    "Slab panels: episodes with rise 18-20 cm only (broad.py draws 17-21 cm).\n"
                    "Numbers per step, heights over that step's own top; short = entered the zone, landed before the face.",
                    fontsize=8.6, va="top", transform=ax.transAxes)
            cax = ax.inset_axes([0.0, 0.10, 0.6, 0.035])
            fig.colorbar(ScalarMappable(Normalize(0, 1.0), "viridis"), cax=cax, orientation="horizontal", label="start distance from rest (m)")
            continue
        _, _, fam, kind, _, two = PK[key]
        S = [s for s in sws if s["panel"] == key and not s["short"] and (not key.startswith("slab") or _slab_ok(s["rise"]))]
        geo = next((e["geo"][key] for e in eps if key in e.get("geo", {})), None)
        st = {1: stats(key, 1, eps, sws)}
        if two:
            st[2] = stats(key, 2, eps, sws)
        allst[key] = st
        txt = [ep_line(st[1])] + step_lines(st[1], kind, "step 1" if two else ("step over" if key == "log" else "step"))
        if two:
            txt += step_lines(st[2], kind, "step 2")
        draw(ax, key, S, geo, txt)
    fig.subplots_adjust(hspace=0.55, wspace=0.10, top=0.985, bottom=0.06, left=0.05, right=0.985)
    fig.savefig(a.out, dpi=90)
    if a.json:
        json.dump(allst, open(a.json, "w"), indent=1, default=float)
    if a.md:
        with open(a.md, "a") as fh:
            fh.write(table(a.label, allst))
    print(a.out)


def table(label, st):
    rows = ["\n### %s\n" % label,
            "| obstacle | step | steps (eps, falls) | short (contacts) | toe/heel at face/edge p10 / p50 cm | rule misses | contacts / step | "
            "peak p50 / p90 cm | support p10 / p50 | heel past edge p10 / p50 cm | unsafe |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, title, fam, kind, _, two in PANELS:
        if key not in st:
            continue
        for step, o in sorted(st[key].items(), key=lambda kv: int(kv[0])):
            rows.append("| %s | %s | %d (%d, %d%s) | %d (%d) | %s / %s | %d / %d | %s | %s / %s | %s / %s | %s | %d / %d |" % (
                title.replace(" (dashed)", ""), step, o["n"], o["n_ep"], o["ep_fall"],
                " (%d off the back)" % o["fall_back"] if o["fall_back"] else "", o["short"], o["short_c"], fcm(o["at_p10"]),
                fcm(o["at_p50"]), o["miss"], o["judged"], "-" if o["per_step"] is None else "%.2f" % o["per_step"],
                fcm(o["peak_p50"]), fcm(o["peak_p90"]), pct(o["sup_p10"]), pct(o["sup_p50"]),
                "-" if kind == "up" else "%s / %s" % (fcm(o["past_p10"]), fcm(o["past_p50"])), o["unsafe"], o["landed"]))
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    main()
