"""Rescore saved NIST (ours_v4) trials with the wall rules of docs/EVAL.md (2026-12-07): any contact with any wall box (fence, walls,
furniture; not the floor obstacles the harness scores as terrain) anywhere on the course is a failure ("wall contact"; user: "we should
not bump into any of the outer fence / walls"), and the B1 kitchen end panel (eval/notouch.py NOTOUCH) is called out separately.
No new simulation. Per trial:
  contact (events)  a wall contact event in results.json (on = wall)
  contact (replay)  qpos replay every STEP-th frame: any robot geom at distance <= 0 from a wall box
  clearance         per body part, the trial's minimum distance to any wall box (replay; capped at CAP), and per station zone
A sole on a wall box's top (near-vertical normal; the landing's deck frame) is support, not a contact. Events are attributed to
the nearest wall box. success_nowall = old success and no wall contact; success_nopanel = old success and no panel contact.
Usage: python eval/tools/notouch_rescore.py OUT_PREFIX LABEL=RUN_DIR[,RUN_DIR...] ...   (RUN_DIR holds part_*/results.json + traj/)"""
import glob
import json
import math
import os
import pathlib
import sys

import numpy as np

EV = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EV))
import mujoco  # noqa: E402
import x2 as X  # noqa: E402
import notouch as NT  # noqa: E402
from apparatus import Apparatus  # noqa: E402

STEP, CAP, PRE = 5, 0.15, 0.12
PARTS = ["foot", "shin", "thigh", "hand", "arm", "trunk", "head"]          # trunk = pelvis, hips, torso
# station zones of the ours_v4 route by waypoint index (approach + stand, turn, leaving), as eval/out/slab19D/fence_B1_tools/fence.py
ST = {"A1": (3, [4, 5, 6], 7), "A2": (9, [10], 11), "B1": (13, [14, 15, 16], 17), "B2": (18, [19, 20, 21], 22),
      "C1": (23, [24], 25), "C2": (26, [27], 28), "D": (31, [], None)}
R_ZONE = 1.0

app = Apparatus("ours_v4")
WPS = app.waypoints
x = X.build(app)
m = x.model; d = mujoco.MjData(m)
panel = set(NT.geoms(x, app))
assert len(panel) == 1, "no-touch geoms %s" % panel
walls = sorted(NT.rule_walls(x, app))                     # wall boxes under the rule (walked-on stair / landing framing out)
AB = [NT.box_aabb(NT.box_of(x, app, g)) for g in walls]
wlo = np.array([a_[0] for a_ in AB]); whi = np.array([a_[1] for a_ in AB])
ispanel = np.array([g in panel for g in walls])
root = m.body("pelvis").id


def in_robot(b):
    while b != 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def part_of_body(b):
    n = m.body(b).name
    if "wrist" in n or "hand" in n:
        return "hand"
    return {"foot": "foot", "shin": "shin", "knee": "shin", "thigh": "thigh", "arm": "arm", "head": "head"}.get(X._group_of(n), "trunk")


rg = np.array([g for g in range(m.ngeom) if in_robot(m.geom_bodyid[g]) and (m.geom_contype[g] or m.geom_conaffinity[g])])
part_of = {g: part_of_body(m.geom_bodyid[g]) for g in rg}
rb = m.geom_rbound[rg]
EVK = {"foot_side": "foot", "shin": "shin", "knee": "shin", "thigh": "thigh", "arm": "arm", "hand": "hand", "trunk": "trunk", "head": "head"}


def zone(wp, px, py):
    for s, (a, turns, lv) in ST.items():
        near = math.hypot(px - WPS[a]["x"], py - WPS[a]["y"]) < R_ZONE
        if (wp == a and near) or wp in turns or (lv is not None and wp == lv and near):
            return s
    return "transit"


PW = walls.index(next(iter(panel)))


def nearest_wall(e):
    p = np.r_[e["xy"][:2], e.get("z") if e.get("z") is not None else 0.0]
    return int(np.argmin(np.linalg.norm(np.maximum(np.maximum(wlo - p, p - whi), 0), axis=-1)))


def wall_name(k):
    b = NT.box_of(x, app, walls[k])
    return (b.get("name") or b.get("part") or m.geom(walls[k]).name).split("/")[-1]


def is_touch(e):
    """a wall event that is a touch: not a sole standing on a wall box's top (near-vertical normal; the landing's deck frame)"""
    return not (e["kind"] == "foot_side" and e.get("nz") is not None and float(e["nz"]) > 0.7)


# clearance by MuJoCo's own collision with a margin (2026-12-07): mj_geomDistance returned 0.0 for mesh-box pairs that the collision
# pipeline (the physics) did not have in contact (270 of 298 replayed "touches" on M355, eval/out/slab19D/notouch_B1/README.md); the
# contact list with margin CAP on the robot and wall geoms gives the signed distance of every pair within CAP, as the physics sees it
WSET = set(int(g) for g in walls); WIDX = {int(g): k for k, g in enumerate(walls)}; RSET = set(int(g) for g in rg)
m.geom_margin[rg] = CAP
m.geom_margin[walls] = CAP


def replay(f):
    z = np.load(f); q, wp = z["qpos"], z["wp"]
    best = {p: CAP for p in PARTS}; bestp = {p: CAP for p in PARTS}
    zmin = {}
    touch, touchp, tz = set(), set(), set()
    for i in range(0, len(q), STEP):
        d.qpos[:] = q[i]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        zn = None
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in WSET and g2 in RSET:
                w, r_ = g1, g2
            elif g2 in WSET and g1 in RSET:
                w, r_ = g2, g1
            else:
                continue
            p = part_of[r_]
            b = WIDX[w]
            if p == "foot" and d.geom_xpos[r_][2] >= whi[b, 2]:          # a foot above the box's top: support, not a touch
                continue
            v = float(c.dist)
            if zn is None:
                zn = zone(int(wp[i]), q[i, 0], q[i, 1])
            best[p] = min(best[p], v)
            zmin[zn] = min(zmin.get(zn, CAP), v)
            if v <= 0:
                touch.add(p); tz.add(zn)
            if ispanel[b]:
                bestp[p] = min(bestp[p], v)
                if v <= 0:
                    touchp.add(p)
    return best, bestp, zmin, touch, touchp, tz


def to_c2(r):
    return all(r["sections"][s]["completed"] for s in ("door", "4x4s", "ramps", "flat")) and all(len(v) > 0 for v in r["beams_crossed"].values())


def wilson(k, n, zz=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; dd = 1 + zz * zz / n; cc = p + zz * zz / (2 * n); hh = zz * math.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n))
    return ((cc - hh) / dd, (cc + hh) / dd)


def run(dirs):
    T = []
    for D in dirs:
        for rf in sorted(glob.glob(D + "/part_*/results.json")):
            for r in json.load(open(rf)):
                ev = [e for e in r.get("events", []) if e.get("on") == "wall" and e.get("xy") is not None and is_touch(e)]
                evp = set(EVK.get(e["kind"], "trunk") for e in ev)
                evz = set(zone(int(e.get("wp", -1)), e["xy"][0], e["xy"][1]) for e in ev)
                evpan = set(EVK.get(e["kind"], "trunk") for e in ev if nearest_wall(e) == PW)
                tf = pathlib.Path(rf).parent / "traj" / ("%s.npz" % r["seed"])
                best, bestp, zmin, rt, rtp, rtz = replay(tf) if tf.exists() else ({p: CAP for p in PARTS}, {p: CAP for p in PARTS}, {}, set(), set(), set())
                T.append(dict(dir=os.path.basename(D.rstrip("/")), seed=r["seed"], ok=bool(r.get("headline_success")), c2=to_c2(r),
                              wall_parts=sorted(evp | rt), wall_zones=sorted(evz | rtz), panel_parts=sorted(evpan | rtp),
                              wall_ev=bool(ev), wall_rp=bool(rt), clr=best, clr_panel=bestp, zmin=zmin, traj=tf.exists()))
    return T


def summ(T):
    n = len(T)
    W = lambda t: bool(t["wall_parts"]); Pn = lambda t: bool(t["panel_parts"])
    S = dict(n=n, ok_old=sum(t["ok"] for t in T), ok_nowall=sum(t["ok"] and not W(t) for t in T), ok_nopanel=sum(t["ok"] and not Pn(t) for t in T),
             c2_old=sum(t["c2"] for t in T), c2_nowall=sum(t["c2"] and not W(t) for t in T),
             wall=sum(W(t) for t in T), wall_ev=sum(t["wall_ev"] for t in T), wall_rp=sum(bool(t["wall_parts"]) and not t["wall_ev"] for t in T),
             panel=sum(Pn(t) for t in T), traj=sum(t["traj"] for t in T),
             parts={p: sum(p in t["wall_parts"] for t in T) for p in PARTS}, panel_parts={p: sum(p in t["panel_parts"] for t in T) for p in PARTS},
             zones={z: sum(z in t["wall_zones"] for t in T) for z in list(ST) + ["transit"]})
    S["clr"] = {}
    tt = [t for t in T if t["traj"]]
    for p in PARTS + ["any"]:
        v = np.array([min(t["clr"].values()) if p == "any" else t["clr"][p] for t in tt])
        if len(v):
            S["clr"][p] = dict(p10=round(float(np.percentile(v, 10)), 3), p50=round(float(np.median(v)), 3), lt5=int((v < 0.05).sum()),
                               lt10=int((v < 0.10).sum()), n=len(v))
    S["zclr"] = {}
    for z in list(ST) + ["transit"]:
        v = np.array([t["zmin"].get(z, CAP) for t in tt])
        if len(v):
            S["zclr"][z] = dict(p50=round(float(np.median(v)), 3), lt5=int((v < 0.05).sum()), lt10=int((v < 0.10).sum()))
    return S


def main():
    out = sys.argv[1]
    res = {}
    for a in sys.argv[2:]:
        label, ds = a.split("=", 1)
        dirs = [x_ for x_ in ds.split(",") if glob.glob(x_ + "/part_*/results.json")]
        if not dirs:
            print("skip %s (no results)" % label, flush=True); continue
        T = run(dirs)
        res[label] = dict(trials=T, summary=summ(T))
        print("done", label, len(T), flush=True)
        json.dump(res, open(out + ".json", "w"), default=str)
    Z = list(ST) + ["transit"]
    L = ["# Wall-contact rescoring (docs/EVAL.md 2026-12-07: any wall / fence contact = failure; the B1 end panel separately)", "",
         "Contact = a wall contact event (results.json, force above the harness floor) or a replayed distance <= 0 (qpos every %d frames = 10 Hz). "
         "Success = harness headline (to the end); to C2 = sections door..flat. Floor obstacles (4x4s, curbs, ramps, stairs) are not walls." % STEP, "",
         "| run | trials | success old | success, no wall contact | 95 % CI | success, no panel contact | to C2 old / no wall | trials with wall contact (events / replay only) | panel contact |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        s = v["summary"]; n = s["n"]; a_, b_ = wilson(s["ok_nowall"], n)
        L.append("| %s | %d | %d (%.0f %%) | %d (%.0f %%) | %.0f-%.0f %% | %d (%.0f %%) | %d / %d | %d (%d / %d) | %d |" % (
            k, n, s["ok_old"], 100 * s["ok_old"] / n, s["ok_nowall"], 100 * s["ok_nowall"] / n, 100 * a_, 100 * b_, s["ok_nopanel"],
            100 * s["ok_nopanel"] / n, s["c2_old"], s["c2_nowall"], s["wall"], s["wall_ev"], s["wall_rp"], s["panel"]))
    L += ["", "## Trials with a wall contact, by body part (any wall | panel only)", "", "| run | " + " | ".join(PARTS) + " |", "|---|" + "---|" * len(PARTS)]
    for k, v in res.items():
        s = v["summary"]
        L.append("| %s | %s |" % (k, " | ".join("%d / %d" % (s["parts"][p], s["panel_parts"][p]) for p in PARTS)))
    L += ["", "## Trials with a wall contact, by station zone (approach, stand, turn, leaving within 1 m) and transit", "", "| run | " + " | ".join(Z) + " |", "|---|" + "---|" * len(Z)]
    for k, v in res.items():
        L.append("| %s | %s |" % (k, " | ".join(str(v["summary"]["zones"][z]) for z in Z)))
    L += ["", "## Minimum clearance to any wall per trial, by body part (m, capped at %.2f): p10 / p50; trials under 5 cm / under 10 cm" % CAP, "",
          "| run | trials replayed | " + " | ".join(PARTS + ["any part"]) + " |", "|---|---|" + "---|" * (len(PARTS) + 1)]
    for k, v in res.items():
        s = v["summary"]
        cells = ["%.2f / %.2f; %d / %d" % (q["p10"], q["p50"], q["lt5"], q["lt10"]) if (q := s["clr"].get(p)) else "-" for p in PARTS + ["any"]]
        L.append("| %s | %d | %s |" % (k, s["traj"], " | ".join(cells)))
    L += ["", "## Minimum clearance by station zone (any part): p50; trials under 5 cm / under 10 cm", "", "| run | " + " | ".join(Z) + " |", "|---|" + "---|" * len(Z)]
    for k, v in res.items():
        L.append("| %s | %s |" % (k, " | ".join("%.2f; %d / %d" % (q["p50"], q["lt5"], q["lt10"]) if (q := v["summary"]["zclr"].get(z)) else "-" for z in Z)))
    open(out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[:6 + len(res)]))


if __name__ == "__main__":
    main()
