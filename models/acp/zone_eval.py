"""Buffer-zone geometry of desktop eval walks (user, 2026-11-29: "have a evaluation metric - that measures if the steps slowly start to
be away from these zones and learn to go higher above the zones"). Reads the recorded trajectories of a ladder run (route probe:
<out>/routes/ladder/tp/<test>/traj/*.npz), rebuilds each course, and runs the training's zone geometry (models/acp/code/acp/zones.py,
the same code, metrics at stage 0) on every walk: per section the toe-to-face distance at touchdown / lift-off, sole height over the
face top at the face line, the share of crossing swings within 5 / 10 / 15 cm of the edge, the share of crossings that land on the
obstacle, the share of steps standing still away from a station. Strikes come from the eval's own side hits (events.csv), not here.

    python3 models/acp/zone_eval.py <ladder_dir> --out <json>     (CPU only; run under systemd-run --user --scope -p MemoryMax=...)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ.setdefault("ACP_ZONE", "1")
os.environ["ACP_ZONE_STAGE"] = "0"
# 2026-11-30: the approach terms (acp/approach_terms.py, computed in Zones exactly as in training) are scored on every walk too:
# zone/approach/raw_<term> (summed per walk: per-step terms x seconds, event terms per crossing), score_<term> = raw x training weight
# at multiplier 1, and the two constraint rates. ACP_APPROACH=0 turns it off.
os.environ.setdefault("ACP_APPROACH", "1")
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(HERE / "code"))
import torch  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("acp_zones", HERE / "code" / "acp" / "zones.py")
Z = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(Z)


class _Terr:
    raster = None

    def __init__(self, app):
        self.app = app

    def height(self, wx, wy, clip):
        h = getattr(self.app, "scan_height", self.app.height)(wx.numpy().ravel(), wy.numpy().ravel())   # with the obstacle boxes, as ACP's scan
        return torch.as_tensor(np.asarray(h, np.float32)).view(wx.shape)


def foot_forces(m, d, x, q, dt):
    import mujoco
    T = len(q)
    nv = m.nv
    qv = np.zeros((T, nv)); qa = np.zeros((T, nv))
    for k in range(1, T):
        mujoco.mj_differentiatePos(m, qv[k], dt, q[k - 1], q[k])
    qa[1:-1] = (qv[2:] - qv[1:-1]) / dt
    foot_body = {b: j for j, b in enumerate(x.foot_ids)}
    F = np.zeros((T, 2, 3))
    f6 = np.zeros(6)
    for k in range(1, T - 1):
        d.qpos[:] = q[k]; d.qvel[:] = 0.5 * (qv[k] + qv[k + 1]); d.qacc[:] = qa[k]
        mujoco.mj_inverse(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            j, sgn = (foot_body[b1], -1.0) if b1 in foot_body else ((foot_body[b2], 1.0) if b2 in foot_body else (None, 0))
            if j is None or (b1 in foot_body and b2 in foot_body):
                continue
            other = b2 if sgn < 0 else b1
            if other in foot_body or m.body_rootid[other] == m.body_rootid[x.foot_ids[0]]:
                continue                                          # robot self-contact
            mujoco.mj_contactForce(m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            F[k, j] += sgn * fw
    return F


STRIKES = os.environ.get("ZE_STRIKES", "inverse")   # inverse: foot forces from inverse dynamics; events: the eval's own foot_side events
BY_LEVEL = os.environ.get("ZE_BY_LEVEL", "0") == "1"  # sections per type and level (tp_<type>_<type>_L<k>_...)


import collections  # noqa: E402
FLIP = None


def landing_flips(app, q, t, wp, wps, extra):
    """Planned-landing flips per approach (2026-11-30): while the pelvis is within 1.0 m before a rising face (along the direction
    to the waypoint), each foot's planned landing (the planner's target, extra tgt_w / occ from ACPD_EXTRA) is classed on top of the
    obstacle (ground under it > floor + 4 cm) or in front of the face; a change between the two is a flip. Returns (flips, approaches)."""
    te, tg, oc = extra["t"], extra["tgt_w"], extra["occ"]
    H = lambda xy: np.asarray(getattr(app, "scan_height", app.height)(np.atleast_2d(xy)[:, 0], np.atleast_2d(xy)[:, 1]), float)
    s_ = np.arange(0, 1.0001, 0.02)
    flips = approaches = 0; inside = False; last = [None, None]
    for k in range(len(q)):
        w = wps[min(wp[k], len(wps) - 1)]
        g = np.array([w["x"] - q[k, 0], w["y"] - q[k, 1]]); dn = np.linalg.norm(g)
        if dn < 0.3:
            inside = False; continue
        u = g / dn
        pts = q[k, :2][None, :] + s_[:, None] * u[None, :]
        h = H(pts); h0 = h[0]
        rise = np.nonzero(h - h0 > 0.04)[0]
        if len(rise) == 0:
            inside = False; continue
        df = s_[rise[0]]
        if not inside:
            inside = True; approaches += 1; last = [None, None]
        j = int(np.argmin(np.abs(te - t[k])))
        if abs(te[j] - t[k]) > 0.03:
            continue
        for f in range(2):
            if oc[j][f] < 0.5:
                continue
            tw = tg[j][f]
            on_top = float(H(tw[:2])[0]) > h0 + 0.04
            front = float(np.dot(tw[:2] - q[k, :2], u)) < df
            cls = "top" if on_top else ("front" if front else None)
            if cls is None:
                continue
            if last[f] is not None and cls != last[f]:
                flips += 1
            last[f] = cls
    return flips, approaches


APP_SUM = None          # approach terms over all walks: {term: summed raw}, walks, counts (crossings, stance gap, face before lift)


def walk(zn, x, m, d, app, tr, fam_i, success=True, events=None, extra=None):
    import mujoco
    r = np.load(tr)
    q, wp, load, t = r["qpos"], r["wp"].astype(int), r["load"], r["t"]
    if len(q) < 3:
        return None
    wps = app.waypoints
    zf_sum = zh_sum = None
    c_prev = torch.ones(1, 9, dtype=torch.bool); air = torch.zeros(1, 9, dtype=torch.long)
    zn.reset(torch.tensor([0]))
    dt0 = float(np.median(np.diff(t)))
    Fw = foot_forces(m, d, x, q.astype(float), dt0)                      # foot contact forces from inverse dynamics (strikes, grades)
    for k in range(1, len(q) - 1):
        d.qpos[:] = q[k]; mujoco.mj_kinematics(m, d)
        P = torch.zeros(1, 9, 3); Rb = torch.eye(3).repeat(1, 9, 1, 1)
        for j, b in enumerate(x.foot_ids):
            P[0, j] = torch.as_tensor(d.xpos[b]); Rb[0, j] = torch.as_tensor(d.xmat[b].reshape(3, 3))
        Rp = torch.as_tensor(d.xmat[1].reshape(3, 3)).float().unsqueeze(0)
        w = wps[min(wp[k], len(wps) - 1)]
        gxy = torch.tensor([[w["x"] - q[k, 0], w["y"] - q[k, 1]]], dtype=torch.float32)
        dist = gxy.norm(dim=-1)
        dt = max(float(t[k] - t[k - 1]), 1e-3)
        speed = torch.tensor([float(np.hypot(*(q[k, :2] - q[k - 1, :2]))) / dt])
        fz = np.abs(Fw[k, :, 2]); fxy = np.linalg.norm(Fw[k, :, :2], axis=-1)
        if STRIKES == "events":                                           # the eval's side-hit events decide the horizontal force
            fxy = np.zeros(2)
            for (te, j) in (events or []):
                if abs(te - t[k]) <= 0.011:
                    fxy[j] = 200.0; fz[j] = 0.0
        c = torch.zeros(1, 9, dtype=torch.bool); c[0, :2] = torch.as_tensor(fz > 1.0)
        Fz = torch.zeros(1, 9); Fxy = torch.zeros(1, 9); Fz[0, :2] = torch.as_tensor(fz).float(); Fxy[0, :2] = torch.as_tensor(fxy).float()
        vel = torch.tensor([[(q[k + 1, 0] - q[k - 1, 0]) / (2 * dt), (q[k + 1, 1] - q[k - 1, 1]) / (2 * dt), 0.0]], dtype=torch.float32)
        if extra is not None:                                             # the planner's planned landings at this time (ACPD_EXTRA)
            j_ = int(np.argmin(np.abs(extra["t"] - t[k])))
            ok_ = abs(float(extra["t"][j_]) - float(t[k])) <= 0.03
            zn.env.plan_w = torch.as_tensor(np.asarray(extra["tgt_w"][j_], np.float32)[:2, :3]).unsqueeze(0)
            zn.env.plan_m = torch.as_tensor((np.asarray(extra["occ"][j_]) > 0.5)[:2] & ok_).unsqueeze(0)
        pen, zf, zh = zn.step(torch.ones(1, dtype=torch.bool), torch.as_tensor(q[k, :3]).float().unsqueeze(0), Rp, Rb, P, c, c_prev, air,
                              Fz, Fxy, dist, gxy, speed, torch.tensor([fam_i]), zn.F, torch.tensor([k + 5]), 0.2, v=vel)
        if k == len(q) - 2:                                               # the walk's end: a failed walk with a face ahead = failed crossing
            zn.end(torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool), torch.tensor([bool(success)]), torch.tensor([fam_i]), zf)
        if Z.APPROACH_ON and getattr(zn, "app_raw", None):
            for k_, v_ in zn.app_raw.items():
                APP_SUM[0][k_] = APP_SUM[0].get(k_, 0.0) + float(v_[0]) * (1.0 if Z.AT.EVENT.get(k_) else dt)
        air = torch.where(c, torch.zeros_like(air), air + 1); c_prev = c
        zf_sum = zf if zf_sum is None else zf_sum + zf
        zh_sum = zh if zh_sum is None else zh_sum + zh
    if Z.APPROACH_ON:
        APP_SUM[1] += 1
    return zf_sum, zh_sum


def gate_course(m, course, record=None):
    """2026-11-30 (user: solid objects everywhere - training, eval, deploy simulation; gate item 4): every course this script rebuilds
    and runs inverse dynamics on must pass the sim realism gate (config/sim_realism.yaml loaded, harness.solid_gate on the compiled
    model: solid-obstacle physics, no colliding height-field step outside a box). A refusal ends the run with exit 3 and no output
    json, so pull_eval_s3v5.sh records the pair as REFUSED instead of scoring walks on unaudited geometry. Returns the number of
    uncovered faces (0) when the course passes; SIM_REALISM_OVERRIDE="solid_obstacles=off" (user's word only) is the one way past."""
    sys.path.insert(0, str(REPO / "config"))
    import sim_realism as SR
    import harness
    try:
        if record and not getattr(gate_course, "_loaded", False):
            SR.require("eval_harness", {}, record=record); gate_course._loaded = True
        return harness.solid_gate(m, course, record=record)
    except SR.RealismError as e:
        print("\033[1;31mzone_eval refused: %s\033[0m" % e, flush=True)
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ladder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import mujoco
    import ladder as L
    import x2 as X
    tests = sorted(p for p in pathlib.Path(a.ladder).glob("*/*") if (p / "traj").is_dir())
    TYPES = sorted(("single_beams", "beam_fields", "beam_pile", "log_corridors", "blocks", "wedges", "wedge_field", "stairs", "nosed_stairs",
                    "real_stairs", "stepping_stones", "loose_debris", "gauntlet", "slopes", "tight_spots", "homes", "street_front"), key=len, reverse=True)

    def split_tp(nm):   # tp_<type>_<tile id with underscores>_r<route>: the type is the longest known prefix
        t = next(t for t in TYPES if nm.startswith("tp_" + t + "_"))
        rest = nm[len("tp_" + t + "_"):]
        tid, route = rest.rsplit("_r", 1)
        return t, tid, int(route)
    def sec_of(nm):
        if not nm.startswith("tp_"):
            return nm
        t, tid, _ = split_tp(nm)
        if BY_LEVEL:
            mm = re.search(r"_L(\d+)", tid)
            return "%s_L%s" % (t, mm.group(1) if mm else "x")
        return t
    secs = sorted({sec_of(p.name) for p in tests})
    zns = []
    F = len(secs)
    ZF, ZH = torch.zeros(F, len(Z.COLS)), torch.zeros(F, 4, Z.NB)
    global FLIP, APP_SUM
    APP_SUM = [{}, 0]
    FLIP = collections.defaultdict(lambda: [0, 0])
    for p in tests:
        try:
            if p.name.startswith("tp_"):
                ttype, tid, route = split_tp(p.name)
                course = L.tile(p.name, ttype, tid, route)
            else:                                                # a ladder test by name
                ttype = p.name
                course = next(L.STEPS[k][p.name] for k in L.STEPS if p.name in L.STEPS[k])()
            x = X.build(course)
        except Exception as e:                                   # a course that does not build is skipped
            print("skip", p.name, str(e)[:100], flush=True)
            continue
        gate_course(x.model, course, a.out + ".realism.txt")     # refuses (exit 3) a rebuilt course with a height-field obstacle
        m = x.model; d = mujoco.MjData(m)
        env = types.SimpleNamespace(dev="cpu", N=1, terrain=_Terr(course), motion=types.SimpleNamespace(clip_id=torch.zeros(1, dtype=torch.long)),
                                    f=torch.zeros(1, dtype=torch.long))
        zn = Z.Zones(env); zn.F = F
        zns.append(zn)
        try:
            okd = {str(r_["seed"]): bool(r_["success"]) for r_ in json.load(open(p / "results.json"))}
        except Exception:
            okd = {}
        for tr in sorted((p / "traj").glob("*.npz")):
            ev = None
            if STRIKES == "events" and (p / "events.csv").exists():
                import csv
                ev = [(float(e["t_s"]), 0 if e["side"].startswith("l") else 1) for e in csv.DictReader(open(p / "events.csv"))
                      if e["seed"] == tr.stem and e["kind"] == "foot_side"]
            xd = p / "extra"
            exw = None
            if xd.is_dir():
                eps_ = sorted(xd.glob("ep*.npz")); i0_ = sorted((p / "traj").glob("*.npz")).index(tr)
                exw = np.load(eps_[i0_]) if i0_ < len(eps_) else None
            res = walk(zn, x, m, d, course, tr, secs.index(sec_of(p.name)), okd.get(tr.stem, True), ev, exw)
            if xd.is_dir():                              # planned landings recorded with ACPD_EXTRA=<test dir>/extra (one file per walk, in order)
                eps = sorted(xd.glob("ep*.npz")); trs = sorted((p / "traj").glob("*.npz"))
                i_ = trs.index(tr)
                if i_ < len(eps):
                    r_ = np.load(tr); ex = np.load(eps[i_])
                    fl, ap = landing_flips(course, r_["qpos"], r_["t"], r_["wp"].astype(int), course.waypoints, ex)
                    FLIP[sec_of(p.name)][0] += fl; FLIP[sec_of(p.name)][1] += ap
            if res is not None:
                ZF += res[0]; ZH += res[1]
    out = Z.family_logs(secs, ZF, ZH)
    APP_CNT = [sum(float(z_.app_counts[i]) for z_ in zns) for i in range(3)]
    for sname, (fl, ap) in FLIP.items():
        if ap:
            out["zone/landing_flips_per_approach/" + sname] = round(fl / ap, 3); out["zone/approaches/" + sname] = ap
    if Z.APPROACH_ON and APP_SUM[1]:
        AT = Z.AT; nw = APP_SUM[1];
        tot = 0.0
        for t_ in AT.TERMS:
            raw = APP_SUM[0].get(t_, 0.0) / nw
            out["zone/approach/raw_%s" % t_] = round(raw, 4)
            out["zone/approach/score_%s" % t_] = round(AT.SIGN[t_] * AT.W_BASE[t_] * raw, 4); tot += AT.SIGN[t_] * AT.W_BASE[t_] * raw
        out["zone/approach/score_total_per_walk"] = round(tot, 4); out["zone/approach/walks"] = nw
        c_ = APP_CNT
        if c_[0] > 0:
            out["zone/approach/crossings"] = int(c_[0])
            out["zone/approach/rate_stance_gap"] = round(c_[1] / c_[0], 4); out["zone/approach/rate_face_before_lift"] = round(c_[2] / c_[0], 4)
    json.dump(out, open(a.out, "w"), indent=1)
    for s in [""] + ["/" + f for f in secs]:
        keys = ("zone/crossings", "zone/cross_within_05cm", "zone/cross_within_10cm", "zone/margin_toe_mean", "zone/margin_toe_p10",
                "zone/touch_toe_to_face_p10", "zone/lift_toe_to_face_p10", "zone/landed_on_top_share", "zone/still_share",
                "zone/strikes_per_crossing", "zone/trips_per_crossing", "zone/grade_clean", "zone/grade_low_quality", "zone/grade_failed")
        print((s or "/all").ljust(22), " ".join(f"{k.split('/')[1]}={out.get(k + s)}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
