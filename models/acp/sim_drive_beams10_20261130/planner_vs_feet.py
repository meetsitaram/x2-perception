"""Planner vs feet per 4x4 (coordinator, 2026-11-30: "understand the model's behaviour before any fix"): the deploy node's black box
(policy.csv: planner contact targets tg, occupancy occ, planner scan plan) aligned to the 1 ms sim recording, so per beam we see
where the PLANNER put each foot's next landing (hollow markers, time-coloured) over the true-scale foot paths, and whether the
beam appears in the planner's scan where it is.
    python planner_vs_feet.py SCENE_XML RUN_DIR OUT_PNG"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_approach as PA  # noqa: E402

FOOT = {0: "left", 1: "right"}


def read_bb(rd):
    b = sorted(glob.glob(os.path.join(rd, "bb", "*")))[-1]
    P = list(csv.reader(open(os.path.join(b, "policy.csv")))); h = P[0]; P = np.array([[float(x) for x in r] for r in P[1:] if len(r) == len(h)])
    col = lambda pre, n: P[:, [h.index("%s%d" % (pre, i)) for i in range(n)]]
    J = list(csv.reader(open(os.path.join(b, "joint_pos.csv")))); jh = J[0]; J = np.array([[float(x) for x in r] for r in J[1:] if len(r) == len(jh)])
    return dict(t=P[:, 0], tg=col("tg", 27).reshape(-1, 9, 3), occ=col("occ", 9), plan=col("plan", 187).reshape(-1, 17, 11),
                jt=J[:, 0], jq=J[:, 1:], jnames=jh[1:])


def align(m, t_s, q_s, bb):
    """Clock offset bb.t - sim.t from the knee angles (cross-correlation on a common 10 ms grid)."""
    names = ("left_knee_joint", "right_knee_joint")
    qa = [m.jnt_qposadr[m.joint(n).id] for n in names]
    sim = q_s[:, qa].sum(1)
    bbk = bb["jq"][:, [bb["jnames"].index(n) for n in names]].sum(1)
    g = 0.01
    ts = np.arange(t_s[0], t_s[-1], g); a = np.interp(ts, t_s, sim)
    tb = np.arange(bb["jt"][0], bb["jt"][-1], g); b = np.interp(tb, bb["jt"], bbk)
    a = a - a.mean(); b = b - b.mean()
    best, off = -1e18, 0.0
    for k in range(-len(b) + 50, len(a) - 50, 1):         # brute force on 10 ms steps (a few thousand)
        lo, hi = max(0, k), min(len(a), k + len(b))
        if hi - lo < 1000:
            continue
        c = float(np.dot(a[lo:hi], b[lo - k:hi - k])) / (hi - lo)
        if c > best:
            best, off = c, tb[0] - ts[0] - k * g
    return off


def main():
    xml, rd, out = sys.argv[1:4]
    m = mujoco.MjModel.from_xml_path(xml)
    t, q, floor, face, top = PA.load(rd)
    floor = PA.debounce(floor)
    tip, heel, low, verts, cons = PA.replay(m, t, q)
    bb = read_bb(rd)
    off = align(m, t, q, bb)
    ts = bb["t"] - off                                    # policy steps on the sim clock
    print("clock offset %.3f s; %d policy steps" % (off, len(ts)))
    # pelvis pose at each policy step
    ii = np.clip(np.searchsorted(t, ts), 0, len(t) - 1)
    px, py, pz = q[ii, 0], q[ii, 1], q[ii, 2]
    w, x_, y_, z_ = q[ii, 3], q[ii, 4], q[ii, 5], q[ii, 6]
    yaw = np.arctan2(2 * (w * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    tgw = np.zeros((len(ts), 2, 3))
    for f in (0, 1):
        tx, ty, tz = bb["tg"][:, f, 0], bb["tg"][:, f, 1], bb["tg"][:, f, 2]
        tgw[:, f, 0] = px + np.cos(yaw) * tx - np.sin(yaw) * ty
        tgw[:, f, 2] = pz + tz
    occ = bb["occ"][:, :2] > 0.5
    # ankle-origin height of a foot standing flat: target z is the foot body origin (training: reference body positions)
    stand_z = []
    d = mujoco.MjData(m)
    for i in range(0, len(t), 500):
        if floor[i].all():
            d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d)
            stand_z.append(d.xpos[m.body("left_ankle_roll_link").id][2])
    z_floor = float(np.median(stand_z)); z_top = z_floor + PA.TOP
    print("foot origin height standing: %.3f m; on a 4x4 top it would be %.3f" % (z_floor, z_top))
    wins = PA.windows(t, floor, tip, heel)
    fig, axs = plt.subplots(5, 2, figsize=(26, 30)); lines = []
    for k, bx in enumerate(PA.BEAMS):
        ax = axs.flat[k]
        if wins[k] is None:
            continue
        n0, n1 = wins[k]
        n0 = max(0, n0 - 300)                             # 0.6 s earlier: the planner's view from about 1 m before
        s = PA.panel(ax, t, floor, tip, heel, verts, cons, bx, n0, n1, "4x4 #%d" % (k + 1), 40, fs=11)
        face_x = bx - PA.HW
        sel = np.where((ts >= t[n0]) & (ts <= t[n1]))[0]
        first_hit = min([t[c[0]] for c in cons if abs(c[3] - bx) < 0.3 and c[2] == "face"] or [np.inf])
        verdict = {}
        for f, mk in ((0, "o"), (1, "s")):
            sf = sel[occ[sel, f]]
            if not len(sf):
                continue
            cm = plt.cm.viridis((ts[sf] - t[n0]) / max(t[n1] - t[n0], 1e-6))
            # planned landing: foot-origin target -> its toe front x (origin + 0.159 forward) and sole height (origin z - z_floor)
            ax.scatter(tgw[sf, f, 0] + 0.159 - bx, tgw[sf, f, 2] - z_floor, s=28, facecolors="none", edgecolors=cm, marker=mk, lw=1.0)
            pre = sf[ts[sf] < first_hit]
            gaps = face_x - (tgw[pre, f, 0] + 0.159)       # planned toe front to face (+ = short of the face)
            short = pre[(gaps > 0) & (gaps < 0.35) & (tgw[pre, f, 2] - z_floor < 0.04)]
            ontop = pre[(np.abs(tgw[pre, f, 0] - bx) < 0.12) & (tgw[pre, f, 2] - z_floor > 0.06)]
            over = pre[(tgw[pre, f, 0] + 0.159 - 0.244 > face_x + 2 * PA.HW)]   # whole foot beyond the far face
            verdict[f] = dict(back_10_30=bool(((gaps > 0.10) & (gaps < 0.30)).any()) if len(pre) else False,
                              min_gap=float(gaps.min() * 100) if len(pre) else np.nan, last_gap=float(gaps[-1] * 100) if len(pre) else np.nan,
                              ontop=len(ontop), over=len(over), n=len(pre))
        # beam in the planner scan: rows x = -0.8 .. 0.8 (heading frame), centre columns; first row >= 5 cm over the local floor
        seen = []
        for i in sel[::5]:
            S = bb["plan"][i]; fl = np.median(S[6:11, 3:8]); rel = S[:, 4:7] - fl
            rows = np.where((rel > 0.05).any(1))[0]
            if len(rows):
                seen.append(px[i] + (-0.8 + 0.1 * rows[0]) - face_x)
        sv = ("scan's first raised cell vs true face: median %+.1f cm (n %d)" % (np.median(seen) * 100, len(seen))) if seen else "beam not in scan"
        ax.set_title(ax.get_title() + "\nplanned landings (hollow: o left, s right; colour = time, dark early) | " + sv, fontsize=10)
        vt = []
        for f in verdict:
            v = verdict[f]
            vt.append("%s: planned toe-to-face before 1st hit min %.1f / last %.1f cm, 10-30 cm back planned %s, on-top plans %d, over plans %d"
                      % (FOOT[f], v["min_gap"], v["last_gap"], v["back_10_30"], v["ontop"], v["over"]))
        lines.append("4x4 #%d | %s | %s" % (k + 1, sv, " | ".join(vt)))
    fig.suptitle("Planner vs feet: release s3_v2 23,000, deploy sim, perfect maps. Lines = true foot paths (true scale); hollow markers = the "
                 "PLANNER's next landing for each foot, drawn as where the toe front would be (target + 15.9 cm) at sole height", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=80)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
