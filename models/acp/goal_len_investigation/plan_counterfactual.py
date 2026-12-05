"""Planner / tracker counterfactual on recorded deploy-sim inputs (2026-11-30): the same proprio history, scans and goal direction,
goal length 1.0 / 0.9 / 0.8. For each 4x4 of beams10: the planner's planned landing for the last step before the face, while the
pelvis is 0.9-0.3 m before the face (toe estimate = planned point + 0.159 m forward, the foot frame's toe offset in plot_approach.py).
    python plan_counterfactual.py RUN_DIR [RUN_DIR ...]      (RUN_DIR has bb/run_*/policy.csv and pose.csv)"""
import glob
import os
import sys

import numpy as np
import onnxruntime as ort

ACP = os.path.expanduser("~/acp_robot_candidates/release_s3v2_023000")
OFF = 1795762811.5038                       # host wall - monotonic (the black box clock is monotonic; pose.csv is wall time)
BEAMS = [1.0 + 1.5 * k for k in range(10)]
HW, TOE = 0.0445, 0.159


def load(rd):
    b = glob.glob(os.path.join(rd, "bb", "run_*", "policy.csv"))[0]
    h = open(b).readline().strip().split(",")
    P = np.genfromtxt(b, delimiter=",", skip_header=1, invalid_raise=False)
    P = P[~np.isnan(P[:, h.index("goal_x")])]
    col = lambda pre, n: P[:, [h.index("%s%d" % (pre, i)) for i in range(n)]]
    pose = np.genfromtxt(os.path.join(rd, "pose.csv"), delimiter=",", skip_header=1)
    t = P[:, 0] + OFF
    x = np.interp(t, pose[:, 0], pose[:, 2]); y = np.interp(t, pose[:, 0], pose[:, 3]); yaw = np.interp(t, pose[:, 0], pose[:, 5])
    return dict(t=t, x=x, y=y, yaw=yaw, goal=P[:, [h.index("goal_x"), h.index("goal_y"), h.index("goal_dpsi")]],
                tg=col("tg", 27).reshape(-1, 9, 3), occ=col("occ", 9), plan=col("plan", 187), track=col("track", 63),
                prop=col("prop", 99), a=col("a", 31))


def prun(pl, H, g, plan):
    tg, occ = [], []
    for i in range(len(H)):
        a, b = pl.run(["contact_targets", "occupancy"], {"proprio_history": H[i:i + 1].astype(np.float32), "goal_command": g[i:i + 1].astype(np.float32),
                                                       "scan_17x11": plan[i:i + 1].astype(np.float32)})
        tg.append(a[0]); occ.append(b[0])
    return np.array(tg), np.array(occ)


def trun(tr, O):
    return np.array([tr.run(None, {"obs": O[i:i + 1].astype(np.float32)})[0][0] for i in range(len(O))])


def main():
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    pl = ort.InferenceSession(os.path.join(ACP, "planner_attn.onnx"), so, providers=["CPUExecutionProvider"])
    tr_path = os.path.join(ACP, "tracker.onnx")
    tr = ort.InferenceSession(tr_path, so, providers=["CPUExecutionProvider"]) if os.path.exists(tr_path) else None
    for rd in sys.argv[1:]:
        d = load(rd)
        n = len(d["t"])
        H = np.stack([d["prop"][np.clip(np.arange(i - 4, i + 1), 0, n - 1)].ravel() for i in range(n)])     # 5 x 99 history
        walking = np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5
        gl = float(np.median(np.linalg.norm(d["goal"][walking, :2], axis=1)))
        print("== %s (recorded goal length %.2f)" % (rd, gl))
        res = {}
        for L in (1.0, 0.9, 0.8):
            g = d["goal"].copy(); nn = np.linalg.norm(g[:, :2], axis=1, keepdims=True)
            g[walking, :2] = g[walking, :2] / nn[walking] * L
            tg, occ = prun(pl, H, g, d["plan"])
            rows = []
            for bx in BEAMS:
                face = bx - HW
                sel = np.where((d["x"] > face - 0.9) & (d["x"] < face - 0.3))[0]
                if not len(sel):
                    continue
                gaps, over = [], 0
                for i in sel:
                    c, s = np.cos(d["yaw"][i]), np.sin(d["yaw"][i])
                    for f in (0, 1):
                        if occ[i, f] > 0.5:
                            lx = d["x"][i] + c * tg[i, f, 0] - s * tg[i, f, 1]
                            if lx + TOE < face + 0.15:          # a landing before (or at) the face
                                gaps.append(face - (lx + TOE))
                            elif tg[i, f, 2] < 0.05:
                                over += 1
                rows.append((min(gaps) if gaps else np.nan, np.median(gaps) if gaps else np.nan))
            r = np.array(rows)
            res[L] = r
            # tracker: action difference for the same obs except the goal (and the planner targets it implies)
            da = np.nan
            if L != 1.0 and tr is not None:
                g1 = d["goal"].copy(); g1[walking, :2] = g1[walking, :2] / np.linalg.norm(g1[walking, :2], axis=1, keepdims=True)
                tg1, occ1 = prun(pl, H, g1, d["plan"])
                o1 = np.concatenate((H, d["track"], (tg1 * (occ1 > 0.5)[..., None]).reshape(n, -1), g1), 1)
                o2 = np.concatenate((H, d["track"], (tg * (occ > 0.5)[..., None]).reshape(n, -1), g), 1)
                a1 = trun(tr, o1); a2 = trun(tr, o2)
                da = float(np.abs(a2 - a1)[walking].mean())
            print("  goal %.1f: planned last-stance toe-to-face, closest over the approach: median %.1f cm (beams: %s)%s" % (
                L, np.nanmedian(r[:, 0]) * 100, " ".join("%.0f" % (v * 100) for v in r[:, 0]),
                "" if np.isnan(da) else " | tracker |action change| %.2f" % da))
        np.savez(os.path.join(rd, "plan_counterfactual.npz"), **{"g%.1f" % k: v for k, v in res.items()})


if __name__ == "__main__":
    main()
