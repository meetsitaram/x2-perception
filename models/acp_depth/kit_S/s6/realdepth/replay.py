"""Replay R3 38,000's planner on the robot's logged inputs (hist = last 5 logged props, goal, logged student map), check it reproduces
the logged targets, then swap the map: real / floor-cleaned (|h - floor| < 4 cm -> floor) / flat (all floor). Targets: 9 x 3, body-yaw
frame; reach = max forward x of occupied targets; step = median forward spacing of occupied targets sorted by x."""
import sys, json, numpy as np, onnxruntime as ort
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import load
PAIR = "/home/stickbot/acp_robot_candidates/pkg_S4_R3_38000/pair/planner_attn.onnx"
so = ort.SessionOptions(); so.intra_op_num_threads = 4
S = ort.InferenceSession(PAIR, sess_options=so, providers=["CPUExecutionProvider"])
d = load.load(); t, P, prop, goal = d["t"], d["plan"], d["prop"], d["goal"]
def run(rows, maps):
    TG, OC = [], []
    for r, m in zip(rows, maps):
        H = prop[r - 4:r + 1].ravel()[None].astype(np.float32)
        tg, occ = S.run(["contact_targets", "occupancy"], {"proprio_history": H, "goal_command": goal[r][None].astype(np.float32), "scan_17x11": m.reshape(1, -1).astype(np.float32)})
        TG.append(tg[0]); OC.append(occ[0])
    return np.array(TG), np.array(OC)
def metrics(tg, occ):
    out = []
    for g, o in zip(tg, occ):
        v = g[o > 0.5]
        if len(v) == 0: out.append((np.nan, np.nan, 0)); continue
        xs = np.sort(v[:, 0]); out.append((xs.max(), np.median(np.diff(xs)) if len(xs) > 1 else np.nan, len(v)))
    return np.array(out)
def clean(m, thr=0.04):
    f = np.median(m, 1, keepdims=True); c = m.copy(); c[np.abs(m - f) < thr] = np.broadcast_to(f, m.shape)[np.abs(m - f) < thr]; return c, f
if __name__ == "__main__":
    walking = np.where((np.linalg.norm(goal[:, :2], axis=1) > 0.5) & (np.arange(len(t)) >= 4))[0]
    rows = walking[::5]
    tg, occ = run(rows, P[rows])
    err = np.abs(tg.reshape(len(rows), -1) - d["tg"][rows]).max(); oerr = np.abs(occ - d["occ"][rows]).max()
    print("replay check on %d walking rows: max |tg - logged| %.2e, |occ - logged| %.2e" % (len(rows), err, oerr))
    c, f = clean(P[rows]); flat = np.broadcast_to(f, P[rows].shape)
    R = {}
    for name, M in (("real", P[rows]), ("clean", c), ("flat", flat)):
        g, o = run(rows, M); R[name] = metrics(g, o)
    dev = np.abs(P[rows] - f)
    print("real map vs its own floor (walking rows): |h-floor| p50 %.1f cm p90 %.1f cm p99 %.1f; cells > +4 cm %.1f %%, < -4 cm %.1f %%" % (
        100 * np.median(dev), 100 * np.percentile(dev, 90), 100 * np.percentile(dev, 99), 100 * (P[rows] - f > 0.04).mean(), 100 * (P[rows] - f < -0.04).mean()))
    for k, v in R.items():
        print("%-5s reach p50 %.2f m  step p50 %.2f m  occupied p50 %.0f" % (k, np.nanmedian(v[:, 0]), np.nanmedian(v[:, 1]), np.median(v[:, 2])))
    np.savez("/tmp/claude-1000/-home-stickbot-projects-x2-perception/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/replay.npz", rows=rows, t=t[rows], **{k + "_m": v for k, v in R.items()}, floor=f.ravel())
