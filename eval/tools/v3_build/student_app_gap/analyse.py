"""Student-only apparatus failures (teacher M_main 36,000 on perfect maps succeeds, waist depth student fails), ours_v3.
For each: where / how it fails, heading vs the nearest wall / border, recent in-place turn, and the maps ACP was given vs the
truth (app.scan_height after harness.seen_gate, i.e. exactly what the perfect-map runs read) by region of the robot frame and by
whether the camera footprint covered the cell in the last 20 s.  Baseline: the same errors on every 1 s of the successful runs.
    python analyse.py OUT_DIR
"""
import csv, glob, json, math, os, sys, pathlib
import numpy as np
REPO = pathlib.Path(os.environ["REPO"]); sys.path.insert(0, str(REPO / "eval"))
A = REPO / "eval/out/student_Cd/app"
OUT = pathlib.Path(sys.argv[1])
TFAIL = {"fixed": {2020, 2049}, "pad": {2000, 2007, 2008, 2020, 2023, 2025, 2030, 2036, 2038}}
RUNS = ["c_a36_robot_fixed", "c_a36_robot_pad", "C_d_robot_fixed", "C_d_robot_pad", "C_e_robot_fixed"]

from apparatus import Apparatus
import x2 as X, harness as H
app = Apparatus("ours_v3")
xm = X.build(app)
H.seen_gate(xm.model, app)
truth = lambda xy: np.asarray(app.scan_height(xy[:, 0], xy[:, 1]), float)
floor = app.floor
# 2D wall boxes (tall ones: walls, rails), for heading-vs-border
tall = [(b["lo"], b["hi"]) for b in app.boxes if b["hi"][2] > 0.25]


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def nearest_wall(p):
    best = (9, None)
    for lo, hi in tall:
        c = np.clip(p, lo[:2], hi[:2]); d = float(np.linalg.norm(c - p))
        if d < best[0]:
            best = (d, c)
    return best


def footprint(xy_w, px, py, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy_w[:, 0] - px, xy_w[:, 1] - py
    xr, yr = c * dx + s * dy, -s * dx + c * dy
    return (xr > 0.25) & (xr < 1.15) & (np.abs(yr) < 0.95 * xr)


def robot_frame(xy_w, px, py, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy_w[:, 0] - px, xy_w[:, 1] - py
    return c * dx + s * dy, -s * dx + c * dy


def frame_stats(M, k, T, seen_win=20.0):
    """errors at maps frame k: plan (187) and scan (63); region masks; seen-in-window mask."""
    t = M["t"][k]
    j = int(np.clip(np.searchsorted(T["t"], t), 0, len(T["t"]) - 1))
    px, py = T["qpos"][j, 0], T["qpos"][j, 1]; yaw = yaw_of(T["qpos"][j, 3:7])
    out = {}
    for nm in ("plan", "scan"):
        xy = M[nm + "_xy"][k]; est = M[nm + "_h"][k]; tr = np.maximum(truth(xy), floor)
        e = est - tr
        xr, yr = robot_frame(xy, px, py, yaw)
        seen = np.zeros(len(xy), bool)
        for kk in range(k, -1, -10):                                   # every 0.2 s back
            if M["t"][kk] < t - seen_win:
                break
            jj = int(np.clip(np.searchsorted(T["t"], M["t"][kk]), 0, len(T["t"]) - 1))
            seen |= footprint(xy, T["qpos"][jj, 0], T["qpos"][jj, 1], yaw_of(T["qpos"][jj, 3:7]))
        out[nm] = dict(e=e, xr=xr, yr=yr, seen=seen, tr=tr, est=est, xy=xy)
    # planned footholds vs the maps at them (nearest plan cell)
    tg = M["tgt_w"][k]; P = out["plan"]
    d = ((tg[:, None, :2] - P["xy"][None]) ** 2).sum(-1); ci = d.argmin(1)
    out["tgt"] = dict(err=P["e"][ci], seen=P["seen"][ci], xr=P["xr"][ci], truth_z=np.maximum(truth(tg[:, :2]), floor), z=tg[:, 2])
    out["pose"] = (px, py, yaw, t)
    return out


def regions(s):
    r = {}
    for nm in ("plan", "scan"):
        S = s[nm]; ae = np.abs(S["e"])
        for lab, m in (("behind", S["xr"] < -0.1), ("under", (S["xr"] >= -0.1) & (S["xr"] < 0.25)), ("ahead", S["xr"] >= 0.25),
                       ("side", np.abs(S["yr"]) > 0.3), ("unseen", ~S["seen"]), ("seen", S["seen"])):
            r[f"{nm}_{lab}_mae"] = float(ae[m].mean()) if m.any() else float("nan")
            r[f"{nm}_{lab}_big"] = float((ae[m] > 0.05).mean()) if m.any() else float("nan")
        r[f"{nm}_unseen_share"] = float((~S["seen"]).mean())
    return r


# check: offline truth == what the perfect-map teacher was given (teacher_2006 rec)
R_ = np.load(OUT / "teacher_2006/rec/ep0001.npz")
dd = [np.abs(np.maximum(truth(R_["plan_xy"][k]), floor) - R_["plan_h"][k]).max() for k in range(0, len(R_["t"]), 100)]
print("truth check vs teacher rec: max abs diff %.4f m over %d frames" % (max(dd), len(dd)), flush=True)
rows, base = [], []
for run in RUNS:
    var = run.rsplit("_", 1)[1]
    for f in sorted(glob.glob(str(A / run / "part_*/trials.csv"))):
        part = pathlib.Path(f).parent; s0 = int(part.name.split("_")[1])
        evs = list(csv.DictReader(open(part / "events.csv")))
        for r in csv.DictReader(open(f)):
            seed = int(r["seed"]); ep = A / run / f"maps_{s0}" / ("ep%04d.npz" % (seed - s0 + 1))
            ok = r["outcome"] == "success"
            if not ep.exists():
                continue
            M = np.load(ep)
            if ok:                                    # baseline: every 1 s of successful runs (traj only kept for some)
                tp = part / "traj" / f"{seed}.npz"
                if tp.exists() and len(base) < 400:
                    T = np.load(tp)
                    for k in range(0, len(M["t"]), 250):
                        base.append(regions(frame_stats(M, k, T, 20.0)))
                continue
            if seed in TFAIL[var]:
                continue
            T = np.load(part / "traj" / f"{seed}.npz")
            tf = float(M["t"][-1])
            yaw = np.array([yaw_of(q) for q in T["qpos"][:, 3:7]])
            i4 = np.searchsorted(T["t"], tf - 4.0)
            dyaw4 = float(np.degrees(np.abs(np.unwrap(yaw[i4:])[-1] - np.unwrap(yaw[i4:])[0])))
            # last in-place turn: hold flag with |yaw rate| > 0.4 rad/s; time since and amount
            yr_ = np.gradient(np.unwrap(yaw), T["t"])
            hold = T["hold"].astype(bool) if "hold" in T.files else np.zeros(len(yaw), bool)
            turning = hold & (np.abs(yr_) > 0.4)
            last_turn = float(T["t"][np.nonzero(turning)[0][-1]]) if turning.any() else float("nan")
            p = T["qpos"][-1, :2]; dw, cw = nearest_wall(p)
            face = float("nan")
            if cw is not None and dw > 1e-3:
                face = float(np.degrees(abs((math.atan2(cw[1] - p[1], cw[0] - p[0]) - yaw[-1] + math.pi) % (2 * math.pi) - math.pi)))
            ev = [e for e in evs if int(e["seed"]) == seed and float(e["t_s"]) > tf - 3.0 and e["kind"] in ("foot_side", "shin", "knee", "thigh", "edge_landing")]
            evs_s = ";".join(f"{e['kind']}/{e['side']}/{e['on']}/{e['class']}@{float(e['t_s']):.1f}" for e in ev[-5:])
            # map at the failure: frames 2.0 .. 0.3 s before the end (mean over them)
            ks = [k for k in range(len(M["t"])) if tf - 2.0 <= M["t"][k] <= tf - 0.3]
            st = [frame_stats(M, k, T) for k in ks[::10]]
            reg = {k: float(np.nanmean([regions(s)[k] for s in st])) for k in regions(st[0])}
            tgt_err = np.concatenate([np.abs(s["tgt"]["err"]) for s in st]); tgt_unseen = np.concatenate([~s["tgt"]["seen"] for s in st])
            tgt_behind = np.concatenate([s["tgt"]["xr"] < 0.25 for s in st])
            rows.append(dict(run=run, seed=seed, reason=r["outcome"], t=round(tf, 1), wp=r["waypoints"], last=r["last_waypoint"],
                             heading_to=r["stopped_heading_to"], section=r["stopped_section"], x=round(float(p[0]), 2), y=round(float(p[1]), 2),
                             z=r["final_pelvis_z"], yaw=round(math.degrees(yaw[-1])), dyaw_4s=round(dyaw4), since_turn=round(tf - last_turn, 1),
                             wall_d=round(dw, 2), wall_face_deg=round(face) if face == face else "", events=evs_s,
                             tgt_mae=round(float(tgt_err.mean()), 3), tgt_big=round(float((tgt_err > 0.05).mean()), 2),
                             tgt_unseen=round(float(tgt_unseen.mean()), 2), tgt_under=round(float(tgt_behind.mean()), 2),
                             **{k: round(v, 3) for k, v in reg.items()}))
OUT.mkdir(parents=True, exist_ok=True)
keys = list(rows[0].keys())
with open(OUT / "failures.csv", "w") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
bk = list(base[0].keys())
bm = {k: float(np.nanmean([b[k] for b in base])) for k in bk}
json.dump(dict(n_frames=len(base), mean=bm), open(OUT / "baseline.json", "w"), indent=1)
print(len(rows), "failures;", len(base), "baseline frames")
