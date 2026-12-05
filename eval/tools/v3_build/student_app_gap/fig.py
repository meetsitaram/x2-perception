"""One picture, 2-3 student-only failures: per row the student's planner map + tracker scan (what ACP was given), the perfect map
at the same cells, student - perfect, and the render frame (chase + waist depth inset) at the same moment. Robot heading arrow,
planned footholds (x), cells outside the camera footprint of the last 20 s ringed.
    python fig.py OUT.png  "run|seed|s0|dt_before_end|video|video_t0" ...
"""
import math, os, sys, pathlib, subprocess
import numpy as np
REPO = pathlib.Path(os.environ["REPO"]); sys.path.insert(0, str(REPO / "eval"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from apparatus import Apparatus
import x2 as X, harness as H
app = Apparatus("ours_v3"); H.seen_gate(X.build(app).model, app)
truth = lambda xy: np.maximum(np.asarray(app.scan_height(xy[:, 0], xy[:, 1]), float), app.floor)
A = REPO / "eval/out/student_Cd/app"


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def fp(xy, px, py, yaw):
    c, s = math.cos(yaw), math.sin(yaw); dx, dy = xy[:, 0] - px, xy[:, 1] - py
    xr, yr = c * dx + s * dy, -s * dx + c * dy
    return (xr > 0.25) & (xr < 1.15) & (np.abs(yr) < 0.95 * xr)


rows = sys.argv[2:]
fig, ax = plt.subplots(len(rows), 4, figsize=(22, 5.2 * len(rows)), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
ax = np.atleast_2d(ax)
for i, spec in enumerate(rows):
    run, seed, s0, dtb, vid, vt0, title = spec.split("|")
    seed, s0, dtb, vt0 = int(seed), int(s0), float(dtb), float(vt0)
    part = A / run / f"part_{s0}"
    M = np.load(A / run / f"maps_{s0}" / ("ep%04d.npz" % (seed - s0 + 1))); T = np.load(part / "traj" / f"{seed}.npz")
    t = M["t"][-1] - dtb; k = int(np.searchsorted(M["t"], t)); j = int(np.searchsorted(T["t"], M["t"][k]))
    px, py = T["qpos"][j, :2]; yaw = yaw_of(T["qpos"][j, 3:7]); pz = T["qpos"][j, 2]
    seen = {}
    for nm in ("plan", "scan"):
        xy = M[nm + "_xy"][k]; s = np.zeros(len(xy), bool)
        for kk in range(k, -1, -5):
            if M["t"][kk] < M["t"][k] - 20: break
            jj = int(np.searchsorted(T["t"], M["t"][kk])); s |= fp(xy, T["qpos"][jj, 0], T["qpos"][jj, 1], yaw_of(T["qpos"][jj, 3:7]))
        seen[nm] = s
    P, S = M["plan_xy"][k], M["scan_xy"][k]
    vals = [(M["plan_h"][k], M["scan_h"][k]), (truth(P), truth(S))]
    vals.append((vals[0][0] - vals[1][0], vals[0][1] - vals[1][1]))
    lo, hi = min(vals[1][0].min(), vals[0][0].min()), max(vals[1][0].max(), vals[0][0].max())
    for c, (vp, vs) in enumerate(vals):
        a = ax[i, c]
        kw = dict(cmap="RdBu_r", vmin=-0.15, vmax=0.15) if c == 2 else dict(cmap="viridis", vmin=lo, vmax=hi)
        sc = a.scatter(P[:, 0], P[:, 1], c=vp, s=150, marker="s", **kw)
        a.scatter(S[:, 0], S[:, 1], c=vs, s=40, marker="o", edgecolors="k", linewidths=0.5, **kw)
        un = ~seen["plan"]; a.scatter(P[un, 0], P[un, 1], s=170, marker="s", facecolors="none", edgecolors="magenta", linewidths=0.6)
        a.arrow(px, py, 0.35 * math.cos(yaw), 0.35 * math.sin(yaw), width=0.025, color="red", zorder=5)
        tg = M["tgt_w"][k]; a.scatter(tg[:, 0], tg[:, 1], marker="x", s=60, c="orange", zorder=6, linewidths=2)
        for b in app.boxes:                                   # walls / rails / station parts (tall boxes) as outlines
            if b["hi"][2] > 0.25:
                a.add_patch(plt.Rectangle(b["lo"][:2], *(b["hi"][:2] - b["lo"][:2]), fill=False, ec="0.3", lw=0.8))
        a.set_xlim(px - 1.1, px + 1.1); a.set_ylim(py - 1.1, py + 1.1); a.set_aspect("equal")
        plt.colorbar(sc, ax=a, fraction=0.046, label="student - perfect (m)" if c == 2 else "height (m, world)")
        a.set_title(["student map given to ACP", "perfect map (same cells)", "student - perfect"][c] + f"  t={M['t'][k]:.1f}s", fontsize=10)
    ax[i, 0].set_ylabel(title, fontsize=11)
    fr = f"/tmp/_fig_{i}.png" if not os.environ.get("SCR") else os.path.join(os.environ["SCR"], f"_fig_{i}.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(max(0.0, M["t"][k] - vt0)), "-i", vid, "-frames:v", "1", fr], check=True)
    ax[i, 3].imshow(plt.imread(fr)); ax[i, 3].axis("off"); ax[i, 3].set_title("render at the same moment (chase + waist depth inset)", fontsize=10)
fig.suptitle("Student-only apparatus failures (ours_v3, teacher M_main 36,000 succeeds on these seeds). Red arrow: robot heading. "
             "Orange x: planned footholds. Magenta ring: planner cell outside the camera footprint for the last 20 s (memory only).", fontsize=12)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=80); print("->", sys.argv[1])
