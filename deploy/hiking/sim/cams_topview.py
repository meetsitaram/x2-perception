"""Top view of the official (NIST) apparatus in its own frame with a 1 m grid, the spectator cameras of cams_nist.json, the named
spawns and the eval route, so marker spots can be read off it (user, 2026-12-06). The picture holds NIST geometry: keep it local
(deploy/hiking/sim/renders/ is git-ignored), never commit or publish it.

    python3 cams_topview.py [--cams cams_nist.json] [--out renders/nist_topview_cams.png]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "eval"))
from apparatus import Apparatus  # noqa: E402  (refuses the old NIST builds: eval/nist_canonical.py)
APPN = "ours_v4"                 # NIST r3 (2026-12-06), the canonical NIST apparatus


def footprint(b):
    """2D convex hull of a (possibly rotated) box's 8 corners"""
    w, x, y, z = b["quat"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    h = np.array(b["half"])
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h @ R.T + b["center"]
    p = c[:, :2]
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    cross = lambda o, a, b_: (a[0] - o[0]) * (b_[1] - o[1]) - (a[1] - o[1]) * (b_[0] - o[0])  # noqa: E731
    lo, up = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in p[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default=str(HERE / "cams_nist.json"))
    ap.add_argument("--scene", default=str(HERE / "scenes" / "park_all_nist" / "scene.json"))
    ap.add_argument("--out", default=str(HERE / "renders" / "nist_topview_cams.png"))
    a = ap.parse_args()
    os.environ.setdefault("PA_APPARATUS_DIR", str(HERE.parents[2] / "eval" / "data" / "apparatus"))
    app = Apparatus(APPN)
    g, x0, y0, res = app.grid, app.x0, app.y0, app.res
    walls, solids, route = app.boxes, app.solid_boxes, app.route
    cams = json.load(open(a.cams))
    fig, ax = plt.subplots(figsize=(17, 8.5), dpi=110)
    ext = (x0 - res / 2, x0 + (g.shape[0] - 0.5) * res, y0 - res / 2, y0 + (g.shape[1] - 0.5) * res)
    ax.imshow(np.clip(g.T, -0.2, 1.2), origin="lower", extent=ext, cmap="YlOrBr", vmin=-0.4, vmax=1.6, interpolation="nearest")
    for b in solids:
        ax.add_patch(Polygon(footprint(b), closed=True, fc="#8c6d46", ec="#5a4026", lw=0.4, alpha=0.8))
    for b in walls:
        ax.add_patch(Polygon(footprint(b), closed=True, fc="#3b3b3b", ec="#222", lw=0.3, alpha=0.85))
    wp = route["waypoints"]
    ax.plot([w["x"] for w in wp], [w["y"] for w in wp], ":", color="#1f77b4", lw=1.2, label="eval route (official)")
    sh = None
    try:
        sj = json.load(open(a.scene))
        sh = [t["shift"] for t in sj["tiles"] if t["course"] in ("apparatus:ours_v4", "apparatus:ours_v3", "apparatus:ours_v2")][0]
        for s in sj.get("spawns", []):
            if s["name"].startswith("nist"):
                x, y, yaw = s["x"] - sh[0], s["y"] - sh[1], math.radians(s["yaw_deg"])
                ax.plot(x, y, "s", color="#2ca02c", ms=7)
                ax.arrow(x, y, 0.45 * math.cos(yaw), 0.45 * math.sin(yaw), color="#2ca02c", width=0.02, head_width=0.12)
                ax.annotate(s["name"], (x, y), (4, -12), textcoords="offset points", fontsize=8, color="#1b6e1b")
    except (OSError, IndexError, KeyError):
        pass
    for i, c in enumerate(cams["cams"], 1):
        col = "#d62728"
        ax.plot(c["x"], c["y"], "o", ms=13, mfc="white" if c.get("placeholder") else col, mec=col, mew=2.5)
        ax.annotate("%d" % i, (c["x"], c["y"]), ha="center", va="center", fontsize=8, fontweight="bold", color=col)
        ax.annotate("%s\n(%.1f, %.1f), eye %.1f m" % (c["name"], c["x"], c["y"], c.get("h", 1.6)), (c["x"], c["y"]), (10, 8),
                    textcoords="offset points", fontsize=7.5, color=col)
    ax.plot(0, 0, "k+", ms=16, mew=2)
    ax.annotate("origin (0, 0)", (0, 0), (-70, -16), textcoords="offset points", fontsize=9)
    ax.annotate("", (1.5, -2.6), (0, -2.6), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(1.6, -2.6, "+x", va="center", fontsize=11, fontweight="bold")
    ax.annotate("", (-2.6, 1.5), (-2.6, 0), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(-2.6, 1.6, "+y", ha="center", fontsize=11, fontweight="bold")
    ax.text(1.25, -0.5, "START END (start area, door at x 2.5)", fontsize=8, ha="center")
    ax.text(9.1, -0.5, "stairs", fontsize=8, ha="center")
    ax.text(10.5, 2.75, "landing end", fontsize=8, ha="center")
    ax.set_xlim(-3.5, 14.0)
    ax.set_ylim(-3.2, 5.6)
    ax.set_xticks(np.arange(-3, 15, 1.0))
    ax.set_yticks(np.arange(-3, 6, 1.0))
    ax.grid(True, color="#4477aa", lw=0.6, alpha=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m): along the apparatus, from the start end")
    ax.set_ylabel("y (m): across (0 = front side)")
    ax.set_title("Official (NIST) apparatus, top view, apparatus frame (deck x 0..10.97, y 0..2.44, deck top z = 0, floor -0.14 m). "
                 "Red = spectator cameras (hollow = placeholder), green = spawns" + ("; world = frame + (%.3f, %.3f)" % (sh[0], sh[1]) if sh else ""),
                 fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
