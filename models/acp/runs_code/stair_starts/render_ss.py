"""Top-down render of the stair-start routes: one panel per family and start level, in the flight frame (x = along the travel
axis from the first nose, y = lateral from the centre line, left of travel positive). Background: the PHYSICS raster + the tile's boxes
+ tile walls of the panel's most used source tile, sampled in that flight's frame (height colour). Overlaid: every start of the panel in
its own flight frame (foot box 0.30 x 0.45 m along the spawn yaw, an arrow for the heading) and its route to the third waypoint;
dashed: the flight's hw edges; red ticks: noses.

    python render_ss.py DATA_CFG SS_ROUTES.json OUT_DIR
writes OUT_DIR/panels.pkl (node, numpy only); then  python render_ss.py plot panels.pkl OUT_DIR  (matplotlib) writes <family>.png, stair_starts_all.png
"""
import collections
import json
import math
import os
import sys

import pickle
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAMS = ["garage_up", "garage_down", "nist_stairs", "slab19_stairs", "slab19_stairs_down"]
LN = {0: "base: centred, square", 1: "+1: 0.50-0.65 hw or <=12 deg", 2: "+2: 0.65-0.80 hw or <=23 deg", 3: "+3: side + angle + nudge"}


def frame(t):
    f = t["info"]["flight"]; u = np.array(f["u"]) * (1 if t["info"]["ss_dir"] == "up" else -1); c = np.array(f["c"])
    s_first = f["s0"] if t["info"]["ss_dir"] == "up" else f["s1"]
    o = c + s_first * np.array(f["u"])
    n = np.array([-u[1], u[0]])
    return o, u, n


def to_l(P, o, u, n):
    P = np.atleast_2d(P) - o
    return np.stack((P @ u, P @ n), -1)


def compute(cfg, ssf, out):
    import stair_align as SA
    from build_stair_starts import Raster
    os.makedirs(out, exist_ok=True)
    c = json.load(open(cfg)); gt = json.load(open(c["goal_tiles"]["file"])); tw = gt.get("tile_walls") or {}
    src = {t["name"]: t for t in gt["tiles"]}
    phys = Raster(c["hmap_phys"])
    ss = json.load(open(ssf))["tiles"]
    by = collections.defaultdict(list)
    for t in ss:
        by[(t["family"], t["info"]["start_level"])].append(t)
    panels = {}
    for fam in FAMS:
        for L in range(4):
            T = by.get((fam, L), [])
            if not T:
                continue
            rep = collections.Counter(t["info"]["ss_source"] for t in T).most_common(1)[0][0]
            t0 = next(t for t in T if t["info"]["ss_source"] == rep); s0 = src[rep]
            o, u, n = frame(t0)
            f = t0["info"]["flight"]; ln = abs(f["s1"] - f["s0"])
            xs = np.arange(-1.4, ln + 1.0, 0.02); ys = np.arange(-f["hw"] - 0.6, f["hw"] + 0.6, 0.02)
            X, Y = np.meshgrid(xs, ys, indexing="xy")
            Wp = o[None, None] + X[..., None] * u + Y[..., None] * n
            W = tw.get((s0.get("info") or {}).get("tile_id"))
            lo_, hi_ = Wp.reshape(-1, 2).min(0) - 0.1, Wp.reshape(-1, 2).max(0) + 0.1
            hp = SA._patch(phys, list(s0.get("boxes") or []) + SA._walls_as_boxes(W), lo_, hi_)
            Z = hp(Wp[..., 0].ravel(), Wp[..., 1].ravel()).reshape(X.shape)
            Z = Z - float(t0["spawn"][2])                    # 0 = the start floor
            sg = 1 if t0["info"]["ss_dir"] == "up" else -1
            nx = [(s_ - (f["s0"] if sg > 0 else f["s1"])) * sg for s_ in (f["noses"] or [])]
            st = []
            for t in T:
                o2, u2, n2 = frame(t)
                sp = np.array(t["spawn"][:2]); yw = t["spawn"][3]
                e = np.array([math.cos(yw), math.sin(yw)]); e2 = np.array([-e[1], e[0]])
                box = np.array([sp + a * e2 + b * e for a, b in ((-0.15, -0.20), (0.15, -0.20), (0.15, 0.25), (-0.15, 0.25), (-0.15, -0.20))])
                p = to_l(sp, o2, u2, n2)[0]; h = to_l(sp + 0.35 * e, o2, u2, n2)[0] - p
                R = to_l(np.array([sp] + [w[:2] for w in t["route"][:3]]), o2, u2, n2)
                st.append((to_l(box, o2, u2, n2), p, h, R))
            panels[(fam, L)] = dict(Z=Z.astype(np.float32), ext=(xs[0], xs[-1], ys[0], ys[-1]), hw=f["hw"], nx=nx, st=st, rep=rep)
    pickle.dump(panels, open(os.path.join(out, "panels.pkl"), "wb"))
    print("PANELS_OK", len(panels))


def plot(pk, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = pickle.load(open(pk, "rb"))
    fig_all, ax_all = plt.subplots(len(FAMS), 4, figsize=(22, 4.2 * len(FAMS)))
    for fi, fam in enumerate(FAMS):
        fig, axs = plt.subplots(1, 4, figsize=(22, 5.0))
        for L in range(4):
            P = panels.get((fam, L))
            for ax in (axs[L], ax_all[fi, L]):
                if P is None:
                    ax.set_title(f"{fam} L{L}: none"); continue
                ax.imshow(P["Z"], origin="lower", extent=P["ext"], cmap="terrain", vmin=-1.8, vmax=1.8)
                for yy in (-P["hw"], P["hw"]):
                    ax.axhline(yy, color="k", ls="--", lw=0.8)
                ax.axhline(0, color="gray", ls=":", lw=0.8)
                for xx in P["nx"]:
                    ax.plot([xx, xx], [-P["hw"], P["hw"]], color="r", lw=0.6)
                for B, p, h, R in P["st"]:
                    ax.plot(B[:, 0], B[:, 1], color="m", lw=0.7)
                    ax.arrow(p[0], p[1], h[0], h[1], head_width=0.05, color="b", lw=0.8)
                    ax.plot(R[:, 0], R[:, 1], color="w", lw=0.6, alpha=0.8)
                ax.set_xlim(P["ext"][0], P["ext"][1]); ax.set_ylim(P["ext"][2], P["ext"][3]); ax.set_aspect("equal")
                ax.set_title(f"{fam} L{L} ({len(P['st'])}): {LN[L]}", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"{fam}.png"), dpi=90); plt.close(fig)
    fig_all.tight_layout(); fig_all.savefig(os.path.join(out, "stair_starts_all.png"), dpi=70)
    print("RENDER_OK", out)


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot(sys.argv[2], sys.argv[3])
    else:
        compute(*sys.argv[1:4])
