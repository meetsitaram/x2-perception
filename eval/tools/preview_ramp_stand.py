"""Top-down preview of the ramp-stand stops per family: height map (physics raster + solid tops), routes, stops, the uphill arrow
(white) and the stop's heading (red); a curb behind is an orange square.   python3 eval/tools/preview_ramp_stand.py BUILD_DIR OUT_DIR"""
import collections, json, math, pathlib, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_ramp_stand as RS
B, O = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
G = json.load(open(B / "goal_tiles_v5zb_app_rs.json"))
R = RS.Rast(B / "hmap_ext_v5zb_app_phys_40mm.npz", B / "hmap_ext_v5zb_app_40mm.npz")
new = [t for t in G["tiles"] if t["info"].get("kind") == "ramp_stand"]
fam = collections.defaultdict(lambda: collections.defaultdict(list))
for t in new:
    fam[(t["family"], t["info"]["rs"]["src_family"])][t["info"]["tile_id"]].append(t)
for (fo, fs), tids in fam.items():
    ids = sorted(tids)[:: max(1, len(tids) // 12)][:12]
    n = len(ids); nc = min(4, n); nr = math.ceil(n / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 5.2 * nr), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, tid in zip(axs.ravel(), ids):
        ts = tids[tid]
        R.use_tile(G["tile_walls"].get(tid), overlay=not fs.startswith("ext_app"))       # the surface this tile's routes have
        Pp = np.array([w[:2] for t in ts for w in [t["spawn"]] + t["route"]])
        (i0, j0), (i1, j1) = R.ij(Pp[:, 0].min() - 0.7, Pp[:, 1].min() - 0.7), R.ij(Pp[:, 0].max() + 0.7, Pp[:, 1].max() + 0.7)
        Z = np.minimum(R.P[i0:i1, j0:j1].astype(float), 0.6)
        ext = [R.x0 + R.res * (i0 - .5), R.x0 + R.res * (i1 - .5), R.y0 + R.res * (j0 - .5), R.y0 + R.res * (j1 - .5)]
        ax.imshow(Z.T, origin="lower", extent=ext, cmap="terrain"); ax.axis("on"); ax.set_aspect("equal")
        for t in ts:
            p = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]])
            ax.plot(p[:, 0], p[:, 1], "-", lw=0.7, color="k", alpha=0.6); ax.plot(p[0, 0], p[0, 1], "x", color="k", ms=4)
            rs = t["info"]["rs"]
            for s in rs["stops"]:
                f = R.fit(s[0], s[1], 0.16); w = next(w for w in t["route"] if w[4] > 0.5 and abs(w[0] - s[0]) < 2e-3 and abs(w[1] - s[1]) < 2e-3)
                ax.add_patch(plt.Circle((s[0], s[1]), 0.2, fill=False, color="m", lw=0.8))
                ax.arrow(s[0], s[1], 0.3 * f["up"][0], 0.3 * f["up"][1], color="w", width=0.015, head_width=0.07)
                ax.arrow(s[0], s[1], 0.3 * math.cos(w[3]), 0.3 * math.sin(w[3]), color="r", width=0.012, head_width=0.06)
                if rs["curb_behind"] and rs["curb_behind"][1] > 0:
                    ax.plot(s[0] - rs["curb_behind"][0] * f["up"][0], s[1] - rs["curb_behind"][0] * f["up"][1], "s", color="orange", ms=5)
        sl = [s[2] for t in ts for s in t["info"]["rs"]["stops"]]
        ax.set_title("%s: %d routes, slope %.0f-%.0f deg" % (tid, len(ts), min(sl), max(sl)), fontsize=9)
    fig.suptitle("%s (from %s): stops (magenta 0.2 m disc), uphill (white), heading (red), curb behind (orange)" % (fo, fs))
    fig.tight_layout(); fig.savefig(O / ("stops_%s_from_%s.png" % (fo, fs)), dpi=70); plt.close(fig)
print("DONE")
