"""Before / after plots of the apparatus tiles' sloped faces: design vs map (old, new) vs physics. python eval/tools/plot_app_slopes.py BUILD_DIR OUT_DIR"""
import json, pathlib, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import slope_check as SK
B, O = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
new, old = {}, {}
SK.app_check(B, dump=new); SK.app_check(B, scan_file=SK.SF + ".prev_20261204", dump=old)
RECT = dict(ext_app_nist=(3.4, 6.4, 0.0, 2.5), ext_app_ours=(3.2, 6.5, 0.0, 2.4))
for fam in new:
    n, o = new[fam], old[fam]; x, y = n["x"], n["y"]; x0, x1, y0, y1 = RECT[fam]
    si = (x >= x0) & (x <= x1); sj = (y >= y0) & (y <= y1); ix = np.ix_(si, sj); ext = [x[si][0], x[si][-1], y[sj][0], y[sj][-1]]
    zs = float(np.median((n["design"] - n["phys"])[n["mask"]])) if n["mask"].any() else 0
    c = lambda a: np.clip(a[ix] - n["design"][ix].min(), -0.05, 0.35)
    fig, ax = plt.subplots(3, 4, figsize=(24, 15))
    cols = [(n["design"], "DESIGN (CAD raster, 4 cm)"), (o["map"], "map BEFORE (planner sees)"), (n["map"], "map AFTER (planner sees)"), (n["phys"], "PHYSICS (raster + box tops)")]
    for k, (a, t) in enumerate(cols):
        ax[0, k].imshow(c(a).T, origin="lower", extent=ext, aspect="equal", vmin=-0.05, vmax=0.35); ax[0, k].set_title(t)
        if k:
            d = np.where(n["design"] - n["design"].min() < 0.45, a - n["design"], 0)[ix]
            ax[1, k].imshow(d.T, origin="lower", extent=ext, aspect="equal", cmap="bwr", vmin=-0.06, vmax=0.06); ax[1, k].set_title("minus design, +-6 cm")
            ax[2, k].imshow(((np.abs(a - n["design"]) > 0.03) & n["mask"])[ix].T, origin="lower", extent=ext, aspect="equal", cmap="gray_r"); ax[2, k].set_title("sloped cells with |diff| > 3 cm")
    ys = y[sj]
    for f, col in [(0.25, "C0"), (0.42, "C1"), (0.78, "C2")]:
        jj = int(f * len(ys))
        ax[1, 0].plot(x[si], c(n["design"])[:, jj], col, label="design y=%.2f" % ys[jj]); ax[1, 0].plot(x[si], c(o["map"])[:, jj], col + "--", label="map before")
        ax[2, 0].plot(x[si], c(n["design"])[:, jj], col, label="design y=%.2f" % ys[jj]); ax[2, 0].plot(x[si], c(n["map"])[:, jj], col + "--", label="map after"); ax[2, 0].plot(x[si], c(n["phys"])[:, jj], col + ":", label="physics")
    ax[1, 0].set_title("profiles along x: design / map BEFORE"); ax[2, 0].set_title("profiles along x: design / map AFTER / physics"); ax[1, 0].legend(fontsize=6); ax[2, 0].legend(fontsize=6)
    fig.suptitle("%s wedge section (course frame)" % fam); fig.tight_layout(); fig.savefig(O / ("wedge_before_after_%s.png" % fam), dpi=60); plt.close(fig)
    # whole tile: where the sloped mask is and where the bad cells are, after
    fig, ax = plt.subplots(1, 3, figsize=(24, 8)); e2 = [x[0], x[-1], y[0], y[-1]]
    ax[0].imshow(np.clip(n["map"] - n["map"].min(), 0, 0.6).T, origin="lower", extent=e2, aspect="equal"); ax[0].set_title("map AFTER (clipped 0.6 m)")
    ax[1].imshow(n["mask"].T, origin="lower", extent=e2, aspect="equal", cmap="gray_r"); ax[1].set_title("sloped walkable cells (checked)")
    bad = (np.abs(n["map"] - n["design"]) > 0.03) & n["mask"]; bo = ((np.abs(o["map"] - o["design"]) > 0.03) | (np.abs(o["map"] - o["phys"]) > 0.03)) & n["mask"]
    ax[2].imshow((bo * 1 + bad * 2).T, origin="lower", extent=e2, aspect="equal", cmap="magma_r"); ax[2].set_title("bad cells: before (light) %d, after (dark) %d" % (bo.sum(), bad.sum()))
    fig.tight_layout(); fig.savefig(O / ("tile_bad_cells_%s.png" % fam), dpi=60); plt.close(fig)
    I, J = np.nonzero(bad)
    print(fam, "after bad:", [(round(float(x[i]), 2), round(float(y[j]), 2), round(float(n["map"][i, j] - n["design"][i, j]), 3)) for i, j in zip(I, J)])
    dl = o["map"] - n["map"]; big = dl > 0.3
    print(fam, "map cells lowered > 0.3 m:", int(big.sum()), "of them design within 5 cm of new map:", int((np.abs(n["map"] - n["design"])[big] < 0.05).sum()),
          "| cells where new map < design - 0.3:", int(((n["design"] - n["map"]) > 0.3).sum()), "old:", int(((o["design"] - o["map"]) > 0.3).sum()))
