"""Overview of every extended_v5 terrain family (2026-11-30): top-down shaded height (height_top), levels 0 / 4 / 9, one variant each;
red title = skipped in the fresh run (user, 2026-11-30). Slopes: one per variant kind.   python tiles_overview.py OUT.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.expanduser("~/Projects/terrain-park/terrains/extended_v5")
FAMS = ["single_beams", "beam_fields", "log_corridors", "beam_pile", "blocks", "gauntlet", "loose_debris", "stepping_stones", "stairs",
        "real_stairs", "nosed_stairs", "wedges", "wedge_field", "slopes", "homes", "street_front", "tight_spots"]
SKIP = {"beam_pile", "gauntlet", "loose_debris", "stepping_stones"}
fams = [f for f in FAMS if os.path.exists(os.path.join(D, f + ".npz"))]
cols = 5
fig, axs = plt.subplots(len(fams), cols, figsize=(3.2 * cols, 3.3 * len(fams)))
plt.style.use("dark_background"); fig.patch.set_facecolor("black")
for r, f in enumerate(fams):
    Z = np.load(os.path.join(D, f + ".npz")); meta = json.load(open(os.path.join(D, f + ".json")))["tiles"]
    lv = np.array([t["level"] for t in meta])
    if f == "slopes":
        kinds = []; picks = []
        for i, t in enumerate(meta):
            if t["level"] == 4 and t["variant_kind"] not in kinds: kinds.append(t["variant_kind"]); picks.append(i)
    else:
        picks = []
        for L in (0, 2, 4, 6, 9):
            i = np.where(lv == L)[0]
            if len(i): picks.append(int(i[0]))
    for c in range(cols):
        ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
        if c >= len(picks): ax.axis("off"); continue
        i = picks[c]; h = Z["height_top"][i]; t = meta[i]
        gy, gx = np.gradient(h); shade = np.clip(0.5 + 6 * (gx - gy), 0, 1)
        ax.imshow(h.T, origin="lower", cmap="terrain", vmin=min(0, h.min()), vmax=max(0.3, h.max()))
        ax.imshow(shade.T, origin="lower", cmap="gray", alpha=0.35)
        lab = "L%d" % t["level"] + (" %s" % t["variant_kind"] if t.get("variant_kind") else "") + "  top %.2f m" % h.max()
        ax.set_title(lab, fontsize=8, color="white")
    axs[r, 0].set_ylabel(f + ("\n(SKIPPED)" if f in SKIP else ""), fontsize=11, color="red" if f in SKIP else "white")
fig.suptitle("extended_v5 terrain families (8 x 8 m tiles, top-down height), red = skipped in the fresh run", fontsize=14, color="white")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=70, facecolor="black")
