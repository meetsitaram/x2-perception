"""Stairs-down landing positions in the deploy sim (stairs2, true geometry): heel from the lower tread's riser, toe to its nosing."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.style.use("dark_background")
D = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(D, "descent_landings_sim.json")))
its = ["023250", "024750", "026500", "026750"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
for k, it in enumerate(its):
    r = [x for x in d[it] if x["level"] >= 1]
    hf = np.array([x["heel_from_riser"] for x in r]); tn = np.array([x["toe_to_nose"] for x in r])
    j = np.random.default_rng(k).uniform(-0.12, 0.12, len(r))
    ax[0].scatter(k - 0.18 + j, hf, s=14, c="#5aa9e6", label="heel from riser" if k == 0 else None)
    ax[0].scatter(k + 0.18 + j, tn, s=14, c="#f4a261", label="toe to nosing (neg = overhang)" if k == 0 else None)
    ax[0].plot([k - 0.32, k - 0.04], [np.median(hf)] * 2, c="w", lw=2); ax[0].plot([k + 0.04, k + 0.32], [np.median(tn)] * 2, c="w", lw=2)
    # sketch: median foot on a 30 cm tread
    y = -k * 0.25
    ax[1].plot([0, 0, 30, 30], [y + 0.12, y, y, y - 0.12], c="#999", lw=1.5)
    h0 = np.median(hf); ax[1].plot([h0, h0 + 24.4], [y + 0.04] * 2, c="#5aa9e6", lw=6, solid_capstyle="butt")
    ax[1].text(-2, y + 0.06, it, ha="right", va="center", fontsize=9)
ax[1].plot([0.5, 24.9], [0.15, 0.15], c="#2a9d48", lw=6, solid_capstyle="butt"); ax[1].text(12.7, 0.185, "wanted: heel at the riser (24.4 cm foot)", ha="center", fontsize=8, color="#2a9d48")
ax[0].axhline(0, c="#666", lw=0.8); ax[0].set_xticks(range(len(its))); ax[0].set_xticklabels(its); ax[0].set_ylabel("cm")
ax[0].set_title("deploy sim stairs2, descending landings (n per ckpt: 20/24/25/6)", fontsize=9); ax[0].legend(fontsize=8, loc="lower left")
ax[1].set_title("median landing, true scale (riser at 0, nosing at 30 cm)", fontsize=9); ax[1].set_yticks([]); ax[1].set_xlim(-12, 50); ax[1].set_ylim(-0.95, 0.24); ax[1].set_xlabel("cm along travel")
fig.suptitle("Stairs down: the landing foot sits ~15 cm from the riser, toe ~9-12 cm past the nosing, since 23,250", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(D, "descent_landing.png"), dpi=110)
