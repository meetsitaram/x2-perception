"""Foot height along the whole 10-4x4 walk (2026-11-30): release (s4x4 run start, 23,250) vs s4x4 26,750 and 28,000.
Lowest sole point of each foot vs the foot's x; brown boxes = the 8.9 cm 4x4s. Shows the shuffle between 4x4s and the huge step over them.
    python plot_shuffle_vs_step.py OUT.png"""
import sys, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.style.use("dark_background")
RUNS = [("release s3_v2 23,000 (s4x4 start, ckpt 23,250)", "023250"), ("s4x4 26,750", "026750"), ("s4x4 28,000", "028000")]
BEAMS = [1.0 + 1.5 * k for k in range(10)]
fig, axs = plt.subplots(len(RUNS), 1, figsize=(22, 9), sharex=True)
for ax, (lab, it) in zip(axs, RUNS):
    z = np.load(os.path.expanduser("~/acp_local_runs/s4x4/scores/%s/walk1/approach_replay.npz" % it))
    tip, low = z["tip"], z["low"]
    for f, c in ((0, "C0"), (1, "C1")):
        ax.plot(tip[:, f, 0], low[:, f] * 100, color=c, lw=1.2, label="%s foot" % ("left" if f == 0 else "right"))
    for bx in BEAMS:
        ax.add_patch(plt.Rectangle((bx - 0.0445, 0), 0.089, 8.9, color="saddlebrown"))
    ap = [low[(tip[:, :, 0].mean(1) > bx - .5) & (tip[:, :, 0].mean(1) < bx + .5)].max() * 100 for bx in BEAMS]
    fl = [low[(tip[:, :, 0].mean(1) > bx + .45) & (tip[:, :, 0].mean(1) < bx + .85)].max() * 100 for bx in BEAMS[:-1]]
    ax.set_title("%s: step over 4x4 peaks at %.0f cm (median), steps between 4x4s peak at %.1f cm" % (lab, np.median(ap), np.median(fl)), fontsize=11)
    ax.set_ylabel("sole lowest point (cm)"); ax.set_ylim(-1, 36); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
axs[-1].set_xlabel("foot position along the course (m); 4x4s every 1.5 m")
fig.suptitle("Deploy sim, perfect maps, 10 solid 8.9 cm 4x4s: the straight-4x4 training shuffles low on the flat and throws one huge step at each 4x4", fontsize=13)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=90)
