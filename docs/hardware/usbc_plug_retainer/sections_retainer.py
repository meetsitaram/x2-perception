"""Dimensioned 2D sections of the retainer (clearer than a 3D view): the plate as seen on the camera's end face, and a side cut."""
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
m = trimesh.load("usbc_retainer_camera_frame.stl"); P = json.load(open("usbc_retainer_summary.json"))["params"]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
def plot_sec(a, origin, normal, to2d, color="#333"):
    s = m.section(plane_origin=origin, plane_normal=normal)
    for e in s.discrete:
        e = np.asarray(e); a.fill(*to2d(e), color=color, alpha=0.85)
plot_sec(ax[0], [0, 0, 1.1], [0, 0, 1], lambda e: (e[:, 0], e[:, 1]))
hx = P["HOLE_SPACING"] / 2
for s in (-1, 1):
    ax[0].add_patch(plt.Circle((s * hx, 0), 1.0, color="r", fill=False)); ax[0].add_patch(plt.Circle((s * hx, 0), 1.9, color="r", ls="--", fill=False))
ax[0].add_patch(plt.Rectangle((-4.4, -1.3), 8.8, 2.6, fill=False, ec="b", lw=1.5))
ax[0].add_patch(plt.Rectangle((-P["OVERMOLD_MAX_W"] / 2, -P["OVERMOLD_MAX_T"] / 2), P["OVERMOLD_MAX_W"], P["OVERMOLD_MAX_T"], fill=False, ec="g", ls="--"))
ax[0].set_title("plate on the camera's end face (z = 1.1 mm)\nred: M2 holes and screw heads, blue: USB-C port, green dashed: largest plug body (%.1f x %.1f)" % (P["OVERMOLD_MAX_W"], P["OVERMOLD_MAX_T"]), fontsize=9)
ax[0].set_xlabel("x, mm (along the two holes)"); ax[0].set_ylabel("y, mm (+ towards the mount seat)"); ax[0].set_aspect("equal"); ax[0].grid(alpha=.3)
ax[0].set_xlim(-12, 12); ax[0].set_ylim(-8, 6)
plot_sec(ax[1], [-2.65, 0, 0], [1, 0, 0], lambda e: (e[:, 2], e[:, 1]))
ax[1].add_patch(plt.Rectangle((0.3, -3.25), 18, 6.5, fill=False, ec="g", ls="--")); ax[1].plot([18.3, 32], [0, 0], "c-", lw=4, alpha=.4)
ax[1].axvline(0, color="k", lw=1); ax[1].text(0.2, 4.5, "camera end face", fontsize=8)
ax[1].set_title("side cut through a slot row (x = -2.65): tongue with 4 zip-tie slots, plug body (green) and cable", fontsize=9)
ax[1].set_xlabel("z, mm (out of the camera)"); ax[1].set_ylabel("y, mm"); ax[1].set_aspect("equal"); ax[1].grid(alpha=.3); ax[1].set_xlim(-2, 33); ax[1].set_ylim(-8, 6)
plt.tight_layout(); plt.savefig("usbc_retainer_sections.png", dpi=110)
