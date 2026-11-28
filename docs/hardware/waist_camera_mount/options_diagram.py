"""Top-view comparison of three ways to hold the waist camera mount on the ring (user, 2026-11-27: "show me renders and visuals on
how they differ"). A horizontal slice through the vent pockets (z = 36 mm), robot frame (x forward, y left), mm. Schematic.
    python options_diagram.py   -> options_diagram.png"""
import math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

R, RIN, A0, A1 = 63.4, 48.4, 24.0, 54.0            # ring radius, pocket floor radius, pocket angles (deg)
HERE = os.path.dirname(os.path.abspath(__file__))


def arc(r, a0, a1, n=40):
    t = np.radians(np.linspace(a0, a1, n)); return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def ring(ax):
    # the shell between and around the pockets, as a band 6 mm thick, with the two pockets cut into it
    outer = np.concatenate([arc(R, -80, -A1), arc(RIN, -A1, -A0), arc(R, -A0, A0), arc(RIN, A0, A1), arc(R, A1, 80)])
    inner = arc(RIN - 8, 80, -80)
    ax.add_patch(Polygon(np.concatenate([outer, inner]), closed=True, fc="#c9ccd3", ec="#555", lw=1))
    for s in (1, -1):
        c = arc((R + RIN) / 2, s * A0, s * A1)[20]
        ax.text(c[0] - 6, c[1], "vent\npocket", fontsize=7, ha="center", va="center", color="#444")
    ax.text(R - 8, 0, "solid\nstrip", fontsize=7, ha="center", va="center", color="#444")
    # the dovetail: the strip's width at the surface vs at the finger tips
    w_s, w_d = 2 * R * math.sin(math.radians(A0)), 2 * 53 * math.sin(math.radians(A0))
    return w_s, w_d


def wedge_poly(r0, r1, a0, a1):
    return np.concatenate([arc(r1, a0, a1), arc(r0, a1, a0)])


def body(ax, col, label=True):
    # camera seat block in front of the strip
    yb = (R + 0.3) * math.sin(math.radians(22.5))
    P = np.array([[R * math.cos(math.radians(22.5)), -yb], [90, -30], [90, 30], [R * math.cos(math.radians(22.5)), yb]])
    th = np.radians(np.linspace(22.5, -22.5, 20))
    P = np.concatenate([np.array([[90, 30], [72, 30], [R + 0.3, yb]]), np.stack([(R + 0.3) * np.cos(th), (R + 0.3) * np.sin(th)], 1), np.array([[72, -30], [90, -30]])])
    ax.add_patch(Polygon(P, closed=True, fc=col, ec="k", lw=1, alpha=0.9))
    ax.add_patch(Polygon([[90, -45], [114, -45], [114, 45], [90, 45]], closed=True, fc="#333", ec="k", lw=1))
    if label: ax.text(102, 0, "D435", color="w", rotation=90, ha="center", va="center", fontsize=8)


def finger(ax, side, col, r_in=53.0, lock=True):
    a0, a1 = (A0 + 0.2, A0 + 4.5)
    s = side
    P = wedge_poly(r_in, R + 1.3, s * a0, s * a1) if s > 0 else wedge_poly(r_in, R + 1.3, s * a1, s * a0)
    ax.add_patch(Polygon(P, closed=True, fc=col, ec="k", lw=1))
    plate = wedge_poly(R + 0.3, R + 14, s * 18.5, s * (A0 + 4.5)) if s > 0 else wedge_poly(R + 0.3, R + 14, s * (A0 + 4.5), s * 18.5)
    ax.add_patch(Polygon(plate, closed=True, fc=col, ec="k", lw=1))


def arrow(ax, p, q, col="#d62728", txt=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=col, lw=2, connectionstyle="arc3,rad=%.2f" % rad))
    if txt: ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 4, txt, color=col, fontsize=7.5, ha="center")


fig, axs = plt.subplots(1, 3, figsize=(16, 6.4))
titles = ["A. Two pieces + 1 screw  (current, to be made strong)", "B. One piece, snap-on (flexing arms)", "C. One piece + strap around the waist"]
notes = ["Body + left finger are one part; the right jaw is a separate\npart pulled in by one M3 screw. Both fingers hook BEHIND the\nstrip's edges: locked, cannot pull off.\n+ firmest hold, prints in PLA, no flexing\n- 2 parts + 1 screw to fit",
         "One part. Fingers are shallower (about 4 mm into each pocket)\nand sit on thin arms that spread about 1.5 mm each side and\nclick over the strip's corners.\n+ one part, no screw, no strap\n- needs PETG / nylon (PLA can crack); weaker hold; arms can creep",
         "One rigid part. Fingers go into both pockets but do not hook\nbehind (straight sides), so it slides straight on; a velcro strap\nor zip tie around the waist ring holds it.\n+ simplest, strongest part\n- a strap around the robot (could rub the waist yaw joint)"]
for k, ax in enumerate(axs):
    w_s, w_d = ring(ax)
    if k == 0:
        body(ax, "#7fb3e6"); finger(ax, +1, "#7fb3e6"); finger(ax, -1, "#f2a65a")
        ax.plot([71, 71], [-37, -23], color="#222", lw=3); ax.text(74, -31, "M3", fontsize=8)
        arrow(ax, (110, -66), (78, -40)); ax.text(96, -72, "fitted last, screwed", color="#d62728", fontsize=7.5)
        ax.text(40, -50, "separate jaw (orange)", color="#c0661f", fontsize=8)
    elif k == 1:
        body(ax, "#8fd19e"); finger(ax, +1, "#8fd19e", r_in=59.5); finger(ax, -1, "#8fd19e", r_in=59.5)
        for s in (1, -1):
            arrow(ax, (82, s * 34), (82, s * 42), txt=None)
        ax.text(80, 50, "arms flex out", color="#d62728", fontsize=8, ha="center")
        arrow(ax, (120, -60), (96, -60), txt="push on")
    else:
        body(ax, "#d9b3e6")
        yl = R * math.sin(math.radians(A0)) + 0.4            # straight fingers just outside the strip's widest point: slide on, no hook
        for s_ in (1, -1):
            ax.add_patch(Polygon([[50, s_ * yl], [65, s_ * yl], [65, s_ * (yl + 4.5)], [50, s_ * (yl + 4.5)]], closed=True, fc="#d9b3e6", ec="k", lw=1))
            plate = wedge_poly(R + 0.3, R + 14, s_ * 18.5, s_ * (A0 + 4.5)) if s_ > 0 else wedge_poly(R + 0.3, R + 14, s_ * (A0 + 4.5), s_ * 18.5)
            ax.add_patch(Polygon(plate, closed=True, fc="#d9b3e6", ec="k", lw=1))
        t = np.radians(np.linspace(-80, 80, 80)); ax.plot((R + 15) * np.cos(t), (R + 15) * np.sin(t), color="#8e44ad", lw=3, ls="--")
        ax.text(10, 82, "strap / zip tie around the ring", color="#8e44ad", fontsize=8)
        arrow(ax, (120, -60), (96, -60), txt="slide on")
    ax.annotate("", xy=(R * math.cos(math.radians(A0)), w_s / 2), xytext=(R * math.cos(math.radians(A0)), -w_s / 2), arrowprops=dict(arrowstyle="<->", color="#555", lw=0.8)) if k == 0 else None
    if k == 0: ax.text(20, 62, "strip %.0f mm at the surface,\n%.0f mm at the finger tips" % (w_s, w_d), fontsize=7, color="#555")
    ax.set_title(titles[k], fontsize=10); ax.set_aspect("equal"); ax.set_xlim(0, 125); ax.set_ylim(-75, 90); ax.axis("off")
    ax.text(2, -74, notes[k], fontsize=7.6, va="bottom", ha="left", family="monospace")
    ax.annotate("forward", xy=(124, 85), xytext=(100, 85), arrowprops=dict(arrowstyle="->"), fontsize=8, va="center")
fig.suptitle("Waist camera mount: three ways to hold it on the ring (top view, slice through the vent pockets; schematic)", fontsize=12)
plt.tight_layout(); fig.savefig(os.path.join(HERE, "options_diagram.png"), dpi=130)
print("options_diagram.png")
