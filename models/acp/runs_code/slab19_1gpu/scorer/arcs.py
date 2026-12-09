"""slab19 scorer, stage 3: side-view arc plot (style of docs/media/slab_arc_now_vs_ideal_20261205.png).

Top row: leading toe (collision front, its lowest point) of each run's first step-up; bottom row: heel (collision rear of the sole, its
lowest point) of the first foot to step down the far edge. Single geometry, planner + cleanup mode. Left: this checkpoint; right: the
32,500 baseline. Colour = start distance (all seeds); red x = face / lip contact. Gate zone shaded, band floor top + CLEAR (green),
ceiling top + 0.15 (orange).
    PY arcs.py THIS_arcs.pkl BASE_arcs.pkl OUT.png "this label" "base label" [--gate 0.10 --clear 0.10 --heel-past 0.10 --mode clean]
"""
import argparse
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TOP = 0.19
COL = {"r0.02": "#1b9e77", "r0.05": "#d95f02", "r0.2": "#7570b3", "r0.4": "#e7298a", "r0.7": "#66a61e", "r0.95": "#a6761d"}


def panel(ax, arcs, kind, a, title):
    if kind == "up":
        ax.fill_between([0, 0.6], 0, TOP, color="#d9d9d9", zorder=0)
        ax.plot([-0.9, 0, 0, 0.6], [0, 0, TOP, TOP], color="#1f1f1f", lw=1.5)
        ax.axvspan(-a.gate, 0, color="#fdd49e", alpha=0.35, zorder=0, lw=0)
        ax.set_xlim(-0.9, 0.6)
        ax.set_xlabel("toe front - riser face (m)")
    else:
        ax.fill_between([-0.6, 0], 0, TOP, color="#d9d9d9", zorder=0)
        ax.plot([-0.6, 0, 0, 0.9], [TOP, TOP, 0, 0], color="#1f1f1f", lw=1.5)
        ax.axvspan(-0.03, a.heel_past, color="#fdd49e", alpha=0.35, zorder=0, lw=0)
        ax.set_xlim(-0.6, 0.9)
        ax.set_xlabel("heel rear - far edge (m)")
    ax.axhline(TOP + a.clear, color="#1b9e77", lw=0.9, ls="--")
    ax.axhline(TOP + 0.15, color="#e6550d", lw=0.9, ls=":")
    ax.text(ax.get_xlim()[1] - 0.02, TOP + a.clear + 0.005, "floor top + %.0f cm" % (100 * a.clear), ha="right", fontsize=7, color="#1b9e77")
    ax.text(ax.get_xlim()[1] - 0.02, TOP + 0.155, "ceiling top + 15 cm", ha="right", fontsize=7, color="#e6550d")
    seen = set()
    sel = [c for c in arcs if c["kind"] == kind and c["lead"] and c["geom"] == "single" and c["mode"] == a.mode]
    for c in sorted(sel, key=lambda c: float(c["start"][1:])):
        lab = None if c["start"] in seen else "from rest %s m" % c["start"][1:]
        seen.add(c["start"])
        ax.plot(c["x"], c["z"] + TOP, color=COL.get(c["start"], "#555555"), lw=1.2, alpha=0.8, label=lab)
        if len(c["cx"]):
            ax.plot(c["cx"][:, 0], c["cx"][:, 1] + TOP, "x", color="red", ms=8, mew=2, label="face / lip contact" if "c" not in seen else None)
            seen.add("c")
    ax.set_ylim(-0.03, 0.50)
    ax.set_aspect("equal")
    ax.grid(color="#eeeeee")
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("height (m)")
    if not sel:
        ax.text(0.5, 0.5, "no swings", transform=ax.transAxes, ha="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("this")
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("label")
    ap.add_argument("blabel")
    ap.add_argument("--gate", type=float, default=0.10)
    ap.add_argument("--clear", type=float, default=0.10)
    ap.add_argument("--heel-past", type=float, default=0.10)
    ap.add_argument("--mode", default="clean")
    a = ap.parse_args()
    A, Bs = pickle.load(open(a.this, "rb")), pickle.load(open(a.base, "rb"))
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for j, (arcs, lab) in enumerate(((A, a.label), (Bs, a.blabel))):
        panel(ax[0, j], arcs, "up", a, "%s - step-up, leading toe (gate zone shaded)" % lab)
        panel(ax[1, j], arcs, "down", a, "%s - step-down, heel of the first foot down" % lab)
    ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()
