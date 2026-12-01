"""The 8-pair eval data (raw/<pair>_w<k>.npz, beam frame) in the approach style of sim_drive_beams10_20261130/plot_approach.py
(user, 2026-11-30): one figure per pair, 10 walks as 2 x 5 panels; BLUE solid = lead foot (crosses first), ORANGE dashed = trail;
window from both feet standing 15+ cm short of the face until both stand beyond it; bars = where each foot stood; red X = face
contact. Same tracked point as before (front sole point), unequal axes: the known v1 limits (docs/FINDINGS.md 2026-11-30).
    python plot_approach_pairs.py OUT_DIR PAIR [PAIR ...]"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swing_plot import FEAT  # noqa: E402

HW, TOP = 0.0445, 0.089
FACE = -HW


def debounce(c, n=8):
    c = c.copy()
    for i in range(1, len(c)):
        if c[i] != c[i - 1] and not np.all(c[i:i + n] == c[i]):
            c[i] = c[i - 1]
    return c


def panel(ax, z):
    toe, heel = z["toe"], z["heel"]
    face = z["contact_face"]
    down = np.stack([debounce(z["contact_floor"][:, f]) for f in (0, 1)], 1)
    past = down & (heel[..., 0] > HW)
    both = np.where(past[:, 0] & past[:, 1])[0]
    if not len(both):
        ax.set_title("did not cross", fontsize=9)
        return None
    t_end = both[0]
    near = face & (np.abs(toe[..., 0] - FACE) < 0.2)
    reach = [n for n in range(t_end) if near[n].any() or (toe[n, :, 0] > FACE).any()]
    n_first = reach[0] if reach else t_end
    ok = np.where(down[:n_first, 0] & down[:n_first, 1] & (toe[:n_first, 0, 0] < FACE - 0.15) & (toe[:n_first, 1, 0] < FACE - 0.15))[0]
    n0 = ok[-1] if len(ok) else max(n_first - 400, 0)
    w = slice(n0, t_end + 1)
    tx = [np.argmax(toe[w, f, 0] > HW) if (toe[w, f, 0] > HW).any() else 10 ** 9 for f in (0, 1)]
    lead = 0 if tx[0] <= tx[1] else 1
    lands = []
    for f in (0, 1):
        dn = down[:, f]
        for n in np.where(dn[1:] & ~dn[:-1])[0] + 1:
            if n < t_end and FACE - 1.2 < toe[n, f, 0] < FACE:
                lands.append((n, f))
    n_last, f_last = max(lands) if lands else (n0, lead)
    hits = []
    for f in (lead, 1 - lead):
        col, ls, nm = ("C0", "-", "lead") if f == lead else ("C1", "--", "trail")
        ax.plot(toe[w, f, 0], toe[w, f, 2], ls, color=col, lw=1.8, label="%s foot (%s)" % (nm, "left" if f == 0 else "right"))
        h = np.where(near[w][:, f])[0]
        hits.append(len(h) > 0)
        if len(h):
            ax.plot(toe[w, f, 0][h], toe[w, f, 2][h], "x", color="red", ms=7, mew=2)
        st = np.where(down[w][:, f])[0]
        if len(st):
            for s in np.split(st, np.where(np.diff(st) > 1)[0] + 1):
                ax.plot([heel[w, f, 0][s[0]], toe[w, f, 0][s[0]]], [-0.006 - 0.006 * f] * 2, color=col, lw=5, solid_capstyle="butt")
    ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.8))
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(-0.7, 0.6); ax.set_ylim(-0.02, 0.3); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    gap = FACE - toe[n_last, f_last, 0]
    ax.set_title("lead = %s (blue), trail = %s (orange)\nclosest step %s, toe %.1f cm from face | face hit: lead %s, trail %s" % (
        "LEFT" if lead == 0 else "RIGHT", "RIGHT" if lead == 0 else "LEFT", "L" if f_last == 0 else "R", gap * 100,
        "YES" if hits[0] else "no", "YES" if hits[1] else "no"), fontsize=9)
    return hits, gap


def main():
    od, pairs = sys.argv[1], sys.argv[2:]
    os.makedirs(od, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for p in pairs:
        fig, axs = plt.subplots(2, 5, figsize=(28, 10), sharey=True)
        res = []
        for k in range(10):
            f = os.path.join(here, "raw", "%s_w%d.npz" % (p, k))
            if not os.path.exists(f):
                continue
            r = panel(axs.flat[k], np.load(f, allow_pickle=True))
            axs.flat[k].set_title("walk %d: " % k + axs.flat[k].get_title(), fontsize=9)
            if r:
                res.append(r)
        for ax in axs[1]:
            ax.set_xlabel("distance along the walk from the beam centre (m)")
        for ax in axs[:, 0]:
            ax.set_ylabel("toe height (m)")
        nl = sum(r[0][0] for r in res); nt = sum(r[0][1] for r in res); nc = sum(not r[0][0] and not r[0][1] for r in res)
        fig.suptitle("%s: %s\neval sim (~0.35 m/s), perfect maps, no student, square-on solid 8.9 cm 4x4 | face hits: lead %d/10, trail %d/10, "
                     "neither %d/10 | BLUE solid = lead foot (crosses first), ORANGE dashed = trail; bars = where each foot stood; red X = face "
                     "contact | front sole point, axes not to scale (known limits)" % (p, FEAT.get(p, p), nl, nt, nc), fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(od, "approach_%s.png" % p), dpi=90); plt.close(fig)
        print("%-12s lead hits %d/10  trail hits %d/10  clean %d/10" % (p, nl, nt, nc))


if __name__ == "__main__":
    main()
