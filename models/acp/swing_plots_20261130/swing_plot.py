"""Side-view plots of the crossing swings recorded by swing_rec.py (square-on solid 8.9 cm 4x4, perfect maps, no student).

    python3 models/acp/swing_plot.py <raw dir> <out dir> <name> ...      (reads raw/<name>_w<k>.npz from swing_rec.py)
Per pair: each walk's leading-foot crossing swing (lift-off to touch-down) as a line (leading foot only), lift-off points
marked, a red X at every 4x4 strike contact (the eval's foot_side events). Title: clean n/10 (eval rule), lift-off toe-to-face p50,
toe over the top at the face line p50. Plus an overlay of the pairs' median leading-foot curves.
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BX, HW, TOP = 0.0, 0.0445, 0.089           # the raw files are in the beam frame (x from the beam centre)
FACE = -HW


# what each pair has (user, 2026-11-30: "instead of labelling s3xxxx, mention what feature it has"). All overnight pairs: buffer zone +
# strike/trip penalty + strike bump, from s3_v6 34,500, scored at 35,500.
FEAT = {"release": "robot's pair today: no bump penalties (release s3_v2 23,000)",
        "s3_v6z4": "zone + strike penalty + strike bump; no late maps",
        "s3_z4_dp1": "+ late maps, strike bump from stage 1",
        "s3_z4_ds1": "+ late maps, second seed, later copy of strike penalty x2",
        "s3_z4_ds8": "+ late maps, strike penalty x2",
        "s3_z4_dw8": "+ late maps, zone weight x2",
        "s3_z4_d85": "+ late maps, 85 % 4x4 tiles (later zone sizes x2)",
        "s3_z4_dsz2": "+ late maps, zone growth x2 (later zone weight x2 + early bump)"}

def ground(xr):
    return np.where(np.abs(xr) <= HW, TOP, 0.0)


def swings(t, toe, heel, f):
    xr_t, xr_h = toe[:, f, 0] - BX, heel[:, f, 0] - BX
    gap = np.minimum(toe[:, f, 2] - ground(xr_t), heel[:, f, 2] - ground(xr_h))
    contact = gap < 0.006
    # debounce: contact must hold 4 samples (10 ms at 400 Hz)
    c = contact.copy()
    for k in range(1, len(c)):
        if contact[k] != c[k - 1] and not all(contact[k:k + 4] == contact[k]):
            c[k] = c[k - 1]
    out, k = [], 0
    while k < len(c):
        if not c[k]:
            j = k
            while j < len(c) and not c[j]:
                j += 1
            if t[min(j, len(t) - 1)] - t[k] > 0.1:
                out.append((max(k - 1, 0), min(j, len(t) - 1)))
            k = j
        else:
            k += 1
    return out, xr_t


def crossing(t, toe, heel, f):
    sw, xr = swings(t, toe, heel, f)
    for a, b in sw:
        if xr[a] < FACE and xr[b] > FACE:
            return a, b
    return None


def main():
    rd, od, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(od, exist_ok=True)
    fig, axs = plt.subplots(2, 4, figsize=(22, 9), sharex=True, sharey=True)
    medians, summary = {}, []
    grid = np.linspace(-0.45, 0.45, 181)
    for ax, n in zip(axs.ravel(), names):
        files = sorted(glob.glob(os.path.join(rd, n + "_w*.npz")), key=lambda f: int(f.rsplit("_w", 1)[1][:-4]))
        res = {}
        lifts, overs, lead_curves, n_strike = [], [], [], 0
        for w in files:
            z = np.load(w); t, toe, heel = z["t"], z["toe"], z["heel"]; seed = str(int(z["seed"]))
            res[seed] = json.loads(str(z["outcome"])); ev = json.loads(str(z["events"]))
            cr = [(f, crossing(t, toe, heel, f)) for f in (0, 1)]
            cr = [(f, c) for f, c in cr if c is not None]
            cr.sort(key=lambda fc: fc[1][0])
            lead_side = ("left", "right")[cr[0][0]] if cr else None
            for rank, (f, (a, b)) in enumerate(cr[:1]):          # the leading foot only (user, 2026-11-30); both feet stay in the raw files
                xr, zz = toe[a:b + 1, f, 0] - BX, toe[a:b + 1, f, 2]
                ax.plot(xr, zz, "-" if rank == 0 else "--", lw=1.2 if rank == 0 else 0.9, color="C0" if rank == 0 else "C1", alpha=0.8)
                ax.plot(xr[0], zz[0], "o", ms=4, color="C0" if rank == 0 else "C1")
                lifts.append(FACE - xr[0])
                k = int(np.argmax(xr >= FACE)); overs.append(zz[k] - TOP)
                if rank == 0:
                    ph = np.linspace(0, 1, len(xr)); g_ = np.linspace(0, 1, 101)      # median over swing phase (x is not monotonic)
                    lead_curves.append(np.stack((np.interp(g_, ph, xr), np.interp(g_, ph, zz))))
            for e in ev:
                if e["seed"] == seed and e["kind"] == "foot_side" and e.get("class") == "4x4" and e.get("side") == lead_side:
                    ax.plot(float(e["x"]) - float(z["beam_x_world"]), float(e["z"]), "x", color="red", ms=9, mew=2); n_strike += 1
        clean = sum(1 for r in res.values() if r.get("clean"))
        ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.8))
        ax.axhline(0, color="k", lw=0.5)
        p50 = lambda v: np.nanmedian(v) * 100 if len(v) else float("nan")
        ax.set_title("%s\nclean %d/%d | lead foot: lift-off %.1f cm before face, over top %.1f cm (p50) | strikes %d" % (
            n, clean, len(res), p50(lifts), p50(overs), n_strike), fontsize=9)
        ax.text(0.5, -0.13 if ax in axs[0] else -0.24, FEAT.get(n, n), transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="navy", wrap=True)
        ax.grid(alpha=0.3)
        if lead_curves:
            medians[n] = np.median(np.array(lead_curves), axis=0)
        summary.append((n, clean, len(res), p50(lifts), p50(overs), n_strike, len(lifts)))
    for ax in axs[1]:
        ax.set_xlabel("distance along the walk from the beam centre (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("toe tip height (m)")
    axs[0, 0].set_xlim(-0.45, 0.45); axs[0, 0].set_ylim(-0.01, 0.32)
    fig.suptitle("Crossing swings over a square-on solid 8.9 cm 4x4 (leading foot's toe tip, side view; dot = lift-off, red X = a strike by the leading foot) - perfect maps, no student", fontsize=11)
    fig.tight_layout(h_pad=3.5); fig.savefig(os.path.join(od, "swings_8pairs.png"), dpi=110)
    plt.figure(figsize=(10, 5)); ax = plt.gca()
    for n, mcur in medians.items():
        ax.plot(mcur[0], mcur[1], label="%s: %s" % (n, FEAT.get(n, n)))
    ax.add_patch(plt.Rectangle((-HW, 0), 2 * HW, TOP, color="saddlebrown", alpha=0.8))
    ax.set_xlim(-0.45, 0.45); ax.set_ylim(-0.01, 0.32); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_xlabel("distance along the walk from the beam centre (m)"); ax.set_ylabel("toe tip height (m)")
    ax.set_title("Median leading-foot toe path over the 4x4 (median over swing phase), 8 pairs - perfect maps, no student")
    plt.tight_layout(); plt.savefig(os.path.join(od, "swings_median_overlay.png"), dpi=110)
    for s in summary:
        print("%-12s clean %d/%d  lift-off toe-to-face p50 %.1f cm  toe over top p50 %.1f cm  strikes %d  crossing swings %d" % s)


if __name__ == "__main__":
    main()
