"""slab19SD reward table from probe_SD.py output (one or more JSON files). Costs recomputed here for a parameter grid, so the margin /
weights / stall times can be chosen from the same replay. Rows per tag x family:
  landings judged; overhang p50 / p90 cm (toe past the nose > 0); eval-poor landings (raster share < 75 %, analyze.py) and what the term
  charges on them vs on eval-clean landings (mean cost per landing, share of landings charged at all); cost per episode (W x cost);
  edge time before the first step down p50 / max s; stall cost per episode.
    python table_SD.py probe_D.json [probe_P.json ...] [--margin 0.03 --ramp 0.08 --w-over 30 --w-share 30 --t0 1.5 --t1 3.0 --w-stall 20]"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--margin", type=float, default=0.03)
ap.add_argument("--ramp", type=float, default=0.08)
ap.add_argument("--w-over", type=float, default=30.0)
ap.add_argument("--w-share", type=float, default=30.0)
ap.add_argument("--sh-hi", type=float, default=0.75)
ap.add_argument("--sh-lo", type=float, default=0.50)
ap.add_argument("--w-stall", type=float, default=20.0)
ap.add_argument("--fams", default="garage_route,garage_pad,nist_route,nist_pad,block_down")
a = ap.parse_args()
FOOT = 0.235


def oc(ov, dep):
    return np.clip((ov + a.margin) / a.ramp, 0, 1) * (dep >= FOOT + 2 * a.margin - 1e-6)     # roomy treads only (stair_descent.roomy)


def sc(sh):
    return np.clip((a.sh_hi - sh) / (a.sh_hi - a.sh_lo), 0, 1)


D = {}
for f in a.files:
    D.update(json.load(open(f)))
print("margin %.3f ramp %.3f W_over %.0f W_share %.0f share %.2f-%.2f | stall W %.0f /s" % (a.margin, a.ramp, a.w_over, a.w_share, a.sh_lo, a.sh_hi, a.w_stall))
print("| run | family | eps | landings | ov p50 / p90 cm | eval-poor (<75 %) | cost / poor landing | charged poor | cost / clean landing | "
      "charged clean | first step-down landing ov p50 cm | support cost / ep | edge time before step-down p50 / max s | timer max s | stall cost / ep |")
print("|" + "---|" * 15)
for tag, R in D.items():
    for fam in a.fams.split(","):
        rr = [r for r in R if r.get("family") == fam and "error" not in r]
        if not rr:
            continue
        L = [x for r in rr for x in r["landings"]]
        if not L:
            continue
        ov = np.array([x["ov"] for x in L]); sh = np.array([x["sh"] for x in L]); dep = np.array([x["dep"] for x in L])
        evp = np.array([x["ev_share"] < 0.75 for x in L])
        c = a.w_over * oc(ov, dep) + a.w_share * sc(sh)
        fsd = []                                                  # the first landing below the top in each episode
        for r in rr:
            nt = [x for x in r["landings"] if not x["top"]]
            if nt:
                fsd.append(nt[0]["ov"])
        eb = np.array([r["edge_before_fd_s"] for r in rr]); tm = np.array([r["t_max"] for r in rr])
        stall = np.array([r["stall_cost_s"] for r in rr]) * a.w_stall
        cp = c[evp].mean() if evp.any() else float("nan"); cc = c[~evp].mean() if (~evp).any() else float("nan")
        print("| %s | %s | %d | %d | %.1f / %.1f | %d (%.1f %%) | %.1f | %.0f %% | %.2f | %.0f %% | %.1f | %.1f | %.2f / %.2f | %.2f | %.2f |" % (
            tag, fam, len(rr), len(L), 100 * np.median(ov), 100 * np.percentile(ov, 90), evp.sum(), 100 * evp.mean(), cp,
            100 * (c[evp] > 0).mean() if evp.any() else float("nan"), cc, 100 * (c[~evp] > 0).mean() if (~evp).any() else float("nan"),
            100 * np.median(fsd) if fsd else float("nan"), c.sum() / len(rr), np.median(eb), eb.max(), tm.max(), stall.sum() / len(rr)))
