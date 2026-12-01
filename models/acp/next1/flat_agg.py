"""Aggregate the deploy-sim flat walk / turn test over several walks (2026-11-30 late; the checkpoint-to-checkpoint swing of one walk was
too large to judge on: user-approved recommendation, score 3 walks per test and report means and spread).
    python flat_agg.py <flat dir>      reads <flat dir>/walk*/flat_metrics.json, writes <flat dir>/flat_metrics.json:
every numeric key = the mean over the walks (so next1_summary.py reads means under the old names), plus <key>_sd (population sd),
<key>_min, <key>_max, <key>_walks (the per-walk values); fell = number of walks that fell; n_walks."""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1]
W = []
for p in sorted(glob.glob(os.path.join(D, "walk*", "flat_metrics.json"))):
    try:
        W.append(json.load(open(p)))
    except Exception as e:
        print("skip", p, e)
if not W:
    print("no walks"); sys.exit(1)
out = {"n_walks": len(W)}
keys = []
for w in W:
    keys += [k for k in w if k not in keys]
for k in keys:
    vals = [w.get(k) for w in W]
    num = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if k == "fell":
        out[k] = int(sum(bool(v) for v in vals))
    elif num and len(num) == len([v for v in vals if v is not None]):
        a = np.array(num, float)
        out[k] = round(float(a.mean()), 3)
        out[k + "_sd"] = round(float(a.std()), 3)
        out[k + "_min"], out[k + "_max"] = round(float(a.min()), 3), round(float(a.max()), 3)
        out[k + "_walks"] = [round(float(x), 3) for x in num]
    else:
        out[k + "_walks"] = vals
        out[k] = vals[0]
json.dump(out, open(os.path.join(D, "flat_metrics.json"), "w"), indent=1)
print(json.dumps({k: out.get(k) for k in ("n_walks", "fell", "walk_steady_mps", "walk_steady_mps_sd", "walk_share_03_05", "turnL_rate_rps",
                                          "turnL_rate_rps_sd", "turnR_rate_rps", "turnR_rate_rps_sd")}))
