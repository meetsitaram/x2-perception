"""Table for section F from ref_ontop.py output. usage: python3 ref_ontop_table.py <full.json>
Planner shares: A = section E rule (harvest_release 32 % of planner samples in 19 equal sets, other reference sets 54 % by config
weight); B = v5z_nh: harvest removed, the 33 original sets take the whole reference part (86 %) by config weight (assumes the
reference / goal-tile split of A is unchanged; not measured on B's run)."""
import json, sys, collections
import numpy as np

d = json.load(open(sys.argv[1]))
sets = {si: (lab, w, n) for si, lab, w, n in d["sets"]}
W_orig = 0.5                     # sum of the 33 original sets' config weights (1 - 19 x 0.026316); sets without props are not in the json
agg = collections.OrderedDict()
err = 0
for (si, lab, name), o in d["clips"]:
    if "err" in o:
        err += 1
        continue
    a = agg.setdefault(si, collections.Counter(clips=0))
    a["clips"] += 1
    for k in ("td", "on_top", "on_top4", "on_top_blk", "tread", "cross", "cross4", "dur"):
        a[k] += o[k]
    a.setdefault("peak", []).extend(o["peak"]) if False else None
    agg.setdefault(("pk", si), []).extend(o["peak"])
    agg.setdefault(("pk4", si), []).extend(o["peak4"])
print("errors", err)


def q(v, p):
    return "%.3f" % np.percentile(v, p) if v else "-"


rows = []
mixA = collections.Counter(); mixB = collections.Counter()
for si, (lab, w, n) in sets.items():
    a = agg.get(si)
    if a is None:
        continue
    h = lab.startswith("harvest")
    shA = 32.0 / 19 if h else 54.0 * w / W_orig
    shB = 0.0 if h else 86.0 * w / W_orig
    top_sh = a["on_top"] / max(a["on_top"] + a["cross"], 1)
    top4 = a["on_top4"] / max(a["on_top4"] + a["cross4"], 1) if a["on_top4"] + a["cross4"] else float("nan")
    r4 = (a["on_top4"] / a["dur"], a["cross4"] / a["dur"])     # 4x4 events per clip-second
    for mix, sh in ((mixA, shA), (mixB, shB)):
        mix["top4"] += sh * r4[0]; mix["cr4"] += sh * r4[1]
        mix["top"] += sh * a["on_top"] / a["dur"]; mix["cr"] += sh * a["cross"] / a["dur"]
    pk, pk4 = agg[("pk", si)], agg[("pk4", si)]
    rows.append((lab, a["clips"], a["td"], a["tread"], a["on_top"], a["cross"], top_sh, a["on_top4"], a["cross4"], top4,
                 q(pk4, 50), q(pk4, 90), q(pk, 50), q(pk, 90), shA, shB))
print("| set | clips | touchdowns | tread landings | on_top (all obstacles) | cleared crossings | top share | on_top 4x4 | cleared 4x4 | 4x4 top share | 4x4 peak clearance median / p90 (m) | all-obstacle peak median / p90 (m) | planner share A | planner share B |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| %s | %d | %d | %d | %d | %d | %.2f | %d | %d | %s | %s / %s | %s / %s | %.1f %% | %.1f %% |" % (
        r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], "-" if r[9] != r[9] else "%.2f" % r[9], r[10], r[11], r[12], r[13], r[14], r[15]))
for nm, m in (("A", mixA), ("B", mixB)):
    print("mix %s: 4x4 events per planner-sample-second %.4f, top share %.3f; all obstacles %.4f, top share %.3f" % (
        nm, (m["top4"] + m["cr4"]) / 100, m["top4"] / max(m["top4"] + m["cr4"], 1e-9), (m["top"] + m["cr"]) / 100, m["top"] / max(m["top"] + m["cr"], 1e-9)))
