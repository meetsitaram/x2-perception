"""smpf checkpoint report (2026-12-02): the plan's section-4 metrics averaged over a 500-iteration window [it-500, it), CPU only.
  python ckpt_report.py METRICS.jsonl WALKS.jsonl IT        -> one JSON line
From walks.jsonl (per handed walk, as ops/tb/tail_metrics.py): planned / executed toe-to-face p10 across walks, contacts per walk, stairs
down / up unsafe share. From metrics.jsonl (mean of the per-iteration rows in the window): toe on the face before lift-off
(approach/rate_face_before_lift), swing clearance p10 (zone/margin_toe_p10), success overall and per goal family, and the last pq3 bin values.
"""
import json
import sys

import numpy as np

msrc, wsrc, IT = sys.argv[1], sys.argv[2], int(sys.argv[3])
lo = IT - 500
FAMS = ("stairs_up", "stairs_down", "ext_single_beams", "ext_beam_fields", "ext_stairs", "ext_nosed_stairs", "ext_real_stairs")
rows = []
for l in open(msrc, errors="ignore"):
    try:
        d = json.loads(l)
    except Exception:
        continue
    if lo <= d.get("it", -1) < IT:
        rows.append(d)
out = {"it": IT, "iters": len(rows)}


def mean(k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return round(float(np.mean(v)), 4) if v else None


out["success"] = mean("goal/success")
for f in FAMS:
    out["succ_" + f] = mean("goal/success_rate/" + f)
out["toe_on_face"] = mean("approach/rate_face_before_lift")
out["clear_p10"] = mean("zone/margin_toe_p10")
if rows:
    last = rows[-1]
    for b in ("0_2", "2_4", "4_7", "7_10", "10_15", "15_20", "20p"):
        out["w0_" + b] = last.get("pq3/w0_bin_" + b)
        out["bad_" + b] = last.get("pq3/bad_bin_" + b)
    out["tgt_w0"] = last.get("pq3/tgt_w0_share")
P = []
for l in open(wsrc, errors="ignore"):
    try:
        r = json.loads(l)
    except Exception:
        continue
    if lo <= int(r.get("it", -1)) < IT:
        P.append(r.get("parts", {}))
out["walks"] = len(P)
if P:
    pl = np.array([p["pe_plan_toe"] / p["pe_toe_n"] for p in P if p.get("pe_toe_n", 0) > 0])
    ex = np.array([p["pe_exec_toe"] / p["pe_toe_n"] for p in P if p.get("pe_toe_n", 0) > 0])
    if len(pl) >= 20:
        out["plan_toe_p10"] = round(float(np.percentile(pl, 10)), 4)
        out["exec_toe_p10"] = round(float(np.percentile(ex, 10)), 4)
    out["contacts_per_walk"] = round(float(np.mean([p.get("contact", 0) for p in P])), 3)
    for side, nm in (("sd", "down"), ("su", "up")):
        nl = sum(p.get(side + "_n", 0) for p in P)
        if nl:
            out["stairs_%s_unsafe" % nm] = round(sum(p.get(side + "_unsafe_exec", 0) for p in P) / nl, 4)
print(json.dumps(out))
