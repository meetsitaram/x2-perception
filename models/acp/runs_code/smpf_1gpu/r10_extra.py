"""smpf r10 (2026-12-02): extra window numbers on the CURRENT restart segment (same segment rule as seg_report.py).
python3 r10_extra.py RUN IT_FROM IT_END -> one JSON line: action_std mean / max, KEY instability per handed walk (as ops/tb/key_metrics.py:
walk-weighted from the cumulative pool/walks and pool/instability_mean), strikes per crossing (mean of zone/strikes_per_crossing rows),
cross_step_p90 (mean of pq3/cross_step_p90 rows), giant share of 4x4 walks (walks.jsonl rows with parts.cross > 0 and giant > 0)."""
import json
import sys

run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def seg(path):
    rows, last, start = [], None, 0
    for l in open(path, errors="ignore"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        it = r.get("it")
        if last is not None and it is not None and it < last:
            start = len(rows)
        rows.append(r)
        if it is not None:
            last = it
    return rows[start:]


M = [r for r in seg(run + "/metrics.jsonl") if a <= r.get("it", -1) < b]
def col(k):
    return [r[k] for r in M if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
def mean(v):
    return round(sum(v) / len(v), 4) if v else None
std = col("ppo/action_std")
pw = [(r["pool/walks"], r["pool/instability_mean"]) for r in M if "pool/walks" in r and "pool/instability_mean" in r]
inst = None
if len(pw) >= 2 and pw[-1][0] > pw[0][0]:
    inst = round((pw[-1][0] * pw[-1][1] - pw[0][0] * pw[0][1]) / (pw[-1][0] - pw[0][0]), 4)
n4 = g4 = 0
for r in seg(run + "/walks.jsonl"):
    if a <= r.get("it", -1) < b and (r.get("parts", {}).get("cross", 0) or 0) > 0:
        n4 += 1; g4 += (r.get("giant", 0) or 0) > 0
print(json.dumps(dict(it_from=a, it_to=b, rows=len(M), action_std_mean=mean(std), action_std_max=round(max(std), 4) if std else None,
                      key_instability=inst, strikes_per_crossing=mean(col("zone/strikes_per_crossing")),
                      cross_step_p90=mean(col("pq3/cross_step_p90")), walks_4x4=n4, giant_share_4x4=round(g4 / max(n4, 1), 4),
                      kl_mean=mean(col("ppo/kl")), lr_last=(col("ppo/lr") or [None])[-1])))
