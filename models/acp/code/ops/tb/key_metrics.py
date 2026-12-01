"""Desktop helper for ops/tb (2026-12-01): the user's key ACP metrics as a TensorBoard run, from a run's metrics.jsonl: obstacle
contacts / quality / instability per walk handed from the tracker to the planner pool (windowed per 25 iterations; the run logs only
process-cumulative means), robots in total, route-batch index, and archive changes per 250-iteration rotation.
  python ops/tb/key_metrics.py METRICS.jsonl OUT_TB_DIR    (re-run any time; already written points are skipped)"""
import json, sys, os
from torch.utils.tensorboard import SummaryWriter
src, out, W = sys.argv[1], sys.argv[2], 25
r = [json.loads(l) for l in open(src) if l.strip()]
r = [x for x in r if "pool/walks" in x]
done = set()
mark = os.path.join(out, ".done")
if os.path.exists(mark):
    done = set(tuple(d) if isinstance(d, list) else d for d in json.load(open(mark)))
w = SummaryWriter(out)
prev = None
for x in r:
    if prev is not None and x["pool/walks"] < prev["pool/walks"]:
        prev = None                                   # process restart: cumulative counters reset
    if prev is None:
        prev = x; continue
    if x["it"] - prev["it"] >= W:
        nw = x["pool/walks"] - prev["pool/walks"]
        if nw > 0 and x["it"] not in done:
            c = (x["pool/walks"] * x["pool/contacts_mean"] - prev["pool/walks"] * prev["pool/contacts_mean"]) / nw
            q = (x["pool/walks"] * x["pool/q_mean"] - prev["pool/walks"] * prev["pool/q_mean"]) / nw
            s = (x["pool/walks"] * x["pool/instability_mean"] - prev["pool/walks"] * prev["pool/instability_mean"]) / nw
            w.add_scalar("KEY/contacts_per_handed_walk", c, x["it"]); w.add_scalar("KEY/quality_Q_per_handed_walk", q, x["it"])
            w.add_scalar("KEY/instability_per_handed_walk", s, x["it"]); w.add_scalar("KEY/walks_handed_per_25it", nw, x["it"])
            w.add_scalar("KEY/envs_total_all_gpus", x.get("envs", 0), x["it"])
            w.add_scalar("KEY/route_batch_index", x["it"] // 250, x["it"])   # route batch rotates every 250 its: compare within a batch
            done.add(x["it"])
        prev = x
# archive changes per route-batch rotation (merged / replaced are cumulative per process and only move at a rotation)
lastk = None
for x in r:
    k = (x.get("pool/arch_merged", 0), x.get("pool/arch_replaced", 0))
    if lastk is not None and k != lastk and k[0] >= lastk[0] and ("rot", x["it"]) not in done:
        w2 = SummaryWriter(out)
        w2.add_scalar("KEY/archive_walks_merged_at_rotation", k[0] - lastk[0], x["it"])
        w2.add_scalar("KEY/archive_walks_replaced_by_better_at_rotation", k[1] - lastk[1], x["it"])
        w2.add_scalar("KEY/archive_routes", x.get("pool/arch_routes", 0), x["it"])
        w2.add_scalar("KEY/archive_walks", x.get("pool/arch_walks", 0), x["it"])
        w2.close(); done.add(("rot", x["it"]))
    lastk = k
w.close(); json.dump(sorted([list(d) if isinstance(d, tuple) else d for d in done], key=str), open(mark, "w"))
