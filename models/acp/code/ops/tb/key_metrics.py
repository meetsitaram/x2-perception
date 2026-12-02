"""Desktop helper for ops/tb (2026-12-01): the user's key ACP metrics as a TensorBoard run, from a run's metrics.jsonl: obstacle
contacts / quality / instability per walk handed from the tracker to the planner pool (windowed per 25 iterations; the run logs only
process-cumulative means), robots in total, route-batch index, and archive changes per 250-iteration rotation.
  python ops/tb/key_metrics.py METRICS.jsonl OUT_TB_DIR    (re-run any time; already written points are skipped)
2026-12-02: one sub-run per trainer process (OUT_TB_DIR/seg<k>_from_<it>, ops/tb/seg.py): a restart repeats iterations from its
checkpoint, and the old version skipped the new process's points at iterations the stopped one had already written."""
import json, sys, os
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg import segments
src, out, W = sys.argv[1], sys.argv[2], 25
KEYS = ("it", "envs", "pool/walks", "pool/contacts_mean", "pool/q_mean", "pool/instability_mean", "pool/arch_merged", "pool/arch_replaced",
        "pool/arch_routes", "pool/arch_walks")
os.makedirs(out, exist_ok=True)
mark = os.path.join(out, ".done")
done = set(json.load(open(mark))) if os.path.exists(mark) else set()


def slim(x):
    return {k: x[k] for k in KEYS if k in x} if "pool/walks" in x else None


for sname, r in segments(src, slim):
    w = None
    prev = None
    for x in r:
        if prev is not None and x["pool/walks"] < prev["pool/walks"]:
            prev = None                                   # counters reset inside a segment (should not happen; kept from v1)
        if prev is None:
            prev = x; continue
        if x["it"] - prev["it"] >= W:
            nw = x["pool/walks"] - prev["pool/walks"]
            tag = "%s:%d" % (sname, x["it"])
            if nw > 0 and tag not in done:
                w = w or SummaryWriter(os.path.join(out, sname))
                c = (x["pool/walks"] * x["pool/contacts_mean"] - prev["pool/walks"] * prev["pool/contacts_mean"]) / nw
                q = (x["pool/walks"] * x["pool/q_mean"] - prev["pool/walks"] * prev["pool/q_mean"]) / nw
                s = (x["pool/walks"] * x["pool/instability_mean"] - prev["pool/walks"] * prev["pool/instability_mean"]) / nw
                w.add_scalar("KEY/contacts_per_handed_walk", c, x["it"]); w.add_scalar("KEY/quality_Q_per_handed_walk", q, x["it"])
                w.add_scalar("KEY/instability_per_handed_walk", s, x["it"]); w.add_scalar("KEY/walks_handed_per_25it", nw, x["it"])
                w.add_scalar("KEY/envs_total_all_gpus", x.get("envs", 0), x["it"])
                w.add_scalar("KEY/route_batch_index", x["it"] // 250, x["it"])   # route batch rotates every 250 its: compare within a batch
                done.add(tag)
            prev = x
    # archive changes per route-batch rotation (merged / replaced are cumulative per process and only move at a rotation)
    lastk = None
    for x in r:
        k = (x.get("pool/arch_merged", 0), x.get("pool/arch_replaced", 0))
        tag = "%s:rot%d" % (sname, x["it"])
        if lastk is not None and k != lastk and k[0] >= lastk[0] and tag not in done:
            w = w or SummaryWriter(os.path.join(out, sname))
            w.add_scalar("KEY/archive_walks_merged_at_rotation", k[0] - lastk[0], x["it"])
            w.add_scalar("KEY/archive_walks_replaced_by_better_at_rotation", k[1] - lastk[1], x["it"])
            w.add_scalar("KEY/archive_routes", x.get("pool/arch_routes", 0), x["it"])
            w.add_scalar("KEY/archive_walks", x.get("pool/arch_walks", 0), x["it"])
            done.add(tag)
        lastk = k
    if w is not None:
        w.close()
json.dump(sorted(done), open(mark, "w"))
