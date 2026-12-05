"""Desktop helper for ops/tb (2026-12-01): worst-case (tail) placement metrics and clean-step shares as a TensorBoard run, per
25-iteration window. User: "The 7.4 cm hides a tail near 0 - thats why we should use metrics like p90 or p99". For a distance where
smaller is worse the tail is the LOW percentiles (p10 / p1 of distance = p90 / p99 of closeness).
  python ops/tb/tail_metrics.py METRICS.jsonl WALKS OUT_TB_DIR      (re-run any time; already written windows are skipped)
WALKS = the run's walks.jsonl (one file, ACP_POOL_WALKLOG on a 1-GPU run) -> one sub-run per trainer process (OUT_TB_DIR/seg<k>_from_<it>,
ops/tb/seg.py; 2026-12-02), or a directory of walks_rank*.jsonl (8-GPU runs) -> written straight into OUT_TB_DIR (as before).
From the per-walk log (per-walk sums, so the TAIL percentiles are tails ACROSS walks of each walk's mean - a bad crossing averaged with
good ones in the same walk is hidden):
  TAIL/walk_exec_toe_gap_p1 / p10 / p50, TAIL/walk_plan_toe_gap_p1 / p10 / p50   4x4 toe-to-face (m), walks with crossings
  TAIL/share_walks_low_clearance                                                 walks with >= 1 crossing under 3 cm clearance
  TAIL/share_walks_with_contact                                                  walks with >= 1 obstacle contact
  TAIL/stairs_up_unsafe_share, TAIL/stairs_down_unsafe_share                     executed unsafe landings / landings
  HANDED/q2_p50, q2_p90, share_clean_q2_lt5, contacts_per_walk, low_clearance_crossings_per_walk
  CLEAN/* (2026-12-02, smpf step marks; "4x4 walk" = a walk with at least one face crossing, parts.cross > 0, as clean_report.py):
    zero_contact_share_4x4_walks, contacts_per_4x4_walk, low_clear_per_crossing, toe_on_face_per_crossing, close_stance_per_crossing,
    swing_brush_per_crossing, walks_with_crossings
From metrics.jsonl (per-crossing histograms in training, p10 only):
  TAIL/lift_toe_to_face_p10, TAIL/touch_toe_to_face_p10, TAIL/swing_clearance_p10 (toe height over the top edge; < 0 = toe below the top)
"""
import glob, json, os, sys
import numpy as np
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg import segments

msrc, wsrc, out, W = sys.argv[1], sys.argv[2], sys.argv[3], 25
os.makedirs(out, exist_ok=True)
mark = os.path.join(out, ".done")
done = set(json.load(open(mark))) if os.path.exists(mark) else set()
n = 0


def walk_slim(r):
    it = r.get("it", -1)
    if not isinstance(it, (int, float)) or it < 0:
        return None
    return {"it": int(it), "Q2": r.get("Q2"), "parts": r.get("parts", {})}


if os.path.isdir(wsrc):                                   # 8-GPU runs: walks_rank*.jsonl, one sub-run (the old layout)
    rows = []
    for f in glob.glob(os.path.join(wsrc, "walks_rank*.jsonl")):
        for l in open(f, errors="ignore"):
            try:
                v = walk_slim(json.loads(l))
            except Exception:
                continue
            if v:
                rows.append(v)
    wsegs = [("", rows)]
else:
    wsegs = list(segments(wsrc, walk_slim))


def window_vals(rs):
    P = [r.get("parts", {}) for r in rs]
    ex = np.array([p["pe_exec_toe"] / p["pe_toe_n"] for p in P if p.get("pe_toe_n", 0) > 0])
    pl = np.array([p["pe_plan_toe"] / p["pe_toe_n"] for p in P if p.get("pe_toe_n", 0) > 0])
    vals = {}
    for nm, a in (("exec", ex), ("plan", pl)):
        if len(a) >= 20:
            for q in (1, 10, 50):
                vals["TAIL/walk_%s_toe_gap_p%d" % (nm, q)] = float(np.percentile(a, q))
    cr = [p for p in P if p.get("cross", 0) > 0]
    if cr:
        vals["TAIL/share_walks_low_clearance"] = sum(p.get("cross_clear", 0) > 0 for p in cr) / len(cr)
        nc = sum(p["cross"] for p in cr)
        vals["CLEAN/walks_with_crossings"] = len(cr)
        vals["CLEAN/zero_contact_share_4x4_walks"] = sum((p.get("contact", 0) or 0) == 0 for p in cr) / len(cr)
        vals["CLEAN/contacts_per_4x4_walk"] = float(np.mean([p.get("contact", 0) or 0 for p in cr]))
        for k in ("cross_clear", "cross_face", "cross_gap", "swing_brush"):
            nm = {"cross_clear": "low_clear", "cross_face": "toe_on_face", "cross_gap": "close_stance", "swing_brush": "swing_brush"}[k]
            vals["CLEAN/%s_per_crossing" % nm] = sum(p.get(k, 0) or 0 for p in cr) / nc
    vals["TAIL/share_walks_with_contact"] = sum(p.get("contact", 0) > 0 for p in P) / len(P)
    for side in ("su", "sd"):
        nl = sum(p.get(side + "_n", 0) for p in P)
        if nl > 0:
            vals["TAIL/stairs_%s_unsafe_share" % ("up" if side == "su" else "down")] = sum(p.get(side + "_unsafe_exec", 0) for p in P) / nl
    q2 = np.array([r["Q2"] for r in rs if isinstance(r.get("Q2"), (int, float)) and r["Q2"] == r["Q2"]])   # quality v2 (lower = cleaner)
    if len(q2) >= 20:
        vals["HANDED/q2_p50"] = float(np.percentile(q2, 50)); vals["HANDED/q2_p90"] = float(np.percentile(q2, 90))
        vals["HANDED/share_clean_q2_lt5"] = float((q2 < 5).mean())
    vals["HANDED/contacts_per_walk"] = float(np.mean([p.get("contact", 0) for p in P]))
    vals["HANDED/low_clearance_crossings_per_walk"] = float(np.mean([p.get("cross_clear", 0) for p in P]))
    vals["TAIL/walks_in_window"] = len(rs)
    return vals


writers = {}


def wr(sname):
    if sname not in writers:
        writers[sname] = SummaryWriter(os.path.join(out, sname) if sname else out)
    return writers[sname]


for si, (sname, rows) in enumerate(wsegs):
    walks = {}
    for r in rows:
        walks.setdefault(r["it"] // W * W, []).append(r)
    newest = max(walks) if (walks and si == len(wsegs) - 1) else None     # the live process's newest window may still be filling
    for win in sorted(walks):
        tag = "%sw%d" % (sname + ":" if sname else "", win)
        if win == newest or tag in done:
            continue
        for k, v in window_vals(walks[win]).items():
            wr(sname).add_scalar(k, v, win + W)
        done.add(tag); n += 1

MKEYS = (("zone/lift_toe_to_face_p10", "TAIL/lift_toe_to_face_p10"), ("zone/touch_toe_to_face_p10", "TAIL/touch_toe_to_face_p10"),
         ("zone/margin_toe_p10", "TAIL/swing_clearance_p10"))


def m_slim(d):
    it = d.get("it")
    if it is None or it % W:
        return None
    v = {dst: d[src] for src, dst in MKEYS if src in d}
    if not v:
        return None
    v["it"] = it
    return v


msegs = list(segments(msrc, m_slim)) if not os.path.isdir(wsrc) else [("", [v for _, rs in segments(msrc, m_slim) for v in rs])]
for sname, rows in msegs:
    for d in rows:
        tag = "%sm%d" % (sname + ":" if sname else "", d["it"])
        if tag in done:
            continue
        for k, v in d.items():
            if k != "it":
                wr(sname).add_scalar(k, v, d["it"])
        done.add(tag)
for w in writers.values():
    w.flush(); w.close()
json.dump(sorted(done), open(mark, "w"))
print("tail_metrics: %d new walk windows" % n)
