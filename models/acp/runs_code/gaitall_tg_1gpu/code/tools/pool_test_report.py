"""Per-rotation summary of a planner-feedback test run (2026-12-01): approach rates, pool admission per rotation (pool/rot_* = deltas of
one rotation, plus direct table counts), and from walks.jsonl the per-route spread of crossing quality across the walks of a route and
the planned vs executed stance gap. CPU only, stdlib + numpy.

    python tools/pool_test_report.py RUN_DIR [ROTATE=250] [IT0=28500]
"""
import json
import sys

import numpy as np


def main():
    run = sys.argv[1]
    rot = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    it0 = int(sys.argv[3]) if len(sys.argv) > 3 else 28500
    M = []
    for line in open(run + "/metrics.jsonl"):
        try:
            M.append(json.loads(line))
        except Exception:
            pass
    out = {"rotations": []}
    keys = ("approach/rate_stance_gap", "approach/rate_face_before_lift", "approach/rate_swing_brush", "approach/crossings",
            "planner/loss_affordance", "planner/loss_occupancy", "goal/success", "goal/success_rate/ext_single_beams", "goal/success_rate/ext_beam_fields")
    for w in range(it0, it0 + 10 * rot, rot):
        rows = [m for m in M if w <= m.get("it", -1) < w + rot]
        if not rows:
            break
        r = {"window": [w, w + rot], "iters": len(rows)}
        for k in keys:
            v = [m[k] for m in rows if k in m]
            if v:
                r[k.split("/", 1)[-1]] = round(float(np.mean(v)), 4)
        rl = [m for m in rows if any(k.startswith("pool/rot_") for k in m)]
        if rl:
            r["pool_rot_last"] = {k[9:]: v for k, v in rl[-1].items() if k.startswith("pool/rot_")}
        out["rotations"].append(r)
    # rotation merges are logged in train.out as [pool-rot] lines (one per merge)
    try:
        out["pool_rot_lines"] = [l.strip()[11:] for l in open(run + "/train.out") if l.startswith("[pool-rot]")]
    except OSError:
        pass
    W = [json.loads(l) for l in open(run + "/walks.jsonl")]
    by = {}
    for w in W:
        by.setdefault(((w["it"] - it0) // rot, w["route"]), []).append(w)
    per_rot = {}
    for (k, route), ws in by.items():
        if len(ws) < 5:
            continue
        P = lambda n: np.array([x["parts"][n] for x in ws], dtype=np.float64)
        nc = P("cross")
        if nc.sum() < 5:
            continue
        g = P("cross_gap") / np.maximum(nc, 1); f = P("cross_face") / np.maximum(nc, 1); c = P("contact") / np.maximum(nc, 1)
        pe_n = P("pe_n"); ex = P("pe_exec_gap"); pl = P("pe_plan_gap")
        q2 = np.array([x["Q2"] for x in ws])
        b = int(np.argmin(q2)); wst = int(np.argmax(q2))
        d = per_rot.setdefault(k, dict(routes=0, walks=0, gap_spread=[], face_spread=[], sev_spread=[], best_exec_minus_plan=[],
                                        all_exec_minus_plan=[], walks_cleaner_than_median=[], best_q2=[], worst_q2=[]))
        d["routes"] += 1; d["walks"] += len(ws)
        d["gap_spread"].append(float(g.max() - g.min())); d["face_spread"].append(float(f.max() - f.min())); d["sev_spread"].append(float(c.max() - c.min()))
        okb = pe_n[b] > 0
        if okb:
            d["best_exec_minus_plan"].append(float((ex[b] - pl[b]) / pe_n[b]))
        ok = pe_n > 0
        if ok.any():
            d["all_exec_minus_plan"].append(float(((ex[ok] - pl[ok]) / pe_n[ok]).mean()))
        d["walks_cleaner_than_median"].append(float((g + f < np.median(g + f)).mean()))
        d["best_q2"].append(float(q2[b])); d["worst_q2"].append(float(q2[wst]))
    out["routes_per_rotation"] = {int(k): {kk: (round(float(np.median(v)), 4) if isinstance(v, list) and v else v) for kk, v in d.items()}
                                  for k, d in sorted(per_rot.items())}
    allw = [w for w in W if w["parts"]["cross"] > 0]
    if allw:
        A = lambda n: np.array([w["parts"][n] for w in allw], dtype=np.float64)
        nc = A("cross")
        out["walks_with_crossings"] = len(allw)
        out["per_crossing"] = dict(stance_gap=round(float(A("cross_gap").sum() / nc.sum()), 4), face_before_lift=round(float(A("cross_face").sum() / nc.sum()), 4),
                                   swing_brush=round(float(A("swing_brush").sum() / nc.sum()), 4), contact_severity=round(float(A("contact").sum() / nc.sum()), 4),
                                   low_clear=round(float(A("cross_clear").sum() / nc.sum()), 4))
        pn = A("pe_n")
        if pn.sum() > 0:
            out["planned_vs_executed"] = dict(crossings=int(pn.sum()), exec_gap_mean=round(float(A("pe_exec_gap").sum() / pn.sum()), 4),
                                              plan_gap_mean=round(float(A("pe_plan_gap").sum() / pn.sum()), 4),
                                              absdiff_mean=round(float(A("pe_absdiff").sum() / pn.sum()), 4))
    json.dump(out, open(run + "/pool_test_report.json", "w"), indent=1)
    print(json.dumps(out)[:6000])


if __name__ == "__main__":
    main()
