"""Summary of one export's deploy-sim scoring (ops/desk_score_export.sh; 2026-11-30, straight-4x4 run): per walk the metrics the
new training features map to, then <out>/summary.json, one row appended to <run>/deploy_scores.jsonl, TensorBoard tags deploy/... at
the export's iteration (<run>/tb), a line in the progress markdown (PROGRESS_MD, default models/acp/straight4x4_progress.md) and
the re-drawn progress plots (models/acp/progress_plots.py <run>).

    python3 models/acp/score_summary.py <out dir> <iteration> <run dir or -> [label]
metrics(walk_dir) is also used by progress_plots.py for the baseline (release pair) and the target (g0.9 beams 2-7).
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grade4x4 as G  # noqa: E402

PROGRESS_MD = os.environ.get("PROGRESS_MD", os.path.join(HERE, "straight4x4_progress.md"))


def _f(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _q(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def metrics(d, beams=None):
    """Per-walk metrics from approach_metrics.json (+ strikes.txt, approach score rows if given)."""
    rows = json.load(open(os.path.join(d, "approach_metrics.json")))
    if beams:
        rows = [r for r in rows if int(r["beam"]) in beams]
    n = max(len(rows), 1)
    g = [G.grade(r) for r in rows]
    m = {"good": sum(x == "GOOD" for x in g), "mixed": sum(x == "MIXED" for x in g), "bad": sum(x == "BAD" for x in g), "beams": len(rows),
         "clean_share": sum(bool(r.get("clean")) for r in rows) / n,
         "approach_mps": _q([_f(r.get("approach_mps")) for r in rows], 50),
         "top_touches_per_beam": sum(bool(r["lead"].get("top_touch")) + bool(r["trail"].get("top_touch")) for r in rows) / n}
    for f in ("lead", "trail"):
        m["face_before_lift_%s" % f] = sum(bool(r[f].get("hit_before_lift")) for r in rows) / n
        m["face_any_%s" % f] = sum(bool(r[f].get("hit_face")) for r in rows) / n          # near face only since 2026-11-30 (v2)
        m["land_short_%s" % f] = sum(bool(r[f].get("land_short")) for r in rows) / n       # far face / far-edge top while coming down
        sg = [_f(r[f].get("stance_gap_cm")) for r in rows]
        m["stance_gap_%s_med" % f], m["stance_gap_%s_p10" % f] = _q(sg, 50), _q(sg, 10)
        m["liftoff_gap_%s_med" % f] = _q([_f(r[f].get("liftoff_gap_cm")) for r in rows], 50)
        m["clearance_%s_med" % f] = _q([_f(r[f].get("clear_cm")) for r in rows], 50)
    sp = os.path.join(d, "strikes.txt")
    if os.path.exists(sp):
        t = open(sp, errors="replace").read()
        m["strikes"] = len(re.findall(r"strike [0-9]", t)); m["holds"] = t.count("HELD")
    return m


def main():
    O, IT, RUN = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    label = sys.argv[4] if len(sys.argv) > 4 else ""
    walks = sorted(glob.glob(os.path.join(O, "walk*")))
    per = {}
    for w in walks:
        if os.path.exists(os.path.join(w, "approach_metrics.json")):
            per[os.path.basename(w)] = metrics(w)
    sc = {}
    try:
        for rd, rows in json.load(open(os.path.join(O, "approach_score.json"))).items():
            sc[os.path.basename(rd.rstrip("/"))] = float(np.mean([r["total"] for r in rows])) if rows else None
    except Exception:
        pass
    for k, v in sc.items():
        if k in per:
            per[k]["approach_score_per_beam"] = v
    keys = sorted({k for v in per.values() for k in v})
    agg = {}
    for k in keys:
        xs = [v[k] for v in per.values() if v.get(k) is not None]
        if xs:
            agg[k] = dict(mean=float(np.mean(xs)), min=float(np.min(xs)), max=float(np.max(xs)))
    tot = {k: int(sum(v.get(k, 0) for v in per.values())) for k in ("good", "mixed", "bad", "beams")}
    out = dict(iteration=IT, label=label, walks=per, agg=agg, totals=tot)
    json.dump(out, open(os.path.join(O, "summary.json"), "w"), indent=1)
    if RUN != "-":
        with open(os.path.join(RUN, "deploy_scores.jsonl"), "a") as f:
            f.write(json.dumps(dict(out, out_dir=O)) + "\n")
        try:
            sys.path.insert(0, os.path.join(HERE, "code"))
            from acp import tblog
            w = tblog.TB(os.path.join(RUN, "tb"))
            s = {"deploy/" + k: v["mean"] for k, v in agg.items()}
            s.update({"deploy/%s_total" % k: v for k, v in tot.items()})
            w.scalars(IT, s); w.close()
        except Exception as e:
            print("tb failed", e)
    a = lambda k, fmt="%.2f": (fmt % agg[k]["mean"]) if k in agg else "-"
    line = ("| %d | %d / %d / %d of %d | %s | %s / %s | %s / %s | %s / %s cm | %s / %s cm | %s cm | %s m/s | %s | %s / %s | %s | %s |" % (
        IT, tot["good"], tot["mixed"], tot["bad"], tot["beams"], a("clean_share"), a("face_before_lift_lead"), a("face_before_lift_trail"),
        a("land_short_lead"), a("land_short_trail"),
        a("stance_gap_lead_med", "%.1f"), a("stance_gap_trail_med", "%.1f"), a("liftoff_gap_lead_med", "%.1f"), a("liftoff_gap_trail_med", "%.1f"),
        a("clearance_lead_med", "%.1f"), a("approach_mps"), a("top_touches_per_beam"), a("strikes", "%.1f"), a("holds", "%.1f"),
        a("approach_score_per_beam", "%+.1f"), label))
    if not os.path.exists(PROGRESS_MD):
        open(PROGRESS_MD, "w").write(
            "# Straight-4x4 run: deploy-sim scoring per export\n\n3 fixed walks over the 10 straight solid 4x4s (pelvis 0.96 / 1.96 / 3.06 m "
            "before the first face, perturbation seeds 11-13), perfect maps, strike perturbation on; grades by models/acp/grade4x4.py; "
            "values are the mean over the 3 walks.\n\n| iteration | good / mixed / bad | clean share | near-face hit before lift lead / trail (per beam) | land short lead / trail (per beam) | "
            "last stance gap lead / trail (median) | lift-off gap lead / trail | clearance lead | approach speed | top touches per beam | "
            "strikes / holds per walk | approach score per beam | label |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    open(PROGRESS_MD, "a").write(line + "\n")
    print(line)
    if RUN != "-":
        subprocess.run([sys.executable, os.path.join(HERE, "progress_plots.py"), RUN], check=False)


if __name__ == "__main__":
    main()
