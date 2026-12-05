"""One row of the next1 per-checkpoint score (models/acp/code/ops/desk_score_next1.sh): square-on 4x4s (clean share, face hits), angled
4x4s (good / mixed / bad), stairs up (good / mixed / bad) and down (heel gap, rear-foot support, nosing, skips), flat (speed, turn in
place rate and torso tilt), map use (landing change with the obstacle erased). Appends to <run>/next1_scores.jsonl and
<run>/next1_scores.md, TensorBoard <run>/tb deploy_next1/*. Compare with the release row (<run>/scores_release).
    python3 next1_summary.py OUT_DIR ITERATION RUN|- [LABEL]
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    O, IT, RUN = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    label = sys.argv[4] if len(sys.argv) > 4 else ""
    r = dict(iteration=IT, label=label)
    b = jl(os.path.join(O, "beams", "summary.json"))
    if b:
        a = b["agg"]; t = b["totals"]
        r.update(beams_good=t["good"], beams_mixed=t["mixed"], beams_bad=t["bad"], beams_n=t["beams"], beams_clean=round(a["clean_share"]["mean"], 3),
                 beams_face_lift_lead=round(a["face_before_lift_lead"]["mean"], 3), beams_face_lift_trail=round(a["face_before_lift_trail"]["mean"], 3),
                 beams_mps=round(a["approach_mps"]["mean"], 3))
    G = [jl(p) for p in sorted(glob.glob(os.path.join(O, "angled", "walk*", "grades.json")))]
    G = [g for g in G if g]
    if G:
        v = [x for g in G for x in g.values()]
        r.update(angled_good=v.count("GOOD"), angled_mixed=v.count("MIXED"), angled_bad=v.count("BAD"), angled_n=len(v))
    s = jl(os.path.join(O, "stairs", "stairs_summary.json"))
    if s:
        r.update(stairs_up_good=s["totals"]["good"], stairs_up_mixed=s["totals"]["mixed"], stairs_up_bad=s["totals"]["bad"])
    D = [w.get("descent", []) for w in (jl(p) for p in sorted(glob.glob(os.path.join(O, "stairs", "walk*", "stairs_metrics.json")))) if w]
    D = [x for d in D for x in d]
    if D:
        g = np.array([x["heel_gap_cm"] for x in D]); sp = np.array([x["support_cm"] for x in D])
        r.update(down_landings=len(D), down_heel_gap_med=round(float(np.median(g)), 1), down_support_med=round(float(np.median(sp)), 1),
                 down_support_short=round(float((sp < 10).mean()), 3), down_heel_near_riser=round(float(((g >= -1) & (g <= 6)).mean()), 3),
                 down_nosing=int(sum(x["nosing_heel"] for x in D)), down_skipped=int(sum(x["skipped"] for x in D)))
    bk = jl(os.path.join(O, "blocks", "blocks_metrics.json"))
    if bk:
        t_ = bk["totals"]
        r.update(blocks_good=t_["GOOD"], blocks_mixed=t_["MIXED"], blocks_bad=t_["BAD"], blocks_missed=t_["MISSED"], blocks_fell=bk["fell"])
    f = jl(os.path.join(O, "flat", "flat_metrics.json"))
    if f:
        r.update(flat_mps=f.get("walk_steady_mps"), flat_fell=f.get("fell"), turnL_rps=f.get("turnL_rate_rps"), turnR_rps=f.get("turnR_rate_rps"),
                 turn_tilt_p95=max(f.get("turnL_tilt_p95_deg") or 0, f.get("turnR_tilt_p95_deg") or 0) or None, walk_tilt_med=f.get("walk_tilt_med_deg"),
                 flat_band=f.get("walk_share_03_05"), flat_fast=f.get("walk_share_gt05"))
        if f.get("n_walks"):                                   # 3 walks (flat_agg.py, 2026-11-30 late): spread beside the means
            r.update(flat_walks=f["n_walks"], flat_mps_sd=f.get("walk_steady_mps_sd"), flat_mps_min=f.get("walk_steady_mps_min"),
                     flat_mps_max=f.get("walk_steady_mps_max"), flat_band_sd=f.get("walk_share_03_05_sd"),
                     turnL_rps_sd=f.get("turnL_rate_rps_sd"), turnL_rps_min=f.get("turnL_rate_rps_min"),
                     turnR_rps_sd=f.get("turnR_rate_rps_sd"), turnR_rps_min=f.get("turnR_rate_rps_min"))
    m = jl(os.path.join(O, "angled", "map_use.json"))
    if m:
        r.update(map_steps=m.get("steps"), map_dxy_mean=m.get("dxy_mean_cm"), map_dz_mean=m.get("dz_mean_cm"), map_moved5=m.get("moved_5cm_share"), map_occ_flip=m.get("occ_flip_share"))
    json.dump(r, open(os.path.join(O, "next1_summary.json"), "w"), indent=1)
    print(json.dumps(r))
    if RUN != "-":
        with open(os.path.join(RUN, "next1_scores.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        cols = [k for k in r if k not in ("label",)]
        mdp = os.path.join(RUN, "next1_scores.md")
        if os.path.exists(mdp) and open(mdp).readline().strip() != "| " + " | ".join(cols) + " |":
            mdp = os.path.join(RUN, "next1_scores_%dcols.md" % len(cols))   # new columns (e.g. the 3-walk flat spread): own table
        if not os.path.exists(mdp):
            open(mdp, "w").write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        open(mdp, "a").write("| " + " | ".join(str(r[k]) for k in cols) + " |\n")
        try:
            sys.path.insert(0, os.path.join(HERE, "..", "code"))
            from acp import tblog
            w = tblog.TB(os.path.join(RUN, "tb"))
            w.scalars(IT, {"deploy_next1/" + k: float(v) for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "iteration"})
            w.close()
        except Exception as e:
            print("tensorboard:", e)


if __name__ == "__main__":
    main()
