"""Raw-state check of the smpf step marks (2026-12-02, docs/PLAN_STEP_MARKED_PLANNER_FEEDBACK.md section 4: "verify each new metric
against the raw simulator state"). CPU only. Reads RUN/probe/probe_*.pt (acp/pool.py probe_step + the pq3_* fields zones.py adds
under ACP_POOL_PROBE_K) and, for every graded 4x4 / log / block crossing (pq3_k 0) of a probed goal env, recomputes from the raw state:
  planned gap   the planner target of the crossing foot (plan_w, world) one step before the touchdown of its pre-crossing stance, ray
                along u at floor + 3 cm to the first solid box face  vs  the logged pq3_gap (the planned TOE gap = target point gap minus
                the toe offset, so the difference must be a near-constant offset) and the bin that pq3/bad_bin_* puts it in
  raw BAD       during the swing (lift-off .. landing): a ring force > 5 N with a ring sphere within 2 cm of a box (strike / graze /
                brush); in the stance before the lift-off: ring force > 20 N with a sphere within 3 cm of a box (toe on the face);
                lowest ring sphere bottom over a box footprint < 3 cm above its top (clearance); at the landing: feet apart along u
                > 0.55 m (giant step) or the landing foot's ring centre over a box footprint above its top (on the top)
                vs the logged grade (1 BAD, 2 CLEAN).
Prints a summary and writes RUN/verify_smpf.json.     python tools/verify_smpf_marks.py RUN_DIR [max_files]
"""
import glob
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_pool_metrics import box_dist, box_ray, td_guess  # noqa: E402

BINS = (0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20)


def gbin(g):
    b = 0
    for k, lo in enumerate(BINS[1:], 1):
        if g >= lo:
            b = k
    return b


def over_top(p, C, R, H):
    """height of point p above the top of the box whose footprint contains it (inf if none)."""
    best = math.inf
    for c, r, h in zip(C, R, H):
        if h.max() < 0.006 or h.min() > 5:
            continue
        o = r.T @ (p - c)
        if abs(o[0]) <= h[0] and abs(o[1]) <= h[1]:
            best = min(best, float(p[2] - (c[2] + abs(r[2] @ h))))
    return best


def main():
    run = sys.argv[1]
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 99
    files = sorted(glob.glob(os.path.join(run, "probe", "probe_*.pt")))[:nmax]
    rows, prev_box = [], {}
    for fp in files:
        ck = torch.load(fp, weights_only=False)
        side = ck["ring_side"].numpy(); rad = ck["ring_size"][:, 0].numpy()
        steps = ck["steps"]
        if "pq3_g" not in steps[0]:
            print("no pq3 fields in", fp); continue
        T, K = len(steps), steps[0]["ep_step"].shape[0]
        A = {k: np.stack([s[k].numpy() for s in steps]) for k in ("ep_step", "ring_xpos", "F_ring", "Fz", "Fxy", "plan_w", "u", "goal",
                                                                   "touch", "lift", "pq3_g", "pq3_k", "pq3_gap", "pq3_clr", "pq3_sep")}
        its = np.array([s["it"] for s in steps])
        bx = {}
        for (si, e), b in ck["boxes"].items():
            bx.setdefault(e, []).append((si, tuple(x.numpy() for x in b)))
        for e in range(K):
            bl = sorted(bx.get(e, []), key=lambda x: x[0])
            if e in prev_box:
                bl = [(-1, prev_box[e])] + bl
            if not bl:
                continue
            prev_box[e] = bl[-1][1]
            for j in range(2):
                rg = np.nonzero(side == j)[0]; ro = np.nonzero(side == 1 - j)[0]
                inc = (A["Fz"][:, e, j] + A["Fxy"][:, e, j] - A["F_ring"][:, e, j]) > 5.0
                for t in np.nonzero((A["pq3_g"][:, e, j] > 0) & (A["pq3_k"][:, e, j] == 0))[0]:
                    if not A["goal"][t, e] or A["ep_step"][t, e] < 3:
                        continue
                    cand = [b for si, b in bl if si <= t and si <= td_guess(A, e, t)]
                    if not cand:
                        continue
                    C, R, H = cand[-1]
                    lo = [k for k in range(t - 1, max(t - 80, -1), -1) if A["lift"][k, e, j] and A["ep_step"][k, e] < A["ep_step"][t, e]]
                    if not lo:
                        continue
                    tl = lo[0]
                    td = [k for k in range(tl - 1, max(tl - 120, -1), -1) if A["touch"][k, e, j] and A["ep_step"][k, e] < A["ep_step"][tl, e]]
                    u = A["u"][tl, e]
                    dist = lambda tt, idx: min(box_dist(x, C, R, H) - r for x, r in zip(A["ring_xpos"][tt, e][idx], rad[idx]))
                    swing_hit = any(A["F_ring"][tt, e, j] > 5.0 and dist(tt, rg) < 0.02 for tt in range(tl, t + 1))
                    t0 = td[0] if td else max(tl - 30, 0)
                    face_st = any(A["F_ring"][tt, e, j] > 20.0 and dist(tt, rg) < 0.03 for tt in range(t0, tl + 1))
                    clr = min(over_top(x - np.array([0, 0, r]), C, R, H) for tt in range(tl, t + 1) for x, r in zip(A["ring_xpos"][tt, e][rg], rad[rg]))
                    pj = A["ring_xpos"][t, e][rg].mean(0); po = A["ring_xpos"][t, e][ro].mean(0)
                    sep = abs(float((pj[:2] - po[:2]) @ u))
                    on_top = over_top(pj - np.array([0, 0, rad[rg].max()]), C, R, H) < 0.5
                    raw_bad = swing_hit or face_st or clr < 0.03 or sep > 0.55 or on_top
                    gt_plan = math.inf
                    if td:
                        pw = A["plan_w"][max(td[0] - 1, 0), e, j]
                        fz = A["ring_xpos"][td[0], e][rg][:, 2].min() - rad[rg].max()
                        gt_plan = box_ray(np.array([pw[0], pw[1], fz + 0.03]), A["u"][td[0], e], C, R, H)
                    g = float(A["pq3_gap"][t, e, j])
                    rows.append(dict(file=os.path.basename(fp), t=int(t), it=int(its[t]), env=e, foot=j, grade=int(A["pq3_g"][t, e, j]),
                                     raw_bad=bool(raw_bad), swing_hit=bool(swing_hit), face_stance=bool(face_st), clr_raw=round(clr, 4) if clr < 9 else None,
                                     clr_log=round(float(A["pq3_clr"][t, e, j]), 4), sep_raw=round(sep, 4), sep_log=round(float(A["pq3_sep"][t, e, j]), 4),
                                     on_top=bool(on_top), gap_log=round(g, 4), plan_point_gap_raw=round(gt_plan, 4) if gt_plan < 9 else None,
                                     bin_log=gbin(g) if g < 9 else None))
    n = len(rows)
    out = dict(n=n)
    if n:
        lb = np.array([r["grade"] in (1, 3) for r in rows]); rb = np.array([r["raw_bad"] for r in rows])
        out.update(logged_bad=int(lb.sum()), raw_bad=int(rb.sum()), agree=round(float((lb == rb).mean()), 3),
                   bad_logged_raw_clean=int((lb & ~rb).sum()), clean_logged_raw_bad=int((~lb & rb).sum()))
        sp = np.array([r["sep_raw"] - r["sep_log"] for r in rows])
        out["sep_raw_minus_log_p50_abs"] = round(float(np.median(np.abs(sp))), 4)
        cl = np.array([(r["clr_raw"], r["clr_log"]) for r in rows if r["clr_raw"] is not None])
        if len(cl):
            out["clr_raw_minus_log_p50_abs"] = round(float(np.median(np.abs(cl[:, 0] - cl[:, 1]))), 4)
        pg = np.array([(r["plan_point_gap_raw"], r["gap_log"]) for r in rows if r["plan_point_gap_raw"] is not None and r["gap_log"] < 9])
        if len(pg):
            d = pg[:, 0] - pg[:, 1]
            out.update(plan_n=len(pg), plan_offset_p50=round(float(np.median(d)), 4), plan_offset_iqr=round(float(np.subtract(*np.percentile(d, [75, 25]))), 4))
        by = {}
        for r in rows:
            if r["bin_log"] is not None:
                b = by.setdefault(r["bin_log"], [0, 0, 0]); b[0] += 1; b[1] += r["grade"] in (1, 3); b[2] += r["raw_bad"]
        out["by_bin_n_logbad_rawbad"] = {k: by[k] for k in sorted(by)}
    print(json.dumps(out))
    for r in rows[:12]:
        print(r)
    json.dump(dict(summary=out, rows=rows), open(os.path.join(run, "verify_smpf.json"), "w"))


if __name__ == "__main__":
    main()
