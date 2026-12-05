"""Ground-truth check of the approach / pool-quality metrics against the raw simulator state (2026-12-01, user: "if metrics are not
accurate, our results will fall apart"). CPU only; reads a test run's probe_*.pt (acp/pool.py probe_step, ACP_POOL_PROBE_K) and walks.jsonl.

For every toe crossing of a probed goal env (zones ct_, the event the approach rates count), recomputed from the raw state only:
  stance gap    toe front (frontmost foot-ring sphere surface along the walking direction u, MuJoCo geom_xpos) to the first solid box face
                ahead (ray along u at the sphere's height, box poses / sizes from geom_xpos / xmat / size), at the foot's last stance step
                before the lift-off (physics foot force > 5 N)  vs  zones df_lift_a (approach/rate_stance_gap uses < 0.15 m)
  face before lift  any stance step (lift-off back to its touchdown) with a ring force > 20 N while a ring sphere is within 3 cm of a box
                vs  zones face_stance (approach/rate_face_before_lift)
  swing brush   ring force > 5 N with a ring sphere within 2 cm of a box during the swing that ends in the crossing touchdown vs zones first
  planned gap   the planner target of the foot (plan_w, world) one step before its touchdown, distance to the face ahead along u (ray at
                floor + 2 cm) vs pq_pl; executed foothold = toe-front point at that touchdown; |planned - executed| along u.
Writes verify.json and verify_*.png (side views of the worst disagreements and a few typical cases with the logged value).

    python tools/verify_pool_metrics.py RUN_DIR [max_files]
"""
import glob
import json
import math
import os
import sys

import numpy as np
import torch


def box_ray(p, u, C, R, H):
    """Distance along horizontal unit u from point p (3,) to the first box (C (B,3), R (B,3,3), H (B,3) half sizes) hit; inf if none."""
    best = math.inf
    d = np.array([u[0], u[1], 0.0])
    for c, r, h in zip(C, R, H):
        if h.max() < 0.006 or h.min() > 5:
            continue
        o = r.T @ (p - c); v = r.T @ d
        t0, t1 = -math.inf, math.inf
        ok = True
        for a in range(3):
            if abs(v[a]) < 1e-9:
                if abs(o[a]) > h[a]:
                    ok = False; break
            else:
                ta, tb = (-h[a] - o[a]) / v[a], (h[a] - o[a]) / v[a]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if ok and t1 >= max(t0, 0.0):
            best = min(best, max(t0, 0.0))
    return best


def box_dist(p, C, R, H):
    o = np.einsum("bji,bj->bi", R, p[None] - C)
    q = np.maximum(np.abs(o) - H, 0.0)
    return np.linalg.norm(q, axis=-1).min() if len(C) else math.inf


def td_guess(A, e, t):
    """The step this env's current episode started (ep_step counts from the reset)."""
    return t - int(A["ep_step"][t, e]) + 2


def main():
    run = sys.argv[1]
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 99
    files = sorted(glob.glob(os.path.join(run, "probe", "probe_*.pt")))[:nmax]
    rows, figs = [], []
    boxes_of = {}
    prev_box = {}
    last_ct = {}
    sb_cmp = []                                                             # (env, file): zones swing brushes vs raw brushes                                                           # env -> its last box set (an episode spanning files)
    side = None
    for fp in files:
        ck = torch.load(fp, weights_only=False)
        side = ck["ring_side"].numpy(); rad = ck["ring_size"][:, 0].numpy()
        steps = ck["steps"]
        for (si, e), b in ck["boxes"].items():
            boxes_of[(fp, e)] = [(si, tuple(x.numpy() for x in b))]
        T = len(steps)
        K = steps[0]["ep_step"].shape[0]
        A = {k: np.stack([s[k].numpy() for s in steps]) for k in ("ep_step", "ring_xpos", "F_ring", "F_part_xy", "Fz", "Fxy", "plan_w", "ct", "gap", "fsn", "sb",
                                                                   "plan_gap", "plan_m", "u", "goal", "contact", "touch", "lift", "clip")}
        its = np.array([s["it"] for s in steps])
        for e in range(K):
            bl = sorted([(si, b) for (f_, ee), lst in boxes_of.items() if f_ == fp and ee == e for si, b in lst], key=lambda x: x[0])
            if e in prev_box:
                bl = [(-1, prev_box[e])] + bl
            if not bl:
                continue
            prev_box[e] = bl[-1][1]
            for j in range(2):
                # raw swing brush (per env and file): a ring force > 5 N onset with a ring sphere within 2 cm of a box while the sole is
                # unloaded, not followed within 0.1 s (5 steps) by a loaded sole (> 50 N) above the floor (a foothold on the top)
                fs_ = A["Fz"][:, e, j] + A["Fxy"][:, e, j] - A["F_ring"][:, e, j]
                rgj = np.nonzero(side == j)[0]
                near = np.array([A["F_ring"][tt, e, j] > 5.0 and fs_[tt] < 5.0 and
                                 min(box_dist(x, C_, R_, H_) - r for x, r in zip(A["ring_xpos"][tt, e][rgj], rad[rgj])) < 0.02
                                 for tt, (C_, R_, H_) in ((tt, ([b for si, b in bl if si <= tt] or [bl[0][1]])[-1]) for tt in range(T))])
                onset = near & ~np.r_[False, near[:-1]]
                raw_b = 0
                for tt in np.nonzero(onset)[0]:
                    top = any(fs_[k_] > 50.0 and A["ring_xpos"][k_, e][rgj][:, 2].min() - rad[rgj].max() > 0.05 for k_ in range(tt, min(tt + 6, T)))
                    raw_b += int(not top)
                sb_cmp.append((int(A["sb"][:, e, j].sum()), raw_b))
                ftot = A["Fz"][:, e, j] + A["Fxy"][:, e, j] - A["F_ring"][:, e, j]   # sole contact: foot force without the ring spheres
                inc = ftot > 5.0
                rg = np.nonzero(side == j)[0]
                for t in np.nonzero(A["ct"][:, e, j])[0]:
                    if not A["goal"][t, e]:
                        continue
                    cand = [b for si, b in bl if si <= t and si <= td_guess(A, e, t)]
                    if not cand:
                        continue
                    C, R, H = cand[-1]
                    if A["ep_step"][t, e] < 3:
                        continue
                    u = A["u"][t, e]
                    # last stance step before the swing of this crossing (physics force), and that stance's touchdown
                    ts = t
                    while ts > 0 and not inc[ts]:
                        ts -= 1
                    if ts == 0 or A["ep_step"][ts, e] > A["ep_step"][t, e]:
                        continue
                    td = ts
                    while td > 0 and inc[td - 1] and A["ep_step"][td - 1, e] < A["ep_step"][td, e]:
                        td -= 1
                    tl = min(ts + 1, t)                                     # the lift-off step: zones sets df_lift_a here (pose, u)
                    u = A["u"][tl, e]
                    P = A["ring_xpos"][tl, e][rg]
                    k_ = int(np.argmax(P[:, :2] @ u))
                    toe = P[k_] + np.array([u[0], u[1], 0.0]) * rad[rg][k_]
                    # zones measures from every toe sole point (corners + centre, heel fallback) along u and keeps the smallest: the
                    # same here over all ring spheres of the foot (sphere surface along u)
                    gt_gap = min(box_ray(x + np.array([u[0], u[1], 0.0]) * r_, u, C, R, H) for x, r_ in zip(P, rad[rg]))
                    gt_gap_front = box_ray(toe, u, C, R, H)
                    # crossing angle: the nearest box ahead's long axis vs u (|cos| > 0.5 = oblique, < 60 deg between path and beam)
                    dists = [box_ray(toe, u, C[b:b + 1], R[b:b + 1], H[b:b + 1]) for b in range(len(C))]
                    bi = int(np.argmin(dists)) if dists else -1
                    if bi >= 0 and dists[bi] < 1.0:
                        ax_ = R[bi][:, int(np.argmax(H[bi]))]; ax2 = ax_[:2] / max(np.linalg.norm(ax_[:2]), 1e-6)
                        obl = float(abs(np.dot(ax2, u)))
                    else:
                        obl = -1.0
                    # the same raw computation at zones' own lift-off step (its contact flag), to separate timing from geometry
                    zl = [k_ for k_ in range(t, max(t - 60, -1), -1) if A["lift"][k_, e, j]]
                    gt_gap_zl = math.inf
                    if zl:
                        uz = A["u"][zl[0], e]
                        gt_gap_zl = min(box_ray(x + np.array([uz[0], uz[1], 0.0]) * r_, uz, C, R, H) for x, r_ in zip(A["ring_xpos"][zl[0], e][rg], rad[rg]))
                    # face before lift: stance td..ts, ring force > 20 N and a sphere within 3 cm of a box
                    # face contact (zones face_contact_any_phase, flag kept from the previous crossing of this foot to this one): toe
                    # ring or toe-tip sole force > 20 N while a ring sphere is within 3 cm (+ 1.5 cm ring height) of a box, any phase
                    fb = False
                    t_prev = last_ct.get((e, j), t - int(A["ep_step"][t, e]) + 1)
                    for tt in range(max(t_prev + 1, 0), t + 1):
                        fo = max(A["F_ring"][tt, e, j], A["F_part_xy"][tt, e, j])
                        if fo > 20.0 and min(box_dist(x, C, R, H) - r for x, r in zip(A["ring_xpos"][tt, e][rg], rad[rg])) < 0.045:
                            fb = True; break
                    last_ct[(e, j)] = t
                    # swing brush: swing ts+1..t, ring force > 5 N with a sphere within 2 cm of a box
                    br = 0
                    for tt in range(ts + 1, t + 1):
                        if A["F_ring"][tt, e, j] > 5.0 and min(box_dist(x, C, R, H) - r for x, r in zip(A["ring_xpos"][tt, e][rg], rad[rg])) < 0.02:
                            br += 1
                    # planned landing for the stance foot: plan_w one step before the touchdown td
                    # zones' own touchdown of this stance (its touch flag), the plan one step before it, the ray at the floor + 3 cm and
                    # with u of the crossing's lift-off step (zones takes u of the touchdown step: u turns slowly, checked below)
                    tz = [k_ for k_ in range(tl, max(tl - 80, -1), -1) if A["touch"][k_, e, j]]
                    tdz = tz[0] if tz else td
                    pw = A["plan_w"][max(tdz - 1, 0), e, j]
                    fz_ = P[:, 2].min() - rad[rg].max()
                    uz = A["u"][tdz, e]
                    gt_plan = box_ray(np.array([pw[0], pw[1], fz_ + 0.03]), uz, C, R, H)
                    sb_log = int(A["sb"][ts + 1:t + 1, e, j].sum())
                    rows.append(dict(file=os.path.basename(fp), t=int(t), it=int(its[t]), env=e, foot=j, clip=int(A["clip"][t, e]),
                                     gap_log=float(A["gap"][t, e, j]), gap_gt=float(gt_gap), gap_gt_front=float(gt_gap_front), beam_cos=obl, gap_gt_zlift=float(gt_gap_zl), zlift_minus_raw_lift=(int(zl[0]) - int(tl)) if zl else None, fsn_log=bool(A["fsn"][t, e, j]), fsn_gt=fb,
                                     sb_log=sb_log, sb_gt_steps=br, plan_log=float(A["plan_gap"][t, e, j]), plan_gt=float(gt_plan),
                                     exec_vs_plan=float(np.dot(A["ring_xpos"][tdz + 5 if tdz + 5 < T else tdz, e][rg][:, :2].mean(0) - pw[:2], uz)),
                                     exec_vs_plan_lat=float(abs(np.cross(np.r_[uz, 0.0], np.r_[A["ring_xpos"][tdz + 5 if tdz + 5 < T else tdz, e][rg][:, :2].mean(0) - pw[:2], 0.0])[2])), plan_m=bool(A["plan_m"][max(tdz - 1, 0), e, j]), sole_z=float(P[:, 2].min() - rad[rg].max()),
                                     on_floor=bool(P[:, 2].min() - rad[rg].max() < 0.05)))
                    if len(figs) < 400:
                        figs.append((rows[-1], toe, u, C, R, H, A["ring_xpos"][ts, e][rg], rad[rg], pw))
    out = dict(n_cross=len(rows), n_cross_stance_on_floor=sum(r["on_floor"] for r in rows))
    rows_all = rows
    rows = [r for r in rows if r["on_floor"]]                               # stance foot on the floor: the stance-gap definition applies
    if rows:
        g = np.array([(r["gap_log"], r["gap_gt"]) for r in rows])
        ok = (g[:, 0] < 1) & (g[:, 1] < 1)
        dg = np.abs(g[ok, 0] - g[ok, 1])
        gz = np.array([(r["gap_log"], r["gap_gt_zlift"]) for r in rows]); okz = (gz[:, 0] < 1) & (gz[:, 1] < 1)
        out.update(gapz_pairs=int(okz.sum()), gapz_within_3cm=float((np.abs(gz[okz, 0] - gz[okz, 1]) < 0.03).mean()) if okz.any() else None,
                   gapz_absdiff_median=float(np.median(np.abs(gz[okz, 0] - gz[okz, 1]))) if okz.any() else None,
                   gapz_flag_agree=float(np.mean((gz[:, 0] < 0.15) == (gz[:, 1] < 0.15))))
        perp = np.array([0 <= r["beam_cos"] < 0.5 for r in rows])
        gp = g[perp & ok]
        out.update(perp_pairs=int(len(gp)), perp_within_3cm=float((np.abs(gp[:, 0] - gp[:, 1]) < 0.03).mean()) if len(gp) else None,
                   perp_absdiff_median=float(np.median(np.abs(gp[:, 0] - gp[:, 1]))) if len(gp) else None,
                   perp_flag_agree=float(np.mean((g[perp, 0] < 0.15) == (g[perp, 1] < 0.15))) if perp.any() else None)
        out.update(gap_pairs=int(ok.sum()), gap_absdiff_median=float(np.median(dg)) if ok.any() else None,
                   gap_absdiff_p90=float(np.quantile(dg, 0.9)) if ok.any() else None, gap_within_3cm=float((dg < 0.03).mean()) if ok.any() else None,
                   gap_flag_agree=float(np.mean((g[:, 0] < 0.15) == (g[:, 1] < 0.15))),
                   fsn_agree=float(np.mean([r["fsn_log"] == r["fsn_gt"] for r in rows])),
                   fsn_log_rate=float(np.mean([r["fsn_log"] for r in rows])), fsn_gt_rate=float(np.mean([r["fsn_gt"] for r in rows])),
                   sb_agree=float(np.mean([(r["sb_log"] > 0) == (r["sb_gt_steps"] > 0) for r in rows])),
                   sb_log_rate=float(np.mean([r["sb_log"] > 0 for r in rows])), sb_gt_rate=float(np.mean([r["sb_gt_steps"] > 0 for r in rows])))
        p = np.array([(r["plan_log"], r["plan_gt"]) for r in rows]); okp = (p[:, 0] < 1) & (p[:, 1] < 1)
        if okp.any():
            dp = np.abs(p[okp, 0] - p[okp, 1])
            out.update(plan_pairs=int(okp.sum()), plan_absdiff_median=float(np.median(dp)), plan_within_3cm=float((dp < 0.03).mean()))
        ev = np.array([r["exec_vs_plan"] for r in rows])
        lat = np.array([r["exec_vs_plan_lat"] for r in rows])
        out.update(exec_minus_plan_lat_median=float(np.median(lat)))
        out.update(exec_minus_plan_median=float(np.median(ev)), exec_minus_plan_iqr=[float(np.quantile(ev, 0.25)), float(np.quantile(ev, 0.75))])
    sbc = np.array(sb_cmp) if sb_cmp else np.zeros((0, 2))
    out.update(sb_env_file_pairs=len(sbc), sb_total_log=int(sbc[:, 0].sum()) if len(sbc) else 0, sb_total_raw=int(sbc[:, 1].sum()) if len(sbc) else 0,
               sb_pairs_equal=float((sbc[:, 0] == sbc[:, 1]).mean()) if len(sbc) else None)
    json.dump(dict(summary=out, rows=rows_all, sb_cmp=sb_cmp), open(os.path.join(run, "verify.json"), "w"))
    print(json.dumps(out))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figs = [f for f in figs if f[0]["on_floor"]]
        sel = sorted(figs, key=lambda f: -abs(min(f[0]["gap_log"], 1) - min(f[0]["gap_gt"], 1)))[:3] + figs[:3]
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        for ax, (r, toe, u, C, R, H, P, rr, pw) in zip(axs.flat, sel):
            for c, rm, h in zip(C, R, H):                                   # boxes in the (along u, z) side view near the foot
                corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                w = corners @ rm.T + c
                s_ = (w[:, :2] - toe[:2]) @ u
                if s_.min() > 0.8 or s_.max() < -0.4 or h.max() < 0.006:
                    continue
                ax.add_patch(plt.Rectangle((s_.min(), w[:, 2].min()), s_.max() - s_.min(), w[:, 2].max() - w[:, 2].min(), color="0.6"))
            for x, rad_ in zip(P, rr):
                ax.add_patch(plt.Circle((float((x[:2] - toe[:2]) @ u), float(x[2])), float(rad_), color="tab:blue", alpha=0.6))
            ax.axvline(float((pw[:2] - toe[:2]) @ u), color="tab:orange", ls="--", label="planned landing")
            ax.set_xlim(-0.4, 0.6); ax.set_ylim(toe[2] - 0.15, toe[2] + 0.35); ax.set_aspect("equal")
            ax.set_title(f"env {r['env']} foot {r['foot']} it {r['it']}\nlogged gap {r['gap_log']:.3f} / raw {r['gap_gt']:.3f} m, "
                         f"face-before-lift {int(r['fsn_log'])}/{int(r['fsn_gt'])}", fontsize=8)
            ax.set_xlabel("along walking direction from toe front (m)")
        axs.flat[0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(run, "verify_gap.png"), dpi=90)
    except Exception as ex:                                                  # plotting is optional
        print("plot failed", ex)


if __name__ == "__main__":
    main()
