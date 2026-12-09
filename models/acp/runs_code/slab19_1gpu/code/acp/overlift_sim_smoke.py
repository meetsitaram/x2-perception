"""fix31ol simulator smoke (CPU MuJoCo Warp, real env.step with the tracker + planner of CKPT; never the GPU), run flags from the
environment (flags_fix31_ring_ol.env):  CUDA_VISIBLE_DEVICES= python -m acp.overlift_sim_smoke CFG CKPT [STEPS] [ENVS]
Checks: overlift is an EVENT term with G weight -W / dt; graded swings exist; every payment is at a graded touchdown and equals
cost(peak - M) (no pay for peaks <= M); the payments sum to the logged cost; no payment for envs that are not goal envs.
Reports: overlift share / mean excess / cost per swing per family and for flat swings, the peak distribution (p50 / p90), and the
reward-hacking table: overlift cost per second for goal envs that stayed (< 0.2 m) vs moved (> 0.5 m), next to the stall / in-place
cost per second. "ALL PASS" or "FAILED n"; one line "SUMMARY {json}"."""
from __future__ import annotations

import json
import sys

import torch


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    envs = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    from acp import approach_terms as AT
    from acp import overlift as OL
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    check("ACP_OVERLIFT on", OL.ON, (OL.W, OL.M, OL.LOOK))
    env, ac = S.build(cfg, ckpt, N=envs)
    PQ3.set_it(10 ** 7)
    DT = 0.02
    G = env.app_w.weights(DT)
    check("overlift is an EVENT term, G = -W / dt", "overlift" in AT.TERMS and AT.EVENT.get("overlift") and abs(G.get("app_overlift", 0) + OL.W / DT) < 1e-9,
          G.get("app_overlift"))
    z = env.zones
    N = env.qpos.shape[0]
    fams = list(env.data.goal_families)
    p0 = env.state()[0][:, :2].clone(); pprev = p0.clone(); path = torch.zeros(N)
    olc = torch.zeros(N); stl = torch.zeros(N)
    peaks, peaks_flat = [], []
    fam_n = {}
    fc_acc = torch.zeros(N, 2); rec = []                           # padded face-contact cost per swing vs its peak (coordinator check)
    lam = float(env.app_w.lam.get("face_before_lift", 1.0)); WF = AT.W_BASE["face_contact_any_phase"]
    n_pay = 0; bad_pay = 0; nongoal_pay = 0; pay_sum = 0.0; cost_sum = 0.0
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            env.step(ac.actor(ac.an(ao)))
            ao, co = env.observe()
            pn = env.state()[0][:, :2]
            jump = (pn - pprev).norm(dim=-1) > 0.5
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); pprev = pn.clone()
            raw = z.app_raw or {}
            gm = env.goal_env.cpu()
            if "overlift" in raw:
                v = raw["overlift"].float().cpu()
                olc += v * OL.W
                nongoal_pay += int(((v > 0) & ~gm).sum())
                pay_sum += float(v.sum())
            for k_ in ("stall", "in_place"):
                if k_ in raw:
                    stl += raw[k_].float().cpu() * abs(G.get("app_" + k_, 0.0)) * DT
            L = getattr(z, "ol_last", None)
            Fr = env.F_ring_xy.float().cpu()
            fcost = torch.where(Fr > 20.0, WF * lam * (Fr / 200.0).clamp(max=1.0) * DT, torch.zeros_like(Fr))
            swf = z.ol_sw.cpu() if getattr(z, "ol_sw", None) is not None else torch.zeros(N, 2, dtype=torch.bool)
            grf = torch.zeros(N, 2, dtype=torch.bool)
            if L is not None:
                grf[L["gi"].cpu()] = L["graded"].cpu()
            fc_acc += fcost * (swf | grf).float()
            if L is not None and grf.any():
                gi_ = L["gi"].cpu(); pkf = torch.full((N, 2), -1e9); pkf[gi_] = L["peak"].cpu(); flf = torch.zeros(N, 2, dtype=torch.bool); flf[gi_] = L["flat"].cpu()
                for e_, f_ in grf.nonzero().tolist():
                    rec.append((float(pkf[e_, f_]), float(fc_acc[e_, f_]), bool(flf[e_, f_])))
            fc_acc[~swf] = 0.0
            if L is not None:
                gi = L["gi"].cpu(); gr = L["graded"].cpu(); pk = L["peak"].cpu(); c = L["cost"].cpu(); fl = L["flat"].cpu()
                cost_sum += float(c.sum())
                if gr.any():
                    exp = OL.cost(pk - OL.M) * gr.float()
                    bad_pay += int(((c - exp).abs() > 1e-5).sum()) + int(((c > 0) & (pk <= OL.M)).sum())
                    n_pay += int((c > 0).sum())
                    fg = env.g_fam.cpu()[gi]
                    for j in range(len(gi)):
                        for f_ in range(2):
                            if gr[j, f_]:
                                name = fams[int(fg[j])] if int(fg[j]) < len(fams) else "?"
                                d = fam_n.setdefault(name, [0, 0, 0.0, 0.0])
                                d[0] += 1; d[1] += int(pk[j, f_] > OL.M); d[2] += max(0.0, float(pk[j, f_]) - OL.M); d[3] += float(c[j, f_]) * OL.W
                                peaks.append(float(pk[j, f_]))
                                if fl[j, f_]:
                                    peaks_flat.append(float(pk[j, f_]))
    ng = sum(d[0] for d in fam_n.values())
    check("graded swings exist", ng > 50, ng)
    check("every payment = cost(peak - M) at a graded touchdown, none for peaks <= M", bad_pay == 0, bad_pay)
    check("payments in app_raw = logged costs", abs(pay_sum - cost_sum) < 1e-3, (round(pay_sum, 4), round(cost_sum, 4)))
    check("no payment outside goal envs", nongoal_pay == 0, nongoal_pay)
    ol_flat = [p for p in peaks_flat if p > OL.M]
    q = lambda xs, a: round(sorted(xs)[int(a * (len(xs) - 1))], 3) if xs else None   # noqa: E731
    fam_tab = {k: dict(swings=v[0], share=round(v[1] / v[0], 3), excess_mean=round(v[2] / max(v[1], 1), 3), cost_per_swing=round(v[3] / v[0], 3))
               for k, v in sorted(fam_n.items())}
    print("per family:", json.dumps(fam_tab), flush=True)
    print(f"peaks (m above the reference): all p50 {q(peaks, .5)} p90 {q(peaks, .9)} p99 {q(peaks, .99)}; flat swings n {len(peaks_flat)} "
          f"p50 {q(peaks_flat, .5)} p90 {q(peaks_flat, .9)} overlift share {round(len(ol_flat) / max(len(peaks_flat), 1), 3)}", flush=True)
    check("flat walking costs ~0: flat-swing median peak <= M", q(peaks_flat, .5) is None or q(peaks_flat, .5) <= OL.M, q(peaks_flat, .5))
    bins = [(-9, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 9)]
    ring_tab = {}
    for lo, hi in bins:
        xs = [c_ for p_, c_, fl_ in rec if lo <= p_ < hi and not fl_]
        ring_tab[f"{lo:.2f}-{hi:.2f}"] = dict(n=len(xs), face_cost_mean=round(sum(xs) / max(len(xs), 1), 3),
                                              touched_share=round(sum(c_ > 0 for c_ in xs) / max(len(xs), 1), 3))
    print(f"padded face-contact cost per obstacle swing by peak bin (lambda {lam:.2f}; overlift cost at the bin's excess = W x cost):",
          json.dumps(ring_tab), flush=True)
    gm = env.goal_env.cpu()
    T = steps * DT
    hack = {}
    for lab, sel in (("moved", gm & (path > 0.5)), ("stayed", gm & (path < 0.2))):
        n_ = int(sel.sum())
        hack[lab] = dict(n=n_, overlift_per_s=round(float(olc[sel].sum()) / max(n_, 1) / T, 3), stall_inplace_per_s=round(float(stl[sel].sum()) / max(n_, 1) / T, 3))
    print("reward hacking (cost per second, goal envs):", json.dumps(hack), flush=True)
    check("walking pays far less overlift per second than stalling / stepping in place costs (moved overlift/s < 5 = 10 % of the 50 / s "
          "in-place charge)", hack["moved"]["overlift_per_s"] < 5.0, hack)
    print("SUMMARY " + json.dumps(dict(swings=ng, paid=n_pay, share=round(sum(v[1] for v in fam_n.values()) / max(ng, 1), 3),
                                       fam=fam_tab, flat_n=len(peaks_flat), flat_share=round(len(ol_flat) / max(len(peaks_flat), 1), 3),
                                       peak_p50=q(peaks, .5), peak_p90=q(peaks, .9), hack=hack, ring_by_peak=ring_tab, lam_face=lam)), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
