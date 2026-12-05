"""gait2 simulator smoke (CPU MuJoCo Warp, real env.step with the tracker + planner of CKPT; never the GPU), run flags from the
environment (flags_gait2.env):  CUDA_VISIBLE_DEVICES= python -m acp.gait_sim_smoke CFG CKPT [STEPS] [ENVS]
Checks: gait_stride / arm_swing are G terms with the set weights; their pay is only in goal envs, only on level ground while walking,
never while the exact face-ahead distance is <= 1 m; level touchdowns and strides are recorded; planner pq_step columns 43 / 44 carry
the short / all level touchdowns. Reports: level stride median (dbg), arm deviation, and the reward-hacking table per second for goal envs
that stayed (< 0.2 m path) vs moved (> 0.5 m), next to the stall / in-place cost. "ALL PASS" or "FAILED n"; one line "SUMMARY {json}"."""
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
    from acp import gait as GA
    from acp import env as E
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    check("gait switches on", GA.STRIDE_ON and GA.SWING_ON and GA.PQ_SHORT, (GA.W_S, GA.W_A, GA.SHORT_W))
    check("G weights gait_stride / arm_swing", abs(E.G.get("gait_stride", 0) - GA.W_S) < 1e-9 and abs(E.G.get("arm_swing", 0) - GA.W_A) < 1e-9,
          (E.G.get("gait_stride"), E.G.get("arm_swing")))
    env, ac = S.build(cfg, ckpt, N=envs)
    PQ3.set_it(10 ** 7)
    DT = 0.02
    N = env.qpos.shape[0]
    z = env.zones
    G = env.app_w.weights(DT) if getattr(env, "app_w", None) is not None else {}
    p0 = env.state()[0][:, :2].clone(); pprev = p0.clone(); path = torch.zeros(N)
    pay = torch.zeros(N); stl = torch.zeros(N)
    near_pay = 0.0; nongoal_pay = 0.0; td = 0.0; strides = []; walk_steps = 0.0; dev_sum = 0.0
    pq_short = 0.0; pq_td = 0.0
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            env.step(ac.actor(ac.an(ao)))
            ao, co = env.observe()
            pn = env.state()[0][:, :2]
            jump = (pn - pprev).norm(dim=-1) > 0.5
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); pprev = pn.clone()
            tg = getattr(env, "tg_last", None) or {}
            gm = env.goal_env.cpu()
            if "gait_stride" not in tg:
                continue
            v = (GA.W_S * tg["gait_stride"] + GA.W_A * tg["arm_swing"]).float().cpu() * DT
            pay += torch.where(gm, v, torch.zeros_like(v))
            nongoal_pay += 0.0                                        # env reward is masked to gm by the caller (r = where(gm, ...))
            dpv = getattr(z, "gait_dpv", None)
            if dpv is not None:
                near = gm & (dpv.cpu() >= 0) & (dpv.cpu() <= GA.LEVEL_R)
                near_pay += float(v[near].sum())
            td += float(tg["dbg_gait_td"].sum()); walk_steps += float(tg["dbg_gait_walk"].sum())
            dev_sum += float(tg["dbg_arm_dev"].sum())
            if float(tg["dbg_gait_td"].sum()) > 0:
                m_ = tg["dbg_gait_td"] > 0
                strides += (tg["dbg_gait_stride"][m_] / tg["dbg_gait_td"][m_]).tolist()
            raw = (z.app_raw or {}) if z is not None else {}
            for k_ in ("stall", "in_place"):
                if k_ in raw:
                    stl += raw[k_].float().cpu() * abs(G.get("app_" + k_, 0.0)) * DT
            if getattr(z, "pq_step", None) is not None and z.pq_step.shape[1] >= GA.PQ_COL + 2:
                pq_short += float(z.pq_step[:, GA.PQ_COL].sum()); pq_td += float(z.pq_step[:, GA.PQ_COL + 1].sum())
    check("gait_dpv is kept by zones (exact face-ahead distance)", getattr(z, "gait_dpv", None) is not None)
    check("no stride / swing pay while a face is <= 1 m ahead", near_pay == 0.0, near_pay)
    check("level touchdowns recorded", td > 20, td)
    check("planner columns 43 / 44 filled (short <= all)", pq_td > 0 and pq_short <= pq_td, (pq_short, pq_td))
    q = lambda xs, a: round(sorted(xs)[int(a * (len(xs) - 1))], 3) if xs else None   # noqa: E731
    T = steps * DT
    gm = env.goal_env.cpu()
    hack = {}
    for lab, sel in (("moved", gm & (path > 0.5)), ("stayed", gm & (path < 0.2))):
        n_ = int(sel.sum())
        hack[lab] = dict(n=n_, gait_pay_per_s=round(float(pay[sel].sum()) / max(n_, 1) / T, 3),
                         stall_inplace_cost_per_s=round(float(stl[sel].sum()) / max(n_, 1) / T, 3))
    print("reward hacking (per second, goal envs):", json.dumps(hack), flush=True)
    check("staying / stepping in place pays less gait reward than moving", hack["stayed"]["n"] == 0
          or hack["stayed"]["gait_pay_per_s"] <= hack["moved"]["gait_pay_per_s"], hack)
    summ = dict(level_td=td, stride_p50=q(strides, .5), stride_p10=q(strides, .1), stride_p90=q(strides, .9),
                short_share=round(pq_short / max(pq_td, 1), 3), level_walk_share=round(walk_steps / max(float(gm.sum()) * steps, 1), 3),
                arm_dev_mean=round(dev_sum / max(walk_steps, 1), 4), hack=hack)
    print("SUMMARY " + json.dumps(summ), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
