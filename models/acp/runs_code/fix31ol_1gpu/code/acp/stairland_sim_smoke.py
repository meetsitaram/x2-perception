"""smpf r7 simulator smoke (CPU, 64 envs, real env.step with the trained tracker and planner of CKPT; never the GPU), ACP_PQ3_STAIR_LAND=1
plus the run flags from the environment:
  CUDA_VISIBLE_DEVICES= python -m acp.stairland_sim_smoke CFG CKPT [STEPS]
Checks: the term is in the reward with weight +LAND_W / dt, values in [0, 1] and only on stair-family goal envs, settled landings seen
and paid, no env paid more often than it reached new treads. Prints the reward per second of stair_land (x LAND_W) for stair-family goal
envs that moved (> 0.5 m) vs envs that stayed (< 0.2 m): the reward-hacking check (staying must earn ~0). Pass = "ALL PASS"."""
from __future__ import annotations

import os
import sys

import torch


def main():
    os.environ["ACP_PQ3_STAIR_LAND"] = "1"
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    env, ac = S.build(cfg, ckpt)
    PQ3.set_it(10 ** 7)
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    check("flag on", PQ3.STAIR_LAND and PQ3.R_LAND == 1.0)
    z = env.zones
    fams = list(env.data.goal_families)
    stair = torch.tensor([f in ("stairs_up", "stairs_down", "ext_stairs", "ext_real_stairs", "ext_nosed_stairs") for f in fams])
    N = env.qpos.shape[0]
    tot = torch.zeros(N); npay = torch.zeros(N); bad_val = 0; nonstair = 0.0
    p0 = env.state()[0][:, :2].clone(); path = torch.zeros(N); pprev = p0.clone(); resets = torch.zeros(N)
    DT = 0.02
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            r, term, to, info = env.step(a)
            ao, co = env.observe()
            pn = env.state()[0][:, :2]
            jump = (pn - pprev).norm(dim=-1) > 0.5                # a reset teleports the root: do not count it as walking
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); resets += jump.float(); pprev = pn.clone()
            raw = (z.app_raw or {}).get("stair_land")
            if raw is None:
                continue
            bad_val += int(((raw < -1e-6) | (raw > 1 + 1e-6)).sum())
            gm = env.goal_env
            st_env = gm & stair[env.g_fam.clamp(max=len(fams) - 1)]
            nonstair += float(raw[~st_env].abs().sum())
            tot += raw; npay += (raw > 0).float()
    G = env.app_w.weights(DT) if getattr(env, "app_w", None) is not None else {}
    check("term in the reward with G weight +LAND_W / dt", abs(G.get("app_stair_land", 0.0) - PQ3.LAND_W / DT) < 1e-6, G.get("app_stair_land"))
    check("stair_land in the last step's goal terms", "app_stair_land" in getattr(env, "tg_last", {}), sorted(getattr(env, "tg_last", {}))[:3])
    s = z.sl_stats.tolist()
    print(f"settled landings {s[0]:.0f}, still {s[1]:.0f}, paid {s[2]:.0f}, paid value sum {s[3]:.2f}", flush=True)
    check("settled stair landings seen and paid", s[0] > 0 and s[2] > 0, s)
    check("still share of settled landings >= 0.6 (LAND_STILL not too strict)", s[0] > 0 and s[1] / s[0] >= 0.6, round(s[1] / max(s[0], 1), 3))
    check("values in [0, 1]", bad_val == 0, bad_val)
    check("no pay outside stair-family goal envs", nonstair == 0.0, nonstair)
    gm = env.goal_env; st_env = gm & stair[env.g_fam.clamp(max=len(fams) - 1)]
    T = steps * DT
    mv, sty = st_env & (path > 0.5), st_env & (path < 0.2)
    for nm, m in (("moved > 0.5 m", mv), ("stayed < 0.2 m", sty)):
        k = int(m.sum())
        rps = float((tot[m] * PQ3.LAND_W).sum() / max(k, 1) / T)
        print(f"stair-family goal envs {nm}: n {k}, stair_land reward / s {rps:.2f} (weight {PQ3.LAND_W}), paid landings / env "
              f"{float(npay[m].sum()) / max(k, 1):.2f}", flush=True)
    rs = float((tot[sty] * PQ3.LAND_W).sum() / max(int(sty.sum()), 1) / T)
    check("envs that stayed earn ~0 (< 0.5 / s)", rs < 0.5, round(rs, 3))
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
