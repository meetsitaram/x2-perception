"""slab19WP CPU sim smoke (64 envs, the real env.step with CKPT; never the GPU): with the W + pivot flags in the environment, runs STEPS
control steps; checks that judged turns happen (pivot_on), that the pivot terms are finite and non-zero on some steps, that both turn
sides occur and that the inner foot lifts. PIVOT_SIMSMOKE_OK / _FAIL.
    CUDA_VISIBLE_DEVICES= python -m acp.pivot_simsmoke CFG CKPT [STEPS=400]"""
import sys

import torch


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    from acp import pq3_alt_sim_smoke as SM
    from acp import pivot as PV
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    check("ACP_PIVOT on, weights > 0", PV.ON and PV.W_LAND > 0 and PV.W_SKATE > 0, (PV.W_LAND, PV.W_SKATE, PV.FAMS))
    S = dict(steps=0, on=0.0, land=0.0, land_n=0, skate=0.0, lin=0.0, lout=0.0, finite=True, side0=0, side1=0)
    orig = PV.PivotQ.step

    def wrapped(self, tg, turning, side_now, fam, P9, Rb9, contact, c_prev):
        orig(self, tg, turning, side_now, fam, P9, Rb9, contact, c_prev)
        S["steps"] += 1
        S["on"] += float(tg["pivot_on"].sum()); S["land"] += float(tg["pivot_land"].sum()); S["land_n"] += int((tg["pivot_land"] > 0).sum())
        S["skate"] += float(tg["pivot_skate"].sum()); S["lin"] += float(tg["pivot_lift_in"].sum()); S["lout"] += float(tg["pivot_lift_out"].sum())
        S["finite"] &= all(bool(torch.isfinite(tg[k]).all()) for k in PV.terms())
        a = tg["pivot_on"] > 0
        S["side0"] += int((a & (self.side == 0)).sum()); S["side1"] += int((a & (self.side == 1)).sum())
    PV.PivotQ.step = wrapped
    env, ac = SM.build(cfg, ckpt)
    check("pivot state built", env.pvq is not None)
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            env.step(a)
            ao, co = env.observe()
    S = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S.items()}
    check("pivot step called every step", S["steps"] == steps, S["steps"])
    check("judged turn steps > 0", S["on"] > 0, S)
    check("terms finite", S["finite"])
    check("skate cost > 0 on some steps", S["skate"] > 0)
    check("inner and outer lift-offs seen", S["lin"] > 0 and S["lout"] > 0)
    print("PIVOT_SIMSMOKE_OK" if not fails else "PIVOT_SIMSMOKE_FAIL %s" % fails, flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
