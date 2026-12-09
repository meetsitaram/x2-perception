"""slab19SD simulator smoke (CPU, 64 envs, real env.step with the trained tracker and planner of CKPT; never the GPU). Run flags from the
environment (the run's flags + ACP_SD_SUP=1 ACP_SD_STALL=1 ACP_SD_EDGE_P=p); the goal families are narrowed to the descents here.
  CUDA_VISIBLE_DEVICES= python -m acp.sd_sim_smoke CFG CKPT [STEPS]
Checks: G weights; edge starts happen (toe 0-0.9 m), robots that start there do not fall in the first second more than the others;
descent landings are judged (sd_over / sd_share values in [0, 1] per landing, only on goal envs with intent down); the edge timer runs
and the stall term is in [0, 1]; P2 label reason "dsup" counted. Prints the reward-hacking table: new-term cost per second for descent
envs that stepped down vs envs that stayed on the top. Pass = "ALL PASS"."""
from __future__ import annotations

import os
import sys

import torch

DESC = ("garage_down", "slab19_stairs_down", "nist_stairs")


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    import json
    gt = json.load(open(json.load(open(cfg))["goal_tiles"]["file"]))
    fams_all = sorted({t["family"] for t in gt["tiles"]})
    os.environ["ACP_GOAL_FAM_W"] = ",".join("%s:%d" % (f, 1 if f in DESC else 0) for f in fams_all)
    from acp import pq3_alt_sim_smoke as S
    from acp import stair_descent as SD
    from acp import phase2 as P2
    from acp import env as E
    env, ac = S.build(cfg, ckpt)
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    DT = SD.DT
    check("flags on", SD.SUP and SD.STALL and SD.EDGE_P > 0)
    check("G weights", abs(E.G.get("sd_over", 0) + SD.W_OVER / DT) < 1e-6 and abs(E.G.get("sd_share", 0) + SD.W_SHARE / DT) < 1e-6
          and abs(E.G.get("sd_stall", 0) + SD.W_STALL) < 1e-6, {k: E.G.get(k) for k in ("sd_over", "sd_share", "sd_stall")})
    check("P2 label reason dsup", "dsup" in P2.REASONS, P2.REASONS)
    fams = list(env.data.goal_families)
    N = env.qpos.shape[0]
    gm = env.goal_env
    dfam = torch.tensor([f in DESC for f in fams])[env.g_fam.clamp(max=len(fams) - 1)] & gm
    moved0 = env.sd_moved.clone()
    print(f"goal envs {int(gm.sum())}, descent-family envs {int(dfam.sum())}, edge starts at the first reset {int(moved0.sum())}", flush=True)
    check("edge starts at the first reset", int(moved0.sum()) > 0)
    z0 = env.state()[0][:, 2].clone()
    acc = {k: torch.zeros(N) for k in ("sd_over", "sd_share", "sd_stall", "dbg_sd_n", "dbg_sd_edge", "dbg_sd_gt0", "dbg_sd_lt75")}
    bad_val = 0; outside = 0.0; t_max = 0.0
    fall1 = torch.zeros(N, dtype=torch.bool); alive = torch.ones(N, dtype=torch.bool); zmin = z0.clone()
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            r, term, to, info = env.step(a)
            ao, co = env.observe()
            tg = getattr(env, "tg_last", {})
            if t < 50:
                fall1 |= term.bool() & ~to.bool() & alive
            alive &= ~(term.bool() | to.bool())
            zmin = torch.where(alive, torch.minimum(zmin, env.state()[0][:, 2]), zmin)
            for k in acc:
                if k in tg:
                    v = tg[k].float()
                    acc[k] += torch.where(alive, v, torch.zeros_like(v))
            for k in ("sd_over", "sd_share"):
                if k in tg:
                    n_ = tg["dbg_sd_n"]
                    bad_val += int(((tg[k] < -1e-6) | (tg[k] > n_ + 1e-6)).sum())
                    outside += float(tg[k][~gm].abs().sum())
            if "sd_stall" in tg:
                bad_val += int(((tg["sd_stall"] < -1e-6) | (tg["sd_stall"] > 1 + 1e-6)).sum())
            t_max = max(t_max, float(env.sd_st.t.max()))
    T = steps * DT
    print("landings judged %d (toe past the nose %d, share < 0.75 %d); over cost sum %.2f, share cost sum %.2f; edge steps %d; "
          "stall cost sum %.2f; timer max %.2f s" % (acc["dbg_sd_n"].sum(), acc["dbg_sd_gt0"].sum(), acc["dbg_sd_lt75"].sum(),
                                                     acc["sd_over"].sum(), acc["sd_share"].sum(), acc["dbg_sd_edge"].sum(), acc["sd_stall"].sum(), t_max), flush=True)
    check("descent landings judged", float(acc["dbg_sd_n"].sum()) > 0)
    check("edge steps seen (timer runs)", float(acc["dbg_sd_edge"].sum()) > 0 and t_max > 0)
    check("costs in range (per landing in [0, 1], stall in [0, 1])", bad_val == 0, bad_val)
    check("no cost outside goal envs", outside == 0.0, outside)
    f_m = float(fall1[moved0].float().mean()) if bool(moved0.any()) else 0.0
    f_o = float(fall1[dfam & ~moved0].float().mean()) if bool((dfam & ~moved0).any()) else 0.0
    print(f"terminated in the first second: edge starts {f_m:.3f} ({int(moved0.sum())}), other descent envs {f_o:.3f} ({int((dfam & ~moved0).sum())})", flush=True)
    check("edge starts do not fall in the first second more often (<= others + 0.1)", f_m <= f_o + 0.1)
    if getattr(env.slq, "p2acc", None) is not None:
        ci = P2.COLS.index("bad_dsup")
        nd = float(env.slq.p2acc[:, ci].sum()); ng = float(env.slq.p2acc[:, P2.COLS.index("graded")].sum())
        print(f"P2 grades: graded {ng:.0f}, bad for dsup {nd:.0f}", flush=True)
    rec = getattr(env.slq, "sd_rec", None)
    if rec:
        X = torch.cat(rec).numpy()
        out = os.environ.get("ACP_SD_DUMP")
        if out:
            import numpy as np
            np.save(out, X)
        print("| family | where | moved start | landings | toe past nose | share < 0.75 | ov p50 cm |\n|---|---|---|---|---|---|---|")
        for fi in sorted(set(X[:, 2].astype(int).tolist())):
            for tp in (1, 0):
                for mv in (1, 0):
                    m = (X[:, 2] == fi) & (X[:, 6] == tp) & (X[:, 7] == 1) & (X[:, 8] == mv)
                    if m.sum():
                        print("| %s | %s | %d | %d | %d | %d | %.1f |" % (fams[fi], "top" if tp else "tread", mv, m.sum(), (X[m, 3] > 0).sum(),
                              (X[m, 4] < 0.75).sum(), 100 * float(sorted(X[m, 3])[int(m.sum()) // 2])), flush=True)
    stepped = dfam & (zmin < z0 - 0.12)
    stayed = dfam & (zmin >= z0 - 0.05)
    print("| descent envs | n | sd_over / s | sd_share / s | sd_stall / s | all new terms / s |\n|---|---|---|---|---|---|")
    for nm, m in (("stepped down (pelvis >= 12 cm lower)", stepped), ("stayed on the top (< 5 cm lower)", stayed)):
        k = max(int(m.sum()), 1)
        o = float(acc["sd_over"][m].sum()) * SD.W_OVER / k / T; s_ = float(acc["sd_share"][m].sum()) * SD.W_SHARE / k / T
        st = float(acc["sd_stall"][m].sum()) * SD.W_STALL * DT / k / T
        print("| %s | %d | %.2f | %.2f | %.2f | %.2f |" % (nm, int(m.sum()), o, s_, st, o + s_ + st), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
