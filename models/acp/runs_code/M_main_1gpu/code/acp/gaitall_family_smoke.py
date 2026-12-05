"""gaitall family smoke (2026-12-03, run C prepare; CPU MuJoCo Warp, never the GPU), run flags from the environment (flags_gaitall.env):
    CUDA_VISIBLE_DEVICES= python -m acp.gaitall_family_smoke CFG CKPT [STEPS] [ENVS]
Checks with the run's family mix (ACP_GOAL_FAM_W) on the data cfg from CKPT: every family of the data has goal envs in the pattern and in
this batch; every family's goal envs step without NaN; goal episodes restart on every family (pelvis jump > 0.5 m = a reset); every raw
goal term (env.tg_last) is finite, and the gait terms (gait_stride, arm_swing) pay somewhere. Prints per family: envs, resets, steps,
mean pelvis path, success latches, NaN count; per term: sum over goal envs and the families where it was non-zero.
"ALL PASS" or "FAILED n"; one line "SUMMARY {json}"."""
from __future__ import annotations

import json
import sys

import torch


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    envs = int(sys.argv[4]) if len(sys.argv) > 4 else 80
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    env, ac = S.build(cfg, ckpt, N=envs)
    PQ3.set_it(10 ** 7)
    fams = list(env.data.goal_families); F = len(fams)
    gm = env.goal_env.cpu(); gf = env.g_fam.cpu()
    per = {f: dict(envs=int((gm & (gf == i)).sum()), resets=0, nan=0, path=0.0, succ=0) for i, f in enumerate(fams)}
    check("every data family has goal envs in this batch", all(per[f]["envs"] > 0 for f in fams),
          {f: per[f]["envs"] for f in fams})
    pprev = env.state()[0][:, :2].clone(); path = torch.zeros(envs)
    tsum = {}; tfam = {}
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            env.step(ac.actor(ac.an(ao)))
            ao, co = env.observe()
            q = env.qpos.cpu()
            pn = env.state()[0][:, :2].cpu()
            jump = (pn - pprev).norm(dim=-1) > 0.5
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); pprev = pn.clone()
            bad = ~torch.isfinite(q).all(dim=-1)
            succ = env.g_succ.cpu()
            for i, f in enumerate(fams):
                m = gm & (gf == i)
                per[f]["resets"] += int((jump & m).sum()); per[f]["nan"] += int((bad & m).sum())
                if t == steps - 1:
                    per[f]["succ"] = int((succ & m).sum())
            for k, v in (getattr(env, "tg_last", None) or {}).items():
                if not torch.is_tensor(v) or v.dim() != 1 or v.shape[0] != envs or k.startswith("dbg_"):
                    continue
                v = v.float().cpu()
                if not torch.isfinite(v).all():
                    tsum[k] = float("nan"); continue
                tsum[k] = tsum.get(k, 0.0) + float(v[gm].sum())
                for i, f in enumerate(fams):
                    if float(v[gm & (gf == i)].abs().sum()) > 0:
                        tfam.setdefault(k, set()).add(f)
    for i, f in enumerate(fams):
        m = gm & (gf == i)
        per[f]["path"] = round(float(path[m].mean()), 2) if m.any() else None
    print("per family:", json.dumps(per), flush=True)
    print("terms (sum over goal envs, families non-zero):",
          json.dumps({k: [round(v, 3), len(tfam.get(k, ()))] for k, v in sorted(tsum.items())}), flush=True)
    check("no NaN state in any family", all(per[f]["nan"] == 0 for f in fams), {f: per[f]["nan"] for f in fams if per[f]["nan"]})
    check("all raw goal terms finite", all(v == v for v in tsum.values()), [k for k, v in tsum.items() if v != v])
    check("goal episodes restarted on every family", all(per[f]["resets"] > 0 for f in fams),
          [f for f in fams if per[f]["resets"] == 0])
    check("gait terms pay (gait_stride, arm_swing non-zero somewhere)",
          all(tsum.get(k, 0.0) > 0 for k in ("gait_stride", "arm_swing")), {k: tsum.get(k) for k in ("gait_stride", "arm_swing")})
    print("SUMMARY " + json.dumps(dict(families=F, steps=steps, envs=envs, goal_envs=int(gm.sum()),
                                       resets={f: per[f]["resets"] for f in fams}, succ={f: per[f]["succ"] for f in fams},
                                       terms_nonzero_families={k: len(v) for k, v in tfam.items()})), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
