"""smpf Part C simulator smoke (CPU, 64 envs, real env.step with the trained tracker and planner of CKPT; never the GPU).
  CUDA_VISIBLE_DEVICES= python -m acp.pq3_alt_sim_smoke alt  CFG CKPT [STEPS]   ALT on (flags from the environment, e.g. flags_smpf.env +
        ACP_PQ3_ALT=1): bad spots seeded on every goal route's waypoints so robots meet them early; checks that substitutions happen, reach
        commanded steps, are graded by the step marks, that real BAD marks store spots, and that every substituted foot target lies
        between MIND and MAXD of the planner's rank-1 point (read back from env.plan_w, the commanded world target).
  CUDA_VISIBLE_DEVICES= python -m acp.pq3_alt_sim_smoke hash CFG CKPT [STEPS]  prints one line "HASH <sha>" of the rollout (root states,
        planned targets, rewards) for the bit-identity check: same value from the patched code with ACP_PQ3_ALT unset and the unpatched code.
Pass = "ALL PASS" (alt) / a HASH line (hash)."""
from __future__ import annotations

import hashlib
import os
import sys

import torch


def build(cfg, ckpt, N=64):
    from acp import planner as P
    from acp import train as TR
    from acp.data import Dataset
    from acp.env import AcpEnv
    dev = torch.device("cpu")
    torch.manual_seed(0)
    data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
    env = AcpEnv(data, N, seed=3, njmax=450)
    env.csi = False
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pl = P.build("attn", 5 * env.PROP); pl.load_state_dict(ck["planner"]); pl.eval()
    env.planner, env.rec = pl, P.Recorder(N, 5 * env.PROP, dev)
    env.eta_obs = env.eta_rew = 1.0
    env.paper_s3 = True
    env.setup_goals(0.5)
    ac = TR.ActorCritic(env.actor_dim, env.critic_dim, env.NJ)
    ac.load_state_dict(ck["model"]); ac.eval()
    env.reset_all()
    return env, ac


def main():
    mode, cfg, ckpt = sys.argv[1], sys.argv[2], sys.argv[3]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else (300 if mode == "alt" else 40)
    from acp import pq3_alt as A
    env, ac = build(cfg, ckpt)
    A.set_it(5)
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    if mode == "alt":
        check("flag on", A.ON)
        st = A.state(env)
        d, cid = env.data, env.motion.clip_id[env.f]
        gi = env.goal_env.nonzero().squeeze(-1)
        rr, xx = [], []
        for c_ in sorted(set(cid[gi].tolist())):
            n = int(d.goal_n[c_])
            rr.append(torch.full((n,), c_, dtype=torch.long)); xx.append(d.goal_wp[c_, :n, :2])
        rr, xx = torch.cat(rr), torch.cat(xx)
        st.mem.add(rr, xx, 5)
        print(f"seeded {len(rr)} spots on {len(set(rr.tolist()))} routes ({len(gi)} goal envs)", flush=True)
        n_before = st.mem.count(5)
        geo_bad, geo_n = 0, 0
    h = hashlib.sha256()
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            if mode == "alt":
                st = env.alt
                if st.app.any():                                   # commanded world targets of the substituted feet vs rank 1
                    e_, f_ = st.app.nonzero(as_tuple=True)
                    dd = (env.plan_w[e_, f_, :2] - st.w1[e_, f_]).norm(dim=-1)
                    geo_n += len(e_); geo_bad += int(((dd < A.MIND - 1e-5) | (dd > A.MAXD + 1e-5)).sum())
            r, term, to, info = env.step(a)
            ao, co = env.observe()
            if mode == "hash":
                S = env.state()
                for x in (S[0], S[1], env.plan_w, r, ao):
                    h.update(x.double().numpy().round(9).tobytes())
    if mode == "hash":
        print("HASH", h.hexdigest(), flush=True)
        return
    st = env.alt
    s = st.s
    print({k: int(v) for k, v in s.items()}, flush=True)
    check("substitutions applied to commanded steps", s.get("alt_n", 0) > 0, int(s.get("alt_n", 0)))
    check("substituted foot targets lie MIND..MAXD from rank 1 (env.plan_w)", geo_n > 0 and geo_bad == 0, f"{geo_bad} of {geo_n} foot-steps outside")
    check("step marks graded during the smoke", s.get("all_graded", 0) > 0, int(s.get("all_graded", 0)))
    check("substituted steps graded by the step marks", s.get("alt_graded", 0) > 0, int(s.get("alt_graded", 0)))
    check("real BAD marks stored as bad spots", s.get("spots_added", 0) > 0 and st.mem.count(5) >= min(n_before + 1, st.mem.it.numel()),
          f"added {int(s.get('spots_added', 0))}, live {st.mem.count(5)} (seeded {n_before})")
    r = st.rows()
    check("metrics rows", "pq3/alt_n" in r and "pq3/alt_clean" in r, r)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
