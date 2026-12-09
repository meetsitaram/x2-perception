"""slab19W CPU sim smoke (64 envs, the real env.step with CKPT; never the GPU): with the W flags in the environment, runs STEPS control
steps and checks that the wedge term is computed and non-zero on some swing steps, that the slab19 metrics carry the wedge logs
(slab/wedge_*/<family>), and that wedge_turn episodes exist. Prints one "ok"/"FAIL" line per check and W_SIMSMOKE_OK / _FAIL.
    CUDA_VISIBLE_DEVICES= python -m acp.wedge19_simsmoke CFG CKPT [STEPS=300]"""
import sys

import torch


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    from acp import pq3_alt_sim_smoke as SM
    from acp import slab19 as SL
    from acp import wedge19 as WG
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    check("ACP_WEDGE on, W_FACE > 0", WG.ON and WG.W_FACE > 0, WG.W_FACE)
    seen = dict(steps=0, act=0, pos=0, mx=0.0)
    orig = WG.WedgeQ.step

    def wrapped(self, sq, s, gi, famL, fg, clip, P9, R9, acc, out, off):
        orig(self, sq, s, gi, famL, fg, clip, P9, R9, acc, out, off)
        v = out["wedge_face"]
        seen["steps"] += 1
        seen["pos"] += int((v > 0).sum())
        seen["mx"] = max(seen["mx"], float(v.max()) if v.numel() else 0.0)
        seen["act"] += int(acc[:, off].sum())
    WG.WedgeQ.step = wrapped
    E = dict(tot=None)
    oend = SL.SlabQ.end

    def wend(self, *a, **k):
        r = oend(self, *a, **k)
        if r is not None:
            E["tot"] = r.clone() if E["tot"] is None else E["tot"] + r
        return r
    SL.SlabQ.end = wend
    env, ac = SM.build(cfg, ckpt)
    fams = list(env.data.goal_families)
    check("wedge_turn in the goal families", "wedge_turn" in fams, len(fams))
    tot = None
    gf = []
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            r, term, to, info = env.step(a)
            ao, co = env.observe()
            gi = env.goal_env.nonzero().squeeze(-1)
            gf += [fams[int(f)] for f in env.g_fam[gi].tolist() if int(f) >= 0]
    import collections
    cnt = collections.Counter(gf)
    check("goal-env steps on wedge_turn", cnt.get("wedge_turn", 0) > 0, dict(cnt.most_common(8)))
    check("wedge term computed on swing steps", seen["act"] > 0, seen)
    check("wedge term > 0 on some steps", seen["pos"] > 0, seen)
    tot = E["tot"]
    m = SL.metrics(tot, fams) if tot is not None else {}
    wk = sorted(k for k in m if k.startswith("slab/wedge_"))
    check("metrics carry slab/wedge_* keys", len(wk) > 0, wk[:8])
    check("slab/wedge_swing_steps/all logged", "slab/wedge_swing_steps/all" in m, m.get("slab/wedge_swing_steps/all"))
    print("W_SIMSMOKE_OK" if not fails else "W_SIMSMOKE_FAIL %s" % fails, flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
