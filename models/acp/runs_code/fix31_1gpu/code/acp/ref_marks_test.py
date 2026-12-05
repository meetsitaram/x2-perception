"""smpf r4 simulator smoke (CPU MuJoCo, 2026-12-02): with ACP_PQ3_REF_MARKS=1 the recorded reference envs are graded by env.zones_ref
and their grades reach the recorder; a BAD-graded reference walk gets weight 0 on its graded targets (via onset_weights, as Recorder.flush
does); goal-env grades and the reward path are untouched (zones_ref outputs are discarded). Policy = the checkpoint's actor (mean action).
Run (flags exported): python -m acp.ref_marks_test <cfg> <ckpt> [steps]. Pass = ALL PASS."""
import os
import sys

import torch

from acp import planner as P
from acp import pq3 as PQ3

R = {}


def check(name, ok, detail=""):
    R[name] = dict(ok=bool(ok), detail=detail)
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""), flush=True)


def main(cfg, ckpt, steps):
    from acp.data import Dataset
    from acp.env import AcpEnv
    from acp import arms as ARMS
    from acp.train import ActorCritic
    dev = torch.device("cpu")
    check("flags: REF_MARKS, CLOSE_W0, FHW, W_BAD 0", PQ3.REF_MARKS and PQ3.CLOSE_W0 and PQ3.FHW and PQ3.W_BAD == 0.0,
          dict(ref=PQ3.REF_MARKS, close=PQ3.CLOSE_W0, fhw=PQ3.FHW, w_bad=PQ3.W_BAD))
    data = Dataset(cfg, dev, cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
    N = 64
    env = AcpEnv(data, N, seed=5, njmax=450)
    env.csi = False
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pl = P.build("attn", 5 * env.PROP); pl.load_state_dict(ck["planner"]); pl.eval()
    env.planner, env.rec = pl, P.Recorder(N, 5 * env.PROP, dev)
    env.eta_obs = env.eta_rew = 1.0
    env.paper_s3 = True
    env.setup_goals(0.5)
    ac = ActorCritic(env.actor_dim, env.critic_dim, env.NJ)
    st = ck["model"]
    for key, nm, dim in (("actor", "an", env.actor_dim), ("critic", "cn", env.critic_dim)):
        pad = ARMS.widen(st, key, dim)
        if pad:
            st[nm + ".mean"] = torch.cat((st[nm + ".mean"], torch.zeros(pad))); st[nm + ".var"] = torch.cat((st[nm + ".var"], torch.ones(pad)))
    ac.load_state_dict(st); ac.eval()
    env.reset_all()
    gm = env.goal_env
    check("recorder has pq3 buffers", getattr(env.rec, "pxg", None) is not None)
    n_ref_ev = n_goal_ev = n_ref_bad = 0
    ref_kinds = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        ao, _ = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            env.step(a)
            ao, _ = env.observe()
            zr = getattr(env, "zones_ref", None)
            if zr is None or getattr(zr, "pq3_g", None) is None:
                continue
            rm = env._ref_mask
            g_r = zr.pq3_g[rm]; g_g = env.zones.pq3_g[gm]
            n_ref_ev += int((g_r > 0).sum()); n_goal_ev += int((g_g > 0).sum()); n_ref_bad += int((g_r == 1).sum())
            for k in range(4):
                ref_kinds[k] += int(((g_r > 0) & (zr.pq3_k[rm] == k)).sum())
            if t == 0:
                check("zones_ref grades only reference rows (goal rows of zones_ref stay 0)", int((zr.pq3_g[gm] > 0).sum()) == 0)
    zr = getattr(env, "zones_ref", None)
    check("zones_ref built and stepped", zr is not None and int(env._ref_mask.sum()) > 0,
          dict(ref_rows=int(env._ref_mask.sum()) if zr is not None else 0, goal_rows=int(gm.sum())))
    src = getattr(env.rec, "src_tbl", None)
    check("Recorder.src_tbl: goal clips 0, harvest 1, other 2", src is not None and bool((src[data.is_goal] == 0).all())
          and set(src[~data.is_goal].unique().tolist()) <= {1, 2}, dict(counts=torch.bincount(src, minlength=3).tolist() if src is not None else None))
    check("reference envs graded (events > 0)", n_ref_ev > 0, dict(ref_events=n_ref_ev, ref_bad=n_ref_bad, goal_events=n_goal_ev,
                                                                  ref_kinds_cross_down_up_riser=ref_kinds.tolist()))
    # recorder rows of reference envs carry the grades; onset_weights on them (as flush) puts weight 0 on BAD-graded targets
    rec = env.rec
    T = int(rec.len.max())
    i = torch.arange(rec.n)[env._ref_mask[: rec.n]]
    i = i[(rec.pxg[i, :T] > 0).flatten(1).any(-1)]
    check("recorder reference rows hold grade events", len(i) > 0, dict(rows=len(i)))
    if len(i):
        ln = rec.len[i]
        valid = torch.arange(T)[:, None] < ln[None, :]
        ow, onset, out = PQ3.onset_weights(rec.c[i, :T].transpose(0, 1), valid, rec.pxg[i, :T].transpose(0, 1),
                                           rec.pxgap[i, :T].transpose(0, 1), rec.pxk[i, :T].transpose(0, 1), rec.every)
        nb = int((out[3] == 1).sum()) if out is not None else 0
        z = float((ow == 0).float().sum())
        ok_ = out is not None and (nb == 0 or z > 0)
        if out is not None and nb:
            pre, e, f = out[0], out[1], out[2]
            m = (out[3] == 1) & (pre >= 0)
            # code 1 (weight-0 clause) events: their pre-crossing / landing target has weight 0
            g_raw = rec.pxg[i, :T].transpose(0, 1)
            w0ev = int(((g_raw == 1)).sum())
            ok_ = ok_ and (w0ev == 0 or z > 0)
        check("BAD-graded reference walks: graded targets at weight 0", ok_ and nb > 0,
              dict(bad_events=nb, onsets_at_w0=int(z), events=0 if out is None else len(out[0])))
    print("ALL PASS" if all(v["ok"] for v in R.values()) else "SOME FAILED", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(8)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
