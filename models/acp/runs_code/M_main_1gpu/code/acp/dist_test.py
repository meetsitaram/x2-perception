"""CPU test of the multi-GPU switch (acp/dist.py), no GPU, no simulator (2026-11-30).

    cd models/acp/code && python -m acp.dist_test

The simulator (MuJoCo Warp) and the data cannot run here, so the PPO update is tested in isolation: real Norm / ActorCritic / mlp /
constants from acp.train, the real planner and planner_loss, the real AcpEnv.setup_goals (env.py is imported with its GPU-only
dependencies stubbed), and an update step that copies train.py's lines 371-442 with the D calls at the same places.
Checks:
  A. switch off: D.moments / D.normalize / setup_goals(id0=0) are bit-identical to the old expressions (default unchanged)
  B. gloo, 2 ranks x N envs vs 1 process x 2N envs on the same data and the same global minibatches (stage 1 and stage 3 with
     warm-up): normaliser statistics, advantages, actor / critic / V_fs weights, lr after several iterations; weights identical
     across ranks (bit for bit); planner: identical across ranks, close to the 1-process update
  C. a checkpoint written by the 2-rank run (rank 0, gathered per-env tensors) loads in the single-process path: model state,
     g_level / g_fam equal to a 2N single-GPU layout (train.py's "same families and layout" branch), shards back on resume
"""
from __future__ import annotations

import os
import sys
import types
from unittest import mock


def _stub_imports():
    for name in ("mujoco", "mujoco_warp", "warp", "joblib", "gear_sonic", "gear_sonic.supermimic", "gear_sonic.supermimic.assets",
                 "gear_sonic.supermimic.kinematics", "gear_sonic.supermimic.motion", "gear_sonic.supermimic.terrain",
                 "simcheck", "simcheck.episode_end", "simcheck.alarm"):
        if name not in sys.modules:
            sys.modules[name] = mock.MagicMock(name=name)


_stub_imports()
import torch                                                                  # noqa: E402
import torch.distributed as dist                                              # noqa: E402
import torch.nn as nn                                                         # noqa: E402

from acp import dist as D                                                     # noqa: E402
from acp import train as T                                                    # noqa: E402
from acp import planner as P                                                  # noqa: E402
from acp.env import AcpEnv                                                    # noqa: E402

AD, CD, GD, ACT = 12, 16, 10, 4          # actor / critic / goal-critic inputs, actions
N2, STEPS, ITERS = 64, T.STEPS, 3         # total envs (each of 2 ranks: 32)
SHARE = 0.5
FAMS = ["fa", "fb", "fc"]


def make_data(it, n_tot):
    """Deterministic 'rollout' of the whole run for iteration it (all ranks build the same tensors and take their slice)."""
    g = torch.Generator().manual_seed(1000 + it)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(ao=r(STEPS, n_tot, AD) * 2 + 1, co=r(STEPS, n_tot, CD) * 3 - 2, cg=r(STEPS, n_tot, GD), a=r(STEPS, n_tot, ACT),
                r=r(STEPS, n_tot), done=(torch.rand(STEPS, n_tot, generator=g) < 0.05).float(), last_co=r(n_tot, CD), last_cg=r(n_tot, GD))


def goal_mask(n, id0):
    e = types.SimpleNamespace(N=n, dev=torch.device("cpu"), id0=id0,
                              data=types.SimpleNamespace(is_goal=torch.ones(1, dtype=torch.bool), goal_families=FAMS))
    AcpEnv.setup_goals(e, SHARE)
    return e.goal_env, e.g_fam


def perms(it, n_tot, ranks):
    """Rank-local minibatch partitions (each rank: randperm of its own flat batch, 8 chunks) and the matching global minibatches
    of the 1-process reference (union of the ranks' minibatch j, in global flat indices s * n_tot + e)."""
    n = n_tot // ranks
    B = STEPS * n
    loc, glob = [], []
    for ep in range(T.EPOCHS):
        per_rank = [torch.randperm(B, generator=torch.Generator().manual_seed(7 + 100 * it + 10 * ep + r)).chunk(T.MINIBATCHES) for r in range(ranks)]
        loc.append(per_rank)
        glob.append([torch.cat([(c // n) * n_tot + r * n + (c % n) for r, c in enumerate(cs)]) for cs in zip(*per_rank)])
    return loc, glob


def iteration(ac, opt, vfs, vfs_n, vopt, lr, data, gm, mbs, stage, warm, target_kl=0.01, ent=0.002):
    """train.py's rollout bookkeeping (normaliser updates, values, log-probs), GAE, advantage normalisation and PPO epochs."""
    N = gm.shape[0]
    B = N * STEPS
    buf = {k: torch.zeros(STEPS, N, *s) for k, s in dict(v=(), logp=(), mu=(ACT,), std=(ACT,)).items()}
    with torch.no_grad():
        for s in range(STEPS):
            ao, co, cg = data["ao"][s], data["co"][s], data["cg"][s]
            ac.an.update(ao)
            if stage == 3:
                if D.any_true(bool((~gm).any())):
                    ac.cn.update(co[~gm])
                vfs_n.update(cg[gm])
            else:
                ac.cn.update(co)
            dist_ = ac.dist(ao)
            v = ac.value(co)
            if stage == 3:
                v = torch.where(gm, vfs(vfs_n(cg)).squeeze(-1), v)
            a = data["a"][s]
            buf["v"][s], buf["logp"][s], buf["mu"][s], buf["std"][s] = v, dist_.log_prob(a).sum(-1), dist_.mean, dist_.stddev
        last_v = ac.value(data["last_co"])
        if stage == 3:
            last_v = torch.where(gm, vfs(vfs_n(data["last_cg"])).squeeze(-1), last_v)
        adv = torch.zeros_like(data["r"]); g = torch.zeros(N)
        for s in reversed(range(STEPS)):
            nv = last_v if s == STEPS - 1 else buf["v"][s + 1]
            nd = 1.0 - data["done"][s]
            g = data["r"][s] + T.GAMMA * nv * nd - buf["v"][s] + T.GAMMA * T.LAM * nd * g
            adv[s] = g
        ret = adv + buf["v"]
        if stage == 3:
            for msk in (gm, ~gm):
                if D.any_true(bool(msk.any())):
                    adv[:, msk] = D.normalize(adv[:, msk])
        else:
            adv = D.normalize(adv)
    flat = {k: x.reshape(B, *x.shape[2:]) for k, x in list(data.items())[:4] + list(buf.items())}
    adv_f, ret_f = adv.reshape(B), ret.reshape(B)
    gm_f = gm.unsqueeze(0).expand(STEPS, -1).reshape(B)
    for ep_mbs in mbs:
        for mb in ep_mbs:
            dist_ = ac.dist(flat["ao"][mb]); logp = dist_.log_prob(flat["a"][mb]).sum(-1); v = ac.value(flat["co"][mb])
            with torch.no_grad():
                mu0, s0 = flat["mu"][mb], flat["std"][mb]
                kl = (torch.log(dist_.stddev / s0) + (s0**2 + (mu0 - dist_.mean) ** 2) / (2 * dist_.stddev**2) - 0.5).sum(-1).mean()
                kl = D.mean(kl)
                if kl > 2 * target_kl:
                    lr = max(1e-5, lr / 1.5)
                elif kl < target_kl / 2 and kl > 0:
                    lr = min(1e-2, lr * 1.5)
                for gp in opt.param_groups:
                    gp["lr"] = lr
            ratio = (logp - flat["logp"][mb]).exp(); a_ = adv_f[mb]
            if warm:
                pw = (~gm_f[mb]).float()
                pl_ = -(torch.min(ratio * a_, ratio.clamp(1 - T.CLIP, 1 + T.CLIP) * a_) * pw).sum() / D.count(pw.sum()).clamp(min=1.0)
            else:
                pl_ = -torch.min(ratio * a_, ratio.clamp(1 - T.CLIP, 1 + T.CLIP) * a_).mean()
            v0 = flat["v"][mb]
            if stage == 3:
                g_ = gm_f[mb]
                v = torch.where(g_, vfs(vfs_n(flat["cg"][mb])).squeeze(-1), v)
            vc = v0 + (v - v0).clamp(-T.CLIP, T.CLIP)
            vle = torch.max((v - ret_f[mb]) ** 2, (vc - ret_f[mb]) ** 2)
            if stage == 3:
                vl = (vle * (~g_).float()).sum() / D.count((~g_).float().sum()).clamp(min=1.0)
                vlg = (vle * g_.float()).sum() / D.count(g_.float().sum()).clamp(min=1.0)
                loss = pl_ + T.VCOEF * (vl + vlg) - ent * dist_.entropy().sum(-1).mean()
            else:
                loss = pl_ + T.VCOEF * vle.mean() - ent * dist_.entropy().sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            if vopt is not None:
                vopt.zero_grad(set_to_none=True)
            loss.backward()
            D.allreduce_grads(list(ac.parameters()) + (list(vfs.parameters()) if vfs is not None else []))
            if not GRADS:                                                     # first minibatch: the averaged gradient itself
                GRADS.append(torch.cat([p.grad.reshape(-1).double() for p in list(ac.parameters()) + (list(vfs.parameters()) if vfs is not None else [])]))
            nn.utils.clip_grad_norm_(ac.parameters(), T.GRADNORM); opt.step()
            if vopt is not None:
                nn.utils.clip_grad_norm_(vfs.parameters(), T.GRADNORM); vopt.step()
    return lr, adv


def build(stage):
    torch.manual_seed(0)
    ac = T.ActorCritic(AD, CD, ACT); opt = torch.optim.Adam(ac.parameters(), lr=T.LR0)
    vfs = vfs_n = vopt = None
    if stage == 3:
        vfs, vfs_n = T.mlp(GD, 1), T.Norm(GD); vopt = torch.optim.Adam(vfs.parameters(), lr=1e-3)
    pl = P.build("attn", 40); popt = torch.optim.Adam(pl.parameters(), lr=1e-4)
    return ac, opt, vfs, vfs_n, vopt, pl, popt


def planner_batch(it, n):
    g = torch.Generator().manual_seed(500 + it)
    return (torch.randn(n, 40, generator=g), torch.randn(n, P.NP, generator=g), torch.randn(n, 3, generator=g),
            torch.randn(n, P.NB, 3, generator=g) * 0.3, torch.rand(n, P.NB, generator=g) < 0.5)


def run(stage, ranks, rank):
    """One training run of ITERS iterations; returns the modules, lr and the last advantages (this rank's share)."""
    n = N2 // ranks
    ac, opt, vfs, vfs_n, vopt, pl, popt = build(stage)
    if rank:                                                                  # other ranks start from other weights: broadcast fixes it
        with torch.no_grad():
            for p in ac.parameters():
                p.add_(1.0)
    D.broadcast(ac, pl, vfs, vfs_n)
    gm, _ = goal_mask(n, rank * n) if stage == 3 else (torch.zeros(n, dtype=torch.bool), None)
    lr = T.LR0
    PB = 64 // ranks
    for it in range(ITERS):
        full = make_data(it, N2)
        data = {k: (x[:, rank * n:(rank + 1) * n] if x.dim() == 3 or k in ("r", "done") else x[rank * n:(rank + 1) * n]) for k, x in full.items()}
        loc, glob = perms(it, N2, 2)
        mbs = [ep[rank] for ep in loc] if ranks == 2 else glob
        lr, adv = iteration(ac, opt, vfs, vfs_n, vopt, lr, data, gm, mbs, stage, warm=(stage == 3 and it < 2))
        hist, scan, goal, pos, occ = planner_batch(it, 64)                    # planner: rank r takes its share of the 64 samples
        sl = slice(rank * PB, (rank + 1) * PB)
        lp, _, _ = P.planner_loss(pl, hist[sl], goal[sl], scan[sl], pos[sl], occ[sl])
        popt.zero_grad(set_to_none=True); lp.backward(); D.allreduce_grads(pl.parameters()); popt.step()
        if len(GRADS) == 1:
            GRADS.append(torch.cat([p.grad.reshape(-1).double() for p in pl.parameters() if p.grad is not None]))
    g = list(GRADS); GRADS.clear()
    return ac, vfs, vfs_n, pl, lr, adv, g


GRADS = []


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def flatw(*mods, buffers=True):
    return torch.cat([t.detach().reshape(-1).double() for m in mods if m is not None for t in list(m.parameters()) + (list(m.buffers()) if buffers else [])])


def worker(rank, ranks, port, out):
    os.environ.update(MASTER_ADDR="<public-ip>", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(ranks), ACP_DIST_BACKEND="gloo")
    D.ON = True
    torch.set_num_threads(2)
    D.init()
    res = {}
    for stage in (1, 3):
        ac, vfs, vfs_n, pl, lr, adv, grads = run(stage, ranks, rank)
        res["g%d" % stage] = grads
        w = flatw(ac, vfs, vfs_n, buffers=False); wp = flatw(pl, buffers=False)
        ws = [torch.empty_like(w) for _ in range(ranks)]; dist.all_gather(ws, w)
        wps = [torch.empty_like(wp) for _ in range(ranks)]; dist.all_gather(wps, wp)
        advs = [torch.empty_like(adv) for _ in range(ranks)]; dist.all_gather(advs, adv)
        res[stage] = dict(w=w, wp=wp, lr=lr, adv=torch.cat(advs, 1), same=max(float((x - ws[0]).abs().max()) for x in ws),
                          same_p=max(float((x - wps[0]).abs().max()) for x in wps), an=(ac.an.mean.clone(), ac.an.var.clone(), float(ac.an.count)))
        if stage == 3:                                                        # C: checkpoint of the 2-rank run
            n = N2 // ranks
            gm, gf = goal_mask(n, rank * n)
            g_level = torch.where(gm, torch.arange(n) % 5 + rank * 10, torch.zeros(n, dtype=torch.long))
            ck = dict(model=ac.state_dict(), lr=lr, it=ITERS, phase=torch.linspace(0, 1, n) + rank, g_level=g_level, g_fam=gf,
                      g_ema=g_level.float() / 10, goal_families=FAMS, vfs=vfs.state_dict(), vfs_norm=vfs_n.state_dict(), planner=pl.state_dict())
            ck = D.full_ckpt(ck); res["in_sync"] = D.in_sync(ac, pl, vfs, vfs_n)
            if D.is_main():
                torch.save(ck, out + ".ckpt.pt")
    if rank == 0:
        torch.save(res, out)
    dist.barrier(); dist.destroy_process_group()


def check_default():
    """A: switch off, bit-identical to the old expressions."""
    D.ON = False
    x = torch.randn(1000, 33) * 5 + 3
    nm = T.Norm(33); nm.update(x); nm.update(x[:10] * 2)
    m, v, c = torch.zeros(33), torch.ones(33), torch.tensor(1e-4)            # the old Norm.update, verbatim
    for xx in (x, x[:10] * 2):
        b = xx.shape[0]; tot = c + b; d = xx.mean(0) - m
        v = (v * c + xx.var(0, unbiased=False) * b + d**2 * c * b / tot) / tot; m = m + d * b / tot; c = tot
    a = torch.randn(24, 500)
    gm_new, gf_new = goal_mask(1000, 0)
    i = torch.arange(1000, dtype=torch.float64); gm_old = torch.floor((i + 1) * SHARE) > torch.floor(i * SHARE)
    k = torch.cumsum(gm_old.long(), 0) - 1; gf_old = torch.where(gm_old, torch.tensor([0, 1, 2])[k.clamp(min=0) % 3], torch.zeros_like(k))
    ok = dict(norm=torch.equal(nm.mean, m) and torch.equal(nm.var, v), adv=torch.equal(D.normalize(a), (a - a.mean()) / (a.std() + 1e-8)),
              layout=torch.equal(gm_new, gm_old) and torch.equal(gf_new, gf_old), split=D.split(36000) == 36000 and D.seed(5) == 5)
    print("A switch off, bit-identical:", ok)
    return all(ok.values())


def main():
    import torch.multiprocessing as mp
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"acp_dist_test_{os.getpid()}.pt")
    okA = check_default()
    mp.start_processes(worker, args=(2, 29500 + os.getpid() % 1000, tmp), nprocs=2, join=True, start_method="spawn")
    two = torch.load(tmp, weights_only=False)
    D.ON = False
    okB = True
    for stage in (1, 3):
        ac, vfs, vfs_n, pl, lr, adv, g1 = run(stage, 1, 0)
        w, wp = flatw(ac, vfs, vfs_n, buffers=False), flatw(pl, buffers=False)
        r, g2 = two[stage], two["g%d" % stage]
        b0 = build(stage); w0, wp0 = flatw(b0[0], b0[2], buffers=False), flatw(b0[5], buffers=False)
        gt, gp = rel(g2[0], g1[0]), rel(g2[1], g1[1])                       # first averaged gradient vs the 1-process gradient
        dw, dp = rel(r["w"] - w0, w - w0), rel(r["wp"] - wp0, wp - wp0)       # whole training update, relative
        da = float((r["adv"] - adv).abs().max())
        dn = float((r["an"][0] - ac.an.mean).abs().max()), float((r["an"][1] - ac.an.var).abs().max() / ac.an.var.abs().max())
        print(f"B stage {stage}: ranks identical (max |diff|) tracker {r['same']:.1e} planner {r['same_p']:.1e}; 2 ranks vs 1 process (relative): "
              f"tracker gradient {gt:.1e}, tracker update after {ITERS} it x 40 minibatches {dw:.1e}, advantages max|diff| {da:.1e}, obs-norm mean "
              f"{dn[0]:.1e} var {dn[1]:.1e}, count {r['an'][2]:.0f} vs {float(ac.an.count):.0f}, lr {r['lr']:.2e} vs {lr:.2e}; "
              f"planner gradient {gp:.1e}, planner update {dp:.1e}")
        okB &= (r["same"] == 0 and r["same_p"] == 0 and gt < 1e-5 and dw < 1e-2 and da < 1e-4 and dn[0] < 1e-5 and dn[1] < 1e-5
                and abs(r["lr"] - lr) < 1e-12 and gp < 0.1)
    # C: the 2-rank checkpoint in the single-process path (train.py's load lines, N = 2N envs)
    ck = torch.load(tmp + ".ckpt.pt", map_location="cpu", weights_only=False)
    ac1 = T.ActorCritic(AD, CD, ACT); ac1.load_state_dict(ck["model"])
    gm1, gf1 = goal_mask(N2, 0)
    okC = dict(load=True, sync=bool(two["in_sync"]), shapes=ck["g_level"].shape[0] == N2 and ck["phase"].shape[0] == N2,
               layout=torch.equal(ck["g_fam"], gf1) and ck["goal_families"] == FAMS,               # -> env.g_level.copy_(ck["g_level"])
               levels=torch.equal(ck["g_level"][N2 // 2:][gm1[N2 // 2:]] // 10, torch.ones(int(gm1[N2 // 2:].sum()), dtype=torch.long)))
    D.ON, D.rank, D.world = True, 1, 2                                                           # resume on 2 ranks: rank 1's slice
    sh = D.shard_ckpt(dict(ck), N2 // 2); D.ON, D.rank, D.world = False, 0, 1
    okC["shard"] = torch.equal(sh["g_fam"], goal_mask(N2 // 2, N2 // 2)[1]) and torch.equal(sh["phase"], ck["phase"][N2 // 2:])
    print("C 2-rank checkpoint in the 1-GPU path:", okC)
    for f in (tmp, tmp + ".ckpt.pt"):
        os.remove(f)
    ok = okA and okB and all(okC.values())
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
