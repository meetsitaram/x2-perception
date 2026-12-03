"""Data-parallel PPO for the ACP trainer: one process per GPU, one run (2026-11-30).

Switch: ACP_DIST=1 (set by ops/dist_rank.sh under torchrun). Without it every function below returns exactly the expression
train.py used before, so the single-GPU trainer is unchanged bit for bit.

Scheme (detail and reasons in the docstrings):
- every count flag of train.py (--envs, --rec-envs, --replay, --probe-envs) and the planner batch are TOTALS over the ranks;
  each rank simulates its share. The world-size-W run then makes the same update as one GPU with the total (strong scaling).
  Weak scaling = multiply those flags by W.
- actor / critic / V_fs / planner gradients are averaged over ranks before clipping, so the weights stay identical.
- the loss denominators that count samples (stage-3 warm-up and per-critic means) use the global count (count()).
- observation normalisers merge the global batch moments every step (moments()); advantage normalisation is global (normalize());
  the KL that drives the adaptive LR is the global mean (mean()).
- curriculum levels are per environment in env.py (each env promotes on its own EMA): nothing to synchronise. The env -> family
  layout of rank r equals the slice [r*N, (r+1)*N) of the single-GPU layout (env.id0), so a gathered checkpoint is exactly a
  single-GPU checkpoint of the total environment count, and a single-GPU checkpoint shards back (shard_ckpt / full_ckpt).
- statistics that steer training (per-set finish for the ramp gate, eta) are reduced every iteration (reduce_iter), so every
  rank takes the same decisions; logging, metrics, heartbeat and checkpoints are written by rank 0 only.
- planner: one hindsight replay per rank (its own environments), each rank draws 4096 / W per update, gradients averaged.
"""
from __future__ import annotations

import math
import os

import torch
import torch.distributed as dist

ON = os.environ.get("ACP_DIST") == "1"
rank, world = 0, 1

# it_acc keys that are counts (summed over ranks); every other key is a per-step mean over a rank's environments (averaged)
SUM_KEYS = {"done", "term", "finished", "bad", "term_pos", "term_rot", "timeout", "place_sum", "place_n", "goal_done", "goal_success",
            "goal_fall", "hs_adm", "hs_clean"}


def init():
    """Join the process group (torchrun sets RANK / WORLD_SIZE / MASTER_ADDR). Backend: nccl on GPUs, gloo for the CPU test."""
    global rank, world
    if not ON:
        return
    if not dist.is_initialized():
        dist.init_process_group(backend=os.environ.get("ACP_DIST_BACKEND", "nccl"))
    rank, world = dist.get_rank(), dist.get_world_size()


def is_main():
    return rank == 0


def split(n, exact=False):
    """A total over the ranks -> this rank's share (environment counts must divide exactly)."""
    if not ON:
        return n
    if exact:
        assert n % world == 0, f"{n} is not divisible by the {world} ranks"
    return max(1, n // world)


def seed(s):
    """Rank 0 keeps the run's seed (a 1-rank run equals the plain trainer); other ranks get their own simulator / sampling stream."""
    return s + 1000003 * rank if ON else s


def _ar(t, op=None):
    dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


def moments(x):
    """Batch size, mean and (biased) variance over dim 0 for Norm.update. Distributed: of the union of all ranks' rows (float64
    sums, one all-reduce), so every rank's normaliser makes the update one GPU would make with all the rows. Empty rows allowed."""
    if not ON:
        return x.shape[0], x.mean(0), x.var(0, unbiased=False)
    x64 = x.double()
    pk = torch.cat((torch.tensor([float(x.shape[0])], dtype=torch.float64, device=x.device), x64.sum(0), (x64 * x64).sum(0)))
    _ar(pk)
    d = x.shape[1]
    n = pk[0].clamp(min=1.0)
    mu = pk[1:1 + d] / n
    var = (pk[1 + d:] / n - mu * mu).clamp(min=0.0)
    return pk[0].to(x.dtype), mu.to(x.dtype), var.to(x.dtype)


def normalize(x):
    """(x - mean) / (std + 1e-8) with the mean and the unbiased std of the union over ranks (advantage normalisation)."""
    if not ON:
        return (x - x.mean()) / (x.std() + 1e-8)
    x64 = x.double()
    pk = _ar(torch.stack((torch.tensor(float(x.numel()), dtype=torch.float64, device=x.device), x64.sum(), (x64 * x64).sum())))
    n = pk[0]
    mu = pk[1] / n.clamp(min=1.0)
    var = ((pk[2] - n * mu * mu) / (n - 1).clamp(min=1.0)).clamp(min=0.0)
    return ((x64 - mu) / (var.sqrt() + 1e-8)).to(x.dtype)


def mean(x):
    """Mean over ranks of a scalar tensor (the minibatch KL: equal minibatch sizes, so this is the global KL)."""
    if not ON:
        return x
    return _ar(x.detach().clone().float()) / world


def count(c):
    """A loss denominator that counts this rank's samples -> the global count / W. With gradients averaged over ranks,
    sum_r (local sum / (C / W)) / W = global sum / C: the single-GPU ratio."""
    if not ON:
        return c
    return _ar(c.detach().clone().float()) / world


def total(x):
    """Sum over ranks of a scalar (logging of counters: recorded episodes, replay size)."""
    if not ON:
        return x
    s = float(_ar(torch.tensor(float(x), dtype=torch.float64, device=_dev())))
    return int(round(s)) if isinstance(x, int) else s


def masked_mean(x, sel):
    """x[sel].float().mean() over all ranks (per-family goal level)."""
    if not ON:
        return x[sel].float().mean()
    pk = _ar(torch.stack(((x.float() * sel.float()).sum().double(), sel.double().sum())))
    return (pk[0] / pk[1]).float() if float(pk[1]) > 0 else torch.tensor(float("nan"))


def any_true(b):
    """A Python bool that guards a collective must be the same on every rank: true if true on any."""
    if not ON:
        return b
    return bool(_ar(torch.tensor(float(bool(b)), device=_dev()), dist.ReduceOp.MAX) > 0)


def all_true(b):
    if not ON:
        return b
    return bool(_ar(torch.tensor(float(bool(b)), device=_dev()), dist.ReduceOp.MIN) > 0)


def from_main(b):
    """Rank 0's decision (time-based saves)."""
    if not ON:
        return b
    t = torch.tensor(float(bool(b)), device=_dev())
    dist.broadcast(t, 0)
    return bool(t > 0)


def _dev():
    return torch.device("cuda") if dist.get_backend() == "nccl" else torch.device("cpu")


def allreduce_grads(params):
    """Average the gradients over ranks in one flat all-reduce (before clip_grad_norm_, so clipping sees the global gradient).
    A parameter without a gradient gets zeros (with torch.where in the losses every trainable parameter has one in practice)."""
    if not ON:
        return
    ps = [p for p in params if p.requires_grad]
    for p in ps:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in ps])
    _ar(flat).div_(world)
    o = 0
    for p in ps:
        k = p.numel(); p.grad.copy_(flat[o:o + k].view_as(p)); o += k


def broadcast(*mods):
    """Rank 0's parameters and buffers (normaliser statistics) to every rank, once after loading."""
    if not ON:
        return
    for m in mods:
        if m is not None:
            for t in list(m.parameters()) + list(m.buffers()):
                dist.broadcast(t.data, 0)


def in_sync(*mods):
    """True if every rank holds rank 0's weights exactly (checked at checkpoints; a drift is re-broadcast and printed)."""
    if not ON:
        return True
    ts = [t.detach().double().sum() for m in mods if m is not None for t in list(m.parameters()) + list(m.buffers())]
    s = torch.stack(ts)
    s0 = s.clone(); dist.broadcast(s0, 0)
    ok = all_true(bool((s == s0).all()))
    if not ok:
        print(f"[dist] rank {rank}: weights drifted from rank 0; re-broadcast", flush=True)
        broadcast(*mods)
    return ok


def reduce_iter(it_acc, sums, means):
    """Per-iteration statistics, in place, before anything reads them: it_acc (counts summed, per-step means averaged), the
    tensors in `sums` (per-set done / finish counts, plan_stats) summed, the lists in `means` (kls, vls, pls, vgl) averaged.
    The ramp gate and eta read these, so all ranks keep the same schedule."""
    if not ON:
        return
    keys = sorted(it_acc)
    v = torch.stack([torch.as_tensor(it_acc[k], dtype=torch.float64, device=_dev()).reshape(()) for k in keys])
    w = torch.tensor([1.0 if k in SUM_KEYS else 1.0 / world for k in keys], dtype=torch.float64, device=v.device)
    _ar(v)
    for k, x in zip(keys, (v * w).unbind()):
        it_acc[k] = x.float()
    for t in sums:
        if t is not None:
            _ar(t)
    for lst in means:
        if lst:
            s = _ar(torch.stack([torch.as_tensor(x, dtype=torch.float32, device=_dev()).reshape(()) for x in lst])) / world
            lst[:] = list(s.unbind())


def reduce_log(acc, ep, set_done, set_fin):
    """The log.jsonl accumulators: acc (per-step means) averaged, ep (episode counts) and the per-set counts summed."""
    if not ON:
        return
    reduce_iter(acc, [set_done, set_fin], [])                       # acc has no SUM_KEYS: all averaged
    ks = sorted(ep)
    v = _ar(torch.tensor([float(ep[k]) for k in ks], dtype=torch.float64, device=_dev()))
    for k, x in zip(ks, v.tolist()):
        ep[k] = x


def fix_row(row):
    """Totals in the rank-0 rows: environment count, samples and throughput of the whole run."""
    if ON:
        for k in ("envs", "env_steps", "env_steps_total_this_process", "env_steps_per_s", "fps"):
            if k in row:
                row[k] = row[k] * world
        row["dist_world"] = world
    return row


ENV_KEYS = ("phase", "g_level", "g_fam", "g_ema")                    # per-environment checkpoint tensors


def shard_ckpt(ck, n_local):
    """A checkpoint of the total environment count (single-GPU or gathered) -> this rank's slice of the per-env tensors."""
    if not ON or ck is None:
        return ck
    for k in ENV_KEYS:
        t = ck.get(k)
        if t is not None and t.dim() >= 1 and t.shape[0] == n_local * world:
            ck[k] = t[rank * n_local:(rank + 1) * n_local].clone()
    return ck


def full_ckpt(ck):
    """Gather the per-env tensors of all ranks in rank order (collective: every rank calls it): the saved checkpoint is then
    the one a single GPU with the total environment count would write, and loads in the plain trainer and the exporter."""
    if not ON:
        return ck
    for k in ENV_KEYS:
        t = ck.get(k)
        if t is not None:
            parts = [torch.empty_like(t) for _ in range(world)]
            dist.all_gather(parts, t.contiguous())
            ck[k] = torch.cat(parts)
    return ck

