"""ACP contact planner (arXiv 2610.31608): hindsight labels from the tracker's own successful rollouts, the paper's
attention planner and its MLP baseline (Table S3), the planner loss (Eq. 1-2), training on the CPU, ONNX export.

Ported from the earlier X2 work (gwbc-v6 scripts/acp/stage2/planner_data.py and planner.py: same hindsight rule and the
same Gaussian-over-scan-points loss), changed to the paper's interface: nine bodies, the tracker's own 5-step
proprioceptive history + goal command + 17 x 11 scan as input (no privileged base velocity), scan centred on the base
([-0.8, 0.8] x [-0.5, 0.5] m), targets chosen among the scan points (top-k, k = 1). No SuperMimic rollout or label is read.

    python -m acp.planner label ROLLOUTS.pt DATA.pt
    python -m acp.planner train DATA.pt OUT.pt [--arch attn|mlp] [--epochs 30]
    python -m acp.planner export OUT.pt OUT.onnx
"""
from __future__ import annotations

import sys
import time

import os
import numpy as np
# POOL>
from acp import pool as POOL                                     # planner pool redesign switches (acp/pool.py; default off)
# <POOL
import torch
import torch.nn as nn
import torch.nn.functional as F

L, Wd, NP, NB = 17, 11, 187, 9
SIGMA_A, HORIZON, MIN_SEG, SETTLE = 0.1, 75, 10, 5       # Table S5: 0.1 m; 75 steps; 10 steps. SETTLE: ours (steps after onset)
DECODE_CHUNK = 4096
FOOT_X, FOOT_Y = 0.8, 0.5                                # target footprint in body-yaw coordinates (Table S5)


def grid():
    xs = -0.8 + 0.1 * torch.arange(L, dtype=torch.float32)
    ys = 0.1 * (torch.arange(Wd, dtype=torch.float32) - (Wd - 1) / 2)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.flatten(), gy.flatten()), -1)      # (187, 2), index = ix * 11 + iy (as env._scan)


# ------------------------------------------------------------------ hindsight labels
def label(rollouts: str, out: str):
    d = torch.load(rollouts, map_location="cpu")
    c, pts, root, alive = d["c"], d["pts"], d["root"], d["alive"]            # (T, N, 9), (T, N, 9, 3), (T, N, 4), (T, N)
    T, N = alive.shape
    ok_env = d["success"]                                                    # only successful episodes (paper)
    cf = c.float()
    # onset at t: contact starts at t and lasts at least MIN_SEG steps (shorter segments are discarded)
    cs = torch.cat((torch.zeros(1, N, NB), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    onset = torch.zeros(T, N, NB, dtype=torch.bool)
    onset[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG)
    every = int(d["obs_every"])
    nxt_pos = torch.zeros(N, NB, 3)
    nxt_t = torch.full((N, NB), 10**6, dtype=torch.long)
    lab_pos = torch.zeros(len(d["hist"]), N, NB, 3)
    lab_occ = torch.zeros(len(d["hist"]), N, NB, dtype=torch.bool)
    for t in range(T - 2, -1, -1):                                           # scan the trajectory backward (paper)
        on = onset[t + 1] & alive[t + 1].unsqueeze(-1)
        s = min(t + 1 + SETTLE, T - 1)
        nxt_pos = torch.where(on.unsqueeze(-1), pts[s], nxt_pos)
        nxt_t = torch.where(on, torch.full_like(nxt_t, t + 1), nxt_t)
        if t % every == 0 and t // every < len(lab_pos):
            yaw = root[t, :, 3]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            dp = nxt_pos - root[t, :, None, :3]
            rel = torch.stack((cy[:, None] * dp[..., 0] + sy[:, None] * dp[..., 1], -sy[:, None] * dp[..., 0] + cy[:, None] * dp[..., 1], dp[..., 2]), -1)
            ok = ((nxt_t - t) <= HORIZON) & (rel[..., 0].abs() <= FOOT_X) & (rel[..., 1].abs() <= FOOT_Y)
            lab_pos[t // every] = rel * ok.unsqueeze(-1)
            lab_occ[t // every] = ok
    keep = alive[::every][: len(lab_pos)] & ok_env.unsqueeze(0)
    idx = keep.nonzero()
    ti, ni = idx[:, 0], idx[:, 1]
    data = dict(hist=d["hist"][ti, ni], scan=d["scan"][ti, ni], goal=d["goal"][ti, ni], pos=lab_pos[ti, ni], occ=lab_occ[ti, ni],
                env=ni.clone(), set_id=d["set_id"][ni], set_names=d["set_names"], iteration=d["iteration"])
    torch.save(data, out)
    occ = data["occ"].float().mean(0)
    print(f"[label] {int(ok_env.sum())} successful episodes of {N}, {len(ti)} samples, occupancy per body {[round(float(x), 3) for x in occ]}", flush=True)


def label_core(c, pts, root, valid, every=2):
    """Hindsight labels for trajectories stored time-first: c (T, N, 9) bool, pts (T, N, 9, 3), root (T, N, 4: x, y, z, yaw),
    valid (T, N) bool. Returns per observation step (every-th control step): target (T/every, N, 9, 3) in the body-yaw
    frame relative to the root, and occupancy (T/every, N, 9)."""
    T, N = valid.shape
    dev = c.device
    cf = (c & valid.unsqueeze(-1)).float()
    cs = torch.cat((torch.zeros(1, N, NB, device=dev), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB, device=dev)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    onset = torch.zeros(T, N, NB, dtype=torch.bool, device=dev)
    onset[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG) & valid[1:].unsqueeze(-1)
    K = (T + every - 1) // every
    nxt_pos = torch.zeros(N, NB, 3, device=dev)
    nxt_t = torch.full((N, NB), 10**6, dtype=torch.long, device=dev)
    lab_pos = torch.zeros(K, N, NB, 3, device=dev)
    lab_occ = torch.zeros(K, N, NB, dtype=torch.bool, device=dev)
    for t in range(T - 2, -1, -1):
        on = onset[t + 1]
        s = min(t + 1 + SETTLE, T - 1)
        nxt_pos = torch.where(on.unsqueeze(-1), pts[s], nxt_pos)
        nxt_t = torch.where(on, torch.full_like(nxt_t, t + 1), nxt_t)
        if t % every == 0:
            yaw = root[t, :, 3]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            dp = nxt_pos - root[t, :, None, :3]
            rel = torch.stack((cy[:, None] * dp[..., 0] + sy[:, None] * dp[..., 1], -sy[:, None] * dp[..., 0] + cy[:, None] * dp[..., 1], dp[..., 2]), -1)
            ok = ((nxt_t - t) <= HORIZON) & (rel[..., 0].abs() <= FOOT_X) & (rel[..., 1].abs() <= FOOT_Y)
            lab_pos[t // every] = rel * ok.unsqueeze(-1)
            lab_occ[t // every] = ok
    return lab_pos, lab_occ
# POOL>


def label_weights(c, valid, ev, every=2, ow=None):
    """ACP_POOL_Q target weights, same onset rule as label_core: (T/every, N, 9) = 0.25 where the next contact onset of the body
    (the target label_core picks) is flagged near a contact event (ev (T, N) bool), else 1. Only read where occupancy is True."""
    T, N = valid.shape
    dev = c.device
    cf = (c & valid.unsqueeze(-1)).float()
    cs = torch.cat((torch.zeros(1, N, NB, device=dev), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB, device=dev)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    onset = torch.zeros(T, N, NB, dtype=torch.bool, device=dev)
    onset[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG) & valid[1:].unsqueeze(-1)
    K = (T + every - 1) // every
    nxt_ev = torch.zeros(N, NB, dtype=torch.bool, device=dev)
    lab_w = torch.ones(K, N, NB, device=dev)
    nxt_ow = torch.ones(N, NB, device=dev)                           # pqv3 (ACP_PQ3_FHW): outcome weight of the next onset (acp/pq3.py)
    for t in range(T - 2, -1, -1):
        on = onset[t + 1]
        nxt_ev = torch.where(on, ev[t + 1].unsqueeze(-1).expand(-1, NB), nxt_ev)
        if ow is not None:
            nxt_ow = torch.where(on, ow[t + 1], nxt_ow)
        if t % every == 0:
            lab_w[t // every] = torch.where(nxt_ev, POOL.EV_W, 1.0) * (nxt_ow if ow is not None else 1.0)
    return lab_w
# <POOL


class Replay:
    """The planner's hindsight replay buffer (ring), on the training device."""

    def __init__(self, cap, hist_dim, dev, clip_set=None, balance="none"):
        """clip_set: (n_clips,) data-set index of every clip; balance "set_clip" = balanced sampling over data sets ->
        clips -> frames (the paper's stage-3 rule types -> tiles -> steps applied to stage 2's reference sets; 2026-11-13)."""
        assert balance in ("none", "set_clip"), balance
        assert balance == "none" or clip_set is not None, "balanced sampling needs clip_set"
        self.cap, self.size, self.ptr, self.balance = cap, 0, 0, balance
        self.hist = torch.zeros(cap, hist_dim, dtype=torch.half, device=dev)
        self.scan = torch.zeros(cap, NP, dtype=torch.half, device=dev)
        self.goal = torch.zeros(cap, 3, device=dev)
        self.pos = torch.zeros(cap, NB, 3, device=dev)
        self.occ = torch.zeros(cap, NB, dtype=torch.bool, device=dev)
        self.clip = torch.full((cap,), -1, dtype=torch.long, device=dev)    # source clip of each sample (-1 = unknown)
        self.clip_set = clip_set.to(dev).long() if clip_set is not None else None
        self.n_sets = int(self.clip_set.max()) + 1 if self.clip_set is not None else 0

    def push(self, hist, scan, goal, pos, occ, clip=None):
        n = hist.shape[0]
        if n == 0:
            return
        if clip is None:
            clip = torch.full((n,), -1, dtype=torch.long, device=hist.device)
        if n > self.cap:
            hist, scan, goal, pos, occ, clip = (x[-self.cap:] for x in (hist, scan, goal, pos, occ, clip)); n = self.cap
        idx = (self.ptr + torch.arange(n, device=hist.device)) % self.cap
        self.hist[idx], self.scan[idx], self.goal[idx], self.pos[idx], self.occ[idx] = hist.half(), scan.half(), goal, pos, occ
        self.clip[idx] = clip.long()
        self.ptr = int((self.ptr + n) % self.cap); self.size = min(self.cap, self.size + n)

    def weights(self):
        """Per-sample probability of the balanced rule: 1 / (sets present x clips of its set present x samples of its clip)."""
        c = self.clip[: self.size]
        assert bool((c >= 0).all()), "balanced sampling: samples without a source clip"
        nc = self.clip_set.numel()
        cnt = torch.bincount(c, minlength=nc)                                   # samples per clip
        present = (cnt > 0).nonzero().squeeze(-1)
        cps = torch.bincount(self.clip_set[present], minlength=self.n_sets)      # clips present per set
        n_sets = int((cps > 0).sum())
        return 1.0 / (n_sets * cps[self.clip_set[c]] * cnt[c]).double()

    def indices(self, n):
        if self.balance == "set_clip":
            return torch.multinomial(self.weights().float(), n, replacement=True)
        return torch.randint(0, self.size, (n,), device=self.clip.device)

    def take(self, i):
        return self.hist[i].float(), self.goal[i], self.scan[i].float(), self.pos[i], self.occ[i]

    def sample(self, n):
        return self.take(self.indices(n))

    def set_share(self, i=None):
        """Share per data set of the given sample indices (default: the buffer content); None without clip_set."""
        if self.clip_set is None:
            return None
        c = self.clip[: self.size] if i is None else self.clip[i]
        c = c[c >= 0]
        if c.numel() == 0:
            return None
        h = torch.bincount(self.clip_set[c], minlength=self.n_sets).double()
        return h / h.sum()


class TileReplay(Replay):
    """Stage-3 hindsight buffer as in the paper (Methods, Table S5; state/acp.md 17k): partitioned by terrain tile (tile = a goal
    tile or a reference clip), quality-based eviction (keep the episodes with the lower positive mechanical work per metre of
    initial horizontal goal distance, floor 0.5 m), sampling uniform over types (goal families and reference data sets), then
    tiles of the type, then samples of the tile. Capacity is not given in the paper (ours). Partition size: the capacity shared
    evenly by the tiles present (the paper gives no per-tile size). When the buffer is full, an episode of a tile at or over its
    share replaces that tile's worst episode if it is better, otherwise it is dropped; an episode of a tile under its share
    evicts the worst episode of the largest tile. Slot bookkeeping is on the CPU; the samples stay on the training device."""
    episodic = True

    def __init__(self, cap, hist_dim, dev, clip_type):
        super().__init__(cap, hist_dim, dev, clip_set=clip_type, balance="set_clip")
        self.balance = "type_tile"
        self.used = torch.zeros(cap, dtype=torch.bool, device=dev)
        self.free = np.arange(cap - 1, -1, -1, dtype=np.int64); self.nfree = cap
        self.tile_cnt = np.zeros(self.clip_set.numel(), dtype=np.int64)
        self.tile_eps = {}                                                    # tile -> [episode ids]
        self.eps = {}                                                         # episode id -> (tile, quality, slots)
        self.next_id = 0
        self.stats = dict(added=0, dropped=0, evicted=0)
        # PAD>
        self.pad_cnt, self.eps_pad, self.pad_next = 0, {}, None          # ACP_PAD_ROUTES: samples of pad-driven episodes, capped share
        self.pad_cap = float(os.environ.get("ACP_PAD_REPLAY_CAP", "0.25"))
        # <PAD

    def _evict(self, eid, freed):
        k, q, sl = self.eps.pop(eid)
        # PAD>
        if getattr(self, "eps_pad", None):
            self.pad_cnt -= len(sl) * int(self.eps_pad.pop(eid, False))
        # <PAD
        self.tile_eps[k].remove(eid)
        self.tile_cnt[k] -= len(sl)
        self.free[self.nfree:self.nfree + len(sl)] = sl; self.nfree += len(sl)
        freed.append(sl); self.stats["evicted"] += 1

    def _alloc(self, n, k, q, freed):
        if n > self.cap:
            return None
        while self.nfree < n:
            mine = self.tile_eps.get(k)
            present = int((self.tile_cnt > 0).sum()) + int(self.tile_cnt[k] == 0)
            if mine and self.tile_cnt[k] + n > self.cap / present:
                worst = max(mine, key=lambda e: self.eps[e][1])
                # POOL>
                v_age = self._full_victim_age(mine, q)                        # ACP_POOL_ADMIT=age: a near-tie replaces the oldest
                if v_age is not None:
                    self._evict(v_age, freed); continue
                # <POOL
                if self.eps[worst][1] <= q:
                    return None                                               # not better than this tile's worst: dropped
                self._evict(worst, freed)
            else:
                v = int(self.tile_cnt.argmax())
                if self.tile_cnt[v] == 0:
                    return None
                self._evict(max(self.tile_eps[v], key=lambda e: self.eps[e][1]), freed)
        sl = self.free[self.nfree - n:self.nfree].copy(); self.nfree -= n
        eid = self.next_id; self.next_id += 1
        self.eps[eid] = (k, float(q), sl); self.tile_eps.setdefault(k, []).append(eid); self.tile_cnt[k] += n
        return sl

    # POOL>
    def _full_victim_age(self, mine, q):
        """The tile is at its share: a kept episode the new one replaces by age (QTileReplay, ACP_POOL_ADMIT=age), or None = the paper rule."""
        return None
    # <POOL
    def push_episodes(self, hist, scan, goal, pos, occ, clip, e, q):
        """Samples sorted by episode index e (0..m-1, as Recorder.flush gives them); q (m,) quality per episode (lower = better)."""
        if hist.shape[0] == 0:
            return
        e_c, clip_c, q_c = e.cpu().numpy(), clip.cpu().numpy(), q.float().cpu().numpy()
        cnt = np.bincount(e_c, minlength=len(q_c)); off = np.concatenate(([0], np.cumsum(cnt)))
        freed, src, dst = [], [], []
        # PAD>
        pn_ = getattr(self, "pad_next", None)
        pn_ = pn_.cpu().numpy() if pn_ is not None else None
        self.pad_next = None
        # <PAD
        for j in np.nonzero(cnt)[0]:
            k = int(clip_c[off[j]])
            # PAD>
            # the first pad walk always enters (2026-11-30: with the share taken after the add, a pad walk into a buffer under 3x its
            # length - every fresh run's first flushes - could never enter: 0 pad walks); the cap holds from the second one on
            if pn_ is not None and bool(pn_[j]) and self.pad_cnt > 0 and self.pad_cnt + int(cnt[j]) > self.pad_cap * (self.cap - self.nfree + int(cnt[j])):
                self.stats["pad_dropped"] = self.stats.get("pad_dropped", 0) + 1    # pad samples would exceed their share of the buffer
                continue
            # <PAD
            # POOL>
            self._j = int(j)                                                  # episode index for QTileReplay's Q / age
            # <POOL
            sl = self._alloc(int(cnt[j]), k, q_c[j], freed)
            if sl is None:
                self.stats["dropped"] += 1; continue
            src.append(np.arange(off[j], off[j + 1])); dst.append(sl); self.stats["added"] += 1
            # PAD>
            if pn_ is not None:
                self.eps_pad[self.next_id - 1] = bool(pn_[j]); self.pad_cnt += int(cnt[j]) * int(bool(pn_[j]))
                self.stats["pad_added"] = self.stats.get("pad_added", 0) + int(bool(pn_[j]))
            # <PAD
        if freed:
            f = torch.from_numpy(np.concatenate(freed)).to(self.used.device)
            self.used[f] = False; self.clip[f] = -1
        if dst:
            s = torch.from_numpy(np.concatenate(src)).to(hist.device); d = torch.from_numpy(np.concatenate(dst)).to(self.used.device)
            self.hist[d], self.scan[d], self.goal[d], self.pos[d], self.occ[d] = hist[s].half(), scan[s].half(), goal[s], pos[s], occ[s]
            self.clip[d] = clip[s].long(); self.used[d] = True
            # POOL>
            self._pool_write(s, d)                                            # no-op here (QTileReplay: target weights)
            # <POOL
        self.size = self.cap - self.nfree
        # PAD>
        if pn_ is not None:
            self.stats["pad_share"] = round(self.pad_cnt / max(self.size, 1), 4)
        # <PAD
    # POOL>

    def _pool_write(self, s, d):
        pass
    # <POOL

    def push(self, *a, **k):
        raise RuntimeError("TileReplay takes whole episodes (push_episodes)")

    def weights(self):
        """1 / (types present x tiles of its type present x samples of its tile) on used slots, 0 on free slots."""
        u = self.used
        c = self.clip[u]
        cnt = torch.bincount(c, minlength=self.clip_set.numel())
        present = (cnt > 0).nonzero().squeeze(-1)
        tpt = torch.bincount(self.clip_set[present], minlength=self.n_sets)       # tiles present per type
        n_types = int((tpt > 0).sum())
        w = torch.zeros(self.cap, dtype=torch.double, device=u.device)
        w[u] = 1.0 / (n_types * tpt[self.clip_set[c]] * cnt[c]).double()
        return w

    def indices(self, n):
        return torch.multinomial(self.weights().float(), n, replacement=True)

    def set_share(self, i=None):
        """Share per type (goal family / reference set) of the given sample indices (default: the buffer content)."""
        c = self.clip[self.used] if i is None else self.clip[i]
        c = c[c >= 0]
        if c.numel() == 0:
            return None
        h = torch.bincount(self.clip_set[c], minlength=self.n_sets).double()
        return h / h.sum()
# POOL>


class QTileReplay(TileReplay):
    """ACP_POOL_Q (docs/PLANNER_POOL_DESIGN.md; user 2026-11-30: "whatever metric - it has to be per-route only"): TileReplay with
    the per-route quality key Q (acp/pool.py walk_quality) instead of work per metre, at most POOL.KEEP walks per route (a new walk
    of a full route enters only if it beats that route's worst kept walk, which it then evicts), and within a route sampling weight
    2^-rank normalised per route and spread over the walk's samples (route totals unchanged: types -> routes -> rank -> samples).
    Per-target weights (0.25 near a contact event) are stored per slot for the affordance loss (take_w)."""

    def __init__(self, cap, hist_dim, dev, clip_type, keep=None):
        super().__init__(cap, hist_dim, dev, clip_type)
        self.keep = POOL.KEEP if keep is None else int(keep)
        self.tw = torch.ones(cap, NB, dtype=torch.half, device=dev)
        self.rw = torch.zeros(cap, device=dev)                       # within-route weight of the slot: 2^-rank / sum / walk length
        self.dirty = set()
        self._tw_in = None
        self.stats.update(q_drop_route=0)
        self.eq = {}                                                 # episode id -> dict(Q, born, k1, v2) (ages / Q, 2026-12-01)
        self.it_now = -1                                             # training iteration (train.py), the walks' age stamp
        self._qin = None
        self.q_next = None                                           # (m,) Q and v1 keys of the next push (Recorder.flush)

    def _evict(self, eid, freed):
        self.dirty.add(self.eps[eid][0])
        self.eq.pop(eid, None)
        super()._evict(eid, freed)

    def _victim(self, mine, q, full_rule):
        """The kept walk the new one (key q) replaces, or None (dropped). Default: the worst, if the new one is better. ACP_POOL_ADMIT=age:
        within the noise band of the worst (POOL.in_band) the oldest walk other than the route's best goes instead."""
        worst = max(mine, key=lambda e: self.eps[e][1])
        if POOL.ADMIT_AGE and self._qin is not None:
            Qn = self._qin[0][self._j]
            if POOL.in_band(q, Qn, self.eps[worst][1], self.eq.get(worst, {}).get("Q", POOL.key_to_Q(self.eps[worst][1]))):
                best = min(mine, key=lambda e: self.eps[e][1])
                old = min((e for e in mine if e != best), key=lambda e: (self.eq.get(e, {}).get("born", -1), e), default=None)
                if old is not None:
                    self.stats["q_admit_age"] = self.stats.get("q_admit_age", 0) + 1
                    return old
        if self.eps[worst][1] <= q:
            return None
        self.stats["q_admit_better"] = self.stats.get("q_admit_better", 0) + 1
        return worst

    def _full_victim_age(self, mine, q):
        """ACP_POOL_ADMIT=age at the tile-share rule: the oldest non-best walk when the new one is in the noise band of the worst."""
        if not POOL.ADMIT_AGE or self._qin is None:
            return None
        worst = max(mine, key=lambda e: self.eps[e][1])
        if not POOL.in_band(q, self._qin[0][self._j], self.eps[worst][1], self.eq.get(worst, {}).get("Q", POOL.key_to_Q(self.eps[worst][1]))):
            return None
        best = min(mine, key=lambda e: self.eps[e][1])
        old = min((e for e in mine if e != best), key=lambda e: (self.eq.get(e, {}).get("born", -1), e), default=None)
        if old is not None:
            self.stats["q_admit_age"] = self.stats.get("q_admit_age", 0) + 1
        return old

    def _alloc(self, n, k, q, freed):
        if n > self.cap:
            return None
        mine = self.tile_eps.get(k)
        if mine and len(mine) >= self.keep:                          # the route is full: only a better walk enters
            if POOL.META_ON:
                v = self._victim(mine, q, False)
                if v is None:
                    self.stats["q_drop_route"] += 1
                    return None
                self._evict(v, freed)
            else:
                worst = max(mine, key=lambda e: self.eps[e][1])
                if self.eps[worst][1] <= q:
                    self.stats["q_drop_route"] += 1
                    return None
                self._evict(worst, freed)
        sl = super()._alloc(n, k, q, freed)
        if sl is not None:
            self.dirty.add(k)
            if POOL.META_ON:
                Q_, k1_ = (self._qin[0][self._j], self._qin[1][self._j]) if self._qin is not None else (POOL.key_to_Q(q), q)
                self.eq[self.next_id - 1] = dict(Q=float(Q_), born=int(self.it_now), k1=float(k1_), v2=bool(POOL.QV2_ON))
        return sl

    def push_episodes(self, hist, scan, goal, pos, occ, clip, e, q, tw=None):
        if tw is None:
            tw = getattr(self, "tw_next", None)
        self.tw_next = None
        self._tw_in = tw
        qn, self.q_next = self.q_next, None
        self._qin = (qn[0].float().cpu().numpy(), qn[1].float().cpu().numpy()) if qn is not None else None
        super().push_episodes(hist, scan, goal, pos, occ, clip, e, q)
        self._tw_in = None
        self._qin = None
        self._reweight()

    def _pool_write(self, s, d):
        self.tw[d] = self._tw_in[s].half() if self._tw_in is not None else 1.0

    def _reweight(self):
        """Within-route rank weights of the routes whose walks changed (CPU bookkeeping, one scatter)."""
        sl, val = [], []
        for k in self.dirty:
            eids = self.tile_eps.get(k) or []
            if not eids:
                continue
            if POOL.WMODE != "rank":
                w = POOL.walk_weights([self.eps[e][1] for e in eids], [self.eq.get(e, {}).get("Q", POOL.key_to_Q(self.eps[e][1])) for e in eids])
            else:
                _, w = POOL.rank_weights([self.eps[e][1] for e in eids])
            for e, wr in zip(eids, w):
                s_ = self.eps[e][2]
                sl.append(s_); val.append(np.full(len(s_), wr / len(s_)))
        self.dirty = set()
        if sl:
            self.rw[torch.from_numpy(np.concatenate(sl)).to(self.rw.device)] = torch.from_numpy(np.concatenate(val)).float().to(self.rw.device)

    def weights(self):
        u = self.used
        c = self.clip[u]
        cnt = torch.bincount(c, minlength=self.clip_set.numel())
        present = (cnt > 0).nonzero().squeeze(-1)
        tpt = torch.bincount(self.clip_set[present], minlength=self.n_sets)
        n_types = int((tpt > 0).sum())
        w = torch.zeros(self.cap, dtype=torch.double, device=u.device)
        w[u] = self.rw[u].double() / (n_types * tpt[self.clip_set[c]]).double()
        return w

    def take_w(self, i):
        return self.tw[i].float()


# <POOL


class Recorder:
    """Records the first n environments' episodes during training (state before each control step, at most MAXT steps;
    Table S5: 500) and turns the successful ones into hindsight samples once per PPO iteration."""
    # 500 = Table S5 (10 s). ACP_REC_MAXT raises it (2026-11-28, user: "You can[not] ignore a perfectly successful walk just because we
    # included longer paths"): with episode times from route length (ACP_GOAL_T_FAMS) a successful walk of 20-40 s kept only its
    # first 10 s for the planner; 2000 steps = 40 s covers 99 % of the routes (about 0.8 kB per env and step: +3.7 GB at 3,000 envs)
    # "auto" (set by train.py before the recorder is built): the longest goal episode of the data, so no successful walk is cut
    MAXT = 500 if os.environ.get("ACP_REC_MAXT", "500") == "auto" else int(os.environ.get("ACP_REC_MAXT", "500"))

    def __init__(self, n, hist_dim, dev, every=2):
        self.n, self.every, self.dev = n, every, dev
        # ceil, not floor (2026-12-01 crash fix, docs/FINDINGS.md "s3_ft1 trainer crashes"): with ACP_REC_MAXT=auto MAXT is the longest goal
        # episode (3371 steps on v5u, odd), and a recorded episode reaching step MAXT - 1 (even, so a history slot) wrote slot
        # (MAXT - 1) // every = MAXT // every: one past the end -> CUDA device-side assert (index out of bounds) hours into the run
        K = self.K = -(-self.MAXT // every)
        self.hist = torch.zeros(n, K, hist_dim, dtype=torch.half, device=dev)
        self.scan = torch.zeros(n, K, NP, dtype=torch.half, device=dev)
        self.goal = torch.zeros(n, K, 3, device=dev)
        self.c = torch.zeros(n, self.MAXT, NB, dtype=torch.bool, device=dev)
        self.pts = torch.zeros(n, self.MAXT, NB, 3, device=dev)
        self.root = torch.zeros(n, self.MAXT, 4, device=dev)
        self.len = torch.zeros(n, dtype=torch.long, device=dev)
        self.state = torch.zeros(n, dtype=torch.long, device=dev)          # 0 idle, 1 recording, 2 finished successfully (waiting)
        self.ar = torch.arange(n, device=dev)
        self.episodes, self.successes = 0, 0
        self.clip = torch.full((n,), -1, dtype=torch.long, device=dev)     # clip of the episode being recorded
        # stage-3 paper rules (Table S5): positive mechanical work and initial horizontal goal distance of each episode (eviction
        # quality = work / max(0.5, d0)); cut = recorded length at the first step within 0.2 m of the goal (-1 = none)
        self.work = torch.zeros(n, device=dev)
        self.d0 = torch.zeros(n, device=dev)
        self.cut = torch.full((n,), -1, dtype=torch.long, device=dev)
        # POOL>
        self.pq = POOL.Q_ON                                            # per-walk contact score, events, roll / pitch / rate, footholds
        if self.pq:
            self.pc = torch.zeros(n, device=dev); self.pfh = torch.zeros(n, device=dev); self.ppoor = torch.zeros(n, device=dev)
            self.pev = torch.zeros(n, self.MAXT, dtype=torch.bool, device=dev)
            self.pst = torch.zeros(n, self.MAXT, 3, dtype=torch.half, device=dev)
            self.plog = torch.zeros(4, device=dev)                     # walks, sum Q, sum C, sum S (pushed walks)
            if POOL.QV2_ON:                                            # 2026-12-01: per-walk parts of the v2 score (POOL.PQ_PARTS)
                self.p2 = torch.zeros(n, len(POOL.PQ_PARTS), device=dev)
                self.p2log = {}                                        # name -> sum over pushed walks; "n" = walks
            if POOL.PQ3.EV_ON:                                         # pqv3: per-step crossing / stair-landing grades per foot (acp/pq3.py)
                self.pxg = torch.zeros(n, self.MAXT, 2, dtype=torch.int8, device=dev)
                self.pxk = torch.zeros(n, self.MAXT, 2, dtype=torch.int8, device=dev)
                self.pxgap = torch.zeros(n, self.MAXT, 2, dtype=torch.half, device=dev)
                self.p3log = POOL.PQ3.Log()
        # <POOL

    def start(self, ids, clip=None, d0=None):
        m = ids < self.n
        ids = ids[m]; clip = clip[m] if clip is not None else None; d0 = d0[m] if d0 is not None else None
        m = self.state[ids] != 2
        ids = ids[m]; clip = clip[m] if clip is not None else None; d0 = d0[m] if d0 is not None else None
        self.state[ids], self.len[ids] = 1, 0
        self.clip[ids] = clip.long() if clip is not None else -1
        self.work[ids], self.cut[ids] = 0.0, -1
        self.d0[ids] = d0 if d0 is not None else 0.0
        # POOL>
        if getattr(self, "pq", False):
            self.pc[ids], self.pfh[ids], self.ppoor[ids] = 0.0, 0.0, 0.0
            self.pev[ids] = False
            if getattr(self, "p2", None) is not None:
                self.p2[ids] = 0.0
            if getattr(self, "pxg", None) is not None:
                self.pxg[ids] = 0; self.pxk[ids] = 0
        # <POOL
    # POOL>

    def pool_step(self, score, hit, rpr, fh, poor):
        """ACP_POOL_Q, once per control step after observe(): (n,) contact score, (n,) event flag, (n, 3) roll / pitch / rate,
        (n,) foot touchdowns, (n,) touchdowns next to an edge, for the episodes being recorded (step index len - 1)."""
        rec = (self.state == 1).float()
        self.pc += score * rec; self.pfh += fh * rec; self.ppoor += poor * rec
        on = (self.state == 1) & (self.len > 0)
        i = self.ar[on]
        if len(i):
            t = (self.len[i] - 1).clamp(max=self.MAXT - 1)
            self.pev[i, t] = hit[i]; self.pst[i, t] = rpr[i].half()
    # <POOL

    # POOL>
    def pool_step2(self, p):
        """ACP_POOL_QV2: (n, len(PQ_PARTS)) per-step parts (pool.step_events -> env.pool_p2) added to the episodes being recorded."""
        self.p2 += p * (self.state == 1).float().unsqueeze(-1)

    def pool_step3(self, g, k, gap, clear, step, vmask=None):
        """pqv3: (n, 2) grade event per foot of this control step (zones.pq3_g: 0 none, 1 bad, 2 clean), kind (0 crossing, 1 stair down,
        2 stair up), planned toe gap of the crossing foot's pre-crossing foothold; clear / step (n, 2): clearance and feet distance of the
        graded crossings (metrics). Stored at step index len - 1 as pool_step."""
        on = (self.state == 1) & (self.len > 0)
        i = self.ar[on]
        if len(i):
            t = (self.len[i] - 1).clamp(max=self.MAXT - 1)
            self.pxg[i, t] = g[i].to(torch.int8); self.pxk[i, t] = k[i].to(torch.int8); self.pxgap[i, t] = gap[i].clamp(-1.0, 9.0).half()
            m = (g[i] > 0) & (k[i] == 0)
            if vmask is not None:                                            # smpf r4: clearance / step metrics from goal rows only
                m = m & vmask[i].unsqueeze(-1)
            if bool(m.any()):
                self.p3log.values(clear[i][m], step[i][m])
    # <POOL
    def add_work(self, w):
        """w: (n,) positive mechanical work of this control step; added to the episodes being recorded."""
        self.work += w * (self.state == 1).float()

    def mark_cut(self, near):
        """near: (n,) bool, within the cut distance of the goal now; the first such step fixes the recorded length."""
        self.cut = torch.where(near & (self.state == 1) & (self.cut < 0), self.len, self.cut)

    def observe(self, env, S, goal, scan17):
        n = self.n
        on = (self.state == 1) & (self.len < self.MAXT)
        i = self.ar[on]
        if len(i) == 0:
            return
        t = self.len[i]
        p, R = S[0][:n][i], S[1][:n][i]
        self.c[i, t] = env.c_prev[:n][i]
        self.pts[i, t] = env.data.body_points(tuple(x[:n][i] for x in S))[0]
        self.root[i, t] = torch.cat((p, torch.atan2(R[:, 1, 0], R[:, 0, 0]).unsqueeze(-1)), -1)
        ev = ((t % self.every) == 0) & (t // self.every < self.K)        # guard: never a slot past the end (see __init__)
        j, k = i[ev], t[ev] // self.every
        self.hist[j, k] = env.hist[:n][j].flatten(1).half()
        self.scan[j, k], self.goal[j, k] = scan17[:n][j].half(), goal[:n][j]
        self.len[i] = t + 1

    def end(self, done, success):
        d, s = done[: self.n] & (self.state == 1), success[: self.n]
        self.episodes += int(d.sum()); self.successes += int((d & s).sum())
        # per goal family (user, 2026-11-28: "will we be able to track [how many] more success paths are being passed on from
        # tracker to planner on the stepping stones?"): recorded episodes and successes by the family of the episode's tile
        fo = getattr(self, "fam_of", None)
        if fo is not None and bool(d.any()):
            f = fo[self.clip.clamp(min=0)]
            ok = d & (self.clip >= 0) & (f >= 0)
            nf = int(fo.max()) + 1
            if not hasattr(self, "fam_ep"):
                self.fam_ep, self.fam_succ = torch.zeros(nf, dtype=torch.long, device=self.dev), torch.zeros(nf, dtype=torch.long, device=self.dev)
            self.fam_ep += torch.bincount(f[ok], minlength=nf)[:nf]
            self.fam_succ += torch.bincount(f[ok & s], minlength=nf)[:nf]
        # PAD>
        pm = getattr(self, "pad", None)
        if pm is not None:                                                  # pad-driven recorded episodes and their successes
            self.pad_ep = getattr(self, "pad_ep", 0) + int((d & pm).sum()); self.pad_succ = getattr(self, "pad_succ", 0) + int((d & pm & s).sum())
        # <PAD
        self.state = torch.where(d, torch.where(s, 2, 0), self.state)

    def flush(self, replay):
        """Label the finished successful episodes and push their samples. Returns the number of samples added."""
        i = self.ar[self.state == 2]
        if len(i) == 0:
            return 0
        ln = self.len[i]
        if getattr(replay, "episodic", False):                               # stage 3: goal segments cut 0.2 m before the goal
            ln = torch.where(self.cut[i] >= 0, torch.minimum(ln, self.cut[i]), ln)
        T = int(ln.max())
        if T == 0:
            self.state[i] = 0
            return 0
        tt = torch.arange(T, device=self.dev)
        valid = (tt[:, None] < ln[None, :])
        # POOL>
        pool_q = getattr(self, "pq", False) and isinstance(replay, QTileReplay)
        if pool_q:
            nev_ = POOL.near_events(self.pev[i, :T], ln)
            ow_ = None
            if getattr(self, "pxg", None) is not None:                       # pqv3: per-foothold outcome weights (acp/pq3.py)
                ow_, _, out_ = POOL.PQ3.onset_weights(self.c[i, :T].transpose(0, 1), valid, self.pxg[i, :T].transpose(0, 1),
                                                      self.pxgap[i, :T].transpose(0, 1), self.pxk[i, :T].transpose(0, 1), self.every)
                out_m = out_
                if out_ is not None and getattr(self, "src_tbl", None) is not None:   # smpf r4: bin / grade metrics from goal walks only
                    sg_ = self.src_tbl[self.clip[i].clamp(min=0)][out_[1]] == 0
                    out_m = tuple(x[sg_] for x in out_)
                self.p3log.events(out_m, ow_ if POOL.PQ3.FHW else torch.ones_like(ow_), nev_)
                if not POOL.PQ3.FHW:                                         # ACP_PQ3_LOG only: measured, not applied
                    ow_ = None
            lw = label_weights(self.c[i, :T].transpose(0, 1), valid, nev_, self.every, ow=ow_)
        # <POOL
        pos, occ = label_core(self.c[i, :T].transpose(0, 1), self.pts[i, :T].transpose(0, 1), self.root[i, :T].transpose(0, 1), valid, self.every)
        K = pos.shape[0]
        keep = valid[:: self.every][:K].transpose(0, 1)                       # (n_i, K)
        e, k = keep.nonzero(as_tuple=True)
        # POOL>
        if pool_q and getattr(self, "pxg", None) is not None:              # smpf (2026-12-02): occupied planner targets at weight 0
            o_ = occ.transpose(0, 1)[e, k]; w_ = lw.transpose(0, 1)[e, k]
            self.p3log.add("tgt_n", o_.sum()); self.p3log.add("tgt_w0", (o_ & (w_ == 0)).sum())
            if getattr(self, "src_tbl", None) is not None:                  # smpf r4: per source (goal / harvest / other reference)
                s_ = self.src_tbl[self.clip[i].clamp(min=0)][e]
                for j_, nm_ in enumerate(POOL.PQ3.SRC_NAMES):
                    m_ = o_ & (s_ == j_).unsqueeze(-1)
                    self.p3log.add("tgt_n_" + nm_, m_.sum()); self.p3log.add("tgt_w0_" + nm_, (m_ & (w_ == 0)).sum())
        # <POOL
        args = (self.hist[i][e, k].float(), self.scan[i][e, k].float(), self.goal[i][e, k], pos.transpose(0, 1)[e, k], occ.transpose(0, 1)[e, k],
                self.clip[i][e])
        if getattr(replay, "episodic", False):
            q = self.work[i] / self.d0[i].clamp(min=0.5)                      # positive work per metre of initial goal distance
            # PAD>
            if getattr(self, "pad", None) is not None:                       # ACP_PAD_ROUTES: which episodes were pad-driven
                replay.pad_next = self.pad[i]
            # <PAD
            # POOL>
            if pool_q:                                                       # per-route quality key (lower = better), target weights
                wpm_ = q
                q, Q, S = POOL.walk_quality(self.pc[i], self.pst[i, :T], self.root[i, :T], ln, self.pfh[i], self.ppoor[i], q)
                self.plog += torch.stack((torch.tensor(float(len(i)), device=self.dev), Q.sum(), self.pc[i].sum(), S.sum()))
                k1 = q
                if getattr(self, "p2", None) is not None:                    # ACP_POOL_QV2: reward-aligned key replaces the v1 key
                    Tf = int(self.len[i].max())
                    giant, med, nst = POOL.step_lengths(self.c[i, :T], self.pts[i, :T], self.root[i, :T], ln)
                    stand = POOL.stand_unstable(self.pst[i, :Tf], self.root[i, :Tf], torch.where(self.cut[i] >= 0, self.cut[i], -1), self.len[i])
                    q2, Q2, parts = POOL.walk_quality_v2(self.p2[i], S, giant, stand, wpm_)
                    if POOL.QV2_RANK:
                        q, Q = q2, Q2
                    lg = self.p2log
                    lg["n"] = lg.get("n", 0) + len(i)
                    for nm, v in parts.items():
                        lg["q_" + nm] = lg.get("q_" + nm, 0.0) + float(v.sum())
                    for j_, nm in enumerate(POOL.PQ_PARTS):
                        lg["n_" + nm] = lg.get("n_" + nm, 0.0) + float(self.p2[i, j_].sum())
                    POOL.walk_log(self, i, Q, k1, Q2, q2, giant, stand, wpm_, ln, replay)
                    lg["q2"] = lg.get("q2", 0.0) + float(Q2.sum()); lg["n_giant"] = lg.get("n_giant", 0.0) + float(giant.sum())
                    lg["step_median"] = lg.get("step_median", 0.0) + float(med.sum())
                if POOL.META_ON:
                    replay.q_next = (Q, k1)
                replay.tw_next = lw.transpose(0, 1)[e, k]                     # read by QTileReplay.push_episodes (as pad_next)
            # <POOL
            replay.push_episodes(*args, e, q)
        else:
            replay.push(*args)
        self.state[i] = 0
        return int(len(e))


# ------------------------------------------------------------------ networks (Table S3)
class Base(nn.Module):
    def __init__(self, hist_dim):
        super().__init__()
        self.hist_dim = hist_dim
        self.register_buffer("pts", grid())
        self.register_buffer("h_mu", torch.zeros(hist_dim)); self.register_buffer("h_sd", torch.ones(hist_dim))
        self.register_buffer("s_mu", torch.zeros(1)); self.register_buffer("s_sd", torch.ones(1))

    def points(self, scan):                                                  # (B, 187, 3) scan points in the body-yaw frame
        return torch.cat((self.pts.expand(scan.shape[0], -1, -1), scan.unsqueeze(-1)), -1)

    def decode(self, hist, goal, scan):
        """-> targets (B, 9, 3) in the body-yaw frame relative to the root (zero when occupancy <= 0.5), occupancy (B, 9).
        Top-k decode with k = 1: the target is the scan point with the largest affordance weight."""
        if scan.shape[0] > DECODE_CHUNK:          # many robots: run in chunks (same result; the attention weights of 36,000
            # POOL>
            if getattr(self, "alt_kc", 0):                      # partc:chunk Part C: keep the candidates of every chunk
                outs_, cands_ = [], []
                for a in range(0, scan.shape[0], DECODE_CHUNK):
                    outs_.append(self.decode(hist[a:a + DECODE_CHUNK], goal[a:a + DECODE_CHUNK], scan[a:a + DECODE_CHUNK]))
                    cands_.append(self.alt_cand)
                self.alt_cand = torch.cat(cands_)
                return torch.cat([o[0] for o in outs_]), torch.cat([o[1] for o in outs_])
            # <POOL
            parts = [self.decode(hist[a:a + DECODE_CHUNK], goal[a:a + DECODE_CHUNK], scan[a:a + DECODE_CHUNK])   # robots at once took ~35 GB)
                     for a in range(0, scan.shape[0], DECODE_CHUNK)]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        logp, occ = self(hist, goal, scan)
        # POOL>
        if getattr(self, "alt_kc", 0):                          # partc:cand Part C (acp/pq3_alt.py): feet's top-KC points, rank order
            ic_ = logp[:, :2].topk(self.alt_kc, -1).indices
            self.alt_cand = torch.gather(self.points(scan).unsqueeze(1).expand(-1, 2, -1, -1), 2, ic_.unsqueeze(-1).expand(-1, -1, -1, 3))
        # <POOL
        k = int(os.environ.get("ACP_DECODE_K", "1"))              # 1 = top-1 (default); k > 1: affordance-weighted mean of the top-k points (CPU test)
        if k > 1:
            v, i = logp.topk(k, -1)                                          # (B, 9, k)
            w = torch.softmax(v, -1).unsqueeze(-1)
            P = self.points(scan).unsqueeze(1).expand(-1, i.shape[1], -1, -1)
            tgt = (torch.gather(P, 2, i.unsqueeze(-1).expand(-1, -1, -1, 3)) * w).sum(2)
        else:
            i = logp.argmax(-1)                                              # (B, 9)
            tgt = torch.gather(self.points(scan), 1, i.unsqueeze(-1).expand(-1, -1, 3))
        p = torch.sigmoid(occ)
        return tgt * (p > 0.5).unsqueeze(-1), p


class MlpPlanner(Base):
    """Paper baseline: shared backbone (in -> 285 -> 285, ELU), terrain-weight head (9 x 187, softmax), occupancy head."""

    def __init__(self, hist_dim):
        super().__init__(hist_dim)
        self.body = nn.Sequential(nn.Linear(hist_dim + 3 + NP, 285), nn.ELU(), nn.Linear(285, 285), nn.ELU())
        self.w, self.o = nn.Linear(285, NB * NP), nn.Linear(285, NB)

    def forward(self, hist, goal, scan):
        x = torch.cat(((hist - self.h_mu) / self.h_sd, goal, (scan - self.s_mu) / self.s_sd), -1)
        h = self.body(x)
        return self.w(h).view(-1, NB, NP).log_softmax(-1), self.o(h)


class AttnPlanner(Base):
    """Paper planner: terrain-point embedding 3 -> 16, height-map conv encoder 1 -> 16 -> 48 (5 x 5), projection 64 -> 96 (keys and
    values), pooled terrain context 96 -> 64 -> 64, proprioception-goal-context encoder -> 128 -> 128 -> 96, nine body embeddings
    with FiLM (96 -> 64 -> 192), one cross-attention layer (d = 96, 32 heads), occupancy head 160 -> 512 -> 512 -> 512 -> 1."""

    def __init__(self, hist_dim):
        super().__init__(hist_dim)
        self.pt = nn.Sequential(nn.Linear(3, 16), nn.ELU())
        self.conv = nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.ELU(), nn.Conv2d(16, 48, 5, padding=2), nn.ELU())
        self.proj = nn.Linear(64, 96)
        self.ctx = nn.Sequential(nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 64))
        self.enc = nn.Sequential(nn.Linear(hist_dim + 3 + 64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 96))
        self.emb = nn.Parameter(torch.randn(NB, 96) * 0.1)
        self.film = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 192))
        self.heads, self.d = 32, 96
        self.q, self.k, self.v, self.out = nn.Linear(96, 96), nn.Linear(96, 96), nn.Linear(96, 96), nn.Linear(96, 96)
        self.occ = nn.Sequential(nn.Linear(160, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

    def forward(self, hist, goal, scan):
        B = scan.shape[0]
        sn = (scan - self.s_mu) / self.s_sd
        pts = torch.cat((self.pts.expand(B, -1, -1), sn.unsqueeze(-1)), -1)
        cm = self.conv(sn.view(B, 1, L, Wd)).flatten(2).transpose(1, 2)        # (B, 187, 48), same point order as the scan
        kv = self.proj(torch.cat((self.pt(pts), cm), -1))                     # (B, 187, 96)
        pooled = self.ctx(kv).amax(1)                                         # (B, 64)
        shared = self.enc(torch.cat(((hist - self.h_mu) / self.h_sd, goal, pooled), -1))
        g = self.film(self.emb)                                               # (9, 192): scale and shift per body
        qy = shared.unsqueeze(1) * (1 + g[:, :96]) + g[:, 96:]                # (B, 9, 96)
        H, dh = self.heads, self.d // self.heads
        q = self.q(qy).view(B, NB, H, dh).transpose(1, 2)
        k = self.k(kv).view(B, NP, H, dh).transpose(1, 2)
        v = self.v(kv).view(B, NP, H, dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2) / dh**0.5).softmax(-1)                 # (B, H, 9, 187)
        o = self.out((att @ v).transpose(1, 2).reshape(B, NB, self.d))
        alpha = att.mean(1)                                                   # affordance weights over the scan points
        occ = self.occ(torch.cat((o, pooled.unsqueeze(1).expand(-1, NB, -1)), -1)).squeeze(-1)
        return (alpha + 1e-9).log(), occ


def planner_loss(net, hist, goal, scan, pos, occ):
    """Eq. 2: masked cross-entropy to a 3-D Gaussian (sigma_a) over the scan points + BCE on occupancy."""
    logp, o = net(hist, goal, scan)
    pts = net.points(scan)                                                   # (B, 187, 3)
    d2 = ((pts.unsqueeze(1) - pos.unsqueeze(2)) ** 2).sum(-1)                # (B, 9, 187)
    tgt = torch.softmax(-d2 / (2 * SIGMA_A**2), -1)
    of = occ.float()
    l_aff = -(of * (tgt * logp).sum(-1)).sum() / of.sum().clamp(min=1.0)
    l_occ = F.binary_cross_entropy_with_logits(o, of)
    return l_aff + l_occ, l_aff, l_occ
# POOL>


def planner_loss_w(net, hist, goal, scan, pos, occ, w):
    """planner_loss with a per-target weight w (B, 9) on the affordance term (ACP_POOL_Q: 0.25 near a contact event): weighted
    mean over the occupied targets; w = 1 gives planner_loss."""
    logp, o = net(hist, goal, scan)
    pts = net.points(scan)
    d2 = ((pts.unsqueeze(1) - pos.unsqueeze(2)) ** 2).sum(-1)
    tgt = torch.softmax(-d2 / (2 * SIGMA_A**2), -1)
    of = occ.float()
    ow = of * w
    l_aff = -(ow * (tgt * logp).sum(-1)).sum() / ow.sum().clamp(min=1e-6)
    l_occ = F.binary_cross_entropy_with_logits(o, of)
    return l_aff + l_occ, l_aff, l_occ
# <POOL


def build(arch, hist_dim):
    return (AttnPlanner if arch == "attn" else MlpPlanner)(hist_dim)


def train(data_path, out, arch="attn", epochs=30, lr=1e-4, batch=4096, threads=16):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    D = torch.load(data_path, map_location="cpu")
    hist, scan, goal, pos, occ = D["hist"].float(), D["scan"].float(), D["goal"].float(), D["pos"], D["occ"]
    envs = D["env"]
    val = (envs % 10) == 0                                                   # a tenth of the episodes held out
    tr, va = (~val).nonzero().squeeze(-1), val.nonzero().squeeze(-1)
    net = build(arch, hist.shape[1])
    if os.environ.get("PLANNER_INIT"):            # fine-tune from an existing planner (2026-11-12)
        net.load_state_dict(torch.load(os.environ["PLANNER_INIT"], map_location="cpu", weights_only=False)["net"])
    net.h_mu.copy_(hist[tr].mean(0)); net.h_sd.copy_(hist[tr].std(0).clamp(min=1e-3))
    net.s_mu.copy_(scan[tr].mean()); net.s_sd.copy_(scan[tr].std().clamp(min=1e-3))
    opt = torch.optim.Adam(net.parameters(), lr=lr)                          # Table S5: Adam 1e-4, 4,096 samples per update
    nparam = sum(p.numel() for p in net.parameters())
    print(f"[train] arch {arch} parameters {nparam} train {len(tr)} val {len(va)} samples", flush=True)
    t0 = time.time()
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), batch):
            i = perm[b:b + batch]
            loss, _, _ = planner_loss(net, hist[i], goal[i], scan[i], pos[i], occ[i])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if ep % 5 == 4 or ep == epochs - 1:
            with torch.no_grad():
                tot, la, lo, errs, acc, n = 0.0, 0.0, 0.0, [], 0.0, 0
                for b in range(0, len(va), 16384):
                    i = va[b:b + 16384]
                    l, a_, o_ = planner_loss(net, hist[i], goal[i], scan[i], pos[i], occ[i])
                    tgt, p = net.decode(hist[i], goal[i], scan[i])
                    logp, _ = net(hist[i], goal[i], scan[i])
                    best = torch.gather(net.points(scan[i]), 1, logp.argmax(-1).unsqueeze(-1).expand(-1, -1, 3))
                    errs.append((best - pos[i]).norm(dim=-1)[occ[i]])
                    acc += float(((p > 0.5) == occ[i])[:, :2].float().sum()); n += len(i) * 2
                    tot += float(l) * len(i); la += float(a_) * len(i); lo += float(o_) * len(i)
                e = torch.cat(errs)
                stats = dict(epoch=ep + 1, val_loss=round(tot / len(va), 4), val_affordance=round(la / len(va), 4), val_occupancy=round(lo / len(va), 4),
                             target_error_median_m=round(float(e.median()), 4), target_error_p90_m=round(float(e.quantile(0.9)), 4),
                             feet_occupancy_accuracy=round(acc / n, 4), minutes=round((time.time() - t0) / 60, 1))
                print("[train]", stats, flush=True)
    torch.save(dict(net=net.state_dict(), arch=arch, hist_dim=hist.shape[1], stats=stats, data=data_path, tracker_iteration=D["iteration"],
                    parameters=nparam), out)
    print("->", out, flush=True)


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, hist, goal, scan):
        return self.net.decode(hist, goal, scan)


def export(ckpt, out):
    ck = torch.load(ckpt, map_location="cpu")
    net = build(ck["arch"], ck["hist_dim"]); net.load_state_dict(ck["net"]); net.eval()
    ex = (torch.zeros(1, ck["hist_dim"]), torch.zeros(1, 3), torch.zeros(1, NP))
    torch.onnx.export(Export(net), ex, out, input_names=["proprio_history", "goal_command", "scan_17x11"],
                      output_names=["contact_targets", "occupancy"], opset_version=17, dynamo=False)
    print("->", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "label":
        label(sys.argv[2], sys.argv[3])
    elif cmd == "train":
        a = sys.argv[4:]
        train(sys.argv[2], sys.argv[3], arch=a[a.index("--arch") + 1] if "--arch" in a else "attn",
              epochs=int(a[a.index("--epochs") + 1]) if "--epochs" in a else 30)
    elif cmd == "export":
        export(sys.argv[2], sys.argv[3])
