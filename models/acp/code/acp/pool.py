"""Planner pool redesign (docs/PLANNER_POOL_DESIGN.md, user 2026-11-30 late). Three switches, all default off (off = the old code
path, byte-identical behaviour):

- ACP_POOL_Q=1      per-route quality score Q = C + 0.2 x S (work per metre only as a tie-break) for the stage-3 hindsight buffer;
                    ranking, admission and eviction compare walks of the SAME route only (no absolute threshold, no family / level
                    floor); sampling weight 2^-rank within a route; targets whose contact onset is within +-0.2 s of a contact
                    event weigh 0.25 in the affordance loss.
- ACP_POOL_BATCH=1  route batches: goal envs train a batch of routes with ~ACP_POOL_ENVS_PER_ROUTE envs per route, rotated every
                    ACP_POOL_ROTATE (250) iterations (iteration-based); ACP_POOL_RANDOM (0.3) of goal resets keep the old random
                    route pick over all families (forgetting guard). Which routes form a batch: the env's family / level cell (equal
                    family shares, curriculum) and, within the cell, the ACP_ROUTE_ADAPT failure-rate weights.
- ACP_POOL_ARCHIVE=1 (needs ACP_POOL_Q) persistent per-route archive: before every rotation each route's best ACP_POOL_ARCH_K (3)
                    walks go to a CPU archive mirrored to <run>/pool_archive/rank<r>.pt; a route's archive slots change only when
                    the route produces a better walk. The planner draws ACP_POOL_ARCH_SHARE (0.5) of its samples from the archive,
                    streamed to the GPU per update.

Multi-GPU (acp/dist.py): every rank keeps its own archive of the routes its envs walked (rank-local, no collective at all). Reason:
the replay buffer and recorder are already per rank, and the route batch is drawn per rank, so all envs of a route in a batch are on
one rank and their walks are ranked against each other there; a rank-0 gather would need variable-size all_gathers of GB-sized
tensors every rotation (slow, and a new collective in the loop that every rank must enter in the same order). With rank-local
archives the collective sequence of the training loop is unchanged (NCCL-safe by construction); the planner gradient all-reduce
already averages over the union of the ranks' archives. A restart with another world size loads files r, r + W, r + 2W, ...
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

Q_ON = os.environ.get("ACP_POOL_Q", "0") == "1"
BATCH_ON = os.environ.get("ACP_POOL_BATCH", "0") == "1"
ARCHIVE_ON = os.environ.get("ACP_POOL_ARCHIVE", "0") == "1"
ROTATE = int(os.environ.get("ACP_POOL_ROTATE", "250"))              # iterations per route batch (user: "15 or 30 minutes")
RANDOM_SHARE = float(os.environ.get("ACP_POOL_RANDOM", "0.3"))      # goal resets with the old random route pick (forgetting guard)
ENVS_PER_ROUTE = float(os.environ.get("ACP_POOL_ENVS_PER_ROUTE", "15"))   # design: 10-20
MIN_ROUTES = int(os.environ.get("ACP_POOL_MIN_ROUTES", "1"))        # batch routes per occupied family / level cell at least; a cell
                                                                    # with no env at rotation gets none (envs promoted into it during
                                                                    # the batch keep the old random pick until the next rotation)
REC_BATCH = os.environ.get("ACP_POOL_REC_BATCH", "1") == "1"        # recorder envs always on batch routes (more walks per route to rank)
KEEP = int(os.environ.get("ACP_POOL_KEEP", "5"))                    # walks kept per route in the live replay
ARCH_K = int(os.environ.get("ACP_POOL_ARCH_K", "3"))                # walks per route in the archive (design: best 3)
ARCH_SHARE = float(os.environ.get("ACP_POOL_ARCH_SHARE", "0.5"))    # share of the planner's update samples from the archive
ARCH_MAX = int(float(os.environ.get("ACP_POOL_ARCH_MAX", "2.5e6")))  # archive samples per rank at most (CPU RAM, ~1.5 kB each)
EV_W = 0.25                                                         # weight of a target near a contact event (design)
EV_WIN = 10                                                         # +-0.2 s at 50 Hz
POOR_EDGE = 0.03                                                    # foothold whose swing came within 3 cm of an edge
WALL_F = 5.0                                                        # N, non-foot body contact (data.py bodies 2-8)
TOE_F = 5.0                                                         # N, ring toe sphere contact
DEG6, RATE60 = math.radians(6.0), math.radians(60.0)
SWAY_WIN, SWAY_STRIDE, SWAY_REF = 50, 10, 0.04                      # worst 1 s lateral sway / 4 cm


# ------------------------------------------------------------------ per-step contact events (env side)
def ring_toe_parts(m, bid, dev):
    """geom -> 0 / 1 (left / right foot-ring toe sphere, name contains 'ring_toe'), -1 otherwise; None if the model has none."""
    import mujoco
    gp = torch.full((m.ngeom,), -1, dtype=torch.long)
    for k, body in enumerate(("left_ankle_roll_link", "right_ankle_roll_link")):
        b = bid(body)
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if "ring_toe" in nm and (int(m.geom_bodyid[g]) == b or nm.startswith(("left", "right")[k])):
                gp[g] = k
    return gp.to(dev) if bool((gp >= 0).any()) else None


class EventCounter:
    """Contact events of the recorded envs, per control step. An event = a condition held for 2 consecutive steps (counted once, at
    the second step). Channels: toe obstacle contact per foot (x1), stair-nosing contact (x1), wall / side contact of each non-foot
    body 2-8 (x2); zones strikes / trips (strike_pen, already one per swing, x2). Also foot touchdowns and the ones next to an edge."""

    def __init__(self, n, dev):
        self.run = torch.zeros(n, 10, dtype=torch.long, device=dev)     # toe L, toe R, nosing, bodies 2..8
        self.cw = torch.tensor([1.0, 1.0, 1.0] + [2.0] * 7, device=dev)
        self.foot_prev = torch.zeros(n, 2, dtype=torch.bool, device=dev)

    def reset(self, ids):
        self.run[ids] = 0; self.foot_prev[ids] = False

    def update(self, toe, nose, wall, strike, foot, edge):
        """toe (n, 2), nose (n,), wall (n, 7) bool conditions; strike (n,) zones strike_pen or None; foot (n, 2) bool contact;
        edge (n, 2) closest swing approach to an edge or None. Returns (score (n,), event (n,) bool, footholds (n,), poor (n,))."""
        cond = torch.cat((toe, nose.unsqueeze(-1), wall), -1)
        self.run = torch.where(cond, self.run + 1, torch.zeros_like(self.run))
        ev = self.run == 2
        score = (ev.float() * self.cw).sum(-1)
        hit = ev.any(-1)
        if strike is not None:
            score = score + 2.0 * strike
            hit = hit | (strike > 0)
        td = foot & ~self.foot_prev
        self.foot_prev = foot
        poor = (td & (edge < POOR_EDGE)).float().sum(-1) if edge is not None else torch.zeros_like(score)
        return score, hit, td.float().sum(-1), poor


def step_events(env, Fz, Fxy, c_meas, R, n):
    """The env step's pool inputs for the first n (recorded) envs -> EventCounter.update outputs."""
    if getattr(env, "pool_ev", None) is None:
        env.pool_ev = EventCounter(n, Fz.device)
    Fz, Fxy = Fz[:n], Fxy[:n]
    if getattr(env, "pool_toe", None) is not None and getattr(env, "F_ring", None) is not None:
        toe = env.F_ring[:n] > TOE_F                                  # foot-ring toe spheres: any touch is an obstacle touch
    elif getattr(env, "part_on", False):
        toe = (env.F_part_xy[:n, :2] - 0.5 * env.F_part_z[:n, :2] - 20.0) > 0   # toe tip pushed horizontally (face contact)
    else:
        toe = (Fxy[:, :2] - 0.5 * Fz[:, :2] - 20.0) > 0              # foot pushed sideways (ACP_CLEAN_HINDSIGHT's rule)
    wall = (Fz[:, 2:9] + Fxy[:, 2:9]) > WALL_F
    z = getattr(env, "zones", None)
    nose = torch.zeros(n, dtype=torch.bool, device=Fz.device)
    strike = edge = None
    if z is not None:
        ar = getattr(z, "app_raw", None) or {}
        if "desc_nosing" in ar:
            nose = ar["desc_nosing"][:n] > 0
        if getattr(z, "strike_pen", None) is not None:
            strike = z.strike_pen[:n]
        edge = z.edge_min[:n]
    sc, hit, fh, poor = env.pool_ev.update(toe, nose, wall, strike, c_meas[:n, :2] > 0.5, edge)
    Rn = R[:n]
    roll = torch.atan2(Rn[:, 2, 1], Rn[:, 2, 2]); pitch = torch.asin((-Rn[:, 2, 0]).clamp(-1.0, 1.0))
    rate = env.qvel[:n, 3:5].norm(dim=-1)                              # body-frame roll / pitch rate
    return sc, hit, torch.stack((roll, pitch, rate), -1), fh, poor


# ------------------------------------------------------------------ per-walk quality (recorder side)
def walk_quality(C, rpr, root, ln, fh, poor, wpm):
    """C (m,) contact score; rpr (m, T, 3) roll, pitch, rate; root (m, T, >=2) pelvis xy; ln (m,) valid steps; fh / poor (m,)
    footholds / poor ones; wpm (m,) work per metre. Returns (key, Q, S): key = floor(Q / 0.25) + 0.5 * wpm / (wpm + 100), so ties
    (|dQ| < 0.25 bucket) go to the lower work per metre (design). Lower = better; compared only within a route."""
    m, T = rpr.shape[:2]
    dev = rpr.device
    valid = torch.arange(T, device=dev)[None, :] < ln[:, None]
    x = torch.where(valid.unsqueeze(-1), rpr.float(), torch.full_like(rpr.float(), float("nan")))
    roll95 = torch.nanquantile(x[..., 0].abs(), 0.95, dim=1)
    pmed = torch.nanmedian(x[..., 1], dim=1).values
    pitch95 = torch.nanquantile((x[..., 1] - pmed[:, None]).abs(), 0.95, dim=1)
    rate95 = torch.nanquantile(x[..., 2].abs(), 0.95, dim=1)
    sway = lateral_sway(root[..., :2].float(), ln)
    S = roll95 / DEG6 + pitch95 / DEG6 + rate95 / RATE60 + sway / SWAY_REF + 4.0 * poor / fh.clamp(min=1.0)
    S = torch.nan_to_num(S, nan=0.0)
    Q = C + 0.2 * S
    key = torch.floor(Q / 0.25) + 0.5 * wpm / (wpm.clamp(min=0.0) + 100.0)
    return key, Q, S


def lateral_sway(xy, ln):
    """Worst 1 s window (stride 0.2 s) of the pelvis's largest sideways offset from the window's chord. xy (m, T, 2)."""
    m, T, _ = xy.shape
    W = min(SWAY_WIN, T)
    if T < 2:
        return torch.zeros(m, device=xy.device)
    st = torch.arange(0, max(T - W, 0) + 1, SWAY_STRIDE, device=xy.device)
    win = xy[:, st[:, None] + torch.arange(W, device=xy.device)[None, :]]          # (m, nw, W, 2)
    a, b = win[:, :, :1], win[:, :, -1:]
    ch = b - a
    L = ch.norm(dim=-1).clamp(min=1e-3)
    d = win - a
    dev = (ch[..., 0] * d[..., 1] - ch[..., 1] * d[..., 0]).abs() / L               # distance from the chord
    ok = (st[None, :] + W) <= ln[:, None].clamp(min=W)                               # windows inside the walk (short walk: first)
    return (dev.amax(-1) * ok).amax(-1)


def near_events(ev, ln):
    """ev (m, T) per-step event flags -> (T, m) True within +-EV_WIN steps of an event (time-first, as label_core)."""
    k = 2 * EV_WIN + 1
    e = F.max_pool1d(ev.float().unsqueeze(1), k, stride=1, padding=EV_WIN).squeeze(1) > 0
    return e.transpose(0, 1)


def rank_weights(qs):
    """Episode qualities of one route -> (ranks, normalised 2^-rank weights). Lower q = rank 0 (best)."""
    order = np.argsort(np.asarray(qs, dtype=np.float64), kind="stable")
    r = np.empty(len(qs), dtype=np.int64); r[order] = np.arange(len(qs))
    w = np.power(0.5, r.astype(np.float64))
    return r, w / w.sum()


# ------------------------------------------------------------------ route batches (env side)
def rotation_due(it, it0):
    """Iteration-based schedule: a new batch at every multiple of ROTATE and at the (re)start iteration (a restart mid-batch draws
    the same batch again: rotate() is seeded by the rotation id it // ROTATE)."""
    return it == it0 or it % ROTATE == 0


class RouteBatch:
    """Per rank: the routes of the current batch per goal family / level cell (bpool, bpool_n); rotate() draws a new batch
    deterministically from (seed, rank, rotation id); pick() puts 1 - RANDOM_SHARE of the goal resets on batch routes."""

    def __init__(self, env, seed=0, rank=0):
        self.env, self.seed, self.rank = env, int(seed), int(rank)
        d = env.data
        self.pool, self.cnt = d.goal_pool, d.goal_pool_n                  # (F, L, P) route ids, (F, L) counts
        Fm, Lm, P = self.pool.shape
        self.bpool = torch.zeros(Fm, Lm, P, dtype=torch.long, device=self.pool.device)
        self.bpool_n = torch.zeros(Fm, Lm, dtype=torch.long, device=self.pool.device)
        self.rot = -1
        self.stats = dict(rot=-1, routes=0, picks=0, batch_picks=0)

    def rotate(self, rot):
        env, pool, cnt = self.env, self.pool, self.cnt
        Fm, Lm, P = pool.shape
        dev = pool.device
        g = torch.Generator(device=dev).manual_seed((self.seed * 1000003 + self.rank * 7919 + int(rot) * 104729) % (2**62))
        gm = env.goal_env
        cell = env.g_fam[gm] * Lm + env.g_level[gm]
        n_cell = torch.bincount(cell, minlength=Fm * Lm).view(Fm, Lm).float()
        nb = torch.ceil(n_cell * (1.0 - RANDOM_SHARE) / ENVS_PER_ROUTE).long().clamp(min=MIN_ROUTES)
        nb = torch.where(n_cell > 0, torch.minimum(nb, cnt), torch.zeros_like(nb))
        valid = torch.arange(P, device=dev)[None, None, :] < cnt[..., None]
        w = torch.ones(Fm, Lm, P, device=dev)
        ra = float(os.environ.get("ACP_ROUTE_ADAPT", "0"))
        rt = getattr(env, "rt_fail", None)
        if ra > 0 and rt is not None:                                    # the existing failure-rate weights, the same share
            fw = rt[pool.clamp(min=0)].clamp(min=0.05) * valid
            fw = fw / fw.sum(-1, keepdim=True).clamp(min=1e-9) * cnt[..., None].clamp(min=1)
            w = (1.0 - ra) + ra * fw
        u = torch.rand(Fm, Lm, P, device=dev, generator=g).clamp(1e-12, 1 - 1e-7)
        key = torch.where(valid, torch.log(w.clamp(min=1e-9)) - torch.log(-torch.log(u)), torch.full_like(w, -float("inf")))
        order = key.argsort(-1, descending=True)                          # Gumbel top-k: weighted sampling without replacement
        self.bpool = pool.gather(-1, order)
        self.bpool_n = nb
        self.rot = int(rot)
        self.stats.update(rot=int(rot), routes=int(nb.sum()))
        return nb

    def pick(self, fam, lvl, clip, gen, rec=None):
        """fam, lvl, clip (n,) of the goal resets (clip = the old random / adaptive pick) -> clip with batch routes. rec (n,) bool:
        recorder envs (always on batch routes with REC_BATCH; the 30 % forgetting guard is for the tracker's other envs)."""
        nb = self.bpool_n[fam, lvl]
        n = len(fam)
        use = torch.rand(n, device=fam.device, generator=gen) >= RANDOM_SHARE
        if rec is not None and REC_BATCH:
            use = use | rec
        use = use & (nb > 0)
        k = (torch.rand(n, device=fam.device, generator=gen) * nb).long().clamp(max=(nb - 1).clamp(min=0))
        b = self.bpool[fam, lvl, k]
        self.stats["picks"] += n; self.stats["batch_picks"] += int(use.sum())
        return torch.where(use, b, clip)


# ------------------------------------------------------------------ persistent archive (CPU, per rank)
FIELDS = ("hist", "scan", "goal", "pos", "occ", "tw", "clip")


class RouteArchive:
    """Best ARCH_K walks per route, flat CPU tensors + an episode table {route: [(q, start, length, uid)]}; mirrored to disk."""

    def __init__(self, root, rank, world, clip_type, dev):
        self.root, self.rank, self.world, self.dev = root, int(rank), int(world), dev
        self.clip_type = clip_type.detach().cpu().long()
        self.n_types = int(self.clip_type.max()) + 1
        self.data = None                                                  # dict of flat tensors
        self.table = {}                                                   # route -> list of (q, start, length, uid)
        self.seen = set()                                                 # replay episode ids merged in this process
        self.cdf = None
        self.stats = dict(arch_routes=0, arch_walks=0, arch_samples=0, arch_merged=0, arch_replaced=0)

    @property
    def size(self):
        return 0 if self.data is None else int(self.data["clip"].shape[0])

    def path(self, r=None):
        return os.path.join(self.root, f"rank{self.rank if r is None else r}.pt")

    # merge ---------------------------------------------------------------
    def merge(self, replay):
        """Each route's best ARCH_K walks of the live replay (QTileReplay) into the archive (route-local comparison only)."""
        cand = []                                                         # (route, q, eid, slots)
        for k, eids in replay.tile_eps.items():
            best = sorted(eids, key=lambda e: replay.eps[e][1])[:ARCH_K]
            for e in best:
                if e not in self.seen:
                    cand.append((int(k), float(replay.eps[e][1]), e, replay.eps[e][2]))
        if not cand:
            return 0
        sl = torch.from_numpy(np.concatenate([c[3] for c in cand])).to(replay.used.device)
        new = {f: getattr(replay, f)[sl].cpu() for f in FIELDS}
        off = np.concatenate(([0], np.cumsum([len(c[3]) for c in cand])))
        old, otab = self.data, self.table
        tab = {}
        for k in set(otab) | {c[0] for c in cand}:
            ents = [("o", q, s, n, u) for (q, s, n, u) in otab.get(k, [])]
            ents += [("n", c[1], int(off[j]), len(c[3]), c[2]) for j, c in enumerate(cand) if c[0] == k]
            ents.sort(key=lambda t: t[1])
            keep = ents[:ARCH_K]
            self.stats["arch_replaced"] += sum(1 for t in keep if t[0] == "n" and len(otab.get(k, [])) >= ARCH_K)
            tab[k] = keep
        for c in cand:
            self.seen.add(c[2])
        self._rebuild(tab, old, new)
        self.stats["arch_merged"] += len(cand)
        return len(cand)

    def _rebuild(self, tab, old, new):
        while sum(t[3] for ents in tab.values() for t in ents) > ARCH_MAX:  # over the RAM cap: the largest route drops its worst
            k = max(tab, key=lambda r: sum(t[3] for t in tab[r]) if len(tab[r]) > 1 else -1)   # walk (space rule, never Q
            if len(tab[k]) <= 1:                                         # across routes); last walks go only if nothing else
                k = max(tab, key=lambda r: sum(t[3] for t in tab[r]))
            tab[k] = tab[k][:-1]
            if not tab[k]:
                del tab[k]
        idx_o, idx_n, table, pos = [], [], {}, 0
        for k in sorted(tab):
            lst = []
            for src, q, s, n, u in tab[k]:
                (idx_o if src == "o" else idx_n).append((pos, np.arange(s, s + n)))
                lst.append((q, pos, n, u)); pos += n
            table[k] = lst
        out = {}
        for f in FIELDS:
            ref = (new if new is not None else old)[f]
            out[f] = torch.empty((pos,) + tuple(ref.shape[1:]), dtype=ref.dtype)
            for idx, src in ((idx_o, old), (idx_n, new)):
                if idx:
                    dst = torch.from_numpy(np.concatenate([np.arange(p, p + len(a)) for p, a in idx]))
                    s_ = torch.from_numpy(np.concatenate([a for _, a in idx]))
                    out[f][dst] = src[f][s_]
        self.data, self.table = out, table
        self._weights()

    def _weights(self):
        """Sampling: types -> routes of the type -> 2^-rank within the route -> samples of the walk."""
        n = self.size
        if n == 0:
            self.cdf = None; self.stats.update(arch_routes=0, arch_walks=0, arch_samples=0); return
        routes = np.array(sorted(self.table), dtype=np.int64)
        rtype = self.clip_type[torch.from_numpy(routes)].numpy()
        tpt = np.bincount(rtype, minlength=self.n_types)
        n_types = int((tpt > 0).sum())
        w = np.zeros(n, dtype=np.float64)
        for k, ty in zip(routes, rtype):
            ents = self.table[int(k)]
            _, rw = rank_weights([e[0] for e in ents])
            for (q, s, ln, u), wr in zip(ents, rw):
                w[s:s + ln] = wr / ln / (n_types * tpt[ty])
        c = np.cumsum(w); c /= c[-1]
        self.cdf = torch.from_numpy(c)
        self.stats.update(arch_routes=len(routes), arch_walks=sum(len(v) for v in self.table.values()), arch_samples=n)

    # sample --------------------------------------------------------------
    def sample(self, n, gen=None):
        """n samples to the training device: (hist, goal, scan, pos, occ, tw) as Replay.take + target weights."""
        u = torch.rand(n, dtype=torch.float64, generator=gen)
        i = torch.searchsorted(self.cdf, u).clamp(max=self.size - 1)
        d = self.data
        nb = self.dev.type == "cuda" if isinstance(self.dev, torch.device) else str(self.dev).startswith("cuda")
        mv = (lambda x: x.pin_memory().to(self.dev, non_blocking=True)) if nb else (lambda x: x.to(self.dev))
        return (mv(d["hist"][i]).float(), mv(d["goal"][i]).float(), mv(d["scan"][i]).float(), mv(d["pos"][i]).float(),
                mv(d["occ"][i]), mv(d["tw"][i]).float())

    # disk ----------------------------------------------------------------
    def save(self):
        if self.data is None:
            return
        os.makedirs(self.root, exist_ok=True)
        p = self.path()
        torch.save(dict(data=self.data, table=self.table, world=self.world), p + ".tmp")
        os.replace(p + ".tmp", p)

    def load(self):
        """This rank's file, plus files r + W, r + 2W, ... of a run saved with more ranks. Returns the number of walks loaded."""
        if not os.path.isdir(self.root):
            return 0
        files = sorted(f for f in os.listdir(self.root) if f.startswith("rank") and f.endswith(".pt"))
        mine = [f for f in files if int(f[4:-3]) % self.world == self.rank]
        tab, parts, base = {}, [], 0
        for f in mine:
            ck = torch.load(os.path.join(self.root, f), map_location="cpu", weights_only=False)
            for k, ents in ck["table"].items():
                tab.setdefault(int(k), []).extend(("o", q, s + base, n, -1) for (q, s, n, u) in ents)
            parts.append(ck["data"]); base += int(ck["data"]["clip"].shape[0])
        if not parts:
            return 0
        old = {f: torch.cat([p[f] for p in parts]) for f in FIELDS}
        for k in tab:
            tab[k] = sorted(tab[k], key=lambda t: t[1])[:ARCH_K]
        self._rebuild(tab, old, None)
        return self.stats["arch_walks"]


def planner_batch(replay, arch, pidx, gen=None):
    """The planner's update samples for the replay draw pidx (n): the first n - n_a from the live replay, n_a = ARCH_SHARE x n
    from the archive (when it has samples); shuffled. Returns (hist, goal, scan, pos, occ, tw)."""
    n = len(pidx)
    n_a = int(round(ARCH_SHARE * n)) if (arch is not None and arch.size > 0 and arch.cdf is not None) else 0
    pr = pidx[: n - n_a]
    parts = list(replay.take(pr)) + [replay.take_w(pr)]
    if n_a:
        a = arch.sample(n_a, gen)
        parts = [torch.cat((x, y.to(x.dtype)), 0) for x, y in zip(parts, a)]
        perm = torch.randperm(n, device=parts[0].device)
        parts = [x[perm] for x in parts]
    return tuple(parts)
