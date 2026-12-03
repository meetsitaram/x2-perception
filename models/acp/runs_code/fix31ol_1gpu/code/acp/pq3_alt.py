"""smpf Part C (docs/PLAN_STEP_MARKED_PLANNER_FEEDBACK.md section 3, 2026-12-02): try another contact point at a bad spot. Default off;
off = no code path changes (bit-identical, acp/pq3_alt_test.py). Needs the step marks (ACP_PQ3_FHW=1 or ACP_PQ3_LOG=1, ACP_ZONE=1).

  ACP_PQ3_ALT=1         on.
  ACP_PQ3_ALT_R=0.3     a foot's next target (planner rank 1, world xy) within R (m) of a stored bad spot of its route = "at a bad spot".
  ACP_PQ3_ALT_P=0.3     probability of substituting, drawn ONCE per foot when it comes to a bad spot and held while it stays there (the
                        planner runs every control step: a per-step draw would flip the target between rank 1 and rank 2 every 20 ms).
  ACP_PQ3_ALT_RANKS=2   "2" = the planner's second-best point for that foot; "23" = rank 2 or 3 with equal odds (drawn with the decision).
                        Ranks count only points at least ALT_MIND from rank 1 (ties / duplicates of the rank-1 point are skipped).
  ACP_PQ3_ALT_MAXD=0.25 no substitution when the alternative is more than MAXD (m, horizontal) from rank 1 (no giant jumps).
  ACP_PQ3_ALT_MIND=0.01 see RANKS.
  ACP_PQ3_ALT_KEEP=300  bad spots older than KEEP training iterations are forgotten.
  ACP_PQ3_ALT_SLOTS=64  ring buffer slots per route (route = clip id; xy in the clip's world frame = the route frame).
  ACP_PQ3_ALT_KC=4      candidate points kept per foot by planner.decode (top-KC of the 187 grid scores).
  ACP_PQ3_ALT_LAST_R=0.6  "last step of a walk": goal envs within LAST_R (m) of the route's final waypoint; reference envs within
                        LAST_F control steps of the clip end. First step: no substitution before the walk's first real step has landed.
  ACP_PQ3_ALT_LOG=<path>  optional jsonl, one row per graded substituted step (it, route, rank, grade, kind).
Bad spot = the foothold a BAD mark attaches to: crossings / riser crossings -> the crossing foot's stance before the obstacle (its xy at
the lift-off of the graded swing); stair landings -> the landing. Grade 1 and 3 (bad, weight kept) both store a spot.
Metrics (train.py, per log window unless _tot): pq3/alt_n new substitutions applied to a commanded step, pq3/alt_graded / pq3/alt_clean
grades (count / clean share) of steps that followed a substitution, pq3/top1_graded_at_bad / pq3/top1_clean_at_bad the same for robots
at a bad spot that kept the top-1 point, pq3/clean_all share clean of all grades, pq3/alt_spots stored live spots."""
from __future__ import annotations

import json
import os

import torch

ON = os.environ.get("ACP_PQ3_ALT", "0") == "1"
R = float(os.environ.get("ACP_PQ3_ALT_R", "0.3"))
P = float(os.environ.get("ACP_PQ3_ALT_P", "0.3"))
RANKS = os.environ.get("ACP_PQ3_ALT_RANKS", "2")
MAXD = float(os.environ.get("ACP_PQ3_ALT_MAXD", "0.25"))
MIND = float(os.environ.get("ACP_PQ3_ALT_MIND", "0.01"))
KEEP = int(os.environ.get("ACP_PQ3_ALT_KEEP", "300"))
SLOTS = int(os.environ.get("ACP_PQ3_ALT_SLOTS", "64"))
KC = int(os.environ.get("ACP_PQ3_ALT_KC", "4"))
LAST_R = float(os.environ.get("ACP_PQ3_ALT_LAST_R", "0.6"))
LAST_F = int(os.environ.get("ACP_PQ3_ALT_LAST_F", "25"))
LOGF = os.environ.get("ACP_PQ3_ALT_LOG", "")
MINMOVE = 0.05        # a target within 5 cm of the foot's current position is its stance, not a next step: never substituted
LAT_T = 100           # control steps (2 s) a substitution / top-1-at-bad-spot stays attributed to the env's next grade
HOLD = 10             # control steps a foot's target must stay away from bad spots before a new arrival draws again (rank-1 jitter at the
                      # radius edge re-drew every few steps in the sim smoke: 518 arrivals in 300 steps x 64 envs)
STANCE_MIN = 3        # contact steps before a contact counts as a stance (touch flicker inside a swing does not)
IT = [0]
assert RANKS in ("2", "23"), RANKS


def set_it(it):
    IT[0] = int(it)


class Mem:
    """Per-route ring buffer of bad spots: xy (n_routes, S, 2), it (n_routes, S) iteration stored (very negative = empty)."""

    def __init__(self, n_routes, slots=SLOTS, dev="cpu"):
        self.S = int(slots)
        self.xy = torch.zeros(n_routes, self.S, 2, device=dev)
        self.it = torch.full((n_routes, self.S), -(1 << 40), dtype=torch.long, device=dev)
        self.ptr = torch.zeros(n_routes, dtype=torch.long, device=dev)

    def add(self, route, xy, it):
        """route (M,) long, xy (M, 2), it int. Vectorised; several spots of one route in one call fill consecutive slots (the last S
        kept)."""
        if route.numel() == 0:
            return
        route = route.long()
        order = torch.argsort(route, stable=True)
        r_s, xy_s = route[order], xy[order]
        idx = torch.arange(len(r_s), device=r_s.device)
        first = torch.ones_like(r_s, dtype=torch.bool)
        first[1:] = r_s[1:] != r_s[:-1]
        rank = idx - torch.where(first, idx, torch.zeros_like(idx)).cummax(0).values
        cnt = torch.bincount(r_s, minlength=self.ptr.shape[0])
        over = (cnt[r_s] - self.S).clamp(min=0)
        keep = rank >= over
        slot = (self.ptr[r_s] + rank - over) % self.S
        self.xy[r_s[keep], slot[keep]] = xy_s[keep].to(self.xy.dtype)
        self.it[r_s[keep], slot[keep]] = int(it)
        self.ptr = (self.ptr + cnt.clamp(max=self.S)) % self.S

    def live(self, it):
        d = int(it) - self.it
        return (d >= 0) & (d <= KEEP)

    def near(self, route, xy, it, r=None):
        """route (N,), xy (N, F, 2) -> (N, F) bool: within r of a live spot of that route."""
        r = R if r is None else r
        ok = self.live(it)[route]                                            # (N, S)
        d = (xy.unsqueeze(2) - self.xy[route].unsqueeze(1)).norm(dim=-1)     # (N, F, S)
        return ((d <= r) & ok.unsqueeze(1)).any(-1)

    def count(self, it):
        return int(self.live(it).sum())


def choose(cand, top1, r23):
    """cand (N, F, K, 3) the planner's top-K points per foot (body-yaw frame, rank order), top1 (N, F, 3) the decoded target, r23 (N, F)
    bool: take the 2nd alternative instead of the 1st (RANKS "23"). Alternatives = candidates at least MIND (horizontal) from top1.
    Returns pick (N, F, 3), ok (N, F) (an alternative exists and lies within MAXD of top1), rank (N, F) (2 = first alternative)."""
    d = (cand[..., :2] - top1.unsqueeze(2)[..., :2]).norm(dim=-1)            # (N, F, K)
    alt = d >= MIND
    cs = alt.long().cumsum(-1)
    j = torch.minimum(1 + r23.long(), cs[..., -1])                          # wanted alternative, capped at what exists
    sel = alt & (cs == j.unsqueeze(-1))
    has = j >= 1
    k = sel.float().argmax(-1)
    pick = torch.gather(cand, 2, k[..., None, None].expand(*k.shape, 1, 3)).squeeze(2)
    ds = torch.gather(d, 2, k.unsqueeze(-1)).squeeze(-1)
    return pick, has & (ds <= MAXD), j + 1


def to_world_xy(p, H, tgt):
    """p (N, 3) root, H (N, 3, 3) yaw rotation, tgt (N, F, 3) body-yaw targets -> (N, F, 2) world xy (env.plan_w)."""
    return (p.unsqueeze(1) + torch.einsum("nij,nkj->nki", H, tgt))[..., :2]


class State:
    def __init__(self, N, n_routes, dev):
        self.N, self.dev = N, dev
        self.mem = Mem(n_routes, SLOTS, dev)
        z2 = lambda dt=torch.bool: torch.zeros(N, 2, dtype=dt, device=dev)   # noqa: E731
        self.cprev, self.swung, self.latch, self.r23, self.near_prev, self.app_prev = z2(), z2(), z2(), z2(), z2(), z2()
        self.app, self.near, self.elig, self.enter = z2(), z2(), z2(), z2()
        self.cst = z2(torch.long)
        self.away = torch.full((N, 2), HOLD, dtype=torch.long, device=dev)
        self.rank = torch.full((N, 2), 2, dtype=torch.long, device=dev)
        self.st_xy, self.pre_xy, self.cur_xy = (torch.zeros(N, 2, 2, device=dev) for _ in range(3))
        self.ntd = torch.zeros(N, dtype=torch.long, device=dev)
        self.lat_alt = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.lat_top = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.lat_rank = torch.full((N,), 2, dtype=torch.long, device=dev)
        self.s, self.last, self.evlog = {}, {}, []

    def add(self, k, v):
        self.s[k] = self.s.get(k, 0.0) + float(v)

    # -------------------------------------------------------------- per control step (env.step, after the step marks)
    def track(self, c, xy, ep_step):
        """c (N, 2) foot contact now, xy (N, 2, 2) foot contact points (world), ep_step (N,). Stance before each swing, real steps."""
        rs = (ep_step <= 1).unsqueeze(-1)
        if bool(rs.any()):
            r1 = rs.squeeze(-1)
            for t in (self.swung, self.latch, self.r23, self.near_prev, self.app_prev):
                t[r1] = False
            self.cst[r1] = 0; self.away[r1] = HOLD; self.ntd[r1] = 0; self.lat_alt[r1] = -1; self.lat_top[r1] = -1
            self.st_xy = torch.where(rs.unsqueeze(-1), xy, self.st_xy); self.pre_xy = torch.where(rs.unsqueeze(-1), xy, self.pre_xy)
            self.cprev = torch.where(rs, c, self.cprev)
        lift = self.cprev & ~c & (self.cst >= STANCE_MIN)
        self.pre_xy = torch.where(lift.unsqueeze(-1), self.st_xy, self.pre_xy)
        self.swung = self.swung | lift
        td = c & ~self.cprev & self.swung
        self.ntd = self.ntd + td.long().sum(-1)
        self.swung = self.swung & ~td
        self.cst = torch.where(c, self.cst + 1, torch.zeros_like(self.cst))
        self.st_xy = torch.where((c & (self.cst >= STANCE_MIN)).unsqueeze(-1), xy, self.st_xy)
        self.cprev = c.clone()
        self.cur_xy = xy.clone()

    def grade(self, g, k, route, ep_step):
        """g (N, 2) step marks of this control step (0 none, 1 bad, 2 clean, 3 bad weight kept), k (N, 2) kind (0 crossing, 1 stairs down,
        2 stairs up, 3 riser), route (N,). Stores bad spots; attributes each grade to a recent substitution / top-1 at a bad spot."""
        ev = g > 0
        if not bool(ev.any()):
            return
        e, f = ev.nonzero(as_tuple=True)
        gg, kk = g[e, f].long(), k[e, f].long()
        bad = (gg == 1) | (gg == 3)
        land = (kk == 1) | (kk == 2)
        xy = torch.where(land.unsqueeze(-1), self.cur_xy[e, f], self.pre_xy[e, f])
        self.mem.add(route[e][bad], xy[bad], IT[0])
        clean = gg == 2
        la = (self.lat_alt[e] >= 0) & (ep_step[e] - self.lat_alt[e] <= LAT_T)
        lt = ~la & (self.lat_top[e] >= 0) & (ep_step[e] - self.lat_top[e] <= LAT_T)
        self.add("spots_added", bad.sum()); self.add("all_graded", len(e)); self.add("all_clean", clean.sum())
        self.add("alt_graded", la.sum()); self.add("alt_clean", (la & clean).sum())
        self.add("top_graded", lt.sum()); self.add("top_clean", (lt & clean).sum())
        if LOGF and bool(la.any()):
            for e_, r_, g_, k_ in zip(e[la].tolist(), route[e][la].tolist(), gg[la].tolist(), kk[la].tolist()):
                self.evlog.append(dict(it=IT[0], route=r_, env=e_, rank=int(self.lat_rank[e_]), grade=g_, kind=k_))
        self.lat_alt[e] = -1; self.lat_top[e] = -1

    # -------------------------------------------------------------- per planner call (env.observe)
    def apply(self, tgt, occ, cand, p, H, route, ep_step, last):
        """tgt (N, 9, 3) decoded targets (body-yaw frame), occ (N, 9) occupancy probability, cand (N, 2, KC, 3) the feet's top-KC points,
        p (N, 3), H (N, 3, 3), route (N,), ep_step (N,), last (N,) bool on the walk's last step. Returns tgt with substituted feet."""
        top = tgt[:, :2]
        w1 = to_world_xy(p, H, top)
        near = self.mem.near(route, w1, IT[0]) & (occ[:, :2] > 0.5)
        enter = near & (self.away >= HOLD)
        self.away = torch.where(near, torch.zeros_like(self.away), (self.away + 1).clamp(max=HOLD))
        u = torch.rand(self.N, 2, 2, device=self.dev)
        self.latch = torch.where(enter, u[..., 0] < P, self.latch & (self.away < HOLD))
        self.r23 = torch.where(enter, (u[..., 1] < 0.5) & (RANKS == "23"), self.r23)
        self.near_prev = near
        pick, okd, rank = choose(cand, top, self.r23)
        move = (w1 - self.cur_xy).norm(dim=-1) > MINMOVE
        elig = ((ep_step > 2) & (self.ntd >= 1) & ~last).unsqueeze(-1) & move
        app = near & self.latch & elig & okd
        self.app, self.near, self.elig, self.enter, self.rank, self.w1 = app, near, elig, enter, rank, w1
        out = tgt.clone()
        out[:, :2] = torch.where(app.unsqueeze(-1), pick, top)
        return out

    def used(self, use, ep_step):
        """use (N,) the env walks on the planner's targets this step (env.observe 'use')."""
        u2 = use.unsqueeze(-1)
        a = self.app & u2
        new = a & ~self.app_prev
        self.app_prev = a
        self.add("alt_n", new.sum()); self.add("alt_rank", (self.rank * new).sum()); self.add("alt_steps", a.sum())
        self.add("near_enter", (self.enter & u2).sum())
        aa = a.any(-1)
        self.lat_alt = torch.where(aa, ep_step, self.lat_alt)
        self.lat_rank = torch.where(new.any(-1), (self.rank * new).amax(-1), self.lat_rank)
        nt = (self.near & ~self.app & self.elig & u2).any(-1) & ~aa
        self.lat_top = torch.where(nt, ep_step, self.lat_top)

    def rows(self):
        w = {k: v - self.last.get(k, 0.0) for k, v in self.s.items()}
        self.last = dict(self.s)
        r = {"pq3/alt_n": int(w.get("alt_n", 0)), "pq3/alt_spots": self.mem.count(IT[0]), "pq3/alt_near_n": int(w.get("near_enter", 0)),
             "pq3/alt_n_tot": int(self.s.get("alt_n", 0))}
        if w.get("alt_n", 0) > 0:
            r["pq3/alt_rank_mean"] = round(w["alt_rank"] / w["alt_n"], 3)
        for pre, nm, src in (("", "alt", w), ("", "top", w), ("_tot", "alt", self.s), ("_tot", "top", self.s), ("", "all", w)):
            n = src.get(f"{nm}_graded", 0.0)
            key = {"alt": "pq3/alt", "top": "pq3/top1", "all": "pq3/all"}[nm]
            sfx = "_at_bad" if nm == "top" else ""
            r[f"{key}_graded{sfx}{pre}"] = int(n)
            if n > 0:
                r[f"{key}_clean{sfx}{pre}"] = round(src.get(f"{nm}_clean", 0.0) / n, 4)
        if LOGF and self.evlog:
            with open(LOGF, "a") as fh:
                for row in self.evlog:
                    fh.write(json.dumps(row) + "\n")
            self.evlog = []
        return r


# ------------------------------------------------------------------ env glue (called from POOL blocks in acp/env.py)
def state(env):
    st = getattr(env, "alt", None)
    if st is None:
        st = env.alt = State(env.N, int(env.data.goal_T.shape[0]), env.dev)
    return st


def last_step(env, p):
    """(N,) bool: the walk's last step (goal envs near the final waypoint, reference envs near the clip end)."""
    m, d = env.motion, env.data
    cid = m.clip_id[env.f]
    ref_last = env.f >= m.clip_end[cid] - LAST_F
    if getattr(d, "goal_wp", None) is None:
        return ref_last
    fin = d.goal_wp[cid, (d.goal_n[cid] - 1).clamp(min=0)]
    return torch.where(env.goal_env, (fin[:, :2] - p[:, :2]).norm(dim=-1) < LAST_R, ref_last)


def env_apply(env, ptgt, pocc, p, H):
    cand = getattr(env.planner, "alt_cand", None)
    env.planner.alt_kc = 0; env.planner.alt_cand = None
    if cand is None:
        return ptgt
    st = state(env)
    return st.apply(ptgt, pocc, cand, p, H, env.motion.clip_id[env.f], env.ep_step, last_step(env, p))


def env_step(env, pts, c_now):
    st = state(env)
    st.track(c_now[:, :2], pts[:, :2, :2], env.ep_step)
    z = env.zones
    g = getattr(z, "pq3_g", None) if z is not None else None
    if g is None or g.shape[0] != env.N:
        return
    g, k = g, z.pq3_k
    zr = getattr(env, "zones_ref", None)                  # smpf r4 (ACP_PQ3_REF_MARKS): reference envs graded by a second Zones
    gr = getattr(zr, "pq3_g", None) if zr is not None else None
    if gr is not None and gr.shape == g.shape:
        g, k = torch.where(gr > 0, gr, g), torch.where(gr > 0, zr.pq3_k, k)
    st.grade(g, k, env.motion.clip_id[env.f], env.ep_step)
