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

from acp import pq3 as PQ3                                          # pqv3 switches (default off)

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
# ---- 2026-12-01 planner feedback (user: "the model is barely learning ... all that learning is discarded when archived walks are not
# replaced"). All default off = the code path above, unchanged:
# ACP_POOL_ADMIT=age   a walk within the noise band of its route's worst kept walk (same ACP_POOL_BUCKET key bucket, or Q within
#                      ACP_POOL_NEAR) replaces the route's OLDEST kept walk other than its best (live replay and archive), instead of
#                      being dropped; a clearly better walk still evicts the worst (as today).
# ACP_POOL_NEWEST=1    one extra archive slot per route for its most recent successful walk (empty when that walk is among the best).
# ACP_POOL_REBAL=1     ARCH_MAX eviction order: worst-rank then oldest non-best walks first, then newest slots (oldest first), then a
#                      route's last walk (oldest first); one sort, no route-size rule.
# ACP_POOL_QV2=1       reward-aligned quality score (walk_quality_v2; weights ACP_PQ_W) instead of Q = C + 0.2 S.
# ACP_POOL_WMODE=rank|adv|rank_adv  within-route planner sample weight: 2^-rank (today), exp(beta (mean Q - Q)) clipped to
#                      exp(+-ACP_POOL_ADV_CLIP) (replaces the rank weight), or both multiplied.
# Every walk carries an age stamp (training iteration of its flush) and its Q; the archive saves them (key "meta") once any of the
# switches is on, so ages survive restarts (before: stored episode ids were reset to -1 on load).
ADMIT_AGE = os.environ.get("ACP_POOL_ADMIT", "best") == "age"
NEWEST = os.environ.get("ACP_POOL_NEWEST", "0") == "1"
REBAL = os.environ.get("ACP_POOL_REBAL", "0") == "1"
QV2_RANK = os.environ.get("ACP_POOL_QV2", "0") == "1"                # the v2 key ranks the walks
QV2_ON = QV2_RANK or os.environ.get("ACP_POOL_QV2_LOG", "0") == "1"  # parts measured and logged (QV2_LOG alone: the v1 key still ranks)
WMODE = os.environ.get("ACP_POOL_WMODE", "rank")
BETA = float(os.environ.get("ACP_POOL_BETA", "2.0"))
ADV_CLIP = float(os.environ.get("ACP_POOL_ADV_CLIP", "1.5"))
NEAR = float(os.environ.get("ACP_POOL_NEAR", "0.1"))
BUCKET = float(os.environ.get("ACP_POOL_BUCKET", "0.25"))
META_ON = ADMIT_AGE or NEWEST or REBAL or QV2_RANK or WMODE != "rank"
PQ_W = dict(contact=1.0, strike=float(os.environ.get("ACP_PQ_STRIKE_W", "") or 0.5), trip=1.0, desc=0.5, cross=0.5, giant=0.25,
            stab=0.2, stand=0.5, retry=0.25)                   # ACP_PQ_STRIKE_W (default 0.5 = C_tg)
PQ_W.update({k: float(v) for k, v in (kv.split("=") for kv in os.environ.get("ACP_PQ_W", "").split(",") if "=" in kv)})
PQ_F_FULL = float(os.environ.get("ACP_PQ_F_FULL", "150"))           # N: contact severity 1 at this peak force (zones strike scale)
PQ_SEV_MIN = float(os.environ.get("ACP_PQ_SEV_MIN", "0.1"))         # a light brush
PQ_GIANT_M = float(os.environ.get("ACP_PQ_GIANT_M", "0.40"))        # m along the heading (X2 leg hip-ankle 0.60 m: 0.67 leg lengths)
PQ_GIANT_X = float(os.environ.get("ACP_PQ_GIANT_X", "1.3"))         # and this many times the walk's median step
PQ_STAND_T = int(round(float(os.environ.get("ACP_PQ_STAND_S", "2.0")) * 50))
PQ_PARTS = ("contact", "strike", "trip", "stumble", "desc_land", "desc_marg", "desc_far", "desc_short", "desc_nose", "cross",
            "cross_gap", "cross_face", "cross_clear", "swing_brush",
            "pe_exec_gap", "pe_plan_gap", "pe_absdiff", "pe_n",              # per crossing: the stance foot's contact point at its touchdown
                                                                             # vs the planner's target for it, distance to the face (sums; not scored)
            "retry",                                                         # stall / in-place / backward onsets near a face (zones)
            "pe_exec_toe", "pe_plan_toe", "pe_toe_n",                        # crossings toe with toe: executed toe at its touchdown vs the
                                                                             # planner's target with the toe points placed on it (sums, count)
            "sd_n", "sd_heel_exec", "sd_heel_plan", "sd_toe_exec", "sd_toe_plan", "sd_yaw", "sd_run", "sd_unsafe_exec", "sd_unsafe_plan",
            "sd_narrow_n", "sd_narrow_unsafe_exec",                          # stair landings DOWN (zones._stair_pose; sums per walk, m / deg)
            "su_n", "su_heel_exec", "su_heel_plan", "su_toe_exec", "su_toe_plan", "su_yaw", "su_run", "su_unsafe_exec", "su_unsafe_plan",
            "su_narrow_n", "su_narrow_unsafe_exec")                          # stair landings UP
if os.environ.get("ACP_PQ_SHORT", "0") == "1":     # fix31g: level touchdowns with stride < ACP_PQ_SHORT_M, level touchdowns (acp/gait.py)
    PQ_PARTS = PQ_PARTS + ("short_n", "short_td")
    PQ_W.setdefault("short", float(os.environ.get("ACP_PQ_SHORT_W", "") or 0.25))
GS_PRIOR = [0.3]                                       # running mean gait score of walks with level walking (for walks with none)
if os.environ.get("ACP_PQ_GSTYLE", "0") == "1":    # gait style: mean fixed gait score over the walk's level-walking steps
    PQ_PARTS = PQ_PARTS + ("gstyle_sum", "gstyle_n")
    PQ_W.setdefault("gstyle", float(os.environ.get("ACP_PQ_GSTYLE_W", "") or 1.5))
                                                                             # unsafe counts; UP the same (zones._stair_pose); sums per walk    # Recorder.p2 columns: contact + zones.pq_step (13)
EV_W = 0.25                                                         # weight of a target near a contact event (design)
EV_WIN = 10                                                         # +-0.2 s at 50 Hz
POOR_EDGE = 0.03                                                    # foothold whose swing came within 3 cm of an edge
WALL_F = 5.0                                                        # N, non-foot body contact (data.py bodies 2-8)
TOE_F = 5.0                                                         # N, ring toe sphere contact
DEG6, RATE60 = math.radians(6.0), math.radians(60.0)
SWAY_WIN, SWAY_STRIDE, SWAY_REF = 50, 10, 0.04                      # worst 1 s lateral sway / 4 cm


# ------------------------------------------------------------------ per-step contact events (env side)
def ring_toe_parts(m, bid, dev):
    """geom -> 0 / 1 (left / right foot-ring sphere), -1 otherwise; None if the model has none. ACP_POOL_RING=all (2026-12-01, user: "for
    steps - that will be anything the upper foot spheres touches and not the default foot collisions that touch the floor"): every
    ring sphere (toe, heel, side; 1.5 cm above the sole, so flat floor never touches them) counts as an obstacle touch; default "toe"
    keeps the earlier toe-only rule."""
    import mujoco
    gp = torch.full((m.ngeom,), -1, dtype=torch.long)
    for k, body in enumerate(("left_ankle_roll_link", "right_ankle_roll_link")):
        b = bid(body)
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if (("_ring_" in nm) if os.environ.get("ACP_POOL_RING", "toe") == "all" else ("ring_toe" in nm)) and (int(m.geom_bodyid[g]) == b or nm.startswith(("left", "right")[k])):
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
        if getattr(self, "peak", None) is not None:
            self.peak[ids] = 0.0; self.paid[ids] = 0.0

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

    def severity(self, cond, force):
        """ACP_POOL_QV2: severity increments of this step. An event (2-step rule, as update) counts clip(peak force / PQ_F_FULL,
        PQ_SEV_MIN, 1) for the peak over its whole duration, paid incrementally as the peak grows. cond / force (n, 10) after update."""
        if getattr(self, "peak", None) is None:
            self.peak = torch.zeros_like(self.cw).expand_as(force).clone(); self.paid = torch.zeros_like(self.peak)
        pk = torch.where(cond, torch.maximum(self.peak, force), torch.zeros_like(force))
        sv = torch.where(self.run >= 2, (pk / PQ_F_FULL).clamp(PQ_SEV_MIN, 1.0), torch.zeros_like(pk))
        inc = (sv - self.paid).clamp(min=0.0)
        self.peak, self.paid = pk, torch.where(cond, torch.maximum(self.paid, sv), torch.zeros_like(sv))
        return inc.sum(-1)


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
    if QV2_ON:                                                         # severity of the same contact events (Recorder.pool_step2)
        if getattr(env, "pool_toe", None) is not None and getattr(env, "F_ring", None) is not None:
            ft = env.F_ring[:n].float()
        else:
            ft = Fxy[:, :2].float()
        fn = (z.app_raw["desc_nosing"][:n] * 100.0) if (z is not None and "desc_nosing" in (getattr(z, "app_raw", None) or {})) else torch.zeros(n, device=Fz.device)
        fw = (Fz[:, 2:9] + Fxy[:, 2:9]).float()
        cond = torch.cat((toe, nose.unsqueeze(-1), wall), -1)
        csev = env.pool_ev.severity(cond, torch.cat((ft, fn.unsqueeze(-1).float(), fw), -1))
        zq = getattr(z, "pq_step", None) if z is not None else None
        zq = zq[:n] if zq is not None else torch.zeros(n, len(PQ_PARTS) - 1, device=Fz.device)
        env.pool_p2 = torch.cat((csev.unsqueeze(-1), zq), -1)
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


def step_lengths(c, pts, root, ln):
    """c (m, T, >=2) foot contact, pts (m, T, >=2, 3) foot points, root (m, T, 4) pelvis x, y, z?, yaw (yaw = last column), ln (m,).
    Step = |(touching-down foot - other foot) . heading| at each touchdown (after the first one). Returns (giant (m,), median (m,),
    steps (m,)); giant = steps > PQ_GIANT_M and > PQ_GIANT_X x the walk's median step."""
    m, T = c.shape[:2]
    dev = c.device
    valid = torch.arange(T, device=dev)[None, :] < ln[:, None]
    f = c[..., :2].bool() & valid.unsqueeze(-1)
    td = f & ~torch.cat((torch.zeros_like(f[:, :1]), f[:, :-1]), 1)            # (m, T, 2) touchdowns
    td[:, 0] = False                                                            # standing start is not a step
    yaw = root[..., -1]
    hd = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)                      # (m, T, 2)
    d = pts[..., 0, :2] - pts[..., 1, :2]                                       # left - right foot
    L = ((d * hd).sum(-1)).abs()                                                # (m, T) along the heading
    st = td.any(-1)
    Ls = torch.where(st, L, torch.full_like(L, float("nan")))
    med = torch.nan_to_num(torch.nanmedian(Ls, dim=1).values, nan=0.0)
    giant = (st & (L > PQ_GIANT_M) & (L > PQ_GIANT_X * med[:, None])).float().sum(-1)
    return giant, med, st.float().sum(-1)


def stand_unstable(rpr, root, cut, full):
    """1 when the robot, once within the cut distance of the goal (step cut), is not stable within PQ_STAND_T steps: no 0.5 s window
    (25 steps) in [cut, cut + PQ_STAND_T] with |roll| < 6 deg, |pitch - walk median| < 6 deg, rate < 60 deg/s and pelvis speed < 0.15 m/s.
    0 when the walk has no cut or fewer than PQ_STAND_T recorded steps after it (cannot judge). rpr (m, T, 3), root (m, T, >=2)."""
    m, T = rpr.shape[:2]
    dev = rpr.device
    out = torch.zeros(m, device=dev)
    W = 25
    for j in range(m):
        c0, fl = int(cut[j]), int(full[j])
        if c0 < 0 or fl - c0 < PQ_STAND_T or c0 + PQ_STAND_T > T:
            continue
        x = rpr[j, c0:c0 + PQ_STAND_T].float()
        pm = torch.median(rpr[j, :fl, 1].float())
        v = (root[j, c0 + 1:c0 + PQ_STAND_T, :2] - root[j, c0:c0 + PQ_STAND_T - 1, :2]).float().norm(dim=-1) * 50.0
        ok = (x[1:, 0].abs() < DEG6) & ((x[1:, 1] - pm).abs() < DEG6) & (x[1:, 2].abs() < RATE60) & (v < 0.15)
        run = F.max_pool1d((~ok).float().view(1, 1, -1), W, stride=1).view(-1) if ok.numel() >= W else torch.ones(1, device=dev)
        out[j] = float(not bool((run == 0).any()))
    return out


def walk_quality_v2(p2, S, giant, stand, wpm):
    """ACP_POOL_QV2 per-walk quality (lower = better; compared only within a route). p2 (m, len(PQ_PARTS)) summed per-step parts,
    S (m,) instability (walk_quality), giant (m,) giant steps, stand (m,) not stable at the goal (0 / 1), wpm (m,). Returns (key, Q2,
    parts dict of (m,) weighted terms)."""
    P = {nm: p2[:, i] for i, nm in enumerate(PQ_PARTS)}
    w = PQ_W
    parts = dict(contact=w["contact"] * P["contact"], strike=w["strike"] * P["strike"], trip=w["trip"] * (P["trip"] + P["stumble"]),
                 desc=w["desc"] * P["desc_marg"],
                 cross=w["cross"] * (P["cross_gap"] + P["cross_face"] + P["cross_clear"] + P["swing_brush"]),
                 giant=w["giant"] * giant, stab=w["stab"] * S, stand=w["stand"] * stand, retry=w["retry"] * P["retry"])
    if "short_n" in P:                                                 # fix31g: share of level steps shorter than ACP_PQ_SHORT_M
        parts["short"] = w["short"] * P["short_n"] / P["short_td"].clamp(min=1.0)
    if "gstyle_n" in P:                                                # gait style: 1 - mean score; a walk without level walking gets
        kn = P["gstyle_n"] > 0                                         # the running mean of the others (no tax on level walking)
        ms = P["gstyle_sum"] / P["gstyle_n"].clamp(min=1.0)
        if bool(kn.any()):
            GS_PRIOR[0] = 0.98 * GS_PRIOR[0] + 0.02 * float(ms[kn].mean())
        parts["gstyle"] = w["gstyle"] * (1.0 - torch.where(kn, ms, torch.full_like(ms, GS_PRIOR[0])))
    Q = sum(parts.values())
    key = torch.floor(Q / BUCKET) + 0.5 * wpm / (wpm.clamp(min=0.0) + 100.0)
    return key, Q, parts


WALKLOG = os.environ.get("ACP_POOL_WALKLOG", "")                   # test only: one JSON line per flushed walk to this file


def walk_log(rec, i, Q1, k1, Q2, k2, giant, stand, wpm, ln, replay):
    """ACP_POOL_WALKLOG: per walk (recorder env index, route, iteration, lengths, v1 / v2 Q and keys, the raw parts) -> JSON lines."""
    if not WALKLOG:
        return
    import json
    it = int(getattr(replay, "it_now", -1))
    rows = []
    p2 = rec.p2[i].cpu().tolist()
    for j in range(len(i)):
        rows.append(json.dumps(dict(it=it, env=int(i[j]), route=int(rec.clip[i[j]]), len=int(rec.len[i[j]]), cut_len=int(ln[j]),
                                    Q1=round(float(Q1[j]) if not QV2_RANK else float("nan"), 4), k1=round(float(k1[j]), 4),
                                    Q2=round(float(Q2[j]), 4), k2=round(float(k2[j]), 4), giant=float(giant[j]), stand=float(stand[j]),
                                    wpm=round(float(wpm[j]), 2), parts={n: round(v, 4) for n, v in zip(PQ_PARTS, p2[j])})))
    path = WALKLOG.replace("{rank}", os.environ.get("RANK", "0"))          # multi-GPU: one file per rank ("{rank}" in the path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write("\n".join(rows) + "\n")


PROBE_K = int(os.environ.get("ACP_POOL_PROBE_K", "0"))
PROBE_DIR = os.environ.get("ACP_POOL_PROBE_DIR", "")


def probe_step(env, Fz, Fxy):
    """Test only (ACP_POOL_PROBE_K envs, the recorder's first ones): the raw simulator state of each step - foot-ring sphere world
    positions (MuJoCo Warp geom_xpos), ring / toe / foot contact forces from the physics contacts, the foot link poses, the planner's
    world targets - next to the zones quantities the metrics are built from; the solid boxes of each env's tile once per episode.
    Written as probe_<n>.pt every 500 steps (ACP_POOL_PROBE_DIR)."""
    K = PROBE_K
    z = getattr(env, "zones", None)
    dbg = getattr(z, "pq_dbg", None) if z is not None else None
    if not K or dbg is None or not PROBE_DIR:
        return
    if getattr(env, "_probe", None) is None:
        rg = (env.pool_toe >= 0).nonzero().squeeze(-1) if getattr(env, "pool_toe", None) is not None else torch.zeros(0, dtype=torch.long)
        env._probe = dict(buf=[], n=0, ring_g=rg, boxes={}, ring_side=env.pool_toe[rg].cpu() if len(rg) else None,
                          ring_size=env.geom_size[0, rg].float().cpu() if len(rg) else None)
        os.makedirs(PROBE_DIR, exist_ok=True)
    pr = env._probe
    k = slice(0, K)
    st = dict(it=int(getattr(env, "pool_it", -1)), ep_step=env.ep_step[k].cpu(), clip=env.motion.clip_id[env.f[k]].cpu(), goal=env.goal_env[k].cpu(),
              ring_xpos=env.geom_xpos[k][:, pr["ring_g"]].float().cpu() if len(pr["ring_g"]) else None,
              F_ring=env.F_ring[k].cpu() if getattr(env, "F_ring", None) is not None else None,
              F_part_xy=env.F_part_xy[k].cpu(), F_part_z=env.F_part_z[k].cpu(), Fz=Fz[k, :2].cpu(), Fxy=Fxy[k, :2].cpu(),
              plan_w=env.plan_w[k, :2].cpu(), plan_m=env.plan_m[k, :2].cpu(),
              pq=z.pq_step[k].cpu(), **{n: v[k].cpu() for n, v in dbg.items()})
    pr["buf"].append(st)
    for e in range(K):                                                  # the tile's solid boxes (wall + prop slots), once per episode
        if int(env.ep_step[e]) <= 2 and bool(env.goal_env[e]):
            gs = [g for g in (getattr(env, "wall_g", None), getattr(env, "pslot_g", None)) if g is not None]
            if gs:
                g = torch.cat(gs)
                pr["boxes"][(len(pr["buf"]) - 1, e)] = (env.geom_xpos[e, g].float().cpu(), env.geom_xmat[e, g].float().cpu().view(-1, 3, 3),
                                                       env.geom_size[e, g].float().cpu())
    if len(pr["buf"]) >= 500:
        torch.save(dict(steps=pr["buf"], boxes=pr["boxes"], ring_side=pr["ring_side"], ring_size=pr["ring_size"]), os.path.join(PROBE_DIR, f"probe_{pr['n']:03d}.pt"))
        pr["buf"], pr["boxes"] = [], {}; pr["n"] += 1


def _arch_born(arch):
    return [e[4]["born"] if len(e) > 4 and e[4] else -1 for v in arch.table.values() for e in v]


def rot_log_begin(replay, arch):
    """Snapshot before a rotation's merge: the cumulative counters and the archive table (for direct counts)."""
    # replay counters move between merges: their deltas are taken against the previous rotation's end (first rotation: process start)
    arch._rl0 = dict(stats=dict(arch.stats), rstats=dict(getattr(arch, "_rl_rstats", {})), walks=arch.stats.get("arch_walks", 0),
                     ids={(k, round(e[0], 6), e[2], e[3]) for k, v in arch.table.items() for e in v}, it0=getattr(arch, "_rl_it", -1))


def rot_log_end(replay, arch, it):
    """After the merge: per-rotation deltas of the counters, and the same read directly from the tables (archive entries that are new
    since the snapshot; walks in the archive / live replay stamped after the previous rotation). Kept in arch.rot_log (pool/rot_*)."""
    s0 = arch._rl0
    d = {k: arch.stats.get(k, 0) - s0["stats"].get(k, 0) for k in ("arch_merged", "arch_replaced", "arch_age_replaced", "arch_newest", "arch_evict_cap")}
    d.update({"replay_" + k: replay.stats.get(k, 0) - s0["rstats"].get(k, 0) for k in ("added", "dropped", "evicted", "q_drop_route", "q_admit_age", "q_admit_better")})
    ids1 = {(k, round(e[0], 6), e[2], e[3]) for k, v in arch.table.items() for e in v}     # key, length, uid: one walk
    born = np.array(_arch_born(arch), dtype=np.float64)
    prev = s0["it0"]
    d.update(tab_arch_walks=int(len(born)), tab_arch_walks_before=int(len(s0["ids"])), tab_arch_new_entries=int(len(ids1 - s0["ids"])),
             tab_arch_fresh=int((born >= prev).sum()) if prev >= 0 else -1, tab_arch_legacy=int((born < 0).sum()),
             tab_replay_fresh=int(sum(1 for m in getattr(replay, "eq", {}).values() if m["born"] >= prev)) if prev >= 0 else -1,
             it_from=int(prev), it_to=int(it))
    arch.rot_log = d
    arch._rl_it = int(it)
    arch._rl_rstats = dict(replay.stats)
    print("[pool-rot] " + " ".join(f"{k}={v}" for k, v in d.items()), flush=True)


def in_band(key_new, Q_new, key_w, Q_w):
    """The new walk is within the noise band of the route's worst kept walk: same key bucket or Q within NEAR."""
    return math.floor(key_new) == math.floor(key_w) or Q_new <= Q_w + NEAR


def walk_weights(keys, Qs):
    """Within-route sample weights by ACP_POOL_WMODE, normalised to 1: rank = 2^-rank (rank_weights), adv = exp(BETA x (mean Q - Q))
    clipped to exp(+-ADV_CLIP), rank_adv = both multiplied."""
    _, w = rank_weights(keys)
    if WMODE == "rank" or len(keys) == 1:
        return w
    q = np.asarray(Qs, dtype=np.float64)
    a = np.exp(np.clip(BETA * (q.mean() - q), -ADV_CLIP, ADV_CLIP))
    w = a if WMODE == "adv" else w * a
    return w / w.sum()


def key_to_Q(k):
    """Q estimate of a legacy archive walk with only its key: the middle of its bucket (ACP_POOL_BUCKET)."""
    return (math.floor(k) + 0.5) * BUCKET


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
        if META_ON:
            return self._merge_v2(replay)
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

    # merge with ages, noise-band admission, newest slot (2026-12-01) -------
    def _merge_v2(self, replay):
        """As merge, with entries ("o"|"n", key, start, length, uid, meta); meta = dict(Q, born, nw, k1, v2). ADMIT_AGE: a candidate in
        the noise band of the route's worst kept walk replaces the oldest non-best kept walk; NEWEST: the route's most recent walk keeps
        an extra slot (nw=True) unless it is among the kept ones."""
        em = getattr(replay, "eq", {})
        cand = []                                                         # (route, key, eid, slots, meta, newest)
        for k, eids in replay.tile_eps.items():
            if not eids:                                                  # a route whose walks were all evicted keeps an empty list
                continue                                                  # (crash at the 2nd merge of the 4x4 test, 2026-12-01)
            best = sorted(eids, key=lambda e: replay.eps[e][1])[:ARCH_K]
            pick = [(e, False) for e in best]
            if NEWEST:
                en = max(eids, key=lambda e: (em.get(e, {}).get("born", -1), e))
                if en not in best:
                    pick.append((en, True))
            for e, isn in pick:
                if e not in self.seen:
                    mt = dict(em.get(e) or dict(Q=key_to_Q(replay.eps[e][1]), born=-1, k1=replay.eps[e][1], v2=False))
                    cand.append((int(k), float(replay.eps[e][1]), e, replay.eps[e][2], mt, isn))
        if not cand:
            return 0
        sl = torch.from_numpy(np.concatenate([c[3] for c in cand])).to(replay.used.device)
        new = {f: getattr(replay, f)[sl].cpu() for f in FIELDS}
        off = np.concatenate(([0], np.cumsum([len(c[3]) for c in cand])))
        old, otab = self.data, self.table
        byk = {}
        for j, c in enumerate(cand):
            byk.setdefault(c[0], []).append(("n", c[1], int(off[j]), len(c[3]), c[2], c[4], c[5]))
        tab = {k: [self._ent(e) for e in v] for k, v in otab.items()}
        st = self.stats
        for k, news in byk.items():
            cur = tab.get(k, [])
            kept = [e for e in cur if not e[5].get("nw")]
            nwst = [e for e in cur if e[5].get("nw")]
            for e in sorted(news, key=lambda t: (t[5]["born"], t[4])):
                ent, isn = e[:6], e[6]
                if isn:
                    nwst = [ent]; continue
                kk = self._keys(kept + [ent])
                if len(kept) < ARCH_K:
                    kept.append(ent); continue
                iw = int(np.argmax(kk[:-1]))
                kn, Qn = kk[-1], ent[5]["Q"]
                if ADMIT_AGE and in_band(kn, Qn, kk[iw], kept[iw][5]["Q"]):
                    ib = int(np.argmin(kk[:-1]))
                    io = min((i for i in range(len(kept)) if i != ib), key=lambda i: (kept[i][5]["born"], kept[i][4]), default=None)
                    if io is not None:
                        kept[io] = ent; st["arch_age_replaced"] = st.get("arch_age_replaced", 0) + 1
                        st["arch_replaced"] += 1
                        continue
                if kn < kk[iw]:
                    kept[iw] = ent; st["arch_replaced"] += 1
            if NEWEST:                                                    # the most recent walk of the route, unless it is kept
                allw = kept + nwst
                if allw:
                    newest = max(allw, key=lambda t: (t[5]["born"], t[4] if t[0] == "n" else -1))
                    nwst = [] if any(t is newest for t in kept) else [newest]
                    if nwst:
                        nwst[0][5]["nw"] = True; st["arch_newest"] = st.get("arch_newest", 0) + 1
                for t in kept:
                    t[5]["nw"] = False
            else:
                nwst = []
            kk = self._keys(kept)
            order = np.argsort(kk, kind="stable")
            tab[k] = [kept[i] for i in order] + nwst
        for c in cand:
            self.seen.add(c[2])
        self._rebuild(tab, old, new)
        st["arch_merged"] += len(cand)
        return len(cand)

    @staticmethod
    def _ent(e):
        """A stored table entry (key, start, length, uid[, meta]) -> ("o", key, start, length, uid, meta)."""
        mt = dict(e[4]) if len(e) > 4 and e[4] is not None else dict(Q=key_to_Q(e[0]), born=-1, k1=e[0], v2=False, nw=False)
        return ("o", e[0], e[1], e[2], e[3], mt)

    @staticmethod
    def _keys(ents):
        """Ranking keys of one route's entries: the active key if every walk has the same score version, else the v1 key (k1)."""
        v = {bool(e[5].get("v2")) for e in ents}
        return np.array([e[1] if len(v) == 1 else e[5].get("k1", e[1]) for e in ents], dtype=np.float64)

    def _evict_rebal(self, tab):
        """ACP_POOL_REBAL: over ARCH_MAX, evict worst-rank then oldest non-best non-newest walks, then newest slots (oldest first),
        then routes' last walks (oldest first)."""
        tot = sum(t[3] for ents in tab.values() for t in ents)
        if tot <= ARCH_MAX:
            return tab
        ev = []                                                           # (class, -rank, born, route, entry index, length)
        for k, ents in tab.items():
            kept = [i for i, e in enumerate(ents) if not (len(e) > 5 and e[5].get("nw"))]
            kk = self._keys([ents[i] for i in kept]) if kept and len(ents[kept[0]]) > 5 else np.array([ents[i][1] for i in kept])
            rk = np.empty(len(kept), dtype=np.int64); rk[np.argsort(kk, kind="stable")] = np.arange(len(kept))
            for i, r in zip(kept, rk):
                born = ents[i][5]["born"] if len(ents[i]) > 5 else -1
                ev.append((0 if r > 0 else 2, -int(r), born, k, i, ents[i][3]))
            for i, e in enumerate(ents):
                if len(e) > 5 and e[5].get("nw"):
                    ev.append((1, 0, e[5]["born"], k, i, e[3]))
        ev.sort(key=lambda t: (t[0], t[1], t[2]))
        drop = {}
        for c, _, _, k, i, n in ev:
            if tot <= ARCH_MAX:
                break
            drop.setdefault(k, set()).add(i); tot -= n
        self.stats["arch_evict_cap"] = self.stats.get("arch_evict_cap", 0) + sum(len(v) for v in drop.values())
        out = {}
        for k, ents in tab.items():
            d = drop.get(k, ())
            keep = [e for i, e in enumerate(ents) if i not in d]
            if keep:
                out[k] = keep
        return out

    def _rebuild(self, tab, old, new):
        if REBAL:
            tab = self._evict_rebal(tab)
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
            for ent in tab[k]:
                src, q, s, n, u = ent[:5]
                (idx_o if src == "o" else idx_n).append((pos, np.arange(s, s + n)))
                lst.append((q, pos, n, u) if len(ent) < 6 else (q, pos, n, u, ent[5])); pos += n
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
            if META_ON and ents and len(ents[0]) > 4:
                kk = self._keys([("o",) + tuple(e) for e in ents])
                rw = walk_weights(kk, [e[4]["Q"] for e in ents])
            else:
                _, rw = rank_weights([e[0] for e in ents])
            for (q, s, ln, u, *_), wr in zip(ents, rw):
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
        if META_ON:                                                       # 4-tuple table (older code reads it) + ages / Q in "meta"
            tab4 = {k: [tuple(e[:4]) for e in v] for k, v in self.table.items()}
            meta = {k: [e[4] if len(e) > 4 else None for e in v] for k, v in self.table.items()}
            torch.save(dict(data=self.data, table=tab4, meta=meta, world=self.world), p + ".tmp")
        else:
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
            mt_ = ck.get("meta") if META_ON else None
            for k, ents in ck["table"].items():
                if META_ON:                                               # ages / Q kept (legacy file: born -1, Q from the key)
                    ms = (mt_ or {}).get(k) or [None] * len(ents)
                    tab.setdefault(int(k), []).extend(self._ent((q, s + base, n, u, m_)) for (q, s, n, u), m_ in zip(ents, ms))
                else:
                    tab.setdefault(int(k), []).extend(("o", q, s + base, n, -1) for (q, s, n, u) in ents)
            parts.append(ck["data"]); base += int(ck["data"]["clip"].shape[0])
        if not parts:
            return 0
        old = {f: torch.cat([p[f] for p in parts]) for f in FIELDS}
        for k in tab:
            if META_ON:
                kept = [e for e in tab[k] if not e[5].get("nw")]; nw = [e for e in tab[k] if e[5].get("nw")]
                kk = self._keys(kept) if kept else np.zeros(0)
                kept = [kept[i] for i in np.argsort(kk, kind="stable")][:ARCH_K]
                tab[k] = kept + (sorted(nw, key=lambda t: -t[5]["born"])[:1] if NEWEST else [])
            else:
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
        if PQ3.LOG:                                                     # smpf r4: archive targets at weight 0 (metrics only)
            oa_ = a[4].bool()
            PQ3.ARCH[0] += float((oa_ & (a[5] == 0)).sum()); PQ3.ARCH[1] += float(oa_.sum())
        parts = [torch.cat((x, y.to(x.dtype)), 0) for x, y in zip(parts, a)]
        perm = torch.randperm(n, device=parts[0].device)
        parts = [x[perm] for x in parts]
    return tuple(parts)
