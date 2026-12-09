"""Stair descents (slab19SD, 2026-12-07; user-approved after the real garage descents: X25 / X27 in docs/FINDINGS.md). Ours, not the
paper's. Everything behind flags; unset = no tensor, no term, no G key, no random draw (flags-off hash identical to the base tree).
Needs ACP_STAIR_ALIGN=1 (the flight tables of acp/stair_align.py: axis u pointing up, centre c, half width hw, nose positions along u
and the tread top behind each nose).

Real robot (run_20261207_230049): the stance foot landed with its heel at the nosing, rolled 21-23 deg onto its outer edge and slid off
the tread nose (both ankles unloaded ~0.25 s); before that it stalled 7-8 s at the top of every descent with the stick forward. In sim the
depth student puts descent feet on the nose 2-4x as often as teacher maps (garage down: < 75 % sole support on 8-15 % of landings vs
3.5 %); the sim never slides or stalls. Two costs and one reset change:

1. ACP_SD_SUP=1  support on descents, once per landing (its 2nd contact step: a foot that rolls off leaves the tread before slab19's
   5-step settle; probe_over.py), goal envs whose route intent points DOWN a flight (intent(): stair_align's gate - walk command, not at a
   station, no big turn pulse - intent within 25 deg of the axis, zone 1.5 m behind the top nose), every ACP_STAIR_ALIGN family with a flight:
     tread    the one under the sole's uphill end (last nose <= that end - 1 cm whose tread top is within 3 cm of that end) = the
              ACP_STAIR_OVER rule (plus: on 24 cm open-riser treads the heel may reach under the next nosing); a foot on the top landing is judged against the top edge.
     overhang ov = that tread's lower edge (nose) - the sole's downhill end (m; > 0: the toe sticks out over the edge).
     share    the sole's share on the tread: 25 x 3 sole grid points (heel rear -0.085 .. toe front +0.150 m, +-0.065 m) at or
              behind the nose.
     sd_over  clamp((ov + MARGIN) / RAMP, 0, 1) x W_OVER per landing on roomy treads (depth >= 23.5 cm foot + 2 MARGIN: garage
              28-32 cm, top landings); free with the toe >= MARGIN behind the nose. Block / NIST 24-28 cm treads: share term only.
     sd_share clamp((SH_HI - share) / (SH_HI - SH_LO), 0, 1) x W_SHARE per landing (SH_HI 0.75, SH_LO 0.50).
   ACP_SD_LABEL=1 (default with SUP; needs ACP_P2=1): a landing with over cost >= LABEL_C or share < SH_HI is dropped from the planner
   labels (phase2 reason "dsup"), so the planner learns its descent targets from landings that kept the margin.
2. ACP_SD_STALL=1  time at a descent edge with a forward goal and no step down, per control step: both feet on the top tread of the
   flight the intent descends (sole bottom not below the top level - 4 cm: standing or lifted, uphill ends behind the top nose), the leading sole's downhill
   end within EDGE_M (1 m: the whole top approach, so stopping short of the edge is no escape) of the top nose, intent down (as 1). A timer t counts these steps (DT each), decays at DECAY x DT on other steps
   (so stepping back and returning does not reset it), and is zeroed when a foot stands on a lower tread or at a reset. Cost
   clamp((t - T0) / (T1 - T0), 0, 1) x W_STALL per second. Standing and stepping in place at the edge both count.
3. ACP_SD_EDGE_P=p  edge starts: at a goal reset of a descent family (EDGE_FAMS) whose spawn stands on a flight's top landing facing
   down it (heading within 35 deg of -u, the sole's front 0-1.2 m behind the top nose), a share p moves the spawn along the axis to a
   toe distance U(0, min(0.9, now)) (toward the edge only: the floor walked is the floor the route walks anyway); not past a first
   waypoint that lies on the top landing. Pad episodes keep their start stop (ACP_PAD_START_STOP), so some stand at the edge first.
"""
from __future__ import annotations

import math
import os

_e = lambda k, d: float(os.environ.get(k, "") or d)   # noqa: E731
SUP = os.environ.get("ACP_SD_SUP", "0") == "1"
STALL = os.environ.get("ACP_SD_STALL", "0") == "1"
EDGE_P = _e("ACP_SD_EDGE_P", 0.0)
ON = SUP or STALL or EDGE_P > 0
LABEL = SUP and os.environ.get("ACP_SD_LABEL", "1") == "1"
DEBUG = os.environ.get("ACP_SD_DEBUG", "0") == "1"           # smoke only: slab19 keeps every judged landing (sd_rec)
W_OVER, W_SHARE = _e("ACP_SD_W_OVER", 30.0), _e("ACP_SD_W_SHARE", 30.0)
MARGIN, RAMP = _e("ACP_SD_MARGIN", 0.03), _e("ACP_SD_RAMP", 0.08)
SH_HI, SH_LO = _e("ACP_SD_SH_HI", 0.75), _e("ACP_SD_SH_LO", 0.50)
LABEL_C = _e("ACP_SD_LABEL_C", 0.5)                   # label rule: over cost >= LABEL_C or share < SH_HI
FOOT_L = 0.235                                          # m: heel rear -0.085 .. toe front +0.150
LAG = int(_e("ACP_SD_LAG", 2))                         # contact step of the judgement (slab19 ls_cnt: 1 = touchdown, 2 = the next)
W_STALL = _e("ACP_SD_W_STALL", 20.0)
T0, T1 = _e("ACP_SD_T0", 3.5), _e("ACP_SD_T1", 5.5)
EDGE_M = _e("ACP_SD_EDGE_M", 1.00)
DECAY = _e("ACP_SD_DECAY", 0.25)
ZONE_SD, ZONE_LO, G_TURN = 1.5, 1.0, math.radians(25.0)   # m behind the top nose, m past the bottom nose; intent cone (= stair_align)
EDGE_FAMS = [x for x in os.environ.get("ACP_SD_EDGE_FAMS", "garage_down,slab19_stairs_down,nist_stairs,nist_curved").split(",") if x]
EDGE_LO, EDGE_HI, EDGE_SEEN = 0.0, 0.9, 1.2
TOE_OFF = 0.13                                          # pelvis -> toe front at the spawn pose (tools/build_slab19.py)
SOLE_X, SOLE_Y, SOLE_Z = (-0.085, 0.150), 0.065, -0.073
NGX = 25                                                # sole grid rows heel -> toe (~1 cm): share resolution
LEVEL_TOL, TOP_TOL, DOWN_TOL = 0.03, 0.04, 0.05
DT = 0.02
SUP_TERMS = ("sd_over", "sd_share")
SUP_DBG = ("dbg_sd_n", "dbg_sd_over_cm", "dbg_sd_gt0", "dbg_sd_lt75")
STALL_DBG = ("dbg_sd_edge", "dbg_sd_stall_t")


def check():
    if ON and os.environ.get("ACP_STAIR_ALIGN", "0") != "1":
        raise SystemExit("ACP_SD_* needs ACP_STAIR_ALIGN=1 (flight tables, acp/stair_align.py)")
    if LABEL and os.environ.get("ACP_P2", "0") != "1":
        raise SystemExit("ACP_SD_LABEL=1 needs ACP_P2=1 (planner label grades, acp/phase2.py); set ACP_SD_LABEL=0")


def slab_terms():
    """landing terms for acp/slab19.terms() (event terms: W per landing; slab19 adds them to EVENT_TERMS)."""
    t = {}
    if SUP:
        t.update(sd_over=-W_OVER, sd_share=-W_SHARE)
        t.update({k: 0.0 for k in SUP_DBG})
    return t


def weights():
    """per-second terms for env.G."""
    w = {}
    if STALL:
        w["sd_stall"] = -W_STALL
        w.update({k: 0.0 for k in STALL_DBG})
    return w


def roomy(depth):
    """treads that can hold the margin on both sides of a centred 23.5 cm foot: depth >= FOOT_L + 2 MARGIN (garage 28-32 cm, the top
    landing (depth 9)); the 24-28 cm block and 24 cm NIST treads cannot (the teacher's clean landings sit at the nose there: replay
    p50 +0.3 cm on NIST), so only the share term judges them."""
    return depth >= FOOT_L + 2 * MARGIN - 1e-6


def over_cost(ov, depth=None):
    c = ((ov + MARGIN) / RAMP).clamp(0.0, 1.0)
    return c if depth is None else c * roomy(depth).float()


def share_cost(sh):
    return ((SH_HI - sh) / (SH_HI - SH_LO)).clamp(0.0, 1.0)


_GRID = {}


def sole_grid(dev):
    import torch
    k = str(dev)
    if k not in _GRID:
        xs = torch.linspace(SOLE_X[0], SOLE_X[1], NGX, device=dev); ys = torch.linspace(-SOLE_Y, SOLE_Y, 3, device=dev)
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        _GRID[k] = torch.stack((X.flatten(), Y.flatten(), torch.full((3 * NGX,), SOLE_Z, device=dev)), -1)   # (3 NGX, 3)
    return _GRID[k]


def judge(sa, P, R, clip):
    """sa = stair_align.StairAlign; P (n, 3) ankle origins, R (n, 3, 3), clip (n,).
    -> ov (n,) m, share (n,), judged (n,) bool, top (n,) bool (judged against the flight's top edge), k (n,) flight, tread depth (n,)."""
    import torch
    W_ = P[:, None, :] + torch.einsum("nij,kj->nki", R, sole_grid(P.device))              # (n, 21, 3)
    on, u, c, hw = sa.on[clip], sa.u[clip], sa.c[clip], sa.hw[clip]                      # (n, NF, ...)
    d = W_[:, None, :, :2] - c[:, :, None, :]                                             # (n, NF, 21, 2)
    s = (d * u[:, :, None, :]).sum(-1)
    l = d[..., 1] * u[:, :, None, 0] - d[..., 0] * u[:, :, None, 1]
    inl = on & (l.abs().amax(-1) <= hw + 0.05)
    smax, imax = s.max(-1); smin = s.min(-1).values                                       # (n, NF)
    zup = W_[..., 2][:, None, :].expand(-1, s.shape[1], -1).gather(-1, imax.unsqueeze(-1)).squeeze(-1)
    nos, tops = sa.nos[clip], sa.tops[clip]                                               # (n, NF, MAXN), 1e9 = unused
    cand = (nos <= (smax - 0.01)[..., None]) & ((zup[..., None] - tops).abs() <= LEVEL_TOL)   # noses below the uphill end, its tread level
    j = (cand.long().cumsum(-1) * cand).argmax(-1, keepdim=True)                         # the last one (open risers: the heel may reach
    has = cand.any(-1)                                                                    # under the next tread's nosing on 24 cm treads)
    nj = nos.gather(-1, j).squeeze(-1)
    nx = nos.gather(-1, (j + 1).clamp(max=nos.shape[-1] - 1)).squeeze(-1)
    dep = torch.where((j.squeeze(-1) + 1 < nos.shape[-1]) & (nx < 1e8), nx - nj, torch.full_like(nj, 9.0))   # tread depth (top landing: 9)
    ok = inl & has
    ov = torch.where(ok, nj - smin, torch.full_like(smin, -9.0))
    sh = torch.where(ok, (s >= nj[..., None]).float().mean(-1), torch.ones_like(smin))   # on the tread: uphill of its lower edge
    nvalid = (nos < 1e8).long().sum(-1)
    top = j.squeeze(-1) == (nvalid - 1)
    k = ov.argmax(-1, keepdim=True)
    g = lambda x: x.gather(1, k).squeeze(1)                                               # noqa: E731
    return g(ov), g(sh), ok.any(-1), g(top & ok), k.squeeze(1), g(dep)


def intent(sa, cid, pxy, ivec, gate):
    """descent intent per env: (dn (N,) bool, k (N,) flight). As stair_align.step's gated zone (walk command, not at a station, intent
    within G_TURN of the flight axis) but pointing DOWN the flight and with the zone reaching ZONE_SD (1.5 m) behind the top nose along
    the axis (stair_align's 1 m on the pelvis missed robots frozen with the toe 0.6-0.9 m from the edge: stair-start routes, 2026-12-07)."""
    import torch
    on, u, c = sa.on[cid], sa.u[cid], sa.c[cid]
    d = pxy[:, None, :] - c
    s = (d * u).sum(-1)
    l = d[..., 1] * u[..., 0] - d[..., 0] * u[..., 1]
    inz = on & (s >= sa.s0[cid] - ZONE_LO) & (s <= sa.s1[cid] + ZONE_SD) & (l.abs() <= sa.hw[cid] + 0.5)
    k = torch.where(inz, -l.abs(), torch.full_like(l, -1e9)).argmax(-1, keepdim=True)
    uk = u.gather(1, k.unsqueeze(-1).expand(-1, 1, 2)).squeeze(1)
    cosd = -(uk * ivec).sum(-1) / ivec.norm(dim=-1).clamp(min=1e-6)                     # 1 = intent straight down the flight
    dn = inz.any(-1) & gate & (cosd >= math.cos(G_TURN))
    return dn, k.squeeze(-1)


class Stall:
    """per-env timer at the top edge of a descent (ACP_SD_STALL)."""

    def __init__(self, N, dev):
        import torch
        self.t = torch.zeros(N, device=dev)

    def reset(self, ids):
        self.t[ids] = 0.0

    def step(self, sa, cid, P, R, pxy, dn, k):
        """sa StairAlign, cid (N,), P (N, 2, 3) ankle origins, R (N, 2, 3, 3), pxy (N, 2) pelvis, dn (N,) bool (gated zone, intent
        down the flight k (N,)). Returns {term: (N,)}."""
        import torch
        N = len(cid)
        W_ = P[:, :, None, :] + torch.einsum("nfij,kj->nfki", R, sole_grid(P.device))       # (N, 2, 21, 3)
        kk = k.clamp(min=0)
        u = sa.u[cid, kk]; c = sa.c[cid, kk]                                                  # (N, 2)
        nos, tops = sa.nos[cid, kk], sa.tops[cid, kk]                                         # (N, MAXN)
        nv = (nos < 1e8).long().sum(-1)
        i1 = (nv - 1).clamp(min=0).unsqueeze(-1)
        s1 = nos.gather(-1, i1).squeeze(-1); z1 = tops.gather(-1, i1).squeeze(-1)             # top nose, top level
        s = ((W_[..., :2] - c[:, None, None, :]) * u[:, None, None, :]).sum(-1)               # (N, 2, 21)
        zb = W_[..., 2].min(-1).values                                                        # (N, 2) sole bottom
        on_top = (zb >= z1[:, None] - TOP_TOL) & (s.max(-1).values > s1[:, None])            # standing on or lifted over the top
        lead = (s.min(-1).values - s1[:, None]).min(-1).values                               # leading sole end behind the top nose
        below = (zb < z1[:, None] - DOWN_TOL) & (s.max(-1).values <= s1[:, None] + 0.02)     # a foot on a lower tread
        valid = dn & (nv > 0) & sa.on[cid, kk]
        edge = valid & on_top.all(-1) & (lead <= EDGE_M)
        down = valid & below.any(-1)
        t = torch.where(edge, self.t + DT, (self.t - DECAY * DT).clamp(min=0.0))
        self.t = torch.where(down, torch.zeros_like(t), t)
        cst = ((self.t - T0) / (T1 - T0)).clamp(0.0, 1.0) * edge.float()
        return dict(sd_stall=cst, dbg_sd_edge=edge.float(), dbg_sd_stall_t=self.t * edge.float())


def edge_shift(sa, p, R, clip, sel, gen, wp0):
    """reset (ACP_SD_EDGE_P): p (n, 3) spawn in place, R (n, 3, 3), clip (n,), sel (n,) bool (goal envs of EDGE_FAMS), gen, wp0 (n, 2)
    the route's first waypoint. Returns (p, moved (n,) bool, toe distance after (n,))."""
    import torch
    n = len(clip)
    r = torch.rand(n, 2, device=p.device, generator=gen)
    k = sa.sk[clip].clamp(min=0)
    on = sa.on[clip, k] & (sa.sk[clip] >= 0)
    u = sa.u[clip, k]; c = sa.c[clip, k]; s1 = sa.s1[clip, k]
    h = R[:, :2, 0]; h = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cosd = -(h * u).sum(-1)                                                                   # 1 = facing straight down the flight
    sinl = (1.0 - cosd ** 2).clamp(min=0.0).sqrt()
    s_toe = ((p[:, :2] + TOE_OFF * h - c) * u).sum(-1) - SOLE_Y * sinl                       # the sole's front corner, along u
    d0 = s_toe - s1
    s_wp = ((wp0 - c) * u).sum(-1)
    do = sel & on & (cosd >= math.cos(math.radians(35.0))) & (d0 >= -0.02) & (d0 <= EDGE_SEEN) & (r[:, 0] < EDGE_P)
    dn = EDGE_LO + r[:, 1] * (torch.minimum(d0, torch.full_like(d0, EDGE_HI)) - EDGE_LO).clamp(min=0.0)
    shift = (d0 - dn).clamp(min=0.0)
    s_p = ((p[:, :2] - c) * u).sum(-1)
    wp_top = s_wp > s1                                                                        # first waypoint on the top landing
    do = do & ~(wp_top & (s_p - shift < s_wp + 0.25))
    p[:, :2] -= torch.where(do.unsqueeze(-1), shift.unsqueeze(-1) * u, torch.zeros_like(p[:, :2]))
    return p, do, torch.where(do, dn, d0)
