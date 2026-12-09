# metrics_v2
"""gait2 (2026-12-03, from the parked fix31g build; changes: level samples 0.10 m apart, exact face-ahead check from the zones pelvis ray,
0.06 s air-time debounce of touchdowns). fix31g (2026-12-03; user: "Yes, one restart" carrying the gait and arm fixes of docs/findings/ARMS_FLAT_STEPS_20261203.md C1.2, C1.3,
C2.2). Three default-off switches, goal environments only, reward / planner-score only (no actor or planner input changes):

  ACP_GAIT_STRIDE=1   level-ground stride reward, per second:  W_S x g_v x s(stride_ema) x level
                      stride       = one foot's horizontal travel from its lift-off to its next touchdown (foot link origin)
                      stride_ema   = mean of the last two strides of either foot (0 after a reset)
                      s            = smoothstep(LO, HI, stride_ema): 0 below 0.15 m, 1 from 0.40 m (capped: no push to giant steps)
                      g_v          = the move2goal speed band (0 when standing / stepping in place / walking off the path)
                      level        = walking (outside the arrival disc, > 0.3 m to the waypoint) and the terrain (privileged height field +
                                     solid boxes, zones._height) within R (1.0 m) of the pelvis spans less than TOL (2.5 cm): off within
                                     1 m of any obstacle face (4x4 beams, stair risers up or down, blocks), both feet on one floor
                      ACP_GAIT_STRIDE_W (8.0 / s, 20 % of move2goal's 40), _LO (0.15), _HI (0.40), ACP_GAIT_LEVEL_R (1.0), _TOL (0.025)
  ACP_PQ_SHORT=1      planner walk score (ACP_POOL_QV2): part short = ACP_PQ_SHORT_W (0.25) x the share of level touchdowns (the same
                      level rule, while walking) whose stride is under ACP_PQ_SHORT_M (0.20 m); the mirror of the giant-step clause
                      (pool.py step_lengths). Two pq_step columns: 43 short level touchdowns, 44 level touchdowns.
  ACP_ARM_SWING=1     arm-swing reward, per second: W_A x g_v x level x mean over the arms of exp(-(q_sp - target)^2 / SIG^2),
                      target = MU + K x (q_hip_opp - hip_mean_opp); K = 0.31 and MU = 0.05 rad fitted on the Pico flat walks (raw joint
                      angles, same sign convention); hip_mean = EMA of the robot's own hip pitch over TAU (1 s). The actor sees its hips,
                      so no new input. ACP_ARM_SWING_W (4.0 / s), _K (0.31), _MU (0.05), _SIG (0.15), _TAU (1.0).
Reward-hacking rule (2026-11-14): standing or stepping in place at an obstacle pays 0 in all three (g_v = 0 and level = 0 there), so
it never pays more than crossing (level = 0 near a face for both). Diagnostics (G weight 0): dbg_gait_walk (level walking steps),
dbg_gait_td (level touchdowns), dbg_gait_stride (sum of their strides), dbg_gait_short (those under PQ_SHORT_M), dbg_arm_dev (mean
|shoulder pitch - its 1 s EMA| on level walking, a swing-amplitude proxy)."""
import math
import os

import torch

STRIDE_ON = os.environ.get("ACP_GAIT_STRIDE", "0") == "1"
PQ_SHORT = os.environ.get("ACP_PQ_SHORT", "0") == "1"
SWING_ON = os.environ.get("ACP_ARM_SWING", "0") == "1"
ON = STRIDE_ON or PQ_SHORT or SWING_ON
W_S = float(os.environ.get("ACP_GAIT_STRIDE_W", "") or 8.0)
LO = float(os.environ.get("ACP_GAIT_STRIDE_LO", "") or 0.15)
HI = float(os.environ.get("ACP_GAIT_STRIDE_HI", "") or 0.40)
LEVEL_R = float(os.environ.get("ACP_GAIT_LEVEL_R", "") or 1.0)
LEVEL_TOL = float(os.environ.get("ACP_GAIT_LEVEL_TOL", "") or 0.025)
SHORT_M = float(os.environ.get("ACP_PQ_SHORT_M", "") or 0.20)
SHORT_W = float(os.environ.get("ACP_PQ_SHORT_W", "") or 0.25)
W_A = float(os.environ.get("ACP_ARM_SWING_W", "") or 4.0)
K = float(os.environ.get("ACP_ARM_SWING_K", "") or 0.31)
MU = float(os.environ.get("ACP_ARM_SWING_MU", "") or 0.05)
SIG = float(os.environ.get("ACP_ARM_SWING_SIG", "") or 0.15)
TAU = float(os.environ.get("ACP_ARM_SWING_TAU", "") or 1.0)
PQ_COL = 43                     # zones.pq_step columns 43 (short level touchdowns), 44 (level touchdowns) when PQ_SHORT
RING_DS = float(os.environ.get("ACP_GAIT_LEVEL_DS", "") or 0.10)   # m between level samples along / across the rings (gait2: 0.15 -> 0.10)
# gait2 ramps (2026-12-03, coordinator relaying the user's "will this also work on ramps?"): ACP_GAIT_SLOPE=1 replaces the flat-span rule by
# "continuous walkable surface": a plane fitted to a 0.10 m grid within LEVEL_R of the pelvis has a slope <= SLOPE_MAX_DEG (20 deg) and no
# neighbouring-cell height jump differs from what that slope explains by JUMP_TOL (2 cm) or more; along the zones pelvis ray (4 cm samples,
# 0-1 m ahead) no jump beyond the ray's own fitted slope either (catches 4-5 cm beams between grid points; replaces the rise-only face
# distance, which calls a 10 deg ramp a face). Stairs, step edges, beams and ramp sides fail the jump rule. Stride stays horizontal (< 6 %
# from along-surface at <= 20 deg). ACP_GAIT_SLOPE_HI=1 (optional): full-pay stride HI on slopes < 8 deg, falling linearly to
# ACP_GAIT_SLOPE_HI_MIN (0.30 m) at 20 deg. Both default off; with them off nothing below changes.
SLOPE_ON = os.environ.get("ACP_GAIT_SLOPE", "0") == "1"
SLOPE_HI_ON = os.environ.get("ACP_GAIT_SLOPE_HI", "0") == "1"
SLOPE_MAX_DEG = float(os.environ.get("ACP_GAIT_SLOPE_MAX_DEG", "") or 20.0)
JUMP_TOL = float(os.environ.get("ACP_GAIT_JUMP_TOL", "") or 0.02)
GRID_DS = float(os.environ.get("ACP_GAIT_GRID_DS", "") or 0.10)
HI_MIN = float(os.environ.get("ACP_GAIT_SLOPE_HI_MIN", "") or 0.30)
SMAX = float(os.environ.get("ACP_GAIT_SMAX", "") or 0.0)   # stride_smax (2026-12-03): strides longer than this are dropped (0 = off)
AIR_MIN = int(os.environ.get("ACP_GAIT_AIR_MIN", "") or 3)       # gait2: a touchdown ends a stride only after >= 3 steps (0.06 s) in the air


def smoothstep(a, b, x):
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3 - 2 * t)


def stride_score(stride, hi=None):
    """hi: per-env full-pay stride (ACP_GAIT_SLOPE_HI), else HI."""
    if hi is None:
        return smoothstep(LO, HI, stride)
    t = ((stride - LO) / (hi - LO)).clamp(0.0, 1.0)
    return t * t * (3 - 2 * t)


def slope_hi(deg):
    """Full-pay stride on a slope: HI below 8 deg, linear to HI_MIN at 20 deg (and beyond)."""
    return HI - (HI - HI_MIN) * ((deg - 8.0) / 12.0).clamp(0.0, 1.0)


def grid_offsets(r=LEVEL_R, ds=GRID_DS, device="cpu"):
    """Square grid (K*K, 2) of spacing ds covering the disc of radius r, the inside mask (K, K) and the plane-fit pseudo-inverse (3, K*K)
    over the inside points (rows: a, gx, gy of h = a + gx x + gy y)."""
    k = int(round(r / ds))
    ax = torch.arange(-k, k + 1, dtype=torch.float32, device=device) * ds
    X, Y = torch.meshgrid(ax, ax, indexing="ij")
    inside = (X ** 2 + Y ** 2) <= r * r + 1e-9
    A = torch.stack((torch.ones_like(X), X, Y), -1).reshape(-1, 3) * inside.reshape(-1, 1).float()
    pinv = torch.linalg.pinv(A)                                   # (3, K*K), zero weight outside the disc
    return torch.stack((X, Y), -1).reshape(-1, 2), inside, pinv


def walkable_mask(hfun, pxy, goff, inside, pinv, ds=GRID_DS, tol=JUMP_TOL, smax=SLOPE_MAX_DEG):
    """-> (ok (n,), slope_deg (n,)). ok: the fitted slope <= smax and every neighbouring pair inside the disc differs from the slope's
    prediction by less than tol."""
    n = pxy.shape[0]
    K = inside.shape[0]
    h = hfun(pxy[:, 0:1] + goff[None, :, 0], pxy[:, 1:2] + goff[None, :, 1])            # (n, K*K)
    c = h @ pinv.T                                                                       # (n, 3)
    gx, gy = c[:, 1], c[:, 2]
    deg = torch.rad2deg(torch.atan(torch.sqrt(gx * gx + gy * gy)))
    H = h.view(n, K, K)
    jx = (H[:, 1:, :] - H[:, :-1, :] - gx[:, None, None] * ds).abs() * (inside[1:, :] & inside[:-1, :]).float()
    jy = (H[:, :, 1:] - H[:, :, :-1] - gy[:, None, None] * ds).abs() * (inside[:, 1:] & inside[:, :-1]).float()
    jmax = torch.maximum(jx.flatten(1).amax(-1), jy.flatten(1).amax(-1))
    return (deg <= smax) & (jmax < tol), deg


def ray_ok(hr, ds=0.04, tol=JUMP_TOL):
    """hr (n, S) heights along the pelvis ray (S samples ds apart): no jump beyond the ray's own least-squares slope."""
    S = hr.shape[-1]
    s = torch.arange(S, dtype=hr.dtype, device=hr.device) * ds
    sc = s - s.mean()
    b = ((hr - hr.mean(-1, keepdim=True)) * sc).sum(-1) / (sc * sc).sum()
    j = (hr[:, 1:] - hr[:, :-1] - b[:, None] * ds).abs().amax(-1)
    return j < tol


def disc_offsets(r=LEVEL_R, ds=RING_DS, device="cpu"):
    """(M, 2) sample offsets: the centre and rings every ds out to r, ds apart along each ring."""
    pts = [(0.0, 0.0)]
    nr = max(1, int(math.ceil(r / ds)))
    for i in range(1, nr + 1):
        ri = r * i / nr
        k = max(6, int(math.ceil(2 * math.pi * ri / ds)))
        pts += [(ri * math.cos(2 * math.pi * j / k), ri * math.sin(2 * math.pi * j / k)) for j in range(k)]
    return torch.tensor(pts, dtype=torch.float32, device=device)


def level_mask(hfun, pxy, off, tol=LEVEL_TOL):
    """hfun(x (n, M), y (n, M)) -> heights (n, M); pxy (n, 2) pelvis; off (M, 2). True where the terrain span is under tol."""
    h = hfun(pxy[:, 0:1] + off[None, :, 0], pxy[:, 1:2] + off[None, :, 1])
    return (h.amax(-1) - h.amin(-1)) < tol


def stride_step(lxy, last2, fxy, lift, td, fresh):
    """Per foot stride bookkeeping. lxy (n, 2, 2) lift-off points, last2 (n, 2) last two strides (newest first), fxy (n, 2, 2) feet now,
    lift / td (n, 2) lift-off / touchdown this step, fresh (n,) first step after a reset. Returns (lxy, last2, stride (n, 2): the stride
    completed at a touchdown this step, else 0; done (n, 2) touchdowns with a recorded lift-off)."""
    lift = lift & ~fresh[:, None]
    lxy = torch.where(lift[..., None], fxy, lxy)
    have = ~torch.isnan(lxy[..., 0])
    done = td & have & ~fresh[:, None]
    s = torch.where(done, (fxy - torch.nan_to_num(lxy)).norm(dim=-1), torch.zeros_like(fxy[..., 0]))
    lxy = torch.where(done[..., None], torch.full_like(lxy, float("nan")), lxy)
    if SMAX > 0:                                        # stride_smax: a > SMAX "stride" (a jump of the robot mid-swing) is no stride
        done = done & (s <= SMAX)
        s = torch.where(done, s, torch.zeros_like(s))
    for f in (0, 1):                                    # left then right (both touching down in one step: both enter)
        d = done[:, f]
        last2 = torch.where(d[:, None], torch.stack((s[:, f], last2[:, 0]), -1), last2)
    last2 = torch.where(fresh[:, None], torch.zeros_like(last2), last2)
    lxy = torch.where(fresh[:, None, None], torch.full_like(lxy, float("nan")), lxy)
    return lxy, last2, s, done


def swing_reward(q_sp, q_hip_opp, hip_mean_opp, mu=MU, k=K, sig=SIG):
    """q_sp (n, 2) shoulder pitch left / right, q_hip_opp (n, 2) the opposite hip pitch (right / left), hip_mean_opp (n, 2) its EMA.
    -> (n,) mean over the arms of exp(-(q_sp - target)^2 / sig^2)."""
    tgt = mu + k * (q_hip_opp - hip_mean_opp)
    return torch.exp(-((q_sp - tgt) ** 2) / sig ** 2).mean(-1)


class Gait:
    """State and per-step terms inside AcpEnv.step (goal envs). Built when ON."""

    def __init__(self, env, joint_names, N, dev):
        jn = list(joint_names)
        self.hip = torch.tensor([jn.index("left_hip_pitch_joint"), jn.index("right_hip_pitch_joint")], device=dev)
        self.sp = torch.tensor([jn.index("left_shoulder_pitch_joint"), jn.index("right_shoulder_pitch_joint")], device=dev)
        self.off = disc_offsets(device=dev)
        if SLOPE_ON:                                         # gait2 ramps
            self.goff, self.ginside, self.gpinv = grid_offsets(device=dev)
        self.slope_deg = torch.zeros(N, device=dev)
        self.lxy = torch.full((N, 2, 2), float("nan"), device=dev)
        self.last2 = torch.zeros(N, 2, device=dev)
        self.hip_m = torch.zeros(N, 2, device=dev)
        self.sp_m = torch.zeros(N, 2, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.air = torch.zeros(N, 2, dtype=torch.long, device=dev)   # gait2: steps since lift-off per foot (contact flicker debounce)
        self.env = env

    def reset(self, ids):
        self.fresh[ids] = True
        self.last2[ids] = 0.0
        self.lxy[ids] = float("nan")
        self.air[ids] = 0

    def level(self, gm, p, hfun):
        lv = torch.zeros_like(gm)
        gi = gm.nonzero().squeeze(-1)
        if SLOPE_ON:                                         # gait2 ramps: continuous walkable surface (see the header)
            if gi.numel():
                ok, deg = walkable_mask(lambda x, y: hfun(x, y, gi), p[gi, :2], self.goff, self.ginside, self.gpinv)
                lv[gi] = ok
                self.slope_deg[gi] = deg
            hr = getattr(getattr(self.env, "zones", None), "gait_hpv", None)
            if hr is not None and hr.shape[0] == lv.shape[0]:
                lv = lv & ray_ok(hr)
            return lv
        if gi.numel():
            lv[gi] = level_mask(lambda x, y: hfun(x, y, gi), p[gi, :2], self.off)
        dpv = getattr(getattr(self.env, "zones", None), "gait_dpv", None)     # gait2: exact face-ahead distance (zones pelvis ray)
        if dpv is not None and dpv.shape[0] == lv.shape[0]:
            lv = lv & ~((dpv >= 0) & (dpv <= LEVEL_R))
        return lv

    def step(self, tg, gm, p, q, P9, c_now, c_prev, g_v, walking, hfun):
        """Fills tg["gait_stride"] / tg["arm_swing"] / dbg_* (all N; reward masked to the goal envs by the caller). c_now / c_prev (N, 2)
        bool measured contact; P9 (N, 9, 3) link origins (feet 0, 1); hfun(x, y, gi) terrain heights for goal envs gi."""
        lv = self.level(gm, p, hfun) & walking & gm
        lift, td = ~c_now & c_prev, c_now & ~c_prev
        td = td & (self.air >= AIR_MIN)                       # gait2: a contact flicker (< 0.06 s up) does not end a stride
        self.air = torch.where(c_now, torch.zeros_like(self.air), self.air + 1)
        self.lxy, self.last2, s, done = stride_step(self.lxy, self.last2, P9[:, :2, :2], lift, td, self.fresh)
        a = min(1.0, 0.02 / TAU)
        qh = q[:, self.hip]
        qs = q[:, self.sp]
        self.hip_m = torch.where(self.fresh[:, None], qh, (1 - a) * self.hip_m + a * qh)
        self.sp_m = torch.where(self.fresh[:, None], qs, (1 - a) * self.sp_m + a * qs)
        self.fresh = torch.zeros_like(self.fresh)
        lvf = lv.float()
        sema = self.last2.mean(-1)
        if STRIDE_ON:
            tg["gait_stride"] = g_v * stride_score(sema, slope_hi(self.slope_deg) if (SLOPE_ON and SLOPE_HI_ON) else None) * lvf
        if SWING_ON:
            tg["arm_swing"] = g_v * lvf * swing_reward(qs, qh.flip(-1), self.hip_m.flip(-1))
        tdl = done & lv[:, None]
        tg["dbg_gait_walk"] = lvf
        tg["dbg_gait_td"] = tdl.float().sum(-1)
        tg["dbg_gait_stride"] = (s * tdl.float()).sum(-1)
        if getattr(self, "st_hist", None) is None:                     # metrics_v2: histogram of the level strides (metric only)
            self.st_hist = torch.zeros(len(ST_EDGES) + 1, device=s.device)
        self.st_hist += torch.nn.functional.one_hot(torch.bucketize(s, torch.tensor(ST_EDGES, device=s.device)), len(ST_EDGES) + 1).float()[tdl].sum(0)
        tg["dbg_gait_short"] = (tdl & (s < SHORT_M)).float().sum(-1)
        tg["dbg_arm_dev"] = (qs - self.sp_m).abs().mean(-1) * lvf
        z = getattr(self.env, "zones", None)
        if PQ_SHORT and z is not None and getattr(z, "pq_step", None) is not None and z.pq_step.shape[1] >= PQ_COL + 2:
            z.pq_step[:, PQ_COL] += tg["dbg_gait_short"]
            z.pq_step[:, PQ_COL + 1] += tg["dbg_gait_td"]
        return lv


ST_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0)   # metrics_v2: level-stride histogram edges (m)


def summary(h):
    """metrics_v2: gait keys from the level-stride histogram (summed over the log window)."""
    h = [float(x) for x in h]
    n = sum(h)
    if n <= 0:
        return {}
    e = [0.0] + list(ST_EDGES) + [10.0]
    def q(p):
        t, c = p * n, 0.0
        for i, x in enumerate(h):
            if c + x >= t and x > 0:
                return round(e[i] + (e[i + 1] - e[i]) * (t - c) / x, 3)
            c += x
        return e[-1]
    k1 = ST_EDGES.index(1.0) + 1
    return {"gait/level_touchdowns": int(n), "gait/stride_p50_m": q(0.5), "gait/stride_p90_m": q(0.9),
            "gait/share_stride_over_1m": round(sum(h[k1:]) / n, 4)}


def G_terms():
    """Module-level G entries (weights per second; dbg_* weight 0)."""
    g = {}
    if STRIDE_ON:
        g["gait_stride"] = W_S
    if SWING_ON:
        g["arm_swing"] = W_A
    if ON:
        for k in ("dbg_gait_walk", "dbg_gait_td", "dbg_gait_stride", "dbg_gait_short", "dbg_arm_dev"):
            g[k] = 0.0
    return g
