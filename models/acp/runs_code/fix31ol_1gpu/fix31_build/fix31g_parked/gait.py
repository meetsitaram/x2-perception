"""fix31g (2026-12-03; user: "Yes, one restart" carrying the gait and arm fixes of docs/findings/ARMS_FLAT_STEPS_20261203.md C1.2, C1.3,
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
RING_DS = 0.15                  # m between level samples along each ring


def smoothstep(a, b, x):
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3 - 2 * t)


def stride_score(stride):
    return smoothstep(LO, HI, stride)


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
        self.lxy = torch.full((N, 2, 2), float("nan"), device=dev)
        self.last2 = torch.zeros(N, 2, device=dev)
        self.hip_m = torch.zeros(N, 2, device=dev)
        self.sp_m = torch.zeros(N, 2, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.env = env

    def reset(self, ids):
        self.fresh[ids] = True
        self.last2[ids] = 0.0
        self.lxy[ids] = float("nan")

    def level(self, gm, p, hfun):
        lv = torch.zeros_like(gm)
        gi = gm.nonzero().squeeze(-1)
        if gi.numel():
            lv[gi] = level_mask(lambda x, y: hfun(x, y, gi), p[gi, :2], self.off)
        return lv

    def step(self, tg, gm, p, q, P9, c_now, c_prev, g_v, walking, hfun):
        """Fills tg["gait_stride"] / tg["arm_swing"] / dbg_* (all N; reward masked to the goal envs by the caller). c_now / c_prev (N, 2)
        bool measured contact; P9 (N, 9, 3) link origins (feet 0, 1); hfun(x, y, gi) terrain heights for goal envs gi."""
        lv = self.level(gm, p, hfun) & walking & gm
        lift, td = ~c_now & c_prev, c_now & ~c_prev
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
            tg["gait_stride"] = g_v * stride_score(sema) * lvf
        if SWING_ON:
            tg["arm_swing"] = g_v * lvf * swing_reward(qs, qh.flip(-1), self.hip_m.flip(-1))
        tdl = done & lv[:, None]
        tg["dbg_gait_walk"] = lvf
        tg["dbg_gait_td"] = tdl.float().sum(-1)
        tg["dbg_gait_stride"] = (s * tdl.float()).sum(-1)
        tg["dbg_gait_short"] = (tdl & (s < SHORT_M)).float().sum(-1)
        tg["dbg_arm_dev"] = (qs - self.sp_m).abs().mean(-1) * lvf
        z = getattr(self.env, "zones", None)
        if PQ_SHORT and z is not None and getattr(z, "pq_step", None) is not None and z.pq_step.shape[1] >= PQ_COL + 2:
            z.pq_step[:, PQ_COL] += tg["dbg_gait_short"]
            z.pq_step[:, PQ_COL + 1] += tg["dbg_gait_td"]
        return lv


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
