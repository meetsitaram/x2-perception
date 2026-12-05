"""ACP_TURN_RATE_CAP and ACP_ARM_SYM (2026-12-04; docs/findings/TURN_CAP_ARM_SYM_20261204.md). Both default off; costs only, never inputs.

Why (docs/findings/RENDER_REVIEW_C_APP_20261203.md): after the turn gate (15 deg / 8 s deadline) station turns went from 0.40 rad/s
(31,000) to 1.1-1.4 rad/s mean with 2.7-3.4 rad/s peaks and 5.5 touchdowns / s; and since C 34,000 the right shoulder-pitch range is
2.3-4.4 x the left, the right hand held forward and high on stairs, where ACP_ARM_SWING (level ground only) pays nothing.

ACP_TURN_RATE_CAP=1  term turn_rate_cap, weight -ACP_TURN_RATE_CAP_W (6.0) per second:
    wf = low-pass (ACP_TURN_RATE_CAP_TAU 0.3 s, about one step) of the pelvis yaw rate, so the within-step pelvis swing is not charged;
    cost = min(relu(|wf| - CAP) / MARGIN, 3)^2, CAP = ACP_TURN_RATE_CAP_RAD 0.8 rad/s (top of the paid 0.4-0.8 gamepad band),
    MARGIN = ACP_TURN_RATE_CAP_MARGIN 0.4 rad/s (soft: 0 at 0.8, 1 at 1.2, 9 from 2.0);
    charged on goal envs at a station waypoint within ACP_TURN_RATE_CAP_NEAR (0.5 m) of it (in-place / station turns; gamepad turn phases
    keep their own band). Turn gate check: (180 - 15) deg at 0.8 rad/s = 3.6 s + 1 s hold = 4.6 s < the 8 s deadline.
ACP_ARM_SYM=1  on every goal-env step, all terrain (stairs and crossings included):
    running mean m and sd s of each shoulder pitch (EMA, ACP_ARM_SYM_TAU 1.2 s = one gait cycle window; first step after a reset starts it);
    term arm_sym, weight -ACP_ARM_SYM_W (3.0) per second = 0.5 * (zr^2 + zo^2),
        zr = min(relu(|sR - sL| / (sR + sL + 0.06) - 0.20) / 0.25, 2)      range asymmetry (0.20 = a 1.5 x range ratio)
        zo = min(relu(|mR - mL| - 0.25) / 0.20, 2)                         mean offset between the sides, rad
    term arm_fwd, weight -ACP_ARM_FWD_W (3.0) per second = mean over the two arms of min(relu(-q_sp - 0.60) / 0.30, 2)^2
        (negative shoulder pitch = arm forward / up; 31,000 reaches -0.47 at most on stairs, C_app -1.2 to -1.8).
Standing still or stepping in place with still, level arms costs 0 on all three; none of them pays anything (no positive part)."""
import math
import os

import torch

TURN_ON = os.environ.get("ACP_TURN_RATE_CAP", "0") == "1"
ARM_ON = os.environ.get("ACP_ARM_SYM", "0") == "1"
ON = TURN_ON or ARM_ON
_f = lambda k, d: float(os.environ.get(k, "") or d)
W_T, CAP, MARGIN, TAU_W, NEAR = _f("ACP_TURN_RATE_CAP_W", 6.0), _f("ACP_TURN_RATE_CAP_RAD", 0.8), _f("ACP_TURN_RATE_CAP_MARGIN", 0.4), _f("ACP_TURN_RATE_CAP_TAU", 0.3), _f("ACP_TURN_RATE_CAP_NEAR", 0.5)
W_S, W_F, TAU_A = _f("ACP_ARM_SYM_W", 3.0), _f("ACP_ARM_FWD_W", 3.0), _f("ACP_ARM_SYM_TAU", 1.2)
A0, A_TOL, A_EPS = _f("ACP_ARM_SYM_RNG0", 0.20), _f("ACP_ARM_SYM_RNG_TOL", 0.25), 0.06
O0, O_TOL = _f("ACP_ARM_SYM_OFF0", 0.25), _f("ACP_ARM_SYM_OFF_TOL", 0.20)
F0, F_TOL = _f("ACP_ARM_FWD0", 0.60), _f("ACP_ARM_FWD_TOL", 0.30)
DT = 0.02
JN = ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]


def gate_ok(gate_deg=15.0, tmax_s=8.0, hold_s=1.0, turn_deg=180.0):
    """Seconds a turn of turn_deg needs at the uncharged rate CAP to get inside the gate and hold; must fit the turn gate's deadline."""
    need = math.radians(turn_deg - gate_deg) / CAP + hold_s
    return need, need < tmax_s


def turn_cost(wf):
    return ((wf.abs() - CAP).clamp(min=0.0) / MARGIN).clamp(max=3.0) ** 2


def arm_costs(q2, m, s):
    """q2, m, s (N, 2) = shoulder pitch now, running mean, running sd (left, right) -> arm_sym, arm_fwd (N,)."""
    zr = (((s[:, 1] - s[:, 0]).abs() / (s[:, 1] + s[:, 0] + A_EPS) - A0).clamp(min=0.0) / A_TOL).clamp(max=2.0)
    zo = (((m[:, 1] - m[:, 0]).abs() - O0).clamp(min=0.0) / O_TOL).clamp(max=2.0)
    zf = ((-q2 - F0).clamp(min=0.0) / F_TOL).clamp(max=2.0)
    return 0.5 * (zr * zr + zo * zo), (zf * zf).mean(-1)


def G_terms():
    g = {}
    if TURN_ON:
        g["turn_rate_cap"] = -W_T
    if ARM_ON:
        g["arm_sym"] = -W_S
        g["arm_fwd"] = -W_F
    return g


class TurnArm:
    """Per-env filters; fills tg["turn_rate_cap"] / tg["arm_sym"] / tg["arm_fwd"] (costs before the weights; the caller masks to goal envs)."""

    def __init__(self, joint_names, N, dev):
        names = list(joint_names)
        self.jx = torch.tensor([names.index(n) for n in JN], device=dev)
        self.wf = torch.zeros(N, device=dev)
        self.m = torch.zeros(N, 2, device=dev)
        self.v = torch.zeros(N, 2, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.acc = torch.zeros(10, device=dev)

    def reset(self, ids):
        self.fresh[ids] = True

    def step(self, tg, gm, turn_mask, wz, q):
        q2 = q[:, self.jx]
        fr = self.fresh
        self.wf = torch.where(fr, torch.zeros_like(self.wf), self.wf)
        self.m = torch.where(fr.unsqueeze(-1), q2, self.m)
        self.v = torch.where(fr.unsqueeze(-1), torch.zeros_like(self.v), self.v)
        self.fresh = torch.zeros_like(fr)
        self.wf = self.wf + (DT / TAU_W) * (torch.nan_to_num(wz).clamp(-20.0, 20.0) - self.wf)
        self.m = self.m + (DT / TAU_A) * (q2 - self.m)
        self.v = self.v + (DT / TAU_A) * ((q2 - self.m) ** 2 - self.v)
        s = self.v.clamp(min=0.0).sqrt()
        gf, tm = gm.float(), (gm & turn_mask).float()
        ct = turn_cost(self.wf) * tm
        cs, cf = arm_costs(q2, self.m, s)
        if TURN_ON:
            tg["turn_rate_cap"] = ct
        if ARM_ON:
            tg["arm_sym"] = cs
            tg["arm_fwd"] = cf
        self.acc += torch.stack((gf.sum(), tm.sum(), ct.sum(), (ct > 0).float().sum(), (self.wf.abs() * tm).sum(), (cs * gf).sum(), (cf * gf).sum(),
                                 (s[:, 0] * gf).sum(), (s[:, 1] * gf).sum(), ((self.m[:, 1] - self.m[:, 0]) * gf).sum()))
        return ct, cs, cf

    def log(self):
        """Per-iteration row; resets the counters. *_per_s_goal = weight x mean cost over goal env steps (what the reward loses per second)."""
        a = self.acc.clone()
        self.acc.zero_()
        g, t = max(float(a[0]), 1.0), max(float(a[1]), 1.0)
        r = lambda x: round(float(x), 4)
        return {"turn_arm/turn_share_goal": r(a[1] / g), "turn_arm/turn_yaw_rate_mean": r(a[4] / t), "turn_arm/turn_over_cap_share": r(a[3] / t),
                "turn_arm/turn_cost_per_s_turn": r(W_T * a[2] / t), "turn_arm/turn_cost_per_s_goal": r(W_T * a[2] / g),
                "turn_arm/arm_sym_per_s_goal": r(W_S * a[5] / g), "turn_arm/arm_fwd_per_s_goal": r(W_F * a[6] / g),
                "turn_arm/sp_sd_ratio_R_over_L": r(a[8] / max(float(a[7]), 1e-6)), "turn_arm/sp_mean_R_minus_L": r(a[9] / g)}
