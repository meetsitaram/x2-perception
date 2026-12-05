"""ACP_GAIT_STYLE (2026-12-03): fixed gait-distance style score on level walking. No discriminator, no reference posture.
Why: the AMP discriminator scored posture (shoulder yaw, elbow, knee range offsets), not gait: good walk and shuffle got the same score
(docs/findings/AMP_WHY_NO_EFFECT_20261203.md). Here a 1.2 s window (13 frames 0.1 s apart) is reduced to gait measurements
(acp/gait_feats.py) and each is compared with a target that depends on the window's own forward speed, so a slow walk is not
punished for a short step. Targets (docs/findings/GAIT_STYLE_SCORE_20261203.md): step size, cadence, knee / hip range and arm swing
from the user's Pico flat walks (BONES-SEED agrees on the speed lines); upper limits from the BONES-SEED relaxed walk (user rule: no
step larger than the relaxed walk on floors); torso roll / pitch are scored against UPRIGHT, never against a reference's tilt; the
feet gap against the robot's own stance band. Full marks start at edge x target (the level the 21,000 / 23,000 walks reached), the
last 20 % is progress from there to the Pico value.
Flags (all default off / unchanged): ACP_GAIT_STYLE=1 reward term gait_style (weight ACP_GAIT_STYLE_W per second, paid x score on
every level-walking step of goal envs); ACP_PQ_GSTYLE=1 planner walk cost part "gstyle" (acp/pool.py), weight ACP_PQ_GSTYLE_W."""
import math
import os

import torch

from acp import gait_feats as GF

ON = os.environ.get("ACP_GAIT_STYLE", "0") == "1"
W = float(os.environ.get("ACP_GAIT_STYLE_W", "") or 16.0)                # per second at score 1 (move2goal: 40 / s at full pay)
PQ_ON = os.environ.get("ACP_PQ_GSTYLE", "0") == "1"
VREF = float(os.environ.get("ACP_GAIT_STYLE_VREF", "") or 0.0)           # stride fix: speed floor (m/s) of the step-size target (0 = off)
SMULT = os.environ.get("ACP_GAIT_STYLE_SMULT", "0") == "1"               # stride fix: score x min(1, spread / (edge x target))
PROG = float(os.environ.get("ACP_GAIT_STYLE_PROG", "") or 0.2)           # share of the score for progress from edge x target to the target
V0, V1 = 0.05, float(os.environ.get("ACP_GAIT_STYLE_V1", "") or 0.15)                                                      # speed gate (m/s): 0 below V0 (standing, stepping in place), 1 above V1
HOP = 5                                                                  # control steps between window frames (0.1 s)
L = (GF.NF - 1) * HOP + 1
I = {n: j for j, n in enumerate(GF.SN)}

# "at least" measures: target(v) = clip(a + b v, lo, hi) (Pico line); full marks from edge x T (the level of the 21,000 / 23,000 walks);
# z = relu(edge * T - x) / (tol * T); weight. Progress from edge x T to T earns the last PROG of the score.
LOW = dict(spread=(0.25, 0.98, 0.30, 0.77, 0.65, 0.15, 3.0), knee_rng=(0.55, 1.20, 0.60, 1.13, 0.42, 0.10, 2.0),
           hip_rng=(0.34, 0.90, 0.40, 0.83, 0.58, 0.15, 1.0), clear=(0.07, 0.12, 0.08, 0.13, 0.45, 0.12, 1.0),
           arm_swing=(-0.12, 0.87, 0.08, 0.32, 0.45, 0.20, 0.5))
# "at most" measures: limit = a + b v (spread: min(1.25 x its target, 0.85 m) = no step larger than the relaxed walk, user rule);
# z = relu(x - limit) / tol; weight. Roll / pitch sway and the tilt band below are costs with UPRIGHT as the target.
HIGH = dict(spread=(0.85, 0.0, 0.08, 3.0), clear=(0.20, 0.0, 0.04, 1.0), cadence=(1.80, 0.90, 0.60, 1.0), roll_sd=(0.05, 0.0, 0.03, 1.5),
            pitch_sd=(0.045, 0.0, 0.025, 0.5), dsup=(0.70, 0.0, 0.20, 0.5))
# band measures: z = relu(|x - mid| - half) / tol; weight (upright torso; the robot's own stance width)
BAND = dict(roll_mean=(0.0, 0.04, 0.04, 1.5), pitch_mean=(0.02, 0.06, 0.05, 1.5), feet_gap=(0.20, 0.06, 0.05, 0.5))


def smooth(x, a, b):
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def score(s, parts=False):
    """s (K, 17) gait summaries (acp/gait_feats.py SN) -> score (K,) in [0, 1]; with parts also {name: z}."""
    v = s[:, I["v_fwd"]].clamp(min=0.0)
    z2, wsum, pr, pw, zs = 0.0, 0.0, 0.0, 0.0, {}
    Ts = None
    sm_ = None
    for n, (a, b, lo, hi, ed, tol, w) in LOW.items():
        T = (a + b * v).clamp(lo, hi)
        x = s[:, I[n]]
        if n == "spread":
            Ts = T                                          # the upper limit stays on the window's own speed (no giant steps)
            if VREF > 0:                                    # stride fix: a slow window is asked for the step of a VREF walk
                T = (a + b * v.clamp(min=VREF)).clamp(lo, hi)
            if SMULT:
                sm_ = (x / (ed * T)).clamp(0.0, 1.0)
        z = (ed * T - x).clamp(min=0.0) / (tol * T)
        z2, wsum = z2 + w * z * z, wsum + w
        pr, pw = pr + w * ((x - ed * T) / ((1.0 - ed) * T)).clamp(0.0, 1.0), pw + w
        zs[n + "_low"] = z
    for n, (a, b, tol, w) in HIGH.items():
        lim = torch.minimum(1.25 * Ts, torch.full_like(Ts, a)) if n == "spread" else (a + b * v)
        z = (s[:, I[n]] - lim).clamp(min=0.0) / tol
        if n in LOW:                                        # one weight per measure: the low and the high side never both fire
            z2 = z2 + w * z * z
        else:
            z2, wsum = z2 + w * z * z, wsum + w
        zs[n + "_high"] = z
    for n, (mid, half, tol, w) in BAND.items():
        z = ((s[:, I[n]] - mid).abs() - half).clamp(min=0.0) / tol
        z2, wsum = z2 + w * z * z, wsum + w
        zs[n] = z
    base = torch.exp(-0.5 * z2 / wsum * NORM)
    sc = smooth(v, V0, V1) * ((1.0 - PROG) * base + PROG * base * pr / pw)
    if sm_ is not None:
        sc = sc * sm_
    return (sc, zs) if parts else sc


NORM = float(os.environ.get("ACP_GAIT_STYLE_NORM", "") or 4.0)            # sharpness: weighted mean z^2 of 0.5 halves-ish the score


def compact(R, v, w, q_rel, p, P9, jx):
    """One compact frame (N, 19) from the env state: R (N, 3, 3) pelvis rotation, v / w world velocities, q_rel = q - default,
    p pelvis position, P9 (N, 9, 3) link origins (ankles 0, 1), jx = indices of knee L/R, hip pitch L/R, shoulder pitch L/R."""
    Rt = R.transpose(-1, -2)
    f = lambda x: (Rt @ x.unsqueeze(-1)).squeeze(-1)
    return torch.cat((-R[:, 2, :], f(v), f(w)[:, 2:3], q_rel[:, jx], f(P9[:, 0] - p), f(P9[:, 1] - p)), -1)


JN = ["left_knee_joint", "right_knee_joint", "left_hip_pitch_joint", "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]


def G_terms():
    g = {}
    if ON:
        g["gait_style"] = W
        for k in ("dbg_gs_score", "dbg_gs_fresh", "dbg_gs_level"):
            g[k] = 0.0
    return g


class GaitStyle:
    """Per-env ring of compact frames; fills tg["gait_style"] (score on level-walking steps of goal envs, before the weight)."""

    def __init__(self, env, joint_names, N, dev, default_q):
        names = list(joint_names)
        self.jx = torch.tensor([names.index(n) for n in JN], device=dev)
        self.N, self.dev, self.env, self.default_q = N, dev, env, default_q
        self.ring = torch.zeros(N, L, GF.CD, device=dev)
        self.ptr = 0
        self.run = torch.zeros(N, dtype=torch.long, device=dev)       # consecutive level-walking steps
        self.held = torch.zeros(N, device=dev)                        # last score from a window that was level walking throughout
        self.acc = torch.zeros(5, device=dev)                         # goal steps, level steps, fresh-window steps, sum score, sum pay
        self.gi = torch.zeros(3, device=dev)                          # scored windows, spread over its limit, spread over 0.85 m
        self.h_tilt = torch.zeros(90, device=dev)                     # 0.5 degree bins, level-walking steps
        self.h_roll = torch.zeros(90, device=dev)

    def reset(self, ids):
        self.run[ids] = 0
        self.held[ids] = 0.0

    def window(self, ids):
        k = torch.arange(GF.NF - 1, -1, -1, device=self.dev) * HOP
        return self.ring[ids][:, (self.ptr - 1 - k) % L]

    def step(self, tg, gm, lv, g_v, S, P9):
        p, R, v, w, q, qd = S
        self.ring[:, self.ptr] = torch.nan_to_num(compact(R, v, w, q - self.default_q, p, P9, self.jx)).clamp(-40.0, 40.0)
        self.ptr = (self.ptr + 1) % L
        self.run = torch.where(lv, self.run + 1, torch.zeros_like(self.run))
        fresh = lv & (self.run >= L)                                  # the whole 1.2 s window is level walking (no obstacle crossing in it)
        fi = fresh.nonzero().squeeze(-1)
        if fi.numel():
            sm = GF.summaries(self.window(fi))
            self.held[fi] = score(sm)
            sp = sm[:, I["spread"]]
            lim = (1.25 * (LOW["spread"][0] + LOW["spread"][1] * sm[:, I["v_fwd"]].clamp(min=0.0)).clamp(LOW["spread"][2], LOW["spread"][3])).clamp(max=HIGH["spread"][0])
            self.gi += torch.stack((torch.ones_like(sp).sum(), (sp > lim).float().sum(), (sp > 0.85).float().sum()))
        li = lv.nonzero().squeeze(-1)
        if li.numel():                                                # metrics only: torso tilt / roll on level-walking steps (degrees)
            self.h_tilt += torch.histc(torch.acos(R[li, 2, 2].clamp(-1.0, 1.0)) * 57.2958, 90, 0.0, 45.0)
            self.h_roll += torch.histc(torch.atan2(R[li, 2, 1], R[li, 2, 2]).abs() * 57.2958, 90, 0.0, 45.0)
        lvf = lv.float()
        sc = self.held * lvf                                          # a level step whose window is not yet clean pays the held score
        tg["gait_style"] = g_v * sc
        tg["dbg_gs_score"] = sc
        tg["dbg_gs_fresh"] = fresh.float()
        tg["dbg_gs_level"] = lvf
        self.acc += torch.stack((gm.float().sum(), lvf.sum(), fresh.float().sum(), sc.sum(), (g_v * sc).sum()))
        z = getattr(self.env, "zones", None)
        if PQ_ON and z is not None and getattr(z, "pq_step", None) is not None:      # planner walk cost: the last two pq_step columns
            z.pq_step[:, -2] += sc
            z.pq_step[:, -1] += lvf

    def log(self):
        """Per-iteration log row; resets the counters. pay_per_s_goal = W x mean pay over goal env steps (per second, no extra 50)."""
        a = self.acc.clone()
        self.acc.zero_()
        g, lvn = float(a[0].clamp(min=1.0)), float(a[1].clamp(min=1.0))

        def p95(h):
            c = h.cumsum(0)
            return round(0.5 * (float((c < 0.95 * c[-1]).sum()) + 1.0), 1) if float(c[-1]) > 0 else 0.0
        gi = self.gi.clone()
        ex = {"gait_style/tilt95_deg": p95(self.h_tilt), "gait_style/roll95_deg": p95(self.h_roll),
              "gait_style/big_step_per_100_windows": round(100.0 * float(gi[1]) / max(float(gi[0]), 1.0), 3),
              "gait_style/giant_per_100_windows": round(100.0 * float(gi[2]) / max(float(gi[0]), 1.0), 3)}
        self.gi.zero_(); self.h_tilt.zero_(); self.h_roll.zero_()
        return {**ex, "gait_style/level_share_goal": round(float(a[1]) / g, 4), "gait_style/fresh_share_level": round(float(a[2]) / lvn, 4),
                "gait_style/score_level": round(float(a[3]) / lvn, 4), "gait_style/pay_per_s_goal": round(W * float(a[4]) / g, 4),
                "gait_style/pay_per_s_level": round(W * float(a[4]) / lvn, 4)}
