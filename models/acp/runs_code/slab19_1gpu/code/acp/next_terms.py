"""Next-run reward terms (2026-11-30 late, docs/EXPERIMENTS_4X4_LIFT.md "Plan for the next run"; approved by the user for a LOCAL
test). Each behind its own switch, default off = the old behaviour. Pure functions on numpy arrays or torch tensors (same helpers as
acp/approach_terms.py), used by acp/zones.py (contact, cap, descent) and acp/env.py (turns); unit tests in acp/next_terms_test.py.

  ACP_TOE_ONLY=1    (1) face contact penalties count only the TOE-TIP collision spheres (user: "no penalties on heels, but only on the
                    toe tip spheres because those are what cause any trips"). x2_ultra.xml foot spheres (ankle-roll frame, r 5 mm):
                    toe tip = local x >= TOE_X_MIN (0.11, +-0.05), (0.139, 0), (0.128, 0, -0.02); heel / rear sole = x <= HEEL_X_MAX
                    (-0.05, +-0.05), (-0.065, +-0.025), (-0.02, +-0.06); the mid-side spheres (0.07, +-0.06) are neither.
  ACP_APP_CAP=1     (2) liftoff_distance and clearance are held back from the toe crossing and paid once, when the foot is past the
                    obstacle (heel crossing or the landing touchdown), only if no toe-tip sphere touched a face since lift-off; nothing
                    for a toe-struck crossing; no height penalty (user: "dont get extra reward once we are past the obstacle radius
                    without bumping into it"; clearance stays capped at C_FULL).
  ACP_TURN_HEAD=1   (3a) while walking: exp(-(heading error to the waypoint / SIG_HEAD)^2), only while move2goal's velocity test holds
                    (moving toward the waypoint), so standing or stepping in place earns nothing.
  ACP_TURN_PROG=1   (3b) at a station: (|e_prev| - |e_now|) / dt (potential-based, telescopes: a turn of D rad earns w * D however
                    slowly it is made; oscillating earns 0); ACP_PSI_TOL (default 0.5) sets standatgoal's heading tolerance.
  ACP_TURN_ALT_PROG=1 (3c) turn_alt pays only when the heading error shrank by EPS_ALT since the foot's previous turn lift-off.
  ACP_DESCENT=1     (4) stairs-down landing (stairs families only, privileged terrain truth): at a touchdown on a lower tread
                    desc_land = exp(-(max(0, heel_gap - G0) / G_SIG)^2) (heel near the riser behind the landing; 0 if the heel is
                    over the riser line by more than 1 cm); desc_support = clip((S_MIN - support) / S_MIN, 0, 1) with support = heel
                    back point to the tread's nosing (the toe MAY overhang); desc_nosing = min(F_heel / F_NOSE, 1) per step while the
                    swing foot's heel / rear-sole spheres touch the nosing of the tread being left.
Walk quality (user, 2026-11-30 late: "high reward around .3 to .5 and diminish faster motions ... without giving enough credit for
the most stable walk"; "stop reward after 2 seconds of stable stand at the end"):
  ACP_SPEED_BAND=1  (5) move2goal's binary velocity gate g_v (v_to > 0.1 and speed <= v_max) becomes a smooth band:
                    smoothstep(V_LO 0.1, V_HI 0.3, v_to) * (1 - smoothstep(v_max, v_max + V_FADE 0.2, speed)); with the 0.5 data cap
                    1 on 0.3-0.5, 0.5 at 0.6, 0 at 0.7 m/s (user correction 2026-11-30: ~0 at 0.7, not 0.8); no cliff.
  ACP_STABLE_WALK=1 (6) positive reward while walking (not inside a waypoint disc), gated by the speed band so standing earns nothing:
                    band * exp(-((roll/S_ROLL)^2 + ((pitch - P0)/S_PITCH)^2 + (|w_xy|/S_RATE)^2 + (v_lat/S_LAT)^2) / 2) from the
                    torso_link roll / pitch, its horizontal angular rate and the pelvis velocity across the line to the waypoint
                    (harvest upper-body filter thresholds: roll 6 deg, pitch 6 deg about the walk median, rate 60 deg/s, sway 4 cm
                    p-p over normal ~ 0.12 m/s at the 0.9 Hz sway frequency). Weight ACP_STABLE_WALK_W (10 / s, a quarter of
                    move2goal). flat_orientation / ang_vel_xy unchanged.
  ACP_GOAL_STAND_CAP=1 (7) at the FINAL waypoint: the at-goal part of move2goal (g_xy) and standatgoal pay only until CAP_STABLE
                    (100 steps = 2 s, cumulative, of standatgoal's conditions) or CAP_INSIDE (300 steps = 6 s inside the final disc,
                    so a wrong-heading stand cannot farm g_xy) is reached; then 0 until the episode ends (no early end: a timeout is
                    bootstrapped by the trainer, so ending early would not be equivalent). Intermediate stations keep the 1 s rule.
  ACP_STABLE_MULT=1 (6b, replaces 6; user 2026-11-30 late: "this should only compete with the speed reward and stand and stop reward at
                    the end. Shouldn't compete with the step rewards too much"): stability score s = exp(-k / 2) with the same k as (6)
                    (walking: v_lat across the waypoint line; inside a waypoint disc: the whole horizontal pelvis speed) multiplies
                    only move2goal (band and at-goal part) and standatgoal by (0.5 + 0.5 s). Approach / descent / turn / contact terms
                    untouched. Use with ACP_STABLE_WALK=0.
"""
from __future__ import annotations

import math
import os

from acp.approach_terms import _clip, _f, _is_torch, _where

# FT> finetune ramp (ops_g8/fresh_run.sh MODE=finetune; user 2026-12-01: "Any fine tuning has to be delicate and minute alterations").
# FT_R in [0, 1] is set by acp/train.py at every iteration: (it - ACP_FT_IT0) / ACP_FT_RAMP; stays 1.0 (no effect) when ACP_FT_RAMP is
# unset. Terms new since the release (s3_v2 23,000) have their weight x FT_R (env.py goal-reward sum); the modifiers of old terms blend
# old -> new by FT_R (speed band, stability multiplier, stand cap: env.py); pad-route share (pad_routes.py) and strike-perturbation
# probability (zones.py) x FT_R. Not ramped: geometry / physics (foot ring, box contact), toe-only and turn_alt progress (inside terms).
FT_RAMP = int(os.environ.get("ACP_FT_RAMP", "0") or 0)
FT_IT0 = int(os.environ.get("ACP_FT_IT0", "0") or 0)
FT_R = 1.0
FT_NEW = ("turn_head", "turn_prog", "arm_style", "arm_pose", "arm_wall", "stable_walk", "pad_turn", "side_hit", "zone", "strike")


def ft_set(it):
    """Called by train.py once per iteration (same value on every rank: it is the global iteration)."""
    global FT_R
    FT_R = 1.0 if FT_RAMP <= 0 else min(1.0, max(0.0, (it - FT_IT0) / FT_RAMP))
    return FT_R


def ft_w(k):
    """Ramp factor of goal-reward term k (new terms and every approach term app_*)."""
    return FT_R if (k in FT_NEW or k.startswith("app_")) else 1.0
# <FT

TOE_ONLY = os.environ.get("ACP_TOE_ONLY", "0") == "1"
CAP_ON = os.environ.get("ACP_APP_CAP", "0") == "1"
TURN_HEAD = os.environ.get("ACP_TURN_HEAD", "0") == "1"
TURN_PROG = os.environ.get("ACP_TURN_PROG", "0") == "1"
TURN_ALT_PROG = os.environ.get("ACP_TURN_ALT_PROG", "0") == "1"
DESC_ON = os.environ.get("ACP_DESCENT", "0") == "1"
DESC_FAMS = [x for x in os.environ.get("ACP_DESC_FAMS", "stairs_down,ext_stairs,ext_real_stairs,ext_nosed_stairs").split(",") if x]

# (1) foot parts
TOE_X_MIN, HEEL_X_MAX = 0.10, 0.0
F_FACE = 20.0                                  # face contact needs a horizontal force over 20 N (as zones.py)


def foot_part(local_x):
    """0 = toe tip, 1 = heel / rear sole, -1 = other (mid sole), from a foot sphere's x in the ankle-roll frame."""
    return _where(local_x >= TOE_X_MIN, 0 * local_x + 0, _where(local_x <= HEEL_X_MAX, 0 * local_x + 1, 0 * local_x - 1))


def face_force(front_any, fxy_foot, fxy_toe, toe_only=None, thr=F_FACE):
    """The horizontal force face_contact_any_phase charges: the foot's front is at a face (front_any) and the force over thr; with
    toe_only the force on the toe-tip spheres alone (a heel or rear-sole contact is never charged)."""
    toe_only = TOE_ONLY if toe_only is None else toe_only
    f = fxy_toe if toe_only else fxy_foot
    return _where(front_any & (f > thr), f, 0.0 * f)


# (2) capped obstacle reward
def cap_step(pend, hit, add, toe_hit, release, lift):
    """One control step per foot (and term). pend: reward held back since the toe crossing; hit: a toe-tip face contact since lift-off
    (bool); add: value earned this step (crossing events); toe_hit: toe-tip face contact this step; release: the foot is past the
    obstacle (heel crossing or landing touchdown); lift: lift-off this step (resets the swing).
    Returns (paid, pend, hit)."""
    hit1 = (hit & ~lift) | toe_hit
    pend1 = pend * (1.0 - _f(lift)) + add
    ok = release & ~hit1
    paid = _where(ok, pend1, 0.0 * pend1)
    pend2 = _where(release, 0.0 * pend1, pend1)
    return paid, pend2, hit1


# (3) turns
SIG_HEAD = 0.35                                # rad (20 deg): 0.61 at 0.25 rad, 0.14 at 0.5 rad
VMAX_PROG = 3.0                                # rad/s clip of the heading-progress rate (a waypoint switch is masked anyway)
EPS_ALT = 0.02                                 # rad the heading error must shrink between turn lift-offs


def wrap(a):
    if _is_torch(a):
        import torch
        return torch.remainder(a + math.pi, 2 * math.pi) - math.pi
    import numpy as np
    return np.remainder(a + math.pi, 2 * math.pi) - math.pi


def heading_track(err, moving, sig=SIG_HEAD):
    return (2.718281828459045 ** (-(_f(err) / sig) ** 2)) * _f(moving)


def heading_progress(e_prev, e_now, valid, dt, vmax=VMAX_PROG):
    return _clip((abs(e_prev) - abs(e_now)) / dt, -vmax, vmax) * _f(valid)


def alt_progress(e_now, e_last_lift, eps=EPS_ALT):
    """turn_alt allowed: the heading error shrank since the previous turn lift-off (e_last_lift = inf before the first)."""
    return abs(e_now) < abs(e_last_lift) - eps


# (4) stairs down
G0, G_SIG, G_NEG = 0.03, 0.06, -0.01           # heel gap free up to 3 cm, 1/e at 9 cm; heel over the riser line beyond 1 cm: 0
S_MIN = 0.10                                   # heel back point to nosing: at least 10 cm of the rear foot on the tread
F_NOSE = 100.0                                 # N, nosing contact force for a full charge
DROP = 0.05                                    # a landing at least 5 cm below the tread the foot left is a descent step
NOSE_H = 0.03                                  # the nosing's level within 3 cm of the tread left; heel within 3 cm above it
INFD = 9.0
SETTLE_D = 5                                   # control steps (0.1 s) in contact after the touchdown before the landing is judged


def desc_land(heel_gap):
    g = _clip(heel_gap - G0, 0.0, INFD)
    return (2.718281828459045 ** (-(g / G_SIG) ** 2)) * _f(heel_gap >= G_NEG) * _f(heel_gap < INFD)


def desc_support(support):
    return _clip((S_MIN - support) / S_MIN, 0.0, 1.0)


def desc_nosing(f_heel, at_nose, cap=F_NOSE):
    return _clip(f_heel / cap, 0.0, 1.0) * _f(at_nose)


def desc_geometry(back, fwd, s, m2h, face):
    """Torch. back / fwd: ground heights along the foot axis from the sole's mid point backward / forward at distances s; m2h: mid
    point to heel back point. face(h, s) -> (distance to the first rise of 4-45 cm, top, has) (zones.Zones._face). Returns (heel_gap =
    heel back point to the riser behind, negative = heel over the riser line; support = heel back point to the nosing ahead), INFD
    when there is none."""
    import torch
    d_r, _, has_r = face(back, s)
    d_n, _, has_n = face(-fwd, s)                       # a drop ahead = a rise of the negated profile
    heel_gap = torch.where(has_r, d_r - m2h, torch.full_like(d_r, INFD))
    support = torch.where(has_n, d_n + m2h, torch.full_like(d_n, INFD))
    return heel_gap, support


def is_descent(h_land, h_lift, drop=DROP):
    return h_land < h_lift - drop


NOSE_LOW = 0.05                                # heel sole down to 5 cm below the nosing top (scraping the riser's top)


def at_nosing(h_nb_max, h_nb_min, h_lift, z_heel, rise=0.04, tol=NOSE_H, low=NOSE_LOW):
    """The heel point straddles an edge (ground within +-4 cm differs by > rise) whose upper level is the tread the foot left, and the
    heel sole is at that nosing's level (from low below to tol above it). A heel standing on the LOWER tread next to the riser is
    not at the nosing (preflight 2026-11-30: without the lower bound, landings tight to the riser were charged)."""
    return ((h_nb_max - h_nb_min) > rise) & (abs(h_nb_max - h_lift) < tol) & (z_heel < h_nb_max + tol) & (z_heel > h_nb_max - low)


# (5) speed band, (6) stable walk, (7) goal stand cap
SPEED_BAND = os.environ.get("ACP_SPEED_BAND", "0") == "1"
STABLE_WALK = os.environ.get("ACP_STABLE_WALK", "0") == "1"
GOAL_STAND_CAP = os.environ.get("ACP_GOAL_STAND_CAP", "0") == "1"
V_LO, V_HI, V_FADE = 0.1, 0.3, 0.2
S_ROLL, S_PITCH, S_RATE, S_LAT = math.radians(6.0), math.radians(6.0), math.radians(60.0), 0.12
P0 = float(os.environ.get("ACP_SW_P0", "0.0"))     # rad, nominal torso pitch while walking (forward positive, as asin(-R20))
CAP_STABLE, CAP_INSIDE = 100, 300


def smoothstep(e0, e1, x):
    t = _clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def speed_band(v_to, speed, vmax):
    """0 for v_to <= 0.1, 1 on 0.3..vmax (pelvis speed), 0.5 at vmax + 0.1, 0 from vmax + 0.2; C1-smooth."""
    return smoothstep(V_LO, V_HI, v_to) * (1.0 - smoothstep(vmax, vmax + V_FADE, speed))


def torso_roll_pitch(Rt):
    """roll, pitch of a body rotation matrix (..., 3, 3) (harvest_metrics.rp)."""
    if _is_torch(Rt):
        import torch
        return torch.atan2(Rt[..., 2, 1], Rt[..., 2, 2]), torch.asin(Rt[..., 2, 0].clamp(-1, 1) * -1.0)
    import numpy as np
    return np.arctan2(Rt[..., 2, 1], Rt[..., 2, 2]), np.arcsin(np.clip(-Rt[..., 2, 0], -1, 1))


def stable_walk(roll, pitch, rate_xy, v_lat, band, walking, p0=None):
    p0 = P0 if p0 is None else p0
    k = (roll / S_ROLL) ** 2 + ((pitch - p0) / S_PITCH) ** 2 + (rate_xy / S_RATE) ** 2 + (v_lat / S_LAT) ** 2
    return (2.718281828459045 ** (-k / 2.0)) * band * _f(walking)


def stand_cap(n_stable, n_inside, final, stable, inside):
    """One step at the final waypoint. Returns (pay, n_stable, n_inside): pay = 1 while the at-goal rewards still pay (counts BEFORE
    this step under the caps), the counters advanced by this step (only at the final waypoint)."""
    pay = _f(~final | ((n_stable < CAP_STABLE) & (n_inside < CAP_INSIDE)))
    n_s = n_stable + (final & stable & inside) * 1
    n_i = n_inside + (final & inside) * 1
    return pay, n_s, n_i


STABLE_MULT = os.environ.get("ACP_STABLE_MULT", "0") == "1"


def stab_score(roll, pitch, rate_xy, v_side, p0=None):
    """s in (0, 1]: 1 for a level, still torso and no sideways pelvis motion; exp(-2) with every measure at its harvest limit."""
    p0 = P0 if p0 is None else p0
    k = (roll / S_ROLL) ** 2 + ((pitch - p0) / S_PITCH) ** 2 + (rate_xy / S_RATE) ** 2 + (v_side / S_LAT) ** 2
    return 2.718281828459045 ** (-k / 2.0)


def stab_mult(s):
    return 0.5 + 0.5 * s


# ---------------------------------------------------------------- arm terms (8)-(10)
# User, 2026-11-30 late: "add an AMP style reward to match our captured motions rather than trying to match it exactly for the arms;
# a small penalty for arms stretched wide open or too close to the body; minor penalty for lower arms bumping into side walls";
# "ok to have shoulder swings front and back; side outward arms, weird twisted arms or backward facing arms are not good";
# "go for it. But don't overdo". Goal environments only, each behind its own switch, default off.
#   ACP_ARM_STYLE=1 (8) exp(-d^2 / ARM_SIG^2), d^2 = min over the library steps of similar speed (and the same lead foot) at the
#                   robot's gait phase of sum_j w_j (q_j - q_lib_j)^2 (the same as joints relative to the default pose: the default
#                   cancels); w = 0.1 for shoulder pitch (fore-aft swing free), 1 otherwise. Library: our own Pico walks
#                   (harvested-motions/release_20261130/arm_style_reference.npz, 708 touchdown-to-touchdown steps x 41 phase samples
#                   x 14 arm joints, mirrors included). Gait phase = time since the last foot touchdown / duration of the previous
#                   step; lead foot = the foot that touched down. Paid only x the move2goal speed gate g_v, outside waypoint discs
#                   (standing or stepping in place earns nothing). Lookup-table nearest neighbour, not a learned discriminator.
#   ACP_ARM_POSE=1  (9) per arm, min(1, excess / EX_SCALE + backward + press): excess = rad outside the Pico 5-95 % range
#                   (arm_pico_ranges.json) plus a margin for shoulder roll (both sides: spread wide / pressed in), shoulder yaw and
#                   the wrists (twisted); shoulder pitch only BEHIND the Pico library's 99th percentile + PITCH_M (forward or backward
#                   swing inside that is free); backward = forearm (elbow -> wrist pitch link) pointing backward in the torso frame
#                   beyond BACK_X0; press = forearm / hand touching the torso or pelvis (self-contact > F_PRESS; the 3 cm proximity
#                   test would need a distance query, contact is its cheap 0 cm form). Value = mean over the two arms, in [0, 1].
#   ACP_ARM_WALL=1  (10) mean over the arms of 1[terrain contact force on the forearm (elbow link) or hand (wrist links) > F_WALL].
# Weights (per second, as the other goal terms): style +1, pose -0.5, wall -0.5: the three together swing at most 2 / s = 5 % of
# move2goal (40 / s), so they shape style but never compete with progress, obstacle, stair or turn terms.
ARM_STYLE = os.environ.get("ACP_ARM_STYLE", "0") == "1"
ARM_POSE = os.environ.get("ACP_ARM_POSE", "0") == "1"
ARM_WALL = os.environ.get("ACP_ARM_WALL", "0") == "1"
ARM_WALL_FORCE = os.environ.get("ACP_ARM_WALL_FORCE", "0") == "1"   # slab19D: arm_wall = force share instead of a 0 / 1 flag
ARM_WALL_FCAP = float(os.environ.get("ACP_ARM_WALL_FCAP", "") or 200.0)


def torch_max(a, b):
    import torch
    return torch.maximum(a, b)
ARM_DATA_DIRS = [os.environ.get("ACP_ARM_DATA", ""), "/mnt/filesystem-g4/tracks/acp/data/harvested-motions/release_20261130",
                 os.path.expanduser("~/acp_data/harvested-motions/release_20261130")]
ARM_SIG = 0.5                                  # rad: d = 0.5 -> e^-1
W_PITCH = 0.1                                  # weight of shoulder pitch in d^2 (fore-aft swing nearly free)
SPEED_C = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)       # m/s, speed bin centres; each bin keeps the K library steps nearest in speed
ARM_K = 32
STEP_T0, STEP_T_MIN, STEP_T_MAX = 0.76, 0.3, 1.1    # s: initial / clipped previous-step duration for the phase (library 5-95 %: 0.34-1.04)
M_ROLL, M_YAW, M_WRIST, PITCH_M = 0.10, 0.20, 0.30, 0.35   # rad margins beyond the Pico range
EX_SCALE = 0.30                                # rad of summed excess for a full penalty
BACK_X0, BACK_X1 = 0.34, 0.70                  # forearm direction x (torso frame): penalty from 20 deg back, full at 44 deg
F_PRESS, F_WALL = 1.0, 5.0                     # N


def arm_data_path(name):
    for d in ARM_DATA_DIRS:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not found in {ARM_DATA_DIRS} (set ACP_ARM_DATA)")


def arm_table(arms_phase, speed, lead, centres=SPEED_C, k=ARM_K):
    """numpy. Library (S, P, 14), step speed (S,), lead foot (S,) -> table (2, len(centres), P, k, 14): per lead foot and speed bin the
    k steps nearest in speed."""
    import numpy as np
    S, P, J = arms_phase.shape
    T = np.zeros((2, len(centres), P, k, J), np.float32)
    for f in (0, 1):
        idx = np.nonzero(lead == f)[0]
        for b, c in enumerate(centres):
            sel = idx[np.argsort(np.abs(speed[idx] - c), kind="stable")[:k]]
            sel = np.resize(sel, k)                       # repeat if a foot has fewer than k steps
            T[f, b] = arms_phase[sel].transpose(1, 0, 2)
    return T


def speed_bin(speed, centres=SPEED_C):
    nb = len(centres)
    return _clip(((speed - centres[0]) / (centres[1] - centres[0])) + 0.5, 0.0, nb - 1e-3)


def gait_phase(t_since, t_prev_step, n_phase=41):
    """Phase sample index 0..n_phase-1 from the time since the last touchdown and the previous step's duration."""
    return _clip(t_since / t_prev_step, 0.0, 1.0) * (n_phase - 1) + 0.5


def arm_style(qa, table, lead, sbin, kph, w, sig=ARM_SIG):
    """torch. qa (N, 14) arm joint angles; table (2, B, P, K, 14); lead (N,) long; sbin, kph (N,) long; w (14,). -> (N,) in (0, 1]."""
    lib = table[lead, sbin, kph]                                          # (N, K, 14)
    d2 = (w * (qa.unsqueeze(1) - lib) ** 2).sum(-1).amin(-1)
    return (2.718281828459045 ** (-d2 / sig ** 2))


def arm_ranges(rng_json, names, arms_phase=None):
    """lo / hi (14,) and margins (14,) for the two-sided band (roll, yaw, wrists; inf for pitch and elbow) and the pitch limit
    (rad, absolute: the Pico library's 99th percentile + PITCH_M, per arm)."""
    import numpy as np
    lo = np.full(len(names), -np.inf, np.float32); hi = np.full(len(names), np.inf, np.float32); m = np.zeros(len(names), np.float32)
    for i, n in enumerate(names):
        jr = rng_json["joints"].get(n)
        if jr is None or "elbow" in n:
            continue
        lo[i], hi[i] = jr["lo"], jr["hi"]
        m[i] = M_ROLL if "roll" in n and "shoulder" in n else M_YAW if "shoulder_yaw" in n else M_WRIST
    pitch = [i for i, n in enumerate(names) if "shoulder_pitch" in n]
    p_hi = np.array([np.percentile(arms_phase[..., i], 99) if arms_phase is not None else 0.35 for i in pitch], np.float32) + PITCH_M
    return lo, hi, m, pitch, p_hi


def arm_pose(qa, lo, hi, m, pitch_i, pitch_hi, fwd_x, press, half=7):
    """torch / numpy. qa (N, 14) (left 0-6, right 7-13); lo / hi / m (14,); pitch_i the two pitch columns, pitch_hi (2,);
    fwd_x (N, 2) forearm direction x in the torso frame (forward +); press (N, 2) bool. -> (N,) in [0, 1]."""
    ex = _clip(lo - m - qa, 0.0, 9.0) + _clip(qa - hi - m, 0.0, 9.0)         # infinite bounds (pitch, elbow) give 0
    exl, exr = ex[:, :half].sum(-1), ex[:, half:].sum(-1)
    pl = _clip(qa[:, pitch_i[0]] - pitch_hi[0], 0.0, 9.0)
    pr = _clip(qa[:, pitch_i[1]] - pitch_hi[1], 0.0, 9.0)
    back = _clip((-fwd_x - BACK_X0) / (BACK_X1 - BACK_X0), 0.0, 1.0)
    al = _clip((exl + pl) / EX_SCALE + back[:, 0] + _f(press[:, 0]), 0.0, 1.0)
    ar = _clip((exr + pr) / EX_SCALE + back[:, 1] + _f(press[:, 1]), 0.0, 1.0)
    return 0.5 * (al + ar)


def arm_wall(F_arm):
    """F_arm (N, 4): terrain contact force magnitude on left forearm, right forearm, left hand, right hand (any order L, R, L, R)."""
    if ARM_WALL_FORCE:                         # slab19D (user-approved 2026-12-06): scaled with force, 1 at ARM_WALL_FCAP N per arm
        fl = torch_max(F_arm[:, 0], F_arm[:, 2]); fr = torch_max(F_arm[:, 1], F_arm[:, 3])
        return 0.5 * (((fl - F_WALL) / ARM_WALL_FCAP).clamp(0.0, 1.0) + ((fr - F_WALL) / ARM_WALL_FCAP).clamp(0.0, 1.0))
    hit = F_arm > F_WALL
    return 0.5 * (_f(hit[:, 0] | hit[:, 2]) + _f(hit[:, 1] | hit[:, 3]))


# ---------------------------------------------------------------- (11) pad turn-rate band (ACP_PAD_ROUTES, acp/pad_routes.py)
TURN_BAND = (0.4, 0.8, 1.2)                    # rad/s: 1 on 0.4-0.8, smooth to 0 at 0 and at 1.2 (spinning faster earns nothing)


def turn_rate_band(rate, band=TURN_BAND):
    """rate = yaw rate on the commanded side (rad/s, negative = the wrong way)."""
    lo, hi, top = band
    return smoothstep(0.0, lo, rate) * (1.0 - smoothstep(hi, top, rate))
