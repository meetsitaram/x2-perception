"""Approach terms for low obstacles (4x4s): reward / penalty numbers for how the feet approach and cross a rising face
(2026-11-30; user: "we need code that helps improve reward or penalize bad behaviour"; "the failures should come as reward/penalty
numbers from the code, and not your judgement"). In the deploy sim every pair walks both feet into the 4x4 face; the zone term charges
only a RISING swing foot and the strike term only a SWINGING foot, so a foot that walks into the face in stance was never charged.

Pure functions on per-step privileged quantities (numpy arrays or torch tensors, any matching shapes). The same functions are used
by training (acp/zones.py, ACP_APPROACH=1) and by the scorer of deploy-sim recordings (models/acp/approach_score.py).
Distances are along the direction of travel, in metres; a face is the approach side of a rising obstacle (a 4x4 side).

  stance_near_face(d_toe, on_floor)        per step, per foot: a foot on the floor (any phase) whose toe front is within D_STANCE of
                                           a face ahead: (1 - d / D)^2, 1 at the face (or pressed past its line), 0 at D and beyond;
                                           a foot standing on the beam top has no face ahead (d = inf) and pays nothing.
  face_contact_any_phase(face_force)       per step, per foot: any contact of the foot with a face (stance, low step or swing),
                                           min(force / F_CAP, 1).
  planned_near_face(d_plan, valid)         per policy step, per foot: the planner's planned landing on the floor within D_PLAN in
                                           front of a face: (1 - d / D)^2.
  liftoff_distance(d_lift)                 per crossing swing (event): reward for leaving the floor 15-30 cm before the face:
                                           0 below 5 cm, rising linearly to 1 at 15 cm, 1 up to 30 cm, falling to 0 at 45 cm.
  clearance(c)                             per crossing (event): reward for the sole's lowest point over the beam top while above it,
                                           min(c / C_FULL, 1), 0 for c <= 0.
  pace_near_obstacle(speed, d_pelvis)      per step: penalty for pelvis speed above V0 within R_PACE before a face:
                                           clip((v - V0) / (V1 - V0), 0, 1); nothing at or below V0 = 0.40 m/s, full at 0.60 (user, 2026-11-30: cap
                                           0.5 m/s; no minimum speed: "the model can learn to go slow and cautious").
  toe_face_distance(d_toe, d_heel, heel_on_floor)
                                           per step, per foot: the toe-to-face distance used by stance_near_face, the face-contact test
                                           and the lift-off distance. A toe pressed past the face line starts its own ray on the box,
                                           sees no rise and reads inf (the trail foot at -1 cm in the deploy sim was never charged);
                                           the heel's ray still sees the face, so d = min(d_toe, d_heel - FOOT_LEN) while the heel is
                                           on the floor (a foot standing on the top, heel overhanging, keeps d_toe).
"""
from __future__ import annotations

import math

D_STANCE, F_CAP, D_PLAN = 0.15, 200.0, 0.15
import os as _os0                                   # fix31b (user 2026-12-02: penalty only inside 2 cm of the face): D flags
D_STANCE = float(_os0.environ.get("ACP_AT_D_STANCE", "") or D_STANCE)
D_PLAN = float(_os0.environ.get("ACP_AT_D_PLAN", "") or D_PLAN)
LIFT_NEAR = tuple(float(x) for x in _os0.environ["ACP_AT_LIFT_NEAR"].split(",")) if _os0.environ.get("ACP_AT_LIFT_NEAR") else None
L0, L1, L2, L3 = 0.05, 0.15, 0.30, 0.45
C_FULL = 0.05
V0, V1, R_PACE = 0.40, 0.60, 1.0          # 2026-11-30 node restart/pace: was 0.50 / 0.70 (deploy-sim approach drifted 0.40 -> 0.59 m/s
#                                            on the 4x4s with nothing pulling below the 0.5 cap); no pull below 0.40 (no minimum speed)
FOOT_LEN = 0.22                            # heel sole point to toe sole point (zones.py TOE_X - HEEL_X)
INF = float("inf")


def _is_torch(x):
    return type(x).__module__.startswith("torch")


def _clip(x, lo, hi):
    if _is_torch(x):
        return x.clamp(lo, hi)
    import numpy as np
    return np.clip(x, lo, hi)


def _f(x):
    return x.float() if _is_torch(x) else (x.astype(float) if hasattr(x, "astype") else float(x))


def near(d, D):
    """(1 - d / D)^2 for 0 <= d < D (d < 0 counts as 0: at or past the face line), 0 for d >= D or no face (inf)."""
    dd = _clip(d, 0.0, D)
    return (1.0 - dd / D) ** 2 * _f(d < D)


def stance_near_face(d_toe, on_floor, D=D_STANCE):
    return near(d_toe, D) * _f(on_floor)


def face_contact_any_phase(face_force, cap=F_CAP):
    return _clip(face_force / cap, 0.0, 1.0)


def planned_near_face(d_plan, valid, D=D_PLAN):
    return near(d_plan, D) * _f(valid)


def liftoff_distance(d_lift):
    if LIFT_NEAR is not None:                       # fix31b: 0 at <= a, full at b, linear down to 0 at c (closer = more, not < a)
        a_, b_, c_ = LIFT_NEAR
        return _clip((d_lift - a_) / (b_ - a_), 0.0, 1.0) * _clip((c_ - d_lift) / (c_ - b_), 0.0, 1.0) * _f(d_lift > a_) * _f(d_lift < c_)
    up = _clip((d_lift - L0) / (L1 - L0), 0.0, 1.0)
    down = _clip((L3 - d_lift) / (L3 - L2), 0.0, 1.0)
    return up * down * _f(d_lift < L3) * _f(d_lift > L0)


def clearance(c, full=C_FULL):
    return _clip(c / full, 0.0, 1.0)


def toe_face_distance(d_toe, d_heel, heel_on_floor, foot_len=FOOT_LEN):
    if _is_torch(d_toe):
        import torch
        dh = torch.where(heel_on_floor, d_heel - foot_len, torch.full_like(d_heel, INF))
        return torch.minimum(d_toe, dh)
    import numpy as np
    return np.minimum(d_toe, np.where(heel_on_floor, d_heel - foot_len, INF))


def pace_near_obstacle(speed, d_pelvis, v0=V0, v1=V1, r=R_PACE):
    return _clip((speed - v0) / (v1 - v0), 0.0, 1.0) * _f(d_pelvis <= r) * _f(d_pelvis >= 0.0)


def lead_trail(ct, since_other, win):
    """Lead / trail split of toe crossings (2026-11-30, metrics only). ct: (n, 2) toe crossed this step (left, right); since_other:
    (n, 2) steps since the OTHER foot last crossed (0 = this step). A crossing is the trail foot's when the other foot crossed within
    1..win steps, or in the same step for the right foot; the lead's otherwise. Returns (lead, trail) boolean (n, 2)."""
    other_ct = ct.flip(-1) if _is_torch(ct) else ct[..., ::-1]
    right = (torch_arange2(ct) == 1)
    trail = ct & (((since_other > 0) & (since_other <= win)) | (other_ct & right))
    return ct & ~trail, trail


def torch_arange2(x):
    if _is_torch(x):
        import torch
        return torch.arange(2, device=x.device)
    import numpy as np
    return np.arange(2)


# Stall and in-place stepping (user, 2026-11-30: "stalls and in-place steps are not acceptable.. reward hacking like that happened in
# the past"; builds on zones.py's "stalled" grade event, which was logged only). Over the last WIN_S = 2 s of a goal env with a forward
# goal (waypoint within 45 deg of the pelvis heading, farther than the arrival radius):
#   STALL    = pelvis progress toward the waypoint < P_STALL (0.05 m) with fewer than TD_MIN (3) touchdowns (standing),
#   IN-PLACE = >= TD_MIN touchdowns with progress < P_INPLACE (0.10 m) (marching on the spot).
# Per-step penalty 1 while it lasts, scaled down near the waypoint: clip((dist - goal_r) / NEAR_S, 0, 1).
WIN_S, P_STALL, P_INPLACE, TD_MIN, NEAR_S, COS_FWD = 2.0, 0.05, 0.10, 3, 0.3, math.cos(math.radians(45.0))


def stall_inplace(progress, touchdowns, eligible, dist, goal_r):
    """(stall, in_place) per env as floats in [0, 1]; eligible = window full & forward goal & dist > goal_r."""
    sc = _clip((dist - goal_r) / NEAR_S, 0.0, 1.0) * _f(eligible)
    many = _f(touchdowns >= TD_MIN)
    return sc * _f(progress < P_STALL) * (1.0 - many), sc * _f(progress < P_INPLACE) * many


# Swing brush (2026-11-30, s4x4 24,000 / 24,250: no near-face touches any more, but on almost every crossing the HEEL of the swinging
# foot brushes the beam's far top edge on the way down - deploy-sim land_short 0.93-1.0 per beam; training counted any top contact
# as stepping onto the beam, which is free (user: stepping on a 4x4 is good), so the brush was never charged).
# A foot-obstacle contact (any part of the foot: top edge, far face, near face) DURING SWING that does not become a stance: the
# contact does not develop into a loaded foothold ON THE TOP (vertical force >= F_LOAD with the foot nearly still, |v_xy| <= V_SB
# and not descending faster than VZ_SB) within LOOK_S = 0.1 s. Charged per step while it lasts, min(force / F_CAP_SB, 1); the charge of
# the first LOOK_S is held back and released when the contact ends, when it outlasts LOOK_S, or when the foot settles anywhere but
# the top (a heel that scrapes the far edge and then lands on the floor behind the beam is a brush); a settle on the top frees it.
# Loaded-and-still steps on the top are held back until SETTLE_S confirms the foothold (freed) or the foot moves on (charged).
# Steps on which face_contact_any_phase already charges the foot (near-face front contact > 20 N) are left out: no double charge.
F_LOAD, V_SB, LOOK_S, F_CAP_SB = 100.0, 0.10, 0.10, 100.0
SETTLE_S = 0.15  # loaded + still on the top for 0.15 s in a row = a foothold (a trail foot that catches the far edge stops ~0.08 s, then slides on)
VZ_SB = 0.30   # "still" allows a slow descent: a loaded foot rolling toe-down over the far edge (ramp release step-ons) sinks ~0.1-0.25 m/s


def _where(c, a, b):
    if _is_torch(c):
        import torch
        a = a if _is_torch(a) else torch.full_like(c, a, dtype=torch.float32)
        b = b if _is_torch(b) else torch.full_like(c, b, dtype=torch.float32)
        return torch.where(c, a, b)
    import numpy as np
    return np.where(c, a, b)


def swing_brush_value(force, cap=F_CAP_SB):
    return _clip(force / cap, 0.0, 1.0)


def swing_brush_candidate(in_swing, touching, obstacle, loaded, face_force):
    """A brush step: foot in its swing (lifted from a foothold, not yet a loaded still foothold), touching (any force), next to an
    obstacle, not loaded-and-still, and not already charged by face_contact_any_phase (face_force = the force that term uses)."""
    return in_swing & touching & obstacle & ~loaded & (face_force <= 0)


def swing_brush_step(pend, age, cand, settle_top, val, look, hold=None):
    """One control step, elementwise per foot. pend: held-back charge; age: steps of the current brush episode; cand: swing-phase
    contact with an obstacle not charged by face_contact (bool); settle_top: the foot's foothold on the top is confirmed (loaded and
    still on the top for SETTLE_S in a row) (bool); hold: loaded and still on the top but not yet confirmed (bool; its value is held
    back, never released while holding: freed if the foothold is confirmed, charged if the foot moves on or off); val: this step's
    force-scaled value; look: LOOK_S in steps.
    Returns (charge released this step, pend, age, released)."""
    hold = (cand & ~cand) if hold is None else hold
    c, s = _f(cand), _f(settle_top)
    on = cand | hold
    pend1 = (pend + val * _f(on)) * (1.0 - s)
    age1 = _where(on, age + 1, 0 * age) * (1.0 - s)
    active = age > 0
    rel = (cand & (age1 >= look)) | (~on & active & ~settle_top)
    charge = _where(rel, pend1, 0.0 * pend1)
    return charge, _where(rel, 0.0 * pend1, pend1), age1, rel


def swing_brush_sequence(cand, settle_top, val, look, hold=None):
    """Offline (numpy) per-foot series: the per-sample charge of swing_brush_step and one flag per brush episode."""
    import numpy as np
    n = len(cand); out = np.zeros(n); rel = np.zeros(n, bool); pend, age = 0.0, 0
    hold = np.zeros(n, bool) if hold is None else hold
    for i in range(n):
        ch, pend, age, r = swing_brush_step(np.float64(pend), np.float64(age), np.bool_(cand[i]), np.bool_(settle_top[i]), float(val[i]), look,
                                            np.bool_(hold[i]))
        out[i], rel[i], pend, age = float(ch), bool(r), float(pend), float(age)
    if age > 0:                                       # series ends inside an unresolved episode: release it (a brush)
        out[-1] += pend; rel[-1] = True
    return out, rel & ~np.concatenate(([False], rel[:-1]))   # episode flags: the first release of each run of releases


# swing_brush is switchable (ACP_SWING_BRUSH, default off: the user has not confirmed it for the node run; the desktop s4x4 test run
# froze its code with it on and must set ACP_SWING_BRUSH=1 at any refreeze). Off: not a reward term and not a constraint; zones.py
# still counts the brushed swings for the rate_swing_brush metric.
import os as _os
SB_ON = _os.environ.get("ACP_SWING_BRUSH", "0") == "1"
# stairs-down landing terms (ACP_DESCENT, acp/next_terms.py; 2026-11-30 late next-run plan): desc_land (event, reward), desc_support
# (event, penalty), desc_nosing (per step, penalty), each with its own settling multiplier below
DESC_ON = _os.environ.get("ACP_DESCENT", "0") == "1"
TERMS = ("stance_near_face", "face_contact_any_phase", "planned_near_face", "liftoff_distance", "clearance", "pace_near_obstacle",
         "stall", "in_place") + (("swing_brush",) if SB_ON else ()) + (("desc_land", "desc_support", "desc_nosing") if DESC_ON else ()) \
    + (("swing_clear",) if _os.environ.get("ACP_PQ3_CLEAR", "0") == "1" else ())     # pqv3 (3): acp/pq3.py
SIGN = dict(stance_near_face=-1, face_contact_any_phase=-1, planned_near_face=-1, liftoff_distance=1, clearance=1, pace_near_obstacle=-1,
            stall=-1, in_place=-1, swing_brush=-1, desc_land=1, desc_support=-1, desc_nosing=-1, swing_clear=1)
EVENT = dict(liftoff_distance=True, clearance=True, desc_land=True, desc_support=True, swing_clear=True)   # per event; the others per step (integrated)

# smpf r7 (2026-12-02, user-approved overnight step 4): stair_land (event reward, acp/pq3.py land_value), only with ACP_PQ3_STAIR_LAND=1
if _os.environ.get("ACP_PQ3_STAIR_LAND", "0") == "1":
    TERMS = TERMS + ("stair_land",); SIGN["stair_land"] = 1; EVENT["stair_land"] = True
# fix31 A (2026-12-02): top_edge (event penalty per edge landing on a 4x4 / log / block top), only with ACP_FIX_TOP_EDGE_W > 0
if float(_os.environ.get("ACP_FIX_TOP_EDGE_W", "0") or 0) > 0:
    TERMS = TERMS + ("top_edge",); SIGN["top_edge"] = -1; EVENT["top_edge"] = True
# fix31b: step_over (event bonus per clean step-over of a 4x4 / log / block), only with ACP_FIX_STEP_OVER_W > 0
if float(_os.environ.get("ACP_FIX_STEP_OVER_W", "0") or 0) > 0:
    TERMS = TERMS + ("step_over",); SIGN["step_over"] = 1; EVENT["step_over"] = True
# fix31ol (2026-12-03): overlift (event penalty per swing: W x Huber(true-sole peak over the reference - M), acp/overlift.py), only
# with ACP_OVERLIFT=1 and ACP_OVERLIFT_W > 0 (W = 0: metric only)
if _os.environ.get("ACP_OVERLIFT", "0") == "1" and float(_os.environ.get("ACP_OVERLIFT_W", "") or 3.0) > 0:
    TERMS = TERMS + ("overlift",); SIGN["overlift"] = -1; EVENT["overlift"] = True


# ---- weights (2026-11-30; derivation and numbers in models/acp/approach_terms_sheet.md) -----------------------------------------
# Per-step terms in reward per second (the env multiplies by DT), event terms in reward units per event.
# Chosen so that, on the deploy-sim recordings (models/acp/approach_score.py), a walk-into-face crossing costs ~32 % of the goal
# reward a crossing earns (~120: 45.5 per s from s3_v6f's logs x ~2.7 s) at multiplier 1, a target crossing (release, goal 0.9,
# beams 2-7) costs ~0, and the largest per-step penalty (both feet at the face with full contact) stays <= 10 % of the value lost
# by a fall (~53, the critic's mean value).
W_BASE = dict(stance_near_face=44.0, face_contact_any_phase=88.0, planned_near_face=25.0, liftoff_distance=6.0, clearance=2.0,
              pace_near_obstacle=35.0, stall=50.0, in_place=50.0,   # stall / in-place: 50 / s, above move2goal's ~45 / s (LEDGER row 28)
              swing_brush=200.0,
              # descent (2026-11-30 late): a clean descent landing earns 8 at multiplier 1 = a well-spaced approach step (liftoff 6 +
              # clearance 2); a landing with < 10 cm of rear foot on the tread costs up to 8; a heel scrape on the nosing being left
              # ~0.1 s at full force costs 8 (80 / s); at the 2x cap the largest one-step charge (both feet) is 2 x 80 x 2 x 0.02 = 6.4
              desc_land=8.0, desc_support=8.0, desc_nosing=80.0,
              swing_clear=float(_os.environ.get("ACP_PQ3_CLEAR_W", "10.0")))   # pqv3 (3): per crossing landing at >= 4 cm clearance  # 200 / s: s4x4 24,000 brushes (0.15 s / beam) cost ~30 per crossing at lambda 1 (25 % of its goal reward), 60 at 2;
#                                   largest one-step charge at lambda 2, both feet: 16 (30 % of the fall loss, one 20 ms step); LEDGER row 31
# pace_near_obstacle 1 -> 35 / s (2026-11-30 node restart/pace, LEDGER row 32): move2goal pays 40 / s x 0.884 of goal steps = 35.4 / s
# on s3_all8 (metrics 24,229-24,248); at 0.60 m/s within 1 m of a face (1.67 s) the penalty (35 x 1.67 = 58) equals the progress
# earned there (35.4 x 1.67 = 59); 0.45 m/s costs 8.75 / s, 0.50 (the cap) 17.5 / s, 0.40 and below 0. At weight 1 the term was 0.04 %
# of the reward (raw 0.022) and did not stop the drift. Ordering table: models/acp/pace_order.py.
import json as _json
# slab19D (2026-12-06, user: "change the desc_support to the 75% foot support rule instead"): weight overrides, unset = 8 / 8
if _os.environ.get("ACP_DESC_LAND_W"):
    W_BASE["desc_land"] = float(_os.environ["ACP_DESC_LAND_W"])
if _os.environ.get("ACP_DESC_SUPPORT_W"):
    W_BASE["desc_support"] = float(_os.environ["ACP_DESC_SUPPORT_W"])
if "stair_land" in TERMS:                         # smpf r7: per settled landing at full support (desc_land scale, 8)
    W_BASE["stair_land"] = float(_os.environ.get("ACP_PQ3_STAIR_LAND_W", "8.0"))
if "top_edge" in TERMS:                           # fix31 A: per edge landing on a top (~30: > 23.5 saved vs a 5 cm stance, < 1 s of stall)
    W_BASE["top_edge"] = float(_os.environ.get("ACP_FIX_TOP_EDGE_W"))
if "step_over" in TERMS:                          # fix31b: per clean step-over (progress-latched)
    W_BASE["step_over"] = float(_os.environ.get("ACP_FIX_STEP_OVER_W"))
if "overlift" in TERMS:                           # fix31ol: 10 cm of excess = W (3: about one light padded face touch)
    W_BASE["overlift"] = float(_os.environ.get("ACP_OVERLIFT_W", "") or 3.0)
W_BASE.update(_json.loads(_os.environ.get("ACP_APPROACH_W", "{}") or "{}"))
# constraints and their multipliers (bounded Lagrange-style): rate measured per crossing, target, the term it scales, bounds, step
# Settling (user, 2026-11-30: "I would like those metrics to converge or stabilize as training continues"): the multiplier update
# reads an EMA of the per-iteration rate (EMA_IT ~ 50 iterations: alpha = 2 / (EMA_IT + 1) = 0.039) and stops inside a dead-band:
# EMA in [target - band, target] = target met, lambda unchanged; above the target -> raised; below target - band -> lowered.
# Bands: stance_gap 0.20 target, band 0.05 (still from 15 % to 20 %); face_before_lift 0.10 target, band 0.03 (7-10 %).
EMA_IT = 50
CONSTRAINTS = dict(stance_gap=dict(term="stance_near_face", target=0.2, band=0.05, lo=0.5, hi=2.0, eta=0.05),
                   face_before_lift=dict(term="face_contact_any_phase", target=0.1, band=0.03, lo=0.5, hi=2.0, eta=0.05),
                   **(dict(swing_brush=dict(term="swing_brush", target=0.1, band=0.03, lo=0.5, hi=2.0, eta=0.05)) if SB_ON else {}),   # brushed swings per crossing
                   # descent (per descent landing): landing far from the riser (heel gap > 9 cm) raises the landing reward; rear-foot
                   # support < 10 cm and heel-on-nosing swings raise their penalties; these start at 1.0 (init), not at lo
                   **(dict(desc_far=dict(term="desc_land", target=0.3, band=0.1, lo=0.5, hi=1.5, eta=0.05, init=1.0),   # hi 1.5: 12 / landing, ~18 / s at most (< move2goal ~35 / s)
                           desc_short=dict(term="desc_support", target=0.1, band=0.03, lo=0.5, hi=2.0, eta=0.05, init=1.0),
                           desc_nose=dict(term="desc_nosing", target=0.1, band=0.03, lo=0.5, hi=2.0, eta=0.05, init=1.0)) if DESC_ON else {}))
if _os.environ.get("ACP_AT_GAP_TARGET"):           # fix31b: stance-gap target / band (rate counts lift-offs within D_STANCE)
    _gt = [float(x) for x in _os.environ["ACP_AT_GAP_TARGET"].split(",")]
    CONSTRAINTS["stance_gap"].update(target=_gt[0], band=_gt[1])
# hi 1.0 -> 2.0 (user, 2026-11-30 restart: the stance-gap multiplier sat at its 1.0 cap with the rate ~0.40 against 0.20); at 2.0 the
# largest one-step penalty is 2 x (44 + 88) x 2 x 0.02 = 10.6 = 20 % of the fall loss (was 10 %); anti-freeze order in LEDGER row 28.


class ApproachWeights:
    """Weights of the approach terms with one bounded multiplier per constraint: raised while the measured rate is above its target,
    lowered while below, clamped to [lo, hi] (lo = a walk-into-face crossing costs ~16 % of a crossing's reward, hi = the 10 %-of-a-
    fall per-step cap). State: lam (dict); update(rates) once per training iteration."""

    def __init__(self, state=None):
        self.lam = {k: c.get("init", c["lo"]) for k, c in CONSTRAINTS.items()}
        self.ema = {}                                                   # smoothed rate per constraint (EMA over ~EMA_IT iterations)
        if state:
            self.lam.update(state)

    def weights(self, dt):
        """{term: G weight} for env.G: per-step terms signed per second, events signed and divided by dt (one event = its value)."""
        mult = {c["term"]: self.lam[k] for k, c in CONSTRAINTS.items()}
        return {"app_" + t: SIGN[t] * W_BASE[t] * mult.get(t, 1.0) / (dt if EVENT.get(t) else 1.0) for t in TERMS}

    def update(self, rates):
        for k, c in CONSTRAINTS.items():
            r = rates.get(k)
            if r is None:
                continue
            a = 2.0 / (EMA_IT + 1)
            e = self.ema[k] = r if k not in self.ema else (1 - a) * self.ema[k] + a * r
            if e > c["target"]:
                step = e - c["target"]                                  # above target: raise
            elif e < c["target"] - c["band"]:
                step = e - (c["target"] - c["band"])                    # well below target: relax towards lo
            else:
                step = 0.0                                              # inside the dead-band: settled
            self.lam[k] = min(c["hi"], max(c["lo"], self.lam[k] + c["eta"] * step))
        return dict(self.lam)

    def settled(self):
        """{constraint: True when its smoothed rate is at or below its target}."""
        return {k: (k in self.ema and self.ema[k] <= c["target"]) for k, c in CONSTRAINTS.items()}
