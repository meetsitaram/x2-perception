"""Gamepad-style training routes (2026-11-30 late; user: "of course we need that - this issue is adding to the sim to real gap where
robot doesn't move in real world"; design: docs/EXPERIMENTS_4X4_LIFT.md "Gamepad-style training routes"). Ours, not the paper's.

On with ACP_PAD_ROUTES=1. A share ACP_PAD_SHARE (default 0.25) of the goal environments, drawn at every reset, is driven the way the
deploy node drives ACP from the pad (deploy/acp/acp_deploy/node.py PadGoal: walking = goal (n cos b, n sin b, b) with n = goal_len 1.0
and the bearing b within +-bearing_max 1.0 rad; stick released = (0, 0, held-heading error); turning = (0, 0, u x 1.0) re-anchored to
the current yaw every step, so the heading error never shrinks):
  walk  the target is the point of the route polyline (spawn -> waypoints, data.goal_wp) at arc length s_proj + L, L ~ U(0.8, 1.2) m
        per episode, s_proj = the robot's projection on the polyline (monotone, windowed so a route passing near itself cannot jump
        ahead). The world point is refreshed every REFRESH = 5 control steps (0.1 s), so the robot never reaches it. It never skips
        a sharp vertex (> SHARP_DEG) or a station: L is clamped to the next one until the robot is within RELEASE m of it, so the
        straight line to the target cuts a corner by at most ~RELEASE; on bends the look-ahead shortens (not below MIN_LEAD 0.3 m) until
        the straight line to the target stays within CUT = 4 cm of the route (chord_s), so it never goes through what the bend avoids;
        the observed goal stays a unit vector, as the pad's. Observation: b = bearing to the target (clamped to
        +-BMAX), goal = (cos b, sin b, b) exactly as PadGoal. Reward: the normal goal terms toward the target (move2goal speed band,
        stability multiplier, toe-only / approach / descent terms).
  stop  goal (0, 0, clamp(held yaw - yaw)); reward anchor = the position at the phase start, heading = the held yaw, station
        (standatgoal applies); pays only with both feet planted for STILL_HOLD (0.8 s) since the last lift-off, and stops after
        STOP_CAP steps (2 s) of planted stable stand in the phase (the GOAL_STAND_CAP rule).
  turn  goal (0, 0, b), b = +-U(TURN_B) fixed for the phase; reward heading = yaw + b every step (the error never shrinks, so the
        potential-based turn_prog pays nothing); the turn-rate band next_terms.turn_rate_band (1 on 0.4-0.8 rad/s on the commanded
        side, 0 at 0 and from 1.2) is paid only in turn phases; turn_alt counts alternating lift-offs while the yaw rate is on the
        commanded side; turn_drift stays.
  end   once s_proj + L reaches the route end the target is the final waypoint and every normal final-goal rule applies (arrival,
        2 s stand cap, success at the route end, curriculum, replay cut at 0.2 m).
  side  (ACP_PAD_SIDEBACK=1; user-approved 2026-11-30 late) lateral stick: goal (0, +-1, clamp(held yaw - yaw)) (pad_goal below, the
        mapping node.py PadGoal must use for vy); reward target = position + L x the held heading's left / right unit vector, refreshed
        every step (never reached, never a station). move2goal's speed band is replaced by slow_term: 1 for 0.15-0.30 m/s toward the
        target, half at 0.40, 0 from 0.48 (pelvis speed), times a held-heading gate (1 within 0.15 rad of the held yaw, 0 beyond
        0.35) and a yaw-rate gate (1 below 0.3 rad/s, 0 above 0.6): turning to face the target and walking, spinning, or standing
        earn 0. Same stability multiplier and contact terms; standatgoal 0 (target 1 m away). SIDE_S seconds (a few steps).
  back  the same with goal (-1, 0, clamp(held yaw - yaw)) (backward stick, vx < -v_walk) and target = position - L x heading.
Phases: walk segments of WALK_S seconds; at a segment end (not in the end state, at most MAX_PH stop / turn / side / back phases per
episode) a stop with P_STOP, a turn with P_TURN, a side step with P_SIDE, a back step with P_BACK, else another walk segment. Time spent in stop / turn phases is added to the route's time limit.
Recorder: pad episodes are flagged; TileReplay admits a pad episode only while pad samples stay <= REPLAY_CAP of the buffer.
Pure torch; unit tests: acp/pad_routes_test.py.
"""
from __future__ import annotations

import math
import os

import torch

ON = os.environ.get("ACP_PAD_ROUTES", "0") == "1"
SHARE = float(os.environ.get("ACP_PAD_SHARE", "0.25"))
L_LO, L_HI = 0.8, 1.2                 # m, look-ahead (PadGoal goal_len 1.0)
REFRESH = 5                           # control steps (0.1 s at 50 Hz)
BMAX = 1.0                            # rad, PadGoal bearing_max
SHARP_DEG, RELEASE = 30.0, 0.2        # a vertex turning more than 30 deg (or a station) clamps the look-ahead until 0.2 m before it
WIN = 1.5                             # m, projection window ahead of the last projection
CUT, MIN_LEAD = 0.04, 0.3             # m: chord-to-route tolerance of the look-ahead line; shortest look-ahead on bends / at corners
WALK_S, STOP_S, TURN_S = (2.0, 6.0), (1.0, 3.0), (2.0, 6.0)   # seconds
P_STOP, P_TURN, MAX_PH = 0.3, 0.3, 2
# side / back steps (ACP_PAD_SIDEBACK=1, off by default; user-approved 2026-11-30 late). Defaults give ~15 % of pad phase time each
# (pad_sideback_test on a 6 m route: walk 0.60, stop 0.05, turn 0.11, side 0.13, back 0.11; without side / back: 0.76 / 0.09 / 0.15).
SIDEBACK = os.environ.get("ACP_PAD_SIDEBACK", "0") == "1"
if SIDEBACK:
    P_STOP = float(os.environ.get("ACP_PAD_STOP_P", "0.2"))
    P_TURN = float(os.environ.get("ACP_PAD_TURN_P", "0.2"))
    MAX_PH = int(os.environ.get("ACP_PAD_MAX_PH", "6"))
STYLE = os.environ.get("ACP_PAD_STYLE", "0") == "1"
if STYLE:                                                          # slab19D: frequent stops, turns at stops (set before the side / back p)
    WALK_S, P_STOP, P_TURN, MAX_PH = (1.5, 4.0), 0.45, 0.0, 10
P_SIDE = float(os.environ.get("ACP_PAD_SIDE_P", "0.3")) if SIDEBACK else 0.0
P_BACK = float(os.environ.get("ACP_PAD_BACK_P", "0.3")) if SIDEBACK else 0.0
SIDE_S, BACK_S = (2.0, 4.0), (2.0, 4.0)   # seconds: a few steps (about 3-6) at the slow band
SL_RISE, SL_FADE = (0.03, 0.15), (0.32, 0.48)   # m/s: slow band rises to 1 at 0.15 toward the target, half at 0.40 pelvis speed, 0 at 0.48
HEAD_TOL, RATE_TOL = (0.15, 0.35), (0.3, 0.6)   # rad, rad/s: held-heading and yaw-rate gates of the side / back phases
TURN_B = (0.3, 1.0)                   # rad, |b| of a turn phase (PadGoal: u x bearing_max)
STOP_CAP = 100                        # steps of stable stand per stop phase that still pay (2 s)
STILL_HOLD = 40                       # steps (0.8 s) both feet must have been planted before a stop pays (coordinator 2026-11-30)
REPLAY_CAP = float(os.environ.get("ACP_PAD_REPLAY_CAP", "0.25"))
W_TURN = float(os.environ.get("ACP_PAD_TURN_W", "15.0"))       # per second at full band (turn_prog pays 25 per rad: 15 /s at 0.6 rad/s)
FAMS = [x for x in os.environ.get("ACP_PAD_FAMS", "flat_turns,corridor,ext_slopes").split(",") if x]   # every level
LEVEL_MAX = int(os.environ.get("ACP_PAD_LEVEL_MAX", "4"))      # other families: levels 0..4
DT = 0.02
WALK, STOP, TURN, SIDE, BACK = 0, 1, 2, 3, 4
# slab19D (2026-12-06, X12 / X13: "stand still next to the obstacle" practice): START_P of the pad episodes begin with a stop phase
# (goal (0, 0, held yaw) for STOP_S = 1-3 s at the spawn); NEAR_P: once per episode, the first time a stance toe is within the episode's
# NEAR_D (U(0.05, 0.45) m) of a rising face (env sets PadState.near from acp/slab19.py), a stop phase starts there. Unset = 0 = unchanged.
START_P = float(os.environ.get("ACP_PAD_START_STOP", "0") or 0)
NEAR_P = float(os.environ.get("ACP_PAD_NEAR_STOP", "0") or 0)
NEAR_D = (0.05, 0.45)
# slab19D pad STYLE (user 2026-12-06: "on gamepad I also mostly hold the stick forward and only use right stick as small pulses for coarse
# corrections"; "For higher in-place turns I have bigger pulses"; "gamepad style motions with more frequent stops and pauses"). With
# ACP_PAD_STYLE=1 the walk phase is driven like the user: forward stick held, the goal from deploy PadGoal (node.py: u -> sign |u|^EXPO,
# dead zone DEAD, b = u x BMAX while the right stick is out of the dead zone with the heading hold re-anchored, else b = held-heading
# error), and a pulse driver: when the bearing to the route look-ahead point is off by more than E_ON, a right-stick pulse of 0.2-0.6 s
# at raw amplitude 0.45-0.8 toward it (then a cool-down); between pulses the heading is held and drifts. The reward target follows the
# command (L ahead along yaw + b), so the policy is paid for doing what the stick says. Turns happen at stops: a stop ends with
# probability P_STOPTURN in an in-place turn driven by big pulses (raw 0.8-1.0, 0.6-1.5 s each, scaled with the angle left, 0.2-0.5 s
# gaps) to the route direction, or 15 % of the time by U(90, 180) deg away (a later stop-and-turn brings it back). Walk segments 1.5-4 s,
# P_STOP 0.45 per segment end, up to MAX_PH 10 phases. The stick has no speed channel in PadGoal (goal length 1.0): no speed changes.
STYLE = os.environ.get("ACP_PAD_STYLE", "0") == "1"
EXPO, DEAD = 2.0, 0.12
E_ON, PULSE_S, PULSE_A, COOL_S = 0.30, (0.2, 0.6), (0.45, 0.8), (0.3, 0.8)
P_STOPTURN, TBIG_A, TBIG_S, TGAP_S, TURN_DONE = 0.35, (0.8, 1.0), (0.6, 1.5), (0.2, 0.5), 0.15
# slab19SA (2026-12-07; user after the real garage stairs: "when I had to make minor turn corrections to keep it straight and not bump into
# side rails, quality degrades"): ACP_STAIR_PULSE=1 (needs ACP_PAD_STYLE=1 and ACP_STAIR_ALIGN=1). A share SA_P of the pad episodes are
# "nudge" episodes: while the env reports them in the gated stair zone (acp/stair_align.py: on a flight or within 1 m of it, walking, the
# route along the flight), every SA_GAP s a small right-stick pulse of SA_S s at raw amplitude SA_A (b = a^EXPO x BMAX = 0.14-0.30 rad,
# above the dead zone DEAD x BMAX = 0.12 and below stair_align's B_TURN 0.35: not a turn), toward the axis / centre line with
# probability SA_CORR (sign of -(yaw error to stair_align's desired heading, which already points back to the centre line)), else left / right at
# random. As the E_ON pulses, the heading hold re-anchors at release; stair_align's yaw cost is off while the stick is out and on again after.
SA_PULSE = os.environ.get("ACP_STAIR_PULSE", "0") == "1"
SA_P = float(os.environ.get("ACP_STAIR_PULSE_P", "0.5"))
SA_A, SA_S, SA_GAP, SA_CORR = (0.37, 0.55), (0.2, 0.6), (1.5, 4.0), float(os.environ.get("ACP_STAIR_PULSE_CORR", "0.6"))
if SA_PULSE:
    assert STYLE, "ACP_STAIR_PULSE=1 needs ACP_PAD_STYLE=1"


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def polyline(spawn_xyz, wp, nwp):
    """spawn (n, 3), waypoints (n, W, 5) padded with the last, count (n,) -> points (n, W+1, 3), arc length at each point (n, W+1),
    number of points (n,), arc length of the sharp vertices / stations (n, W+1; inf elsewhere)."""
    pts = torch.cat((spawn_xyz.unsqueeze(1), wp[..., :3]), 1)
    K = pts.shape[1]
    npt = nwp + 1
    seg = (pts[:, 1:, :2] - pts[:, :-1, :2]).norm(dim=-1)
    cum = torch.cat((torch.zeros_like(seg[:, :1]), torch.cumsum(seg, 1)), 1)
    k = torch.arange(K, device=pts.device)
    d_in, d_out = pts[:, 1:-1, :2] - pts[:, :-2, :2], pts[:, 2:, :2] - pts[:, 1:-1, :2]
    ang = wrap(torch.atan2(d_out[..., 1], d_out[..., 0]) - torch.atan2(d_in[..., 1], d_in[..., 0])).abs()
    ok_ = (d_in.norm(dim=-1) > 1e-4) & (d_out.norm(dim=-1) > 1e-4)
    sharp = torch.zeros(pts.shape[:2], dtype=torch.bool, device=pts.device)
    sharp[:, 1:-1] = (ok_ & (ang > math.radians(SHARP_DEG))) | (wp[:, :-1, 4] > 0.5)
    sharp = sharp & (k[None, :] >= 1) & (k[None, :] < (npt - 1)[:, None])        # interior points only (the end is the end)
    s_sharp = torch.where(sharp, cum, torch.full_like(cum, float("inf")))
    return pts, cum, npt, s_sharp


def project(p_xy, pts, cum, npt, s_prev, win=WIN):
    """Arc length of the nearest polyline point among segments that start no further than s_prev + win; monotone (>= s_prev)."""
    a, b = pts[:, :-1, :2], pts[:, 1:, :2]
    ab = b - a
    ln2 = (ab ** 2).sum(-1).clamp(min=1e-9)
    t = (((p_xy.unsqueeze(1) - a) * ab).sum(-1) / ln2).clamp(0.0, 1.0)
    d = (a + t.unsqueeze(-1) * ab - p_xy.unsqueeze(1)).norm(dim=-1)
    s = cum[:, :-1] + t * ln2.sqrt()
    i = torch.arange(a.shape[1], device=pts.device)
    ok = (i[None, :] < (npt - 1)[:, None]) & (cum[:, :-1] <= s_prev.unsqueeze(-1) + win)
    d = torch.where(ok, d, torch.full_like(d, float("inf")))
    j = d.argmin(-1, keepdim=True)
    return torch.maximum(s.gather(1, j).squeeze(-1), s_prev)


def point_at(pts, cum, npt, s):
    """Polyline point (n, 3) at arc length s (clipped to [0, total])."""
    tot = cum.gather(1, (npt - 1).unsqueeze(-1)).squeeze(-1)
    s = torch.minimum(s.clamp(min=0.0), tot)
    j = (torch.searchsorted(cum.contiguous(), s.unsqueeze(-1).contiguous(), right=True) - 1).clamp(min=0)
    j = torch.minimum(j, (npt - 2).clamp(min=0).unsqueeze(-1))
    a, b = pts.gather(1, j.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1), pts.gather(1, (j + 1).unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)
    c0, c1 = cum.gather(1, j).squeeze(-1), cum.gather(1, j + 1).squeeze(-1)
    t = ((s - c0) / (c1 - c0).clamp(min=1e-9)).clamp(0.0, 1.0).unsqueeze(-1)
    return a + t * (b - a)


def carrot_s(s_proj, L, s_sharp, tot):
    """Arc length of the target: s_proj + L, never past the next sharp vertex / station more than RELEASE ahead, never past the end."""
    nxt = torch.where(s_sharp > s_proj.unsqueeze(-1) + RELEASE, s_sharp, torch.full_like(s_sharp, float("inf"))).amin(-1)
    return torch.minimum(torch.minimum(s_proj + L, nxt), tot)


def chord_s(p_xy, pts, cum, npt, s_proj, s_max, cut=CUT, n_c=8, n_s=5):
    """Largest look-ahead arc in (s_proj, s_max] whose chord (from the robot's projection) stays within `cut` of the route between them (a
    pure-pursuit follower cuts a bend by ~4x its chord sagitta, so 4 cm keeps the full ~1 m look-ahead on bends of radius >= 3 m and the
    robot within ~0.16-0.2 m of the route on tighter ones); never below MIN_LEAD (or s_max when that is shorter)."""
    lead = (s_max - s_proj).clamp(min=0.0)
    best = torch.minimum(lead, torch.full_like(lead, MIN_LEAD))
    p_xy = point_at(pts, cum, npt, s_proj)[:, :2]       # the route's own bend over the look-ahead (the robot's offset is not the route's)
    for k in range(2, n_c + 1):
        l = lead * (k / n_c)
        c = point_at(pts, cum, npt, s_proj + l)[:, :2]
        ab = c - p_xy
        ln2 = (ab ** 2).sum(-1).clamp(min=1e-9)
        dmax = torch.zeros_like(l)
        for j in range(1, n_s + 1):
            q = point_at(pts, cum, npt, s_proj + l * (j / (n_s + 1)))[:, :2]
            t = (((q - p_xy) * ab).sum(-1) / ln2).clamp(0.0, 1.0)
            dmax = torch.maximum(dmax, (p_xy + t.unsqueeze(-1) * ab - q).norm(dim=-1))
        best = torch.where((dmax <= cut) & (l > best), l, best)
    return s_proj + best


def turn_term(yaw_rate, b, turn_phase):
    """Turn-rate band on the commanded side, only in turn phases (0 elsewhere: no reward for turning when not asked to)."""
    from acp.next_terms import turn_rate_band
    return turn_rate_band(yaw_rate * torch.sign(b)) * turn_phase.float()


def stop_cap(n_stable, stop, stable, inside, still=None, cap=STOP_CAP, hold=STILL_HOLD):
    """One step of a stop phase: pay = 1 only with both feet planted for at least `hold` steps (still = steps since the last foot
    lift-off; any lift-off zeroes the stand pay for the next 0.8 s, so stepping in place earns ~nothing) and while fewer than cap
    steps of planted stable stand were made in this phase; counter advanced."""
    planted = (still >= hold) if still is not None else torch.ones_like(stop)
    pay = (~stop | ((n_stable < cap) & planted)).float()
    return pay, n_stable + (stop & stable & inside & planted).long()


def _smooth(a, b, x):
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3 - 2 * t)


def slow_term(v_to, speed, head_err, yaw_rate):
    """Side / back phase replacement of move2goal's speed band: slow band toward the target x held heading x no yaw rate."""
    band = _smooth(*SL_RISE, v_to) * (1.0 - _smooth(*SL_FADE, speed))
    return band * (1.0 - _smooth(*HEAD_TOL, wrap(head_err).abs())) * (1.0 - _smooth(*RATE_TOL, yaw_rate.abs()))


def pad_goal(vx, vy, wz, yaw, hold, v_walk=0.05, bmax=BMAX, dead=0.05, glen=1.0, wz_max=1.0):
    """Reference pad mapping (vx, vy, wz) -> ((gx, gy, dpsi), new hold) with side and back steps: node.py PadGoal for turn / walk /
    stand, plus lateral stick |vy| > v_walk -> (0, sign(vy) glen, held error) and backward stick vx < -v_walk -> (-glen, 0, held
    error); priority turn > forward > side > back > stand. hold is re-anchored only while turning (as PadGoal). The training
    observation (PadState.obs_goal) is exactly this; node.py PadGoal must use it before a model trained with ACP_PAD_SIDEBACK=1
    is given lateral / backward stick (deploy change: sim + dry run first, RULES.md 4)."""
    u = max(-1.0, min(1.0, wz / wz_max))
    if abs(u) > dead or hold is None:
        hold = yaw
    e = max(-bmax, min(bmax, math.atan2(math.sin(hold - yaw), math.cos(hold - yaw))))
    if abs(u) > dead:
        b = u * bmax
        return (0.0, 0.0, b) if vx <= v_walk else (glen * math.cos(b), glen * math.sin(b), b), hold
    if vx > v_walk:
        return (glen * math.cos(e), glen * math.sin(e), e), hold
    if abs(vy) > v_walk:
        return (0.0, math.copysign(glen, vy), e), hold
    if vx < -v_walk:
        return (-glen, 0.0, e), hold
    return (0.0, 0.0, e), hold


def goal_terms_mirror(g_xy, g_v, g_h, g_psi, d_foot, d_tilt, d_q, station, pay, mult):
    """Mirror of env.py's move2goal / standatgoal (raw, per step, before the weights 40 / 20) for the CPU reward table and tests."""
    sag = g_xy * g_h * g_psi * torch.exp(-(d_foot + d_tilt + d_q) / 3) * station
    return ((1 - g_xy) * g_v + g_xy * pay) * mult, sag * pay * mult


class PadState:
    """Per-environment pad state. Only environments with mask = True are touched; everything is (N,)-sized."""

    def __init__(self, N, dev, gen, W):
        self.N, self.dev, self.gen = N, dev, gen
        z = lambda dt=torch.float32: torch.zeros(N, dtype=dt, device=dev)
        self.mask = z(torch.bool)
        self.phase, self.timer, self.nph, self.t, self.extra, self.sc = z(torch.long), z(torch.long), z(torch.long), z(torch.long), z(torch.long), z(torch.long)
        self.L, self.s, self.b, self.hold, self.psi_t = z(), z(), z(), z(), z()
        self.sdir = z()                                                    # side phase: +1 left, -1 right (0 otherwise)
        if STYLE:                                                          # slab19D pulse driver: pulse steps left, pulse b, cool-down, b now
            self.pt, self.cool = z(torch.long), z(torch.long)
            self.ub, self.bc, self.tgt, self.yaw_now = z(), z(), z(), z()
            self.pon = z(torch.bool)                                       # slab19SA: the stick is out this step (read by stair_align)
        if SA_PULSE:                                                       # slab19SA: nudge episode, steps to the next nudge, env zone info
            self.nud, self.ntm, self.sa_zone = z(torch.bool), z(torch.long), z(torch.bool)
            self.sa_e, self.sa_l = z(), z()
        self.sstop = z(torch.bool)                                         # slab19D: this pad episode began with a start stop
        self.still = torch.full((N,), 10 ** 6, dtype=torch.long, device=dev)   # steps since the last foot lift-off (stop pay)
        self.final = z(torch.bool)
        self.anchor, self.carrot = torch.zeros(N, 3, device=dev), torch.zeros(N, 3, device=dev)
        self.pts = torch.zeros(N, W + 1, 3, device=dev)
        self.cum = torch.zeros(N, W + 1, device=dev)
        self.ssh = torch.full((N, W + 1), float("inf"), device=dev)
        self.npt = torch.full((N,), 2, dtype=torch.long, device=dev)
        self.nwp = torch.ones(N, dtype=torch.long, device=dev)

    def _u(self, n, lo, hi):
        return torch.rand(n, device=self.dev, generator=self.gen) * (hi - lo) + lo

    def _steps(self, n, rng):
        return (self._u(n, *rng) / DT).long().clamp(min=1)

    def tot(self):
        return self.cum.gather(1, (self.npt - 1).unsqueeze(-1)).squeeze(-1)

    def reset(self, ids, eligible, wp, nwp, p, yaw):
        """ids (n,), eligible (n,) bool, waypoints (n, W, 5), count (n,), spawn position (n, 3), yaw (n,). Draws the pad flag."""
        n = len(ids)
        from acp import next_terms as _NT                            # FT> finetune ramp: share x FT_R (1.0 without ACP_FT_RAMP) <FT
        m = eligible & (torch.rand(n, device=self.dev, generator=self.gen) < SHARE * _NT.FT_R)
        self.mask[ids] = m
        pts, cum, npt, ssh = polyline(p, wp, nwp)
        self.pts[ids], self.cum[ids], self.npt[ids], self.ssh[ids], self.nwp[ids] = pts, cum, npt, ssh, nwp
        self.L[ids] = self._u(n, L_LO, L_HI)
        self.s[ids] = 0.0
        self.phase[ids], self.timer[ids], self.nph[ids], self.t[ids], self.extra[ids], self.sc[ids] = WALK, self._steps(n, WALK_S), 0, 0, 0, 0
        self.final[ids] = False
        self.hold[ids], self.psi_t[ids], self.b[ids] = yaw, yaw, 0.0
        self.anchor[ids] = p
        self.sstop[ids] = False
        if STYLE:
            self.pt[ids] = 0; self.cool[ids] = 0; self.ub[ids] = 0.0; self.bc[ids] = 0.0; self.yaw_now[ids] = yaw
            self.pon[ids] = False
        if SA_PULSE:
            self.nud[ids] = m & (torch.rand(n, device=self.dev, generator=self.gen) < SA_P)
            self.ntm[ids] = self._steps(n, SA_GAP); self.sa_zone[ids] = False
        if START_P > 0 or NEAR_P > 0:                                      # slab19D
            if getattr(self, "nstop", None) is None:
                self.nstop = torch.zeros(self.N, dtype=torch.bool, device=self.dev); self.near_d = torch.zeros(self.N, device=self.dev)
            self.nstop[ids] = False; self.near_d[ids] = self._u(n, *NEAR_D)
            if START_P > 0:
                ss = m & (torch.rand(n, device=self.dev, generator=self.gen) < START_P)
                self.phase[ids] = torch.where(ss, STOP, self.phase[ids])
                self.timer[ids] = torch.where(ss, self._steps(n, STOP_S), self.timer[ids])
                self.nph[ids] += ss.long()
                self.sstop[ids] = ss
        self._refresh(ids, p)
        return m

    def _refresh(self, ids, p):
        tot = self.cum[ids].gather(1, (self.npt[ids] - 1).unsqueeze(-1)).squeeze(-1)
        sc = carrot_s(self.s[ids], self.L[ids], self.ssh[ids], tot)
        sc = chord_s(p[:, :2], self.pts[ids], self.cum[ids], self.npt[ids], self.s[ids], sc)
        self.carrot[ids] = point_at(self.pts[ids], self.cum[ids], self.npt[ids], sc)

    def update(self, p, yaw):
        """Once per control step after physics, before the rewards. Returns the waypoint index of every env (pad envs: progress)."""
        m = self.mask
        if not bool(m.any()):
            return None
        ids = m.nonzero().squeeze(-1)
        pi, yi = p[ids], yaw[ids]
        s = project(pi[:, :2], self.pts[ids], self.cum[ids], self.npt[ids], self.s[ids])
        self.s[ids] = s
        tot = self.cum[ids].gather(1, (self.npt[ids] - 1).unsqueeze(-1)).squeeze(-1)
        self.final[ids] = self.final[ids] | (carrot_s(s, self.L[ids], self.ssh[ids], tot) >= tot - 1e-6)   # target = the route end
        self.t[ids] += 1
        self.timer[ids] -= 1
        ph, tm, fin = self.phase[ids], self.timer[ids], self.final[ids]
        end = tm <= 0
        # walk segment over: maybe a stop or a turn (never in the end state, at most MAX_PH per episode)
        r = torch.rand(len(ids), device=self.dev, generator=self.gen)
        can = (ph == WALK) & end & ~fin & (self.nph[ids] < MAX_PH)
        to_stop, to_turn = can & (r < P_STOP), can & (r >= P_STOP) & (r < P_STOP + P_TURN)
        p2 = P_STOP + P_TURN
        to_side, to_back = can & (r >= p2) & (r < p2 + P_SIDE), can & (r >= p2 + P_SIDE) & (r < p2 + P_SIDE + P_BACK)
        to_walk = ((ph != WALK) & end) | ((ph == WALK) & end & ~to_stop & ~to_turn & ~to_side & ~to_back)
        nr = getattr(self, "near", None)
        if NEAR_P > 0 and nr is not None:                                  # slab19D: a stop next to an obstacle face
            cn = (ph == WALK) & ~fin & ~self.nstop[ids] & nr[ids] & (self.nph[ids] < MAX_PH) & ~to_stop & ~to_turn & ~to_side & ~to_back
            to_ns = cn & (torch.rand(len(ids), device=self.dev, generator=self.gen) < NEAR_P)
            self.nstop[ids] = self.nstop[ids] | cn
            to_stop = to_stop | to_ns; to_walk = to_walk & ~to_ns
        bt = self._u(len(ids), *TURN_B) * torch.where(torch.rand(len(ids), device=self.dev, generator=self.gen) < 0.5, -1.0, 1.0)
        ph = torch.where(to_stop, STOP, torch.where(to_turn, TURN, torch.where(to_side, SIDE, torch.where(to_back, BACK, torch.where(to_walk, WALK, ph)))))
        tm = torch.where(to_stop, self._steps(len(ids), STOP_S), torch.where(to_turn, self._steps(len(ids), TURN_S),
                         torch.where(to_walk, self._steps(len(ids), WALK_S), tm)))
        if SIDEBACK:
            tm = torch.where(to_side, self._steps(len(ids), SIDE_S), torch.where(to_back, self._steps(len(ids), BACK_S), tm))
            sd = torch.where(torch.rand(len(ids), device=self.dev, generator=self.gen) < 0.5, -1.0, 1.0)
            self.sdir[ids] = torch.where(to_side, sd, torch.where(to_back | to_walk, torch.zeros_like(sd), self.sdir[ids]))
        self.nph[ids] += (to_stop | to_turn | to_side | to_back).long()
        self.phase[ids], self.timer[ids] = ph, tm
        new_hold = to_stop | to_turn | to_side | to_back
        self.anchor[ids] = torch.where(new_hold.unsqueeze(-1), torch.cat((pi[:, :2], point_at(self.pts[ids], self.cum[ids], self.npt[ids], s)[:, 2:]), -1), self.anchor[ids])
        self.hold[ids] = torch.where(to_stop | to_side | to_back, yi, self.hold[ids])
        self.b[ids] = torch.where(to_turn, bt, self.b[ids])
        self.sc[ids] = torch.where(new_hold, torch.zeros_like(self.sc[ids]), self.sc[ids])
        self.psi_t[ids] = torch.where(ph == TURN, yi + self.b[ids], torch.where((ph == STOP) | (ph == SIDE) | (ph == BACK), self.hold[ids], self.psi_t[ids]))
        self.extra[ids] += (ph != WALK).long()
        rf = ((self.t[ids] % REFRESH) == 0) | to_walk | self.final[ids]
        if bool(rf.any()):
            self._refresh(ids[rf], pi[rf])
        sb = (ph == SIDE) | (ph == BACK)
        if bool(sb.any()):                                 # side / back: target L ahead along the held frame's lateral / backward axis
            i2, h = ids[sb], self.hold[ids][sb]
            sdv = self.sdir[i2]
            dx = torch.where(ph[sb] == SIDE, -sdv * torch.sin(h), -torch.cos(h))
            dy = torch.where(ph[sb] == SIDE, sdv * torch.cos(h), -torch.sin(h))
            self.carrot[i2] = torch.stack((pi[sb, 0] + self.L[i2] * dx, pi[sb, 1] + self.L[i2] * dy, self.anchor[i2, 2]), -1)
        if STYLE:
            self._style(ids, pi, yi, ph)
        return ids

    def _style(self, ids, pi, yi, ph):
        """slab19D: the user's stick (held forward, right-stick pulses through PadGoal's mapping) and stop-and-turn."""
        n = len(ids); dev = self.dev
        rnd = lambda: torch.rand(n, device=dev, generator=self.gen)   # noqa: E731
        # a stop that just ended -> in-place turn with probability P_STOPTURN (to the route direction, or 30 %: 90-180 deg away)
        was_stop = getattr(self, "_prev_ph", None)
        prev = was_stop[ids] if was_stop is not None else torch.full_like(ph, WALK)
        g = self.carrot[ids, :2] - pi[:, :2]
        e_route = wrap(torch.atan2(g[:, 1], g[:, 0]) - yi)
        st_end = (prev == STOP) & (ph == WALK) & ~self.final[ids] & (rnd() < P_STOPTURN)
        if bool(st_end.any()):
            away = rnd() < 0.15
            off = self._u(n, 1.5708, 3.1416) * torch.where(rnd() < 0.5, -1.0, 1.0)
            tgt = torch.where(away | (e_route.abs() < 0.5), yi + off * away.float() + e_route * (~away).float(), yi + e_route)
            ph = torch.where(st_end, TURN, ph)
            self.phase[ids] = ph
            self.timer[ids] = torch.where(st_end, self._steps(n, (4.0, 6.0)), self.timer[ids])
            self.tgt[ids] = torch.where(st_end, tgt, self.tgt[ids])
            self.pt[ids] = torch.where(st_end, 0, self.pt[ids]); self.cool[ids] = torch.where(st_end, 0, self.cool[ids])
            self.anchor[ids] = torch.where(st_end.unsqueeze(-1), torch.cat((pi[:, :2], self.anchor[ids, 2:]), -1), self.anchor[ids])
        walk, turn = ph == WALK, ph == TURN
        pt, cool, ub, hold = self.pt[ids], self.cool[ids], self.ub[ids], self.hold[ids]
        e = torch.where(turn, wrap(self.tgt[ids] - yi), e_route)
        inp = pt > 0
        thr = torch.where(turn, torch.full_like(e, TURN_DONE), torch.full_like(e, E_ON))
        start = (walk | turn) & ~inp & (cool <= 0) & (e.abs() > thr)
        a = torch.where(turn, self._u(n, *TBIG_A), self._u(n, *PULSE_A))
        u = torch.sign(e) * a ** EXPO
        dur_turn = (e.abs() / 0.7).clamp(TBIG_S[0], TBIG_S[1])
        dur = torch.where(turn, (dur_turn / DT).long(), self._steps(n, PULSE_S))
        gap = torch.where(turn, self._steps(n, TGAP_S), self._steps(n, COOL_S))
        if SA_PULSE:                                                       # slab19SA: nudges on the stair flight
            nz = walk & ~inp & (cool <= 0) & ~start & self.nud[ids] & self.sa_zone[ids] & (self.ntm[ids] <= 0)
            cr = -torch.sign(self.sa_e[ids])                          # toward the desired heading (axis + centring, stair_align)
            sg = torch.where((rnd() < SA_CORR) & (cr != 0), cr, torch.where(rnd() < 0.5, -1.0, 1.0))
            an = self._u(n, *SA_A)
            u = torch.where(nz, sg * an ** EXPO, u)
            dur = torch.where(nz, self._steps(n, SA_S), dur)
            gap = torch.where(nz, self._steps(n, COOL_S), gap)
            start = start | nz
            self.ntm[ids] = torch.where(nz, self._steps(n, SA_GAP), (self.ntm[ids] - 1).clamp(min=0))
            self.nz_last = nz                                              # (tests) nudges started this step, per ids
        ub = torch.where(start, u * BMAX, ub)
        pt = torch.where(start, dur, pt)
        cool = torch.where(start, dur + gap, cool)
        on = (pt > 0) & (walk | turn) & (ub.abs() > DEAD * BMAX)
        hold = torch.where(on | ~(walk | turn), torch.where(on, yi, hold), hold)
        self.pon[ids] = on
        b = torch.where(on, ub, wrap(hold - yi).clamp(-BMAX, BMAX))
        self.pt[ids] = (pt - 1).clamp(min=0) * (walk | turn).long()
        self.cool[ids] = (cool - 1).clamp(min=0)
        self.ub[ids] = ub
        self.hold[ids] = torch.where(walk | turn, hold, self.hold[ids])
        self.bc[ids] = torch.where(walk | turn, b, self.bc[ids])
        self.yaw_now[ids] = yi
        self.b[ids] = torch.where(turn, b, self.b[ids])                    # the pad turn reward's commanded side (0 between pulses)
        self.psi_t[ids] = torch.where(turn, yi + b, self.psi_t[ids])
        done_t = turn & ~on & (e.abs() <= TURN_DONE)
        self.timer[ids] = torch.where(done_t, torch.zeros_like(self.timer[ids]), self.timer[ids])
        if getattr(self, "_prev_ph", None) is None:
            self._prev_ph = torch.zeros(self.N, dtype=torch.long, device=dev)
        self._prev_ph[ids] = self.phase[ids]

    def wp_index(self, ids):
        """Waypoints passed (by arc length); the final index only in the end state, so `last` == the end state."""
        cw = self.cum[ids, 1:]
        k = torch.arange(cw.shape[1], device=self.dev)
        passed = ((cw <= self.s[ids].unsqueeze(-1)) & (k[None, :] < self.nwp[ids].unsqueeze(-1))).long().sum(-1)
        return torch.where(self.final[ids], self.nwp[ids] - 1, torch.minimum(passed, (self.nwp[ids] - 2).clamp(min=0)))

    def active(self):
        return self.mask & ~self.final

    def waypoint(self, p):
        """(N, 5) override of the goal waypoint for active pad envs (x, y, z, heading, station) and their mask."""
        a = self.active()
        g = self.carrot - p
        brg = torch.atan2(g[:, 1], g[:, 0])
        walk = self.phase == WALK
        mv = walk | (self.phase == SIDE) | (self.phase == BACK)          # moving phases: the target; side / back hold the heading
        xyz = torch.where(mv.unsqueeze(-1), self.carrot, self.anchor)
        psi = torch.where(walk, brg, self.psi_t)
        if STYLE:                                                          # slab19D: the target L ahead along the commanded heading
            hd = self.yaw_now + self.bc
            cmd = torch.stack((p[:, 0] + self.L * torch.cos(hd), p[:, 1] + self.L * torch.sin(hd), self.carrot[:, 2]), -1)
            xyz = torch.where(walk.unsqueeze(-1), cmd, xyz)
            psi = torch.where(walk, hd, psi)
        st = (~mv).float()
        return torch.cat((xyz, psi.unsqueeze(-1), st.unsqueeze(-1)), -1), a

    def obs_goal(self, p, yaw):
        """PadGoal's (gx, gy, dpsi) for active pad envs: walk (cos b, sin b, b) toward the target; stop (0, 0, held error); turn (0, 0, b)."""
        g = self.carrot - p
        bw = wrap(torch.atan2(g[:, 1], g[:, 0]) - yaw).clamp(-BMAX, BMAX)
        bs = wrap(self.hold - yaw).clamp(-BMAX, BMAX)
        if STYLE:                                                          # slab19D: the pulse driver's PadGoal bearing
            bw = self.bc
        walk, stop = self.phase == WALK, self.phase == STOP
        side, back = self.phase == SIDE, self.phase == BACK
        b = torch.where(walk, bw, torch.where(stop | side | back, bs, self.b))
        n = walk.float()
        gx = torch.where(back, -torch.ones_like(b), n * b.cos())                 # pad_goal: back (-1, 0, e), side (0, +-1, e)
        gy = torch.where(side, self.sdir, n * b.sin())
        return torch.stack((gx, gy, b), -1), self.active()

    def sideback(self):
        """(N,) bool: active pad envs in a side or back phase."""
        return self.active() & ((self.phase == SIDE) | (self.phase == BACK))
