"""Approach-side buffer zones (user, 2026-11-29): privileged terrain truth used ONLY in the goal-environment reward and in metrics.

User: "we need to slowly introduce penalty buffer zone on the approaching side of obstacles in incremental manner ... the robot decided
to not move at all [last time] ... it did hurt stair climbs - so we have to not be aggressive and have a evaluation metric";
"these buffer zones are privileged data that only available in training and evaluation criteria but never go into the model run";
"smaller buffer zones initially and gradually increase the buffer area". Nothing here is read by an actor, planner or student input.

Zone (user, 2026-11-29, shape: "use a gaussian kind of area for the buffer zone - higher penalty near the edges, and lower as the
feet swing is far away from the core"). For each foot, rays are cast along the direction of travel u (to the current waypoint; the heading at a station) from sole-level
points of the foot's collision box (toe corners, toe centre, heel centre). A FACE is the first rise of more than RISE (and less than
RISE_MAX) over the ground under the point within the ray; its distance d_f, its top = highest ground within 6 cm past the face. A point
pays a Gaussian field around the face's approach-side edge (the core: the face from the ground up to its top):
    field = exp(-(d_f / SX_eff)^2 - (dz / SZ)^2),  dz = max(0, z - top)  (a point below the top is "at" the face vertically).
Descents and the far side never qualify (no rise ahead). SX_eff = min(SX, spare / 2), spare = (tread - FOOT_L) / 2 the room left on
each side of a centred foot on the tread it stands on (`tread` = from the face back to the previous step): a stair tread keeps a legal
foothold that pays at most exp(-4) = 0.02 (user: the earlier attempt "did hurt stair climbs"). On open ground spare is large: SX.
Penalty (a goal reward term, weight W <= 0, per foot, in [0, 1]) ONLY for a foot in the RISING part of its swing (lift-off until its
vertical speed first falls below -0.1 m/s; user, 2026-11-29: "only in the rising swing"), for a foot in swing (user, 2026-11-29: "this penalty only should be
for the swing - but shouldn't penalize stepping on the 4x4 - which is very important and good in most situations"): max over its points
of the field. A planted foot is never penalised. Over the top the field vanishes: a point above a surface with no rise ahead has no
face (0); once the foot's toe is over the top (landing on it), its heel / mid points count only if they are below the top by more than
1 cm (they would hit the edge), not when they overhang at or above the top as a normal landing on a 4x4 or a tread does.
Stages grow the widths SX, SZ; W stays modest.
Metrics are plain geometry, independent of the stage: toe-to-face distance at touchdown and at lift-off, sole height over the top
when the toe / heel crosses the face line, strikes, and the share of crossing swings that came within 5 / 10 / 15 cm of the edge
(closest sqrt(d_f^2 + dz^2) over the swing).
"""
from __future__ import annotations

import json
import math
import os

import torch

ON = os.environ.get("ACP_ZONE", "0") == "1"
# stages "SX:SZ:W,..." (m, m, reward weight); stage 0 = no zone (identical to the run without it). Widths grow, the weight stays modest.
def _parse(txt):
    out = []
    for x in [y for y in txt.split(",") if y]:
        t = [float(v) for v in x.split(":")]
        assert len(t) in (3, 4)
        out.append(tuple(t) if len(t) == 4 else (*t, 0.0))
    return out


# 4th field (optional, default 0 = OFF): strike cost in reward units for one strike of severity 1 (a trip costs the same again, a
# graze half); user, 2026-11-29: "even the real robot recovers - but the strike and trip has to be penalized"
STAGES = _parse(os.environ.get(
    "ACP_ZONE_STAGES", "0:0:0:0,0.01:0.005:-4:1,0.02:0.01:-4:2,0.03:0.015:-4:3,0.04:0.02:-4:4,0.06:0.03:-4:4,0.08:0.04:-4:4"))
START = int(os.environ.get("ACP_ZONE_STAGE", "0"))           # stage at the first start (later starts resume from zone_state.json)
AUTO = os.environ.get("ACP_ZONE_AUTO", "1") == "1"           # advance / hold / step back by the guards
STAGE_IT = int(os.environ.get("ACP_ZONE_STAGE_IT", "400"))   # minimum iterations in a stage before it is judged
WIN = int(os.environ.get("ACP_ZONE_WIN", "150"))             # iterations averaged for a guard reading
TOL_SUCC = float(os.environ.get("ACP_ZONE_TOL_SUCC", "0.02"))      # goal success may fall at most this much (absolute) per stage
TOL_STAIR = float(os.environ.get("ACP_ZONE_TOL_STAIR", "0.03"))    # stairs families' success (episode-weighted)
TOL_LVL = float(os.environ.get("ACP_ZONE_TOL_LVL", "0.3"))         # stairs families' mean curriculum level
TOL_STILL = float(os.environ.get("ACP_ZONE_TOL_STILL", "0.01"))    # share of goal steps standing still away from a station
WIN_MAX = 400                                                      # rows kept for readings (zone_ctrl.txt may ask for up to this)
CUM = 1.5                                                          # against the stage-0 baseline the tolerances are 1.5 x

# Strike perturbation (user, 2026-11-30: "The strike perturbation: this one works - I like them as they are able to produce real world
# bumps"; eval/strike_phys.py, docs/FINDINGS.md 2026-11-30): on a qualifying strike the struck foot is held by a viscous force
# -c v_foot (z <= 0: never lifts or pushes the foot on), capped at fmax, for T s, written to xfrc_applied every physics substep.
# Qualifying: the zones strike event (swing foot front, mostly horizontal force, not landing) at least 1.2 cm below the face top, the
# foot moving into the face (along the direction of travel) faster than 0.15 m/s and not descending (vz > -0.1 m/s); one per swing,
# 0.35 s refractory after a hold. Per strike: c U(400, 800) N s/m, fmax U(150, 300) N, T U(0.05, 0.30) s (was 200-400 N, 0.05-0.45 s before 2026-11-30 late); fires on PERT_P of
# qualifying strikes so both outcomes are seen. Faces: families in PERT_FAMS (beams, logs, boxes, blocks); stair risers only with
# PERT_RISER=1 (families with "stair" in the name, T at most 0.15 s), OFF.
# Release (ACP_STRIKE_RELEASE=1; user, 2026-11-30 late: "We should let go early if the force commanded by the robot is close to
# vertical, where in the real world it goes sliding along the face"): at every substep of a hold, the held foot's velocity is checked
# and the hold ends at once (force 0 that substep, refractory starts) when the foot moves mostly upward: v_z > PERT_REL_VZ (0.1 m/s)
# and within PERT_REL_DEG (30 deg) of vertical (v_z >= |v| cos 30), OR the robot's own push on the foot is mostly upward: the leg's
# actuator minus bias torques mapped to the foot through the leg Jacobian (robot_push, F = J^-T tau) has F_z > PERT_REL_F (40 N) within
# 30 deg of vertical (this path releases a foot the hold has brought nearly to rest: the hold is viscous, it slows but never locks).
# A foot pushing mostly horizontally into the face stays held. Same rule: bridge_run.py _StrikePert (SIM_STRIKE_RELEASE),
# eval/strike_phys.py (STRIKE_RELEASE); config/sim_realism.yaml training_release / deploy_sim_release.
# Approach terms (2026-11-30, user: "the failures should come as reward/penalty numbers from the code"): acp/approach_terms.py,
# computed here from the same privileged geometry, ON with ACP_APPROACH=1 (env.py adds them to the goal reward).
APPROACH_ON = os.environ.get("ACP_APPROACH", "0") == "1"
LT_WIN = 50                                                    # steps (1 s): the other foot crossed within this -> a trail-foot crossing
APP_FAM_COLS = ("near_steps", "speed_sum", "pace_sum", "over_v0", "over_050", "lead_n", "lead_gap", "lead_fbl", "trail_n", "trail_gap",
                "trail_fbl")
CLUTTER = os.environ.get("ACP_APPROACH_CLUTTER", "beam_fields,beam_pile,loose_debris,gauntlet,wedge_field,homes,street_front,tight_spots,blocks").split(",")
from acp import approach_terms as AT  # noqa: E402
from acp import next_terms as NT  # noqa: E402
from acp import overlift as OL  # noqa: E402   fix31ol: overlift penalty / metric (ACP_OVERLIFT, default off)
from acp import slab19 as SL  # noqa: E402   slab19: tracker quality terms (ACP_SLAB, default off)
from acp import pq3 as PQ3  # noqa: E402   (pqv3: crossing grades, stance band, swing clearance; default off)   (toe-only contact, capped obstacle reward, stairs-down terms; default off)
# POOL>
# ACP_POOL_QV2 (acp/pool.py, 2026-12-01): per-env, per-step parts of the reward-aligned walk quality, written into pq_step (N, PQ_COLS) for
# the planner recorder (Recorder.pool_step2). Columns (pool.PQ_ZONE_COLS): strike severity (strike sev + 0.5 x graze sev), trips (eval
# stumble rule), stumble part of each trip, descent landings, marginal descent landings, far / short / nosing landings, crossings, stance
# gap < 15 cm, face contact before lift-off, toe clearance < ACP_PQ_CLEAR, swing brushes. Off: pq_step stays None (no extra work).
PQ2 = os.environ.get("ACP_POOL_QV2", "0") == "1" or os.environ.get("ACP_POOL_QV2_LOG", "0") == "1"
PQ_CLEAR = float(os.environ.get("ACP_PQ_CLEAR", "0.03"))
GAIT_DPV = any(os.environ.get(k_, "0") == "1" for k_ in ("ACP_GAIT_STRIDE", "ACP_ARM_SWING", "ACP_PQ_SHORT"))   # gait2 (acp/gait.py)
PQ_COLS = 43                                 # + planned vs executed stance gap per crossing (13-16, logged only, not scored)
if os.environ.get("ACP_PQ_SHORT", "0") == "1":   # fix31g: 43 short level touchdowns, 44 level touchdowns (filled by acp/gait.py)
    PQ_COLS += 2
if os.environ.get("ACP_PQ_GSTYLE", "0") == "1":  # gait style: sum of scores, level-walking steps (the last two columns; acp/gait_style.py)
    PQ_COLS += 2
PQ_STAIR_FAMS = [x for x in os.environ.get("ACP_PQ_STAIR_FAMS", "stairs_up,stairs_down,ext_stairs,ext_real_stairs,ext_nosed_stairs").split(",") if x]
PQ_RETRY_D = float(os.environ.get("ACP_PQ_RETRY_D", "0.8"))   # m: an obstacle face this close ahead of the pelvis makes a stall a retry
PQ_PROBE = int(os.environ.get("ACP_POOL_PROBE_K", "0"))     # test only: keep this step's crossing quantities for pool.probe_step
# <POOL
PERT_ON = os.environ.get("ACP_STRIKE_PERT", "0") == "1"
PERT_P = float(os.environ.get("ACP_STRIKE_PERT_P", "0.4"))
PERT_STAGE = int(os.environ.get("ACP_STRIKE_PERT_STAGE", "0"))   # fires only from this zone stage on (no restart needed to switch on)
PERT_FAMS = os.environ.get("ACP_STRIKE_PERT_FAMS", "ext_single_beams,ext_beam_fields,ext_beam_pile,ext_log_corridors,logs,logs_sq,corridor,blocks,ext_blocks").split(",")
PERT_RISER = os.environ.get("ACP_STRIKE_PERT_RISER", "0") == "1"
# swing_brush charged only in these goal families (exact names, comma list; empty = every family, the desktop s4x4 behaviour).
# 2026-11-30 s3_all8 restart/logsq_brush: with the term on in every family, stair falls rose within 150 iterations (stairs_up
# 0.50 -> 0.75, ext_nosed_stairs 0.46 -> 0.67, ext_stairs 0.39 -> 0.56) while the 4x4 families held: a swing toe on a riser is
# charged like a beam brush, and a flight of brushed risers costs more than a fall (LEDGER row 33).
SB_FAMS = [x for x in os.environ.get("ACP_SWING_BRUSH_FAMS", "").split(",") if x]
# 2026-11-30 late (user-approved, real strikes docs/findings/real_20261130_s3all8_27000/strike_cmp_out.txt: real stops p90 0.25 s,
# tilt rise median ~4 / p90 ~9 / max 17 deg): fmax 200-400 -> 150-300 N, hold 0.05-0.45 -> 0.05-0.30 s; c and P unchanged.
PERT_C, PERT_F, PERT_T, PERT_T_RISER = (400.0, 800.0), (150.0, 300.0), (0.05, 0.30), 0.15
PERT_REFRACT = 0.35
PERT_RELEASE = os.environ.get("ACP_STRIKE_RELEASE", "0") == "1"
PERT_REL_DEG, PERT_REL_VZ, PERT_REL_F = 30.0, 0.1, 40.0


def up_slide(v, deg=PERT_REL_DEG, vz_min=PERT_REL_VZ):
    """(..., 3) foot velocities -> bool: moving mostly upward (v_z > vz_min and within deg of vertical): the foot slides up the face.
    The same test on a force (vz_min = PERT_REL_F) says the robot pushes the foot mostly upward."""
    vz = v[..., 2]
    return (vz > vz_min) & (vz >= v.norm(dim=-1) * math.cos(math.radians(deg)))


def robot_push(p_foot, anchor, axis, tau, lam=1e-5):
    """The force the leg's own actuators put through the foot (world frame), from the joint torques via the leg Jacobian.
    p_foot (..., 3) foot body origin; anchor / axis (..., J, 3) hinge anchors and unit axes of the J leg joints; tau (..., J) actuator
    minus bias (gravity, Coriolis) torques. Static balance M qacc = tau + J^T F_ext = 0 gives the push on the world F = J^-T tau (the
    6-D foot wrench; damped least squares for a straight knee); the force part is returned. With the foot held still this is what the
    robot commands: a push up the face shows here before the foot moves."""
    Jt = torch.cat((torch.cross(axis, p_foot.unsqueeze(-2) - anchor, dim=-1), axis), -1)          # (..., J, 6) = J^T
    A = Jt.transpose(-1, -2) @ Jt + lam * torch.eye(6, dtype=Jt.dtype, device=Jt.device)
    return torch.linalg.solve(A, (Jt.transpose(-1, -2) @ tau.unsqueeze(-1)))[..., :3, 0]


def leg_chain(m, body):
    """hinge joint ids from a foot body up to the floating base (MuJoCo model)"""
    js = []
    while body > 0:
        for j in range(int(m.body_jntadr[body]), int(m.body_jntadr[body] + m.body_jntnum[body])):
            if int(m.jnt_type[j]) == 3:
                js.append(j)
        body = int(m.body_parentid[body])
    return js

RISE, RISE_MAX = 0.04, 0.45
DS, N_LONG, N_SHORT = 0.01, 41, 31          # long ray 0-0.40 m (toe centre: metrics), short rays 0-0.30 m (toe corners, heel); 1 cm
BACK_DS, N_BACK = 0.04, 15                  # behind the toe 0.04-0.60 m: the tread length
FOOT_L = 0.22                               # foot collision box length (heel -0.072 to toe 0.148 in the ankle frame)
TOE_X, HEEL_X, HALF_Y, SOLE_Z = 0.148, -0.072, 0.065, -0.073
NEAR = (0.05, 0.10, 0.15)                   # metric: crossing swings that came this close to the edge
NB = 40                                     # histogram bins: toe-to-face 0-0.40 m by 1 cm; margin -0.10-0.30 m by 1 cm
COLS = ("goal_steps", "still_steps", "cross_toe", "near05", "near10", "near15", "margin_toe_sum", "cross_heel", "margin_heel_sum", "strikes",
        "lift_df_sum", "lift_df_n", "pen_swing_sum", "land_after_cross", "touch_near", "touch_in_band", "land_on_top",
        "fld_first_all", "fld_first_rise", "fld_last_all", "fld_last_rise",
        "grazes", "trips", "strike_sev_sum", "grade_clean", "grade_low", "grade_failed",
        "pert_fired", "strikes_nopert", "trips_pert", "trips_nopert")
STAGE_REF = ((0.01, 0.005), (0.08, 0.04))   # field sizes for the rising-share metric (first and last default stage)
INF = 9.0


class Zones:
    def __init__(self, env):
        self.env, dev, N = env, env.dev, env.N
        self.dev = dev
        self.stage = START
        self.SX, self.SZ, self.W, self.S = STAGES[START]
        self.pts = torch.tensor([[TOE_X, HALF_Y, SOLE_Z], [TOE_X, -HALF_Y, SOLE_Z], [HEEL_X, 0.0, SOLE_Z], [TOE_X, 0.0, SOLE_Z]], device=dev)
        self.line = torch.stack((torch.linspace(HEEL_X, TOE_X, 5), torch.zeros(5), torch.full((5,), SOLE_Z)), -1).to(dev)
        self.crossed = torch.zeros(N, 2, dtype=torch.bool, device=dev)     # the toe crossed a face during this swing
        self.base_h = torch.zeros(N, 2, device=dev)                         # ground the toe left at that crossing
        self.s_long = torch.arange(N_LONG, device=dev).float() * DS
        self.s_short = torch.arange(N_SHORT, device=dev).float() * DS
        self.s_back = (torch.arange(N_BACK, device=dev).float() + 1) * BACK_DS
        self.arm = torch.zeros(N, 2, 2, dtype=torch.bool, device=dev)   # toe centre / heel saw a face ahead (crossing detection)
        self.arm_base = torch.zeros(N, 2, 2, device=dev)               # ground under the point then
        self.arm_top = torch.zeros(N, 2, 2, device=dev)                # that face's top
        self.arm_line = torch.zeros(N, 2, 2, device=dev)               # the face's position along the direction of travel
        self.edge_min = torch.full((N, 2), INF, device=dev)        # closest approach of the foot to an edge in the current swing
        self.face_stance = torch.zeros(N, 2, dtype=torch.bool, device=dev)   # approach: the foot touched a face in stance since its last crossing
        self.app_raw = None                                         # approach: per-env raw terms of this step (dict of (N,) tensors)
        self.app_fam = None                                         # approach per family (F, APP_FAM_COLS): pace near faces, lead / trail
        self.app_counts = torch.zeros(15 if PQ3.STAIR_MASK else 13, device=dev)               # approach: crossings, stance gap < 15 cm, face contact before lift-off,
                                                                    # stall-eligible goal steps, stall steps, in-place steps, brushed swings,
                                                                    # descent (NT.DESC_ON): landings, far (heel gap > 9 cm or heel off the
                                                                    # tread), support < S_MIN, nosing-contact swings, heel gap sum, support sum
        # next_terms state: capped obstacle reward (held-back liftoff / clearance per foot, toe-tip face contact since lift-off);
        # descent (tread level the foot left, swing latch, nosing contact this swing)
        self.cap_pend = torch.zeros(N, 2, 2, device=dev); self.cap_hit = torch.zeros(N, 2, 2, dtype=torch.bool, device=dev)
        self.d_lift_h = torch.zeros(N, 2, device=dev); self.d_sw = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.d_nflag = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.d_cnt = torch.zeros(N, 2, dtype=torch.long, device=dev)          # control steps in contact since the touchdown (settle)
        self.s_desc = torch.arange(41, device=dev).float() * 0.01            # descent rays 0-0.40 m from the sole's mid point
        self.fam_desc = None
        # swing brush (AT.swing_brush_step): swing latch (lift-off -> loaded still foothold), held-back charge, episode age, brushed
        # this swing, ground the foot lifted from
        self.sb_sw = torch.zeros(N, 2, dtype=torch.bool, device=dev); self.sb_flag = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.sb_pend = torch.zeros(N, 2, device=dev); self.sb_age = torch.zeros(N, 2, device=dev); self.lift_h = torch.zeros(N, 2, device=dev)
        self.sb_ld = torch.zeros(N, 2, device=dev)                      # consecutive steps loaded + still (anywhere; top_now for the settle)
        self.sb_look = int(round(AT.LOOK_S / 0.02))
        self.s_nb = torch.tensor([-0.04, 0.0, 0.04], device=dev)       # sole-point neighbourhood along the direction of travel
        self.WIN = int(round(AT.WIN_S / 0.02))                      # stall / in-place window (control steps)
        self.ph = torch.zeros(N, self.WIN, 2, device=dev)           # pelvis xy ring buffer
        self.tdr = torch.zeros(N, self.WIN, device=dev)             # touchdowns per step ring buffer
        self.ph_ptr = 0; self.ph_n = torch.zeros(N, dtype=torch.long, device=dev)
        # reward per crossing by grade (user, 2026-11-30: see the reward of clean > bumped > stalled crossings over training): per env
        # the goal reward of the last ~1 s (decaying sum, 0.98 per step, win_r); at a graded crossing or a stall it goes to its class.
        # rg[class] = (reward sum, count) for CLEAN, BUMPED (struck / grazed / tripped, still crossed), STALLED (stood > 2 s with the
        # pelvis within 0.5 m before a face, no crossing); cluttered families left out.
        self.win_r = torch.zeros(N, device=dev); self.stall_t = torch.zeros(N, dtype=torch.long, device=dev)
        self.ev = torch.zeros(N, 3, dtype=torch.bool, device=dev); self.rg = torch.zeros(3, 2, device=dev)
        self.s_pelvis = torch.arange(26, device=dev).float() * 0.04 # approach: pelvis ray 0-1.0 m
        self.prev_fz = torch.zeros(N, 2, device=dev)               # ankle link height at the previous step (rising swing)
        self.desc = torch.zeros(N, 2, dtype=torch.bool, device=dev) # the swing's descent has begun (latched until the next lift-off)
        self.df_lift = torch.full((N, 2), INF, device=dev)
        self.df_lift_a = torch.full((N, 2), INF, device=dev)       # approach: toe-to-face at lift-off with the heel fallback
        self.prev_hit = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.sw_hit = torch.zeros(N, 2, dtype=torch.bool, device=dev)          # a strike / graze / trip since the foot's last graded crossing
        self.hit_age = torch.full((N, 2), 99, dtype=torch.long, device=dev)   # steps since the foot's last strike / graze event
        self.trip_t = torch.full((N,), 99, dtype=torch.long, device=dev)      # steps since the last strike (trip window)
        self.trip_v = torch.zeros(N, 2, device=dev)                            # pelvis velocity at that strike
        self.trip_c = torch.ones(N, device=dev)                                # pelvis up-axis z at that strike
        self.trip_p = torch.zeros(N, dtype=torch.bool, device=dev)             # that strike was perturbed
        # strike perturbation state (per world and foot)
        self.hold = torch.zeros(N, 2, device=dev)                              # s of hold left
        self.pfree = torch.zeros(N, 2, device=dev)                             # s of refractory left
        self.pswing = torch.zeros(N, 2, dtype=torch.bool, device=dev)          # this swing already had a qualifying strike
        self.pc = torch.zeros(N, 2, device=dev); self.pf = torch.zeros(N, 2, device=dev)
        self.prev_pxy = torch.zeros(N, 2, 2, device=dev)
        self.fam_ok = self.fam_riser = None
        if PERT_ON:
            import mujoco, warp as wp_
            m = env.m if hasattr(env, "m") else None
            self.fb = torch.tensor(env.foot_bids, device=dev)
            self.xpos_t = wp_.to_torch(env.dd.xpos); self.xfrc_t = wp_.to_torch(env.dd.xfrc_applied)
            self.pxp = self.xpos_t[:, self.fb].clone()
            if PERT_RELEASE:                           # leg joints of each foot, for the robot's own push (robot_push)
                mm = env.x2.model
                jl = [leg_chain(mm, int(b)) for b in env.foot_bids]
                self.leg_j = torch.tensor(jl, device=dev)
                self.leg_d = torch.tensor([[int(mm.jnt_dofadr[j]) for j in c] for c in jl], device=dev)
                self.xanc_t, self.xaxis_t = wp_.to_torch(env.dd.xanchor), wp_.to_torch(env.dd.xaxis)
                self.qfa_t, self.qfb_t = wp_.to_torch(env.dd.qfrc_actuator), wp_.to_torch(env.dd.qfrc_bias)
        self.since_cross = torch.full((N, 2), 99, dtype=torch.long, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)

    def set_stage(self, k):
        self.stage = k
        self.SX, self.SZ, self.W, self.S = STAGES[k]

    def reset(self, ids):
        self.edge_min[ids] = INF; self.desc[ids] = False; self.crossed[ids] = False; self.arm[ids] = False; self.df_lift[ids] = INF; self.df_lift_a[ids] = INF; self.prev_hit[ids] = False; self.sw_hit[ids] = False; self.hit_age[ids] = 99; self.trip_t[ids] = 99;
        self.hold[ids] = 0.0; self.pfree[ids] = 0.0; self.pswing[ids] = False; self.since_cross[ids] = 99; self.fresh[ids] = True
        self.face_stance[ids] = False
        # POOL>
        if getattr(self, "pq_rt", None) is not None:
            self.pq_rt[ids] = False
        if getattr(self, "pq_pl", None) is not None:
            self.pq_pl[ids] = INF; self.pq_dprev[ids] = INF
        if getattr(self, "pq_ex", None) is not None:
            self.pq_ex[ids] = INF
        if getattr(self, "pq_ext", None) is not None:
            self.pq_ext[ids] = INF
        for nm_ in ("pq_plt", "pq_tprev", "pq_pc", "pq_pcprev"):
            if getattr(self, nm_, None) is not None:
                getattr(self, nm_)[ids] = INF
        if getattr(self, "so_d", None) is not None:                   # fix31b: step-over progress latch per episode
            self.so_d[ids] = INF; self.so_dp[ids] = INF
        OL.reset(self, ids)                                             # fix31ol: swing latches per episode (no-op when off)
        if getattr(self, "m_age", None) is not None:                  # fix31m: true-size latches per episode
            self.m_age[ids] = 99; self.m_prev_hit[ids] = False; self.m_sw_hit[ids] = False; self.m_face_stance[ids] = False; self.m_trip_t[ids] = 99
        if getattr(self, "sl_up", None) is not None:                   # smpf r7: stair-landing latch per episode
            self.sl_up[ids] = -INF; self.sl_dn[ids] = INF; self.sl_xy[ids] = INF
            if getattr(self, "sl_lxy", None) is not None:             # fix31r: lift-off xy cleared at the episode reset
                self.sl_lxy[ids] = INF
        # <POOL
        self.sb_sw[ids] = False; self.sb_flag[ids] = False; self.sb_pend[ids] = 0.0; self.sb_age[ids] = 0.0; self.sb_ld[ids] = 0.0
        self.win_r[ids] = 0.0; self.stall_t[ids] = 0; self.ev[ids] = False
        self.ph_n[ids] = 0; self.tdr[ids] = 0.0
        self.cap_pend[ids] = 0.0; self.cap_hit[ids] = False; self.d_sw[ids] = False; self.d_nflag[ids] = False; self.d_cnt[ids] = 0

    def add_reward(self, r, gm, fam):
        """After the step's reward: window sums, and the windows that ended in a graded crossing or a stall go to rg."""
        if not APPROACH_ON:
            return
        self.win_r = torch.where(gm, 0.98 * self.win_r + r, self.win_r)   # reward of the last ~1 s (decay 0.98 per 20 ms step)
        if getattr(self, "fam_clutter", None) is not None:
            ok = gm & ~self.fam_clutter[fam.clamp(min=0, max=len(self.fam_clutter) - 1)]
        else:
            ok = gm
        e = self.ev & ok.unsqueeze(-1)
        self.rg[:, 0] += (e.float() * self.win_r.unsqueeze(-1)).sum(0); self.rg[:, 1] += e.float().sum(0)
        self.ev = torch.zeros_like(self.ev)

    def _ray(self, px, py, u, s, clip):
        B, P = px.shape
        wx = px[..., None] + u[:, 0, None, None] * s
        wy = py[..., None] + u[:, 1, None, None] * s
        return self._height(wx.reshape(B, -1), wy.reshape(B, -1), clip).view(B, P, len(s))

    def _height(self, wx, wy, clip):
        """Terrain.height with the course raster interpolated bilinearly, as the physics heightfield is (Terrain.height takes the
        nearest raster point, which the actor's scan keeps using; this is for the zone geometry only)."""
        T = self.env.terrain
        r = T.raster
        if getattr(T, "patch", None) is not None:                         # per-route seen maps (cfg "route_seen_maps"): same bilinear
            top = T.height(wx, wy, clip, with_raster=False)                 # interpolation over the clip's patch / the global raster
            P = T.patch
            fi, fj = (wx - P["x0"]) / P["res"], (wy - P["y0"]) / P["res"]
            i0, j0 = fi.floor().long(), fj.floor().long()
            ax, ay = fi - i0, fj - j0
            at = lambda i, j: T.cell(i, j, clip)
            h = (at(i0, j0) * (1 - ax) * (1 - ay) + at(i0 + 1, j0) * ax * (1 - ay) + at(i0, j0 + 1) * (1 - ax) * ay + at(i0 + 1, j0 + 1) * ax * ay)
            return torch.maximum(top, h)
        if r is None:
            return T.height(wx, wy, clip)
        T.raster = None
        try:
            top = T.height(wx, wy, clip)                                   # prop boxes and the floor
        finally:
            T.raster = r
        g = r["t"]; nx, ny = g.shape
        fi, fj = (wx - r["x0"]) / r["res"], (wy - r["y0"]) / r["res"]
        i0, j0 = fi.floor().long(), fj.floor().long()
        ax, ay = fi - i0, fj - j0
        def at(i, j):
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            return torch.where(ok, g[i.clamp(0, nx - 1), j.clamp(0, ny - 1)], torch.zeros_like(fi))
        h = (at(i0, j0) * (1 - ax) * (1 - ay) + at(i0 + 1, j0) * ax * (1 - ay) + at(i0, j0 + 1) * (1 - ax) * ay + at(i0 + 1, j0 + 1) * ax * ay)
        return torch.maximum(top, h)

    @staticmethod
    def _face(h, s):
        """First rise of RISE..RISE_MAX over h[..., 0] along the ray: distance (INF if none), top within 6 cm past it."""
        rise = h - h[..., :1]
        isf = (rise > RISE) & (rise < RISE_MAX)
        has = isf.any(-1)
        k = isf.float().argmax(-1)
        ds = float(s[1] - s[0])                               # the face lies between samples k-1 and k: take the midpoint
        df = torch.where(has, (s[k] - ds / 2).clamp(min=0.0), torch.full_like(k, INF, dtype=h.dtype))
        idx = torch.arange(h.shape[-1], device=h.device)
        win = (idx >= k[..., None]) & (idx <= k[..., None] + 3)
        top = torch.where(win, h, torch.full_like(h, -INF)).amax(-1)
        top = torch.where(has, top, h[..., 0])
        return df, top, has

    def _ray_f(self, px, py, d, s, clip):
        """Heights along per-foot directions: px, py (n, k), d (n, k, 2) unit, s (S,) -> (n, k, S)."""
        n, k = px.shape
        wx = px[..., None] + d[..., 0, None] * s
        wy = py[..., None] + d[..., 1, None] * s
        return self._height(wx.reshape(n, -1), wy.reshape(n, -1), clip).view(n, k, len(s))

    def _descent(self, gi, n, fam, clip, Rb, P, wp_, lw, h0_s, zs, lift, touch, N, contact):
        """Stairs-down terms (next_terms 4), stairs families only (NT.DESC_FAMS). Along each foot's own forward axis from the HEEL
        back point (the tread under the heel is the landing tread: preflight 2026-11-30, with the sole's mid point a foot standing on
        the upper tread's nosing with its forefoot overhanging read as a lower-tread landing): the first rise behind = the riser behind
        that tread (heel_gap), the first drop ahead = its nosing (support = rear foot on the tread)."""
        if self.fam_desc is None:
            fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
            self.fam_desc = torch.tensor([f_ in NT.DESC_FAMS for f_ in fams_] or [False], device=self.dev)
        fok = self.fam_desc[fam[gi].clamp(max=len(self.fam_desc) - 1)].unsqueeze(-1)            # (n, 1)
        fa = Rb[gi, :2, :2, 0]
        fa = fa / fa.norm(dim=-1, keepdim=True).clamp(min=1e-6)                                 # (n, 2, 2) foot forward, horizontal
        mx, my = wp_[..., 2, 0], wp_[..., 2, 1]                                                 # heel back sole point
        back = self._ray_f(mx, my, -fa, self.s_desc, clip)
        fwd = self._ray_f(mx, my, fa, self.s_desc, clip)
        heel_gap, support = NT.desc_geometry(back, fwd, self.s_desc, 0.0, self._face)
        h_mid = back[..., 0]                                                                    # ground under the heel
        self.d_lift_h[gi] = torch.where(lift, torch.maximum(h0_s[..., 2], h_mid), self.d_lift_h[gi])
        # the landing is judged once the foot has settled: SETTLE_D control steps in contact after the touchdown (preflight 2026-11-30:
        # at the first touch the heel was often still over the tread above - toe-first landings and nosing scrapes - heel gap median 0.5 cm)
        cnt = torch.where(touch, torch.ones_like(self.d_cnt[gi]), torch.where(contact & (self.d_cnt[gi] > 0), self.d_cnt[gi] + 1, torch.zeros_like(self.d_cnt[gi])))
        self.d_cnt[gi] = cnt.clamp(max=1000)
        dsc = (cnt == NT.SETTLE_D) & NT.is_descent(h_mid, self.d_lift_h[gi]) & fok
        land_r = torch.where(dsc, NT.desc_land(heel_gap), torch.zeros_like(heel_gap))
        sup_p = torch.where(dsc, NT.desc_support(support), torch.zeros_like(support))
        # nosing contact: heel / rear-sole force while the heel point straddles the edge of the tread being left (swing latch from
        # lift-off until a touchdown away from that nosing)
        hx, hy = wp_[..., 2, 0], wp_[..., 2, 1]
        hn = self._ray_f(hx - 0.04 * fa[..., 0], hy - 0.04 * fa[..., 1], fa, self.s_nb + 0.04, clip)   # (n, 2, 3): -4, 0, +4 cm
        at_n = NT.at_nosing(hn.amax(-1), hn.amin(-1), self.d_lift_h[gi], zs[..., 2])
        fh = torch.sqrt(self.env.F_part_z[gi, 2:4] ** 2 + self.env.F_part_xy[gi, 2:4] ** 2)
        in_sw = (self.d_sw[gi] | lift) & fok
        nose = NT.desc_nosing(fh, at_n & in_sw)
        self.d_nflag[gi] = torch.where(lift, nose > 0, self.d_nflag[gi] | (nose > 0))
        self.d_sw[gi] = in_sw & ~(touch & ~at_n)
        self.d_stash = (gi, dsc, heel_gap)                                                      # slab19D (acp/slab19.py): far landings
        for k_, v_ in (("desc_land", land_r.sum(-1)), ("desc_support", sup_p.sum(-1)), ("desc_nosing", nose.sum(-1))):
            full = torch.zeros(N, device=self.dev); full[gi] = v_; self.app_raw[k_] = full
        if getattr(self, "d_dbg", None) is not None:                                           # preflight diagnostics only
            self.d_dbg.append(torch.stack((heel_gap[dsc], support[dsc], fam[gi].unsqueeze(-1).expand(-1, 2)[dsc].float(),
                                           (self.d_lift_h[gi] - h_mid)[dsc]), -1).cpu())
            self.d_prof.append(torch.cat((back[dsc], fwd[dsc], zs[..., 2][dsc].unsqueeze(-1), lw[..., 2][dsc][:, :1] * 0 + lw[..., 0, 2][dsc].unsqueeze(-1),
                                          lw[..., 4, 2][dsc].unsqueeze(-1)), -1).cpu())   # profiles, heel sole z, heel line z, toe line z
        far = dsc & (land_r < math.exp(-1.0))
        # POOL>
        if PQ2:
            self._stair_pose(gi, n, fam, clip, Rb, P, touch, cnt, h_mid, N)
            sh_ = dsc & (support < NT.S_MIN); no_ = dsc & self.d_nflag[gi]
            self.pq_step[gi, 3] += dsc.float().sum(-1)
            self.pq_step[gi, 4] += (far | sh_ | no_).float().sum(-1)
            self.pq_step[gi, 5] += far.float().sum(-1); self.pq_step[gi, 6] += sh_.float().sum(-1); self.pq_step[gi, 7] += no_.float().sum(-1)
        # <POOL
        self.app_counts[7:13] += torch.stack((dsc.float().sum(), far.float().sum(), (dsc & (support < NT.S_MIN)).float().sum(),
                                              (dsc & self.d_nflag[gi]).float().sum(), (heel_gap.clamp(-0.2, 0.4) * dsc).sum(),
                                              (support.clamp(-0.2, 0.4) * dsc).sum()))

    # POOL>
    def _stair_pose(self, gi, n, fam, clip, Rb, P, touch, cnt, h_mid, N):
        """Where the foot sits on the tread at a settled stair landing (user 2026-12-01; logged only), executed and planned, along the walking
        direction u from the foot centre (mid of heel tip and toe tip): down = heel tip and toe tip to the nosing of the landing tread; up =
        heel tip to the tread's back edge and toe tip to the next riser face; foot yaw vs u (deg); tread run; unsafe: down = heel tip within
        3 cm of the nosing or past it, up = toe tip within 3 cm of the next riser or the heel tip off the back edge. Planned = the same from the planner's target for the
        foot one step before its touchdown (the foot's current yaw: the planner gives positions only). pq_step columns 21-42 (down, up):
        n, heel exec / plan, toe exec / plan (m), yaw (deg), run (m), unsafe exec / plan, narrow (run < 0.22 m) n, narrow unsafe exec.
        (User correction 2026-12-01: heel and toe margins kept separately - on narrow treads they carry different information.)"""
        if getattr(self, "fam_stair", None) is None:
            fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
            self.fam_stair = torch.tensor([f_ in PQ_STAIR_FAMS for f_ in fams_] or [False], device=self.dev)
        fok = self.fam_stair[fam[gi].clamp(max=len(self.fam_stair) - 1)].unsqueeze(-1)
        u = self.pq_u                                                                           # (n, 2) walking direction of this step
        uu = u[:, None, :].expand(n, 2, 2)
        off = torch.einsum("nfij,j->nfi", Rb[gi, :2], torch.tensor([(TOE_X + HEEL_X) / 2, 0.0, 0.0], device=self.dev))[..., :2]
        cen_x = P[gi, :2, :2] + off
        pw_ = getattr(self.env, "plan_w", None); pm_ = getattr(self.env, "plan_m", None)
        cen_p = (pw_[gi, :2, :2] + off) if pw_ is not None else torch.full_like(cen_x, INF)
        if getattr(self, "pq_pc", None) is None or self.pq_pc.shape[0] != N:
            self.pq_pc = torch.full((N, 2, 2), INF, device=self.dev); self.pq_pcprev = torch.full((N, 2, 2), INF, device=self.dev)
            self.pq_pcm = torch.zeros(N, 2, dtype=torch.bool, device=self.dev); self.pq_pcmprev = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)
        self.pq_pc[gi] = torch.where(touch.unsqueeze(-1), self.pq_pcprev[gi], self.pq_pc[gi]); self.pq_pcprev[gi] = cen_p
        self.pq_pcm[gi] = torch.where(touch, self.pq_pcmprev[gi], self.pq_pcm[gi])
        self.pq_pcmprev[gi] = pm_[gi, :2] if pm_ is not None else torch.zeros_like(touch)
        if PQ3.STAIR_LAND:                                             # smpf r7: stair-landing reward state (acp/pq3.py land_value / land_pay)
            if getattr(self, "sl_up", None) is None or self.sl_up.shape[0] != N:
                self.sl_up = torch.full((N,), -INF, device=self.dev); self.sl_dn = torch.full((N,), INF, device=self.dev)
                self.sl_xy = torch.full((N, 2, 2), INF, device=self.dev); self.sl_stats = torch.zeros(4, device=self.dev)
            self.sl_xy[gi] = torch.where(touch.unsqueeze(-1), P[gi, :2, :2], self.sl_xy[gi])
            if self.app_raw is not None:
                self.app_raw["stair_land"] = torch.zeros(N, device=self.dev)
        settle = (cnt == NT.SETTLE_D) & fok
        if not bool(settle.any()):
            return
        down = settle & NT.is_descent(h_mid, self.d_lift_h[gi])
        up = settle & (h_mid > self.d_lift_h[gi] + NT.DROP)
        fa = Rb[gi, :2, :2, 0]; fa = fa / fa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cy = (fa * uu).sum(-1).clamp(-1.0, 1.0)
        yaw = torch.rad2deg(torch.acos(cy))
        half = (TOE_X - HEEL_X) / 2
        for k0, (msk, isup) in enumerate(((down, False), (up, True))):
            if not bool(msk.any()):
                continue
            res = []
            for cen in (cen_x, self.pq_pc[gi]):
                cx, cy_ = cen[..., 0].clamp(-1e4, 1e4), cen[..., 1].clamp(-1e4, 1e4)
                fr = self._ray_f(cx, cy_, uu, self.s_desc, clip); bk = self._ray_f(cx, cy_, -uu, self.s_desc, clip)
                if isup:                                                   # tread: back edge (drop) behind, next riser (rise) ahead
                    d_f, _, h_f = self._face(fr, self.s_desc); d_b, _, h_b = self._face(-bk, self.s_desc)
                    heel = d_b - half * cy                                 # heel tip to the back edge (negative = hanging off)
                    toe = d_f - half * cy                                  # toe tip to the next riser face
                    uns = (toe < 0.03) | (heel < 0.0)
                    if PQ3.EV_ON:                                          # pqv3 fixed rule: sole support < 80 % or a hit in that swing
                        uns = heel < -(1.0 - PQ3.UP_SUPPORT) * (TOE_X - HEEL_X)
                        if cen is cen_x:
                            uns = uns | self.pq3_hit[gi]
                else:                                                      # tread: riser behind, nosing (drop) ahead
                    d_f, _, h_f = self._face(-fr, self.s_desc); d_b, _, h_b = self._face(bk, self.s_desc)
                    heel = d_f + half * cy                                 # heel tip to the nosing
                    toe = d_f - half * cy                                  # toe tip to the nosing (negative = overhang, allowed)
                    uns = heel < 0.03
                    if PQ3.EV_ON:                                          # pqv3 (user 2026-12-01): support < SUP_DOWN, heel rule or nosing contact
                        uns = PQ3.down_unsafe(heel, (TOE_X - HEEL_X) * cy, self.d_nflag[gi] if cen is cen_x else None)
                res.append((heel, toe, uns, h_f & h_b, d_f + d_b))
            (hx, tx, ux, vx, run), (hp, tp, up_, vp, _) = res
            if PQ3.STAIR_LAND and (isup or not PQ3.LAND_UP_ONLY):         # smpf r7: pay once per settled landing on a new tread (executed pose); fix31 B up-only
                okl = msk & vx
                L_ = TOE_X - HEEL_X
                sup_ = (1.0 + hx / L_) if isup else hx / (L_ * cy).clamp(min=1e-3)
                sup_ = torch.nan_to_num(sup_, nan=0.0).clamp(0.0, 1.0)
                hit_l = self.pq3_hit[gi] if isup else self.d_nflag[gi]
                still_ = (P[gi, :2, :2] - self.sl_xy[gi]).norm(dim=-1) < PQ3.LAND_STILL
                val_ = PQ3.land_value(sup_, hx, isup, hit_l) * still_
                if isup and getattr(self, "sl_lxy", None) is not None:     # fix31r: forward up-landings only (no pay for a back step up)
                    fwd_ = (((P[gi, :2, :2] - self.sl_lxy[gi]) * uu).sum(-1) > 0.05) & (self.sl_lxy[gi][..., 0] < INF)
                    val_ = val_ * fwd_
                    wp_e = self.env.data.goal_wp[clip, self.env.g_wp[gi].clamp(max=self.env.data.goal_wp.shape[1] - 1)]   # fix31r: target above
                    val_ = val_ * (wp_e[:, 2:3] > self.d_lift_h[gi] + NT.DROP).float()
                    pad_e = getattr(self.env, "pad", None)                    # fix31r: no stair_land on pad-driven envs
                    if pad_e is not None:
                        val_ = val_ * (~pad_e.mask[gi]).float().unsqueeze(-1)
                pay_, lat_ = PQ3.land_pay(val_, okl, h_mid, self.sl_up[gi] if isup else self.sl_dn[gi], isup)
                if isup:
                    self.sl_up[gi] = lat_
                else:
                    self.sl_dn[gi] = lat_
                if self.app_raw is not None:
                    self.app_raw["stair_land"][gi] += pay_ * PQ3.R_LAND
                self.sl_stats += torch.stack((okl.float().sum(), (okl & still_).float().sum(), (pay_ > 0).float().sum(), pay_.sum()))
            ok = msk & vx & vp & self.pq_pcm[gi] & (self.pq_pc[gi][..., 0] < INF)
            if PQ3.EV_ON:                                                  # pqv3: grade the settled landing (executed pose; plan not needed)
                okg = msk & vx
                self.pq3_g[gi] = torch.where(okg, torch.where(ux, 1, 2), self.pq3_g[gi])
                self.pq3_k[gi] = torch.where(okg, 2 if isup else 1, self.pq3_k[gi])
            nar = ok & (run < (TOE_X - HEEL_X))                              # narrow tread: run shorter than the foot (0.22 m)
            c0 = 21 + 11 * k0
            for c_, v_ in enumerate((ok.float(), hx.clamp(-0.4, 0.6) * ok, hp.clamp(-0.4, 0.6) * ok, tx.clamp(-0.4, 0.6) * ok, tp.clamp(-0.4, 0.6) * ok,
                                     yaw * ok, run.clamp(max=1.0) * ok, (ux & ok).float(), (up_ & ok).float(), nar.float(), (ux & nar).float())):
                self.pq_step[gi, c0 + c_] += v_.sum(-1)
    # <POOL

    def step(self, gm, p, R, Rb, P, c_now, c_prev, air, Fz, Fxy, wpt_dist, gxy, speed, fam, F, ep_step, goal_r, v=None):
        """Goal envs only. Rb, P: (N, 9, 3, 3) link rotations and (N, 9, 3) link origins (feet = 0, 1). Returns the per-env penalty
        (N,) in [0, 2], per-family sums (F, len(COLS)) and histograms (F, 3, NB)."""
        N = p.shape[0]
        gi = gm.nonzero().squeeze(-1)
        pen = torch.zeros(N, device=self.dev)
        # POOL>
        if PQ2:
            if getattr(self, "pq_step", None) is None or self.pq_step.shape[0] != N:
                self.pq_step = torch.zeros(N, PQ_COLS, device=self.dev)
            self.pq_step.zero_()
        if PQ3.EV_ON:                                                  # pqv3: this step's grade events per foot (acp/pq3.py)
            if getattr(self, "pq3_g", None) is None or self.pq3_g.shape[0] != N:
                self.pq3_g = torch.zeros(N, 2, dtype=torch.long, device=self.dev); self.pq3_k = torch.zeros_like(self.pq3_g)
                self.pq3_gap = torch.full((N, 2), INF, device=self.dev); self.pq3_clr = torch.zeros(N, 2, device=self.dev)
                self.pq3_stp = torch.zeros(N, 2, device=self.dev)
                self.pq3_bad = torch.zeros(N, 2, dtype=torch.bool, device=self.dev); self.pq3_hit = torch.zeros_like(self.pq3_bad)
                self.pq3_xd = torch.zeros_like(self.pq3_bad); self.pq3_cl = torch.zeros(N, 2, device=self.dev)
                self.pq3_gp = torch.full((N, 2), INF, device=self.dev); self.pq3_line = torch.zeros(N, 2, device=self.dev)
            self.pq3_g.zero_(); self.pq3_k.zero_(); self.pq3_gap.fill_(INF); self.pq3_clr.zero_(); self.pq3_stp.zero_()
        # <POOL
        zf = torch.zeros(F, len(COLS), device=self.dev)
        zh = torch.zeros(F, 4, NB, device=self.dev)
        if len(gi) == 0:
            return pen, zf, zh
        n = len(gi)
        clip = self.env.motion.clip_id[self.env.f[gi]]
        # direction of travel: to the waypoint; the pelvis heading near a station
        hd = torch.stack((R[gi, 0, 0], R[gi, 1, 0]), -1)
        hd = hd / hd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dist = wpt_dist[gi]
        u = torch.where((dist > 0.3).unsqueeze(-1), gxy[gi] / dist.clamp(min=1e-6).unsqueeze(-1), hd)
        self.pq_u = u                                                                        # POOL (PQ2): _stair_pose
        # sole points of both feet: (n, 2 feet, 4 points, 3) world: toe-L, toe-R, heel-C, toe-C
        wp_ = P[gi, :2, None, :] + torch.einsum("nfij,pj->nfpi", Rb[gi, :2], self.pts)
        x, y, z = wp_[..., 0].reshape(n, 8), wp_[..., 1].reshape(n, 8), wp_[..., 2].reshape(n, 8)
        sel_s = torch.tensor([0, 1, 2, 4, 5, 6], device=self.dev); sel_c = torch.tensor([3, 7], device=self.dev)
        hs = self._ray(x[:, sel_s], y[:, sel_s], u, self.s_short, clip)                    # (n, 6, 16)
        hl = self._ray(x[:, sel_c], y[:, sel_c], u, self.s_long, clip)                     # (n, 2, 21)
        hb = self._ray(x[:, sel_c], y[:, sel_c], -u, self.s_back, clip)                    # (n, 2, 15)
        df_s, top_s, _ = self._face(hs, self.s_short)
        df_c, top_c, has_c = self._face(hl, self.s_long)                                   # (n, 2)
        h0_c = hl[..., 0]
        brk = ((hb - h0_c[..., None]).abs() > RISE)
        run = torch.where(brk.any(-1), self.s_back[brk.float().argmax(-1)], torch.full_like(h0_c, 1.0))
        spare = ((df_c + run - FOOT_L) / 2).clamp(min=0.01)                               # room each side of a centred foot
        zs = z[:, sel_s].view(n, 2, 3); df_s = df_s.view(n, 2, 3); top_s = top_s.view(n, 2, 3); h0_s = hs[..., 0].view(n, 2, 3)
        zc = z[:, sel_c]
        dz_s = (zs - top_s).clamp(min=0.0)
        dft = torch.minimum(df_s[..., :2].amin(-1), df_c)                                  # toe (any toe point) to face
        contact = c_now[gi, :2]
        # approach terms: toe-to-face per foot with the heel fallback (2026-11-30 restart, user: "both feet charged / rewarded
        # symmetrically"): a toe pressed past the face line reads inf on its own rays (trail foot at -1 cm), the heel's ray still sees
        # the face; used only while the heel is on its floor (within 3 cm), so a foot standing on the top keeps dft
        heel_floor = ((zs[..., 2] - h0_s[..., 2]) < 0.03) & (df_s[..., 2] < INF)
        dft_a = AT.toe_face_distance(dft, df_s[..., 2], heel_floor) if APPROACH_ON else dft
        over = (h0_c - h0_s[..., 2]) > RISE                                                # toe over a top, heel behind its face
        lift = c_prev[gi, :2] & ~contact
        if os.environ.get("ACP_FIX_STAIR_LAND_FWD", "0") == "1":        # fix31r: lift-off xy per foot (stair_land forward rule)
            if getattr(self, "sl_lxy", None) is None or self.sl_lxy.shape[0] != N:
                self.sl_lxy = torch.full((N, 2, 2), INF, device=self.dev)
            self.sl_lxy[gi] = torch.where(lift.unsqueeze(-1), P[gi, :2, :2], self.sl_lxy[gi])
        # rising part of the swing (user, 2026-11-29: "on a swing foot only - only in the rising swing"): from lift-off until the foot's
        # vertical speed first drops below -0.1 m/s (the apex has passed; latched until the next lift-off, so a wobble near the apex or
        # sim noise does not switch it back on). The ankle link's height is differenced over one control step.
        fz = P[gi, :2, 2]
        vz = torch.where(self.fresh[gi].unsqueeze(-1), torch.zeros_like(fz), (fz - self.prev_fz[gi]) / 0.02)
        self.prev_fz[gi] = fz
        self.desc[gi] = torch.where(lift, torch.zeros_like(contact), self.desc[gi]) | (~contact & (vz < -0.1))
        rising = ~contact & ~self.desc[gi]

        def field(SX, SZ):
            sx = torch.minimum(torch.full_like(spare, SX), spare / 2)[..., None]
            g_app = torch.exp(-(dz_s / SZ) ** 2)                                           # approaching: 1 up to the top, then falls
            g_ovr = (zs < top_s - 0.01).float()                                            # landing on it: only points below the top
            return (torch.exp(-(df_s / sx) ** 2) * torch.where(over[..., None], g_ovr, g_app)).amax(-1) * (~contact).float()   # swing

        if self.SX > 0 and self.W != 0:
            sw = field(self.SX, self.SZ) * rising.float()                                  # rising swing only
            pen[gi] = sw.sum(-1)
        else:
            sw = torch.zeros(n, 2, device=self.dev)
        f1, f6 = field(*STAGE_REF[0]), field(*STAGE_REF[1])                                 # metric: field at the first / last size
        # ---- metrics (geometry only)
        touch = contact & ~c_prev[gi, :2] & (air[gi, :2] >= 5)
        fr = self.fresh[gi].unsqueeze(-1)
        edge = torch.sqrt(df_s.clamp(max=INF) ** 2 + dz_s ** 2).amin(-1)                    # closest point of the foot to the edge
        edge_c = torch.sqrt(df_c.clamp(max=INF) ** 2 + (zc - top_c).clamp(min=0.0) ** 2)
        edge = torch.minimum(edge, edge_c)
        em = torch.where(lift, torch.full_like(edge, INF), self.edge_min[gi])
        self.edge_min[gi] = torch.where(~contact, torch.minimum(em, edge), em)
        self.df_lift[gi] = torch.where(lift, torch.where(has_c, df_c, torch.full_like(df_c, INF)), self.df_lift[gi])
        self.df_lift_a[gi] = torch.where(lift, dft_a.clamp(max=INF), self.df_lift_a[gi])      # approach: lift-off distance, either foot
        h0 = torch.stack((h0_c, h0_s[..., 2]), -1)                                         # (n, 2 feet, toe / heel)
        # crossing of the face line (toe centre, heel): the point saw a face within 10 cm ahead (armed, remembering the ground it was
        # on and the face top) and is now above the face's mid height (the 40 mm raster's faces are 4 cm ramps in the physics)
        dfp = torch.stack((df_c, df_s[..., 2]), -1); topp = torch.stack((top_c, top_s[..., 2]), -1)
        arm, ab, at = self.arm[gi] & ~fr.unsqueeze(-1), self.arm_base[gi], self.arm_top[gi]
        half = ab + 0.5 * (at - ab)
        see = dfp < 0.10
        upd = see & ~(arm & (h0 > half))
        pc = torch.stack((x[:, sel_c], torch.stack((x[:, 2], x[:, 6]), -1)), -1) * u[:, 0, None, None] \
            + torch.stack((y[:, sel_c], torch.stack((y[:, 2], y[:, 6]), -1)), -1) * u[:, 1, None, None]   # toe centre / heel along u
        al = torch.where(upd, pc + dfp.clamp(max=1.0), self.arm_line[gi])                 # the face line along u
        ab = torch.where(upd, h0, ab); at = torch.where(upd, topp, at); arm = arm | see
        half = ab + 0.5 * (at - ab)
        cross = arm & ((h0 > half) | (pc > al + 0.02)) & (~contact).unsqueeze(-1) & (ep_step[gi] > 1)[:, None, None]   # or passed the line
        self.arm_line[gi] = al
        margin = torch.stack((zc, zs[..., 2]), -1) - at                                    # sole height over the face top at the line
        arm = arm & ~cross & ~((dfp > 0.20) & (h0 <= half))
        self.arm[gi], self.arm_base[gi], self.arm_top[gi] = arm, ab, at
        cr_t = cross[..., 0]
        self.base_h[gi] = torch.where(cr_t & ~self.crossed[gi], ab[..., 0], self.base_h[gi])
        self.crossed[gi] = torch.where(lift, False, self.crossed[gi]) | cr_t
        # landing after a crossing: on top of the obstacle when the highest ground under the sole's centre line is above the ground the
        # toe left (by RISE) and the sole rests on it (within 3 cm)
        lw = P[gi, :2, None, :] + torch.einsum("nfij,pj->nfpi", Rb[gi, :2], self.line)    # (n, 2, 5, 3)
        hline = self._height(lw[..., 0].reshape(n, 10), lw[..., 1].reshape(n, 10), clip).view(n, 2, 5).amax(-1)
        land = touch & self.crossed[gi]
        on_top = land & (hline > self.base_h[gi] + RISE) & ((lw[..., 2].amin(-1) - hline).abs() < 0.03)
        self.crossed[gi] = self.crossed[gi] & ~touch
        self.since_cross[gi] = torch.where(cross.any(-1), 0, (self.since_cross[gi] + 1).clamp(max=99))
        ol_c_ = OL.zones_step(self, gi, n, N, F, fam, clip, P, wp_, lw, u, contact, lift, fr) if OL.ON else None   # fix31ol: true-sole swing peak
        # STRIKE: the front of a foot that was in the air (toe corners / centre within 3 cm of a rising face, more than 1 cm below its
        # top) meets terrain with a mostly horizontal force (Table 3 stumbling test). GRAZE: the same force with a sole point at the top
        # edge (within 3 cm of the face, from 1 cm below to 2 cm above the top). Not events: a landing (vertical force dominates, or the
        # foot is in the descending part of its swing with the sole within 1.5 cm of the ground under it: toe meeting the next riser), standing on or pushing off a top (the foot was in contact). One event per onset, then 5
        # steps refractory. Severity = clip((F_xy - F_z) / 150 N, 0.2, 1).
        dfr = torch.cat((df_s[..., :2], df_c.unsqueeze(-1)), -1); zr = torch.cat((zs[..., :2], zc.unsqueeze(-1)), -1)
        tr_ = torch.cat((top_s[..., :2], top_c.unsqueeze(-1)), -1)
        front = ((dfr <= 0.03) & (zr < tr_ - 0.01)).any(-1)
        edge_pt = ((df_s <= 0.03) & (zs >= top_s - 0.01) & (zs <= top_s + 0.02)).any(-1)
        horiz = Fxy[gi, :2] > 1.1 * Fz[gi, :2] + 1.0
        airb = ~c_prev[gi, :2]
        landing = self.desc[gi] & ((zs - h0_s).amin(-1) < 0.015)                            # coming down, sole within 1.5 cm of its ground
        rf_ = bool(getattr(self.env, "ring_all", False))                 # fix31m: padded ring -> strike / graze onset on any ring touch
        if rf_:
            hit = horiz & airb & (front | edge_pt | (self.env.F_ring_xy[gi] > NT.F_FACE)) & ~landing
        else:
            hit = horiz & airb & (front | edge_pt) & ~landing
        age = self.hit_age[gi]
        ev = hit & ~self.prev_hit[gi] & (age >= 5)
        strike = ev & front
        graze = ev & ~front
        sev = ((Fxy[gi, :2] - Fz[gi, :2]) / 150.0).clamp(0.2, 1.0)
        self.hit_age[gi] = torch.where(ev, 0, (age + 1).clamp(max=99))
        # POOL>
        if PQ2:
            self.pq_step[gi, 0] += (strike.float() * sev).sum(-1) + 0.5 * (graze.float() * sev).sum(-1)
        # <POOL
        self.prev_hit[gi] = hit
        if rf_:                                                           # fix31m: TRUE-size events for the metrics (original rule)
            if getattr(self, "m_age", None) is None or self.m_age.shape[0] != N:
                self.m_age = torch.full((N, 2), 99, dtype=torch.long, device=self.dev); self.m_prev_hit = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)
                self.m_sw_hit = torch.zeros_like(self.m_prev_hit); self.m_face_stance = torch.zeros_like(self.m_prev_hit)
                self.m_trip_t = torch.full((N,), 99, dtype=torch.long, device=self.dev); self.m_trip_v = torch.zeros(N, 2, device=self.dev)
                self.m_trip_c = torch.ones(N, device=self.dev)
                self.ring_pad_stats = torch.zeros(6, device=self.dev); self.m_counts = torch.zeros(3, device=self.dev)
            E_ = self.env
            FxyT = Fxy[gi, :2] - E_.F_ring_xy[gi] + E_.F_true_xy[gi]
            FzT = Fz[gi, :2] - E_.F_ring_z[gi] + E_.F_true_z[gi]
            hitT = (FxyT > 1.1 * FzT + 1.0) & airb & (front | edge_pt) & ~landing
            evT = hitT & ~self.m_prev_hit[gi] & (self.m_age[gi] >= 5)
            strikeT, grazeT = evT & front, evT & ~front
            sevT = ((FxyT - FzT) / 150.0).clamp(0.2, 1.0)
            self.m_age[gi] = torch.where(evT, 0, (self.m_age[gi] + 1).clamp(max=99)); self.m_prev_hit[gi] = hitT
        near = (df_s.amin(-1) < 0.15) | (df_c < 0.15) | (self.since_cross[gi] < 10)
        # ---- strike perturbation (ACP_STRIKE_PERT)
        pxy = P[gi, :2, :2]
        vxy = torch.where(fr.unsqueeze(-1), torch.zeros_like(pxy), (pxy - self.prev_pxy[gi]) / 0.02)
        self.prev_pxy[gi] = pxy
        fired = torch.zeros(n, 2, dtype=torch.bool, device=self.dev)
        if PERT_ON:
            if self.fam_ok is None:
                fams = list(self.env.data.goal_families)
                self.fam_ok = torch.tensor([f in PERT_FAMS for f in fams], device=self.dev)
                self.fam_riser = torch.tensor([PERT_RISER and "stair" in f for f in fams], device=self.dev)
            into = (vxy * u[:, None, :]).sum(-1)
            low = ((dfr <= 0.03) & (zr < tr_ - 0.012)).any(-1)
            fg_ = fam[gi]
            okf = (self.fam_ok[fg_] | self.fam_riser[fg_]).unsqueeze(-1)
            self.pswing[gi] = torch.where(lift, torch.zeros_like(contact), self.pswing[gi])
            qual = strike & low & (into > 0.15) & (vz > -0.1) & ~self.pswing[gi] & (self.pfree[gi] <= 0) & (self.hold[gi] <= 0) & okf
            qual = qual & (self.stage >= PERT_STAGE)
            self.pswing[gi] = self.pswing[gi] | qual
            g = self.env.gen
            fired = qual & (torch.rand(n, 2, device=self.dev, generator=g) < PERT_P * NT.FT_R)   # FT: x1 unless ACP_FT_RAMP
            T = PERT_T[0] + (PERT_T[1] - PERT_T[0]) * torch.rand(n, 2, device=self.dev, generator=g)
            T = torch.where(self.fam_riser[fg_].unsqueeze(-1), T.clamp(max=PERT_T_RISER), T)
            cc = PERT_C[0] + (PERT_C[1] - PERT_C[0]) * torch.rand(n, 2, device=self.dev, generator=g)
            ff = PERT_F[0] + (PERT_F[1] - PERT_F[0]) * torch.rand(n, 2, device=self.dev, generator=g)
            h_old = self.hold[gi]
            h_new = torch.where(fired, T, (h_old - 0.02).clamp(min=0.0))
            ended = (h_old > 0) & (h_new <= 0)
            self.pfree[gi] = torch.where(ended, torch.full_like(h_new, PERT_REFRACT), (self.pfree[gi] - 0.02).clamp(min=0.0))
            self.hold[gi] = h_new
            self.pc[gi] = torch.where(fired, cc, self.pc[gi]); self.pf[gi] = torch.where(fired, ff, self.pf[gi])
        # TRIP: within 0.3 s of a strike the pelvis velocity changes by >= 0.3 m/s or its tilt by >= 5 degrees (the eval's stumble rule)
        trip = torch.zeros(n, dtype=torch.bool, device=self.dev)
        tripT = torch.zeros(n, dtype=torch.bool, device=self.dev)        # fix31m: true-size trip (metrics; rf_ only)
        if v is not None:
            vg, cz = v[gi, :2].to(self.trip_v.dtype), R[gi, 2, 2].to(self.trip_c.dtype)
            any_s = (strike | graze).any(-1) if rf_ else strike.any(-1)     # fix31m: a padded heel / side touch can start a trip
            tt = torch.where(any_s, 0, (self.trip_t[gi] + 1).clamp(max=99))
            tv = torch.where(any_s.unsqueeze(-1), vg, self.trip_v[gi]); tc = torch.where(any_s, cz, self.trip_c[gi])
            self.trip_p[gi] = torch.where(any_s, fired.any(-1), self.trip_p[gi])
            dtilt = (torch.acos(cz.clamp(-1, 1)) - torch.acos(tc.clamp(-1, 1))).abs()
            trip = (tt > 0) & (tt <= 15) & (((vg - tv).norm(dim=-1) >= 0.3) | (dtilt >= 0.0873))
            ka = getattr(self.env, "kick_age", None)                                       # a training push in the window: not a trip
            if ka is not None:                                                             # (as the eval leaves pushes out)
                trip = trip & ~(ka[gi] <= tt)
            # POOL>
            if PQ2:                                                                        # trip + stumble part (0 at the rule, 1 at twice it)
                stp = torch.maximum((vg - tv).norm(dim=-1) / 0.3, dtilt / 0.0873)
                self.pq_step[gi, 1] += trip.float()
                self.pq_step[gi, 2] += trip.float() * (stp - 1.0).clamp(0.0, 1.0)
            # <POOL
            tt = torch.where(trip, torch.full_like(tt, 99), tt)                                # one trip per strike
            self.trip_t[gi], self.trip_v[gi], self.trip_c[gi] = tt, tv, tc
            if rf_:                                                       # fix31m: the same trip rule seeded by TRUE strikes
                aT_ = strikeT.any(-1)
                ttT = torch.where(aT_, 0, (self.m_trip_t[gi] + 1).clamp(max=99))
                tvT = torch.where(aT_.unsqueeze(-1), vg.to(self.m_trip_v.dtype), self.m_trip_v[gi]); tcT = torch.where(aT_, cz.to(self.m_trip_c.dtype), self.m_trip_c[gi])
                dtT = (torch.acos(cz.clamp(-1, 1)) - torch.acos(tcT.clamp(-1, 1))).abs()
                tripT = (ttT > 0) & (ttT <= 15) & (((vg - tvT).norm(dim=-1) >= 0.3) | (dtT >= 0.0873))
                if ka is not None:
                    tripT = tripT & ~(ka[gi] <= ttT)
                ttT = torch.where(tripT, torch.full_like(ttT, 99), ttT)
                self.m_trip_t[gi], self.m_trip_v[gi], self.m_trip_c[gi] = ttT, tvT, tcT
        # crossing grades (user, 2026-11-29): clean crossing / low quality crossing (struck, grazed or tripped but got over) / failed
        # (fell or did not get over: end(), below). Graded at the touchdown that ends a swing in which the toe crossed a face.
        # a foot's strike / graze (or a trip) stays pending until that foot's next crossing is graded: a foot that hits the face,
        # steps back and then gets over makes that crossing low quality
        hs = self.sw_hit[gi] | ev | trip.unsqueeze(-1)
        land_g = land                                                                        # touch & crossed (before the clear above)
        g_clean, g_low = land_g & ~hs, land_g & hs
        self.sw_hit[gi] = hs & ~land_g
        if rf_:                                                           # fix31m: true-size crossing grade latch (metrics) + counts
            hsT = self.m_sw_hit[gi] | evT | tripT.unsqueeze(-1)
            g_cleanT, g_lowT = land_g & ~hsT, land_g & hsT
            self.m_sw_hit[gi] = hsT & ~land_g
            self.ring_pad_stats += torch.stack((strike.float().sum(), graze.float().sum(), trip.float().sum(),
                                                strikeT.float().sum(), grazeT.float().sum(), tripT.float().sum()))
        if self.S > 0:
            pen_s = (strike.float() * sev).sum(-1) + 0.5 * (graze.float() * sev).sum(-1) + trip.float()
            self.strike_pen = torch.zeros(N, device=self.dev); self.strike_pen[gi] = pen_s
        else:
            self.strike_pen = None
        if SL.ON:                                                      # slab19 (ACP_SLAB): this step's geometry for acp/slab19.py
            SL.zones_hook(self, gi, N, dict(strike=strike, graze=graze, strikeT=strikeT if rf_ else strike, grazeT=grazeT if rf_ else graze,
                                            trip=trip, cross=cross[..., 0], margin=margin[..., 0], at=at[..., 0], ab=ab[..., 0], dft=dft,
                                            zs=zs, zc=zc, df_s=df_s, top_s=top_s, h0_s=h0_s, df_c=df_c, top_c=top_c, h0_c=h0_c,
                                            contact=contact, lift=lift, touch=touch, land=land, u=u, wp=wp_))
        if APPROACH_ON:
            # (1) stance_near_face: a foot on the floor whose toe front is within 15 cm of a face ahead (dft = toe to face; inf on a top)
            st_ = AT.stance_near_face(dft_a, contact)
            # (2) face_contact_any_phase: the foot's front against a face (toe point within 3 cm of it, below its top) with a horizontal
            # force over 20 N, in any phase; scaled by that force
            front_any = ((dfr <= 0.03) & (zr < tr_ - 0.01)).any(-1) | ((dft_a <= 0.03) & (zc < top_s[..., 2] - 0.01))   # + heel fallback
            # ACP_TOE_ONLY: the force on the toe-tip spheres only (heel / rear-sole contacts are never charged; NT.face_force)
            f_toe = self.env.F_part_xy[gi, :2] if NT.TOE_ONLY else Fxy[gi, :2]
            fforce = NT.face_force(front_any, Fxy[gi, :2], f_toe, NT.TOE_ONLY)
            if getattr(self.env, "ring_all", False):                    # fix31r: any ring sphere's horizontal force over 20 N
                frx_ = self.env.F_ring_xy[gi]
                fforce = torch.where(frx_ > NT.F_FACE, frx_, torch.zeros_like(frx_))
            fc_ = AT.face_contact_any_phase(fforce)
            # (3) planned_near_face: the planner's planned landing for each foot, on the floor within 15 cm in front of a face
            pl_ = torch.zeros(n, 2, device=self.dev)
            dpl_q = torch.full((n, 2), INF, device=self.dev)               # POOL (PQ2): no plan -> INF
            dpt_q = torch.full((n, 2), INF, device=self.dev)
            pw = getattr(self.env, "plan_w", None); pm = getattr(self.env, "plan_m", None)
            if pw is not None and pm is not None:
                tx, ty = pw[gi, :2, 0], pw[gi, :2, 1]
                hp = self._ray(tx, ty, u, self.s_short, clip)
                dpl, _, hasp = self._face(hp, self.s_short)
                pl_ = AT.planned_near_face(dpl, pm[gi, :2] & hasp)
                if PQ2:                                                     # POOL: planned landing's distance to the face ahead
                    dpl_q = torch.where(pm[gi, :2] & hasp, dpl, torch.full_like(dpl, INF))
                    # planned TOE (user 2026-12-01 "planned and actual both as toe-to-face"): the toe points (corners + centre, as the
                    # executed dft) placed at the planned target with the foot's current yaw (the planner gives positions only), same ray
                    tpw = pw[gi, :2, None, :] + torch.einsum("nfij,pj->nfpi", Rb[gi, :2], self.pts[[0, 1, 3]])
                    dpt, _, hast = self._face(self._ray(tpw[..., 0].reshape(n, 6), tpw[..., 1].reshape(n, 6), u, self.s_short, clip), self.s_short)
                    dpt_q = torch.where(hast, dpt, torch.full_like(dpt, INF)).view(n, 2, 3).amin(-1)
                    dpt_q = torch.where(pm[gi, :2], dpt_q, torch.full_like(dpt_q, INF))
            # (4) liftoff_distance and (5) clearance: per crossing (toe crossing event): where the swing left the floor; sole over the top
            ct_ = cross[..., 0]
            lf_ = torch.where(ct_ & (self.df_lift_a[gi] < INF), AT.liftoff_distance(self.df_lift_a[gi].clamp(max=1.0)), torch.zeros_like(dft))
            if PQ3.STAIR_MASK:                                              # fix31 B: no stance / plan / lift-off shaping on stair risers
                if getattr(self, "fam_stairB", None) is None:
                    fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
                    self.fam_stairB = torch.tensor([f_ in PQ_STAIR_FAMS for f_ in fams_] or [False], device=self.dev)
                smB_ = self.fam_stairB[fam[gi].clamp(max=len(self.fam_stairB) - 1)].unsqueeze(-1)       # (n, 1)
                st_ = torch.where(smB_, torch.zeros_like(st_), st_)
                pl_ = torch.where(smB_, torch.zeros_like(pl_), pl_)
                lf_ = torch.where(smB_, torch.zeros_like(lf_), lf_)
            cl_ = torch.where(ct_, 0.5 * AT.clearance(margin[..., 0]), torch.zeros_like(dft)) + torch.where(cross[..., 1], 0.5 * AT.clearance(margin[..., 1]), torch.zeros_like(dft))
            if NT.CAP_ON:                       # (next_terms 2) held back until the foot is past (heel crossing / touchdown), paid only
                rel_ = (cross[..., 1] | touch).unsqueeze(-1).expand(-1, -1, 2)     # if no toe-tip face contact since lift-off
                paid_, self.cap_pend[gi], self.cap_hit[gi] = NT.cap_step(self.cap_pend[gi], self.cap_hit[gi], torch.stack((lf_, cl_), -1),
                                                                         (fforce > 0).unsqueeze(-1).expand(-1, -1, 2), rel_,
                                                                         lift.unsqueeze(-1).expand(-1, -1, 2))
                lf_, cl_ = paid_[..., 0], paid_[..., 1]
            # (6) pace_near_obstacle: pelvis speed over AT.V0 (0.40 m/s, full at 0.60) within 1 m before a face
            hpv = self._ray(p[gi, 0:1], p[gi, 1:2], u, self.s_pelvis, clip)
            dpv, _, _ = self._face(hpv, self.s_pelvis)
            pc_ = AT.pace_near_obstacle(speed[gi], dpv[:, 0])
            if GAIT_DPV:                                                  # gait2: face-ahead distance per env for acp/gait.py (INF = none)
                if getattr(self, 'gait_dpv', None) is None or self.gait_dpv.shape[0] != p.shape[0]:
                    self.gait_dpv = torch.full((p.shape[0],), INF, device=p.device)
                self.gait_dpv.fill_(INF)
                self.gait_dpv[gi] = dpv[:, 0]
                if getattr(self, 'gait_hpv', None) is None or self.gait_hpv.shape[0] != p.shape[0]:   # gait2 ramps: ray heights
                    self.gait_hpv = torch.zeros(p.shape[0], hpv.shape[-1], device=p.device)
                self.gait_hpv.zero_()
                self.gait_hpv[gi] = hpv.reshape(len(gi), -1)[:, :hpv.shape[-1]]
            # (7) stall / (8) in-place stepping over the last 2 s (AT.stall_inplace): pelvis progress along the current waypoint direction
            pxy = p[gi, :2]; k_ptr = self.ph_ptr
            prog = ((pxy - self.ph[gi, k_ptr]) * u).sum(-1)
            tdn = touch.float().sum(-1)
            tds = self.tdr[gi].sum(-1) - self.tdr[gi, k_ptr] + tdn
            self.ph[gi, k_ptr] = pxy; self.tdr[gi, k_ptr] = tdn
            self.ph_ptr = (k_ptr + 1) % self.WIN
            self.ph_n[gi] = (self.ph_n[gi] + 1).clamp(max=10 ** 6)
            elig = (self.ph_n[gi] > self.WIN) & ((hd * u).sum(-1) > AT.COS_FWD) & (dist > goal_r)
            gs_ = getattr(self.env, "g_succ", None)                 # route finished (paper success latch): nothing left to walk to
            if gs_ is not None:
                elig = elig & ~gs_[gi]
            stl_, inp_ = AT.stall_inplace(prog, tds, elig, dist, goal_r)
            # POOL>
            if PQ2:                                                        # retries (user 2026-12-01: "it just keeps tripping back and trying
                # to recover"): onsets of a stall / in-place / backward window (the stall_inplace rule: 2 s without forward progress along
                # the waypoint direction, facing it, not at the station) with an obstacle face within PQ_RETRY_D of the pelvis ahead; one
                # per onset (per walk count, not per step); pad-driven envs (commanded side / back steps, stops) are left out
                pad_ = getattr(self.env, "pad", None)
                padm = pad_.mask[gi] if pad_ is not None else torch.zeros_like(elig)
                rt_on = ((stl_ + inp_) > 0.5) & (dpv[:, 0] < PQ_RETRY_D) & ~padm
                if getattr(self, "pq_rt", None) is None or self.pq_rt.shape[0] != N:
                    self.pq_rt = torch.zeros(N, dtype=torch.bool, device=self.dev)
                self.pq_step[gi, 17] += (rt_on & ~self.pq_rt[gi]).float()
                self.pq_rt[gi] = rt_on
            # <POOL
            self.app_counts[3:6] += torch.stack((elig.float().sum(), stl_.sum(), inp_.sum()))   # rates weighted by the near-goal scale
            self.app_raw = {}
            for k_, v_ in (("stance_near_face", st_.sum(-1)), ("face_contact_any_phase", fc_.sum(-1)), ("planned_near_face", pl_.sum(-1)),
                           ("liftoff_distance", lf_.sum(-1)), ("clearance", cl_.sum(-1)), ("pace_near_obstacle", pc_),
                           ("stall", stl_), ("in_place", inp_)):
                full = torch.zeros(N, device=self.dev); full[gi] = v_; self.app_raw[k_] = full
            if PQ3.TOP_PEN:                                                 # fix31 A: filled at the top-landing grade below
                self.app_raw["top_edge"] = torch.zeros(N, device=self.dev)
            if PQ3.SO_ON:                                                   # fix31b: filled at the crossing grade below
                self.app_raw["step_over"] = torch.zeros(N, device=self.dev)
            if ol_c_ is not None and "overlift" in AT.TERMS:              # fix31ol: overlift event (cost units; G weight -W / dt)
                self.app_raw["overlift"] = torch.zeros(N, device=self.dev); self.app_raw["overlift"][gi] = ol_c_
            # constraint rates for the multipliers: per crossing, stance gap < 15 cm and face contact in stance before its lift-off
            fsn = self.face_stance[gi] | (contact & (fforce > 0))
            fsn_q = fsn                                                    # POOL: kept for pq_step (face_stance is cleared below)
            if rf_:                                                       # fix31m: TRUE toe on the face before lift-off (metrics)
                f_toeT = (self.env.F_part_xy[gi, :2] - self.env.F_ring_toe_xy[gi] + self.env.F_true_toe_xy[gi]) if NT.TOE_ONLY else FxyT
                fforceT = NT.face_force(front_any, FxyT, f_toeT, NT.TOE_ONLY)
                fsnT = self.m_face_stance[gi] | (contact & (fforceT > 0))
            # the rates that drive the multipliers leave out cluttered families (user, 2026-11-30: "these new metrics can be terrible in
            # fields with several obstacles scattered around"): ACP_APPROACH_CLUTTER, family-name substrings
            if getattr(self, "fam_clutter", None) is None:
                fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
                self.fam_clutter = torch.tensor([any(c_ in f_ for c_ in CLUTTER) for f_ in fams_] or [False], device=self.dev)
            cnt_ = ct_ & ~self.fam_clutter[fam[gi].clamp(max=len(self.fam_clutter) - 1)].unsqueeze(-1)
            self.app_counts[:3] += torch.stack((cnt_.float().sum(), (cnt_ & (self.df_lift_a[gi] < AT.D_STANCE)).float().sum(), (cnt_ & fsn).float().sum()))
            if rf_:                                                       # fix31m: true / padded toe-on-face crossings (logged)
                self.m_counts += torch.stack(((cnt_ & fsnT).float().sum(), (cnt_ & fsn).float().sum(), cnt_.float().sum()))
            if PQ3.STAIR_MASK:                                              # fix31 B: stance-gap rate over non-stair crossings (train.py)
                cB_ = cnt_ & ~smB_
                self.app_counts[13:15] += torch.stack((cB_.float().sum(), (cB_ & (self.df_lift_a[gi] < AT.D_STANCE)).float().sum()))
            # per-family approach pace and lead / trail rates (2026-11-30 restart/pace; train.py logs approach/*/<family>). Lead / trail:
            # a crossing is the trail foot's when the other foot crossed (toe or heel) within the last LT_WIN steps (1 s; consecutive
            # beams are > 1.2 m apart = > 2.4 s at 0.5 m/s), the lead's otherwise; both in the same step: the right foot is the trail.
            if self.app_fam is None or self.app_fam.shape[0] != F:
                self.app_fam = torch.zeros(F, len(APP_FAM_COLS), device=self.dev)
            led, trl = AT.lead_trail(ct_, self.since_cross[gi].flip(-1), LT_WIN)
            gap_ = self.df_lift_a[gi] < 0.15
            nr_ = (dpv[:, 0] >= 0) & (dpv[:, 0] <= AT.R_PACE)
            sp_ = speed[gi]
            acols = torch.stack((nr_.float(), sp_ * nr_, pc_, (nr_ & (sp_ > AT.V0)).float(), (nr_ & (sp_ > 0.5)).float(),
                                 led.float().sum(-1), (led & gap_).float().sum(-1), (led & (fsnT if rf_ else fsn)).float().sum(-1),
                                 trl.float().sum(-1), (trl & gap_).float().sum(-1), (trl & (fsnT if rf_ else fsn)).float().sum(-1)), -1)
            self.app_fam.index_add_(0, fam[gi], acols)
            self.face_stance[gi] = fsn & ~ct_
            if rf_:
                self.m_face_stance[gi] = fsnT & ~ct_                   # fix31m
            # (9) swing_brush: a foot-obstacle contact during swing that does not become a loaded foothold on the top within 0.1 s
            # (AT.swing_brush_step). Obstacle = ground within 4 cm (along u) of a sole point higher than the ground the foot lifted
            # from by RISE; contact = any force on the foot (> 5 N, horizontal included: a far-face scrape has ~no vertical force).
            h0m = h0.amin(-1)
            lift_sb = lift & ~self.sb_sw[gi]                               # a lift-off from a foothold (not the end of a brush)
            self.lift_h[gi] = torch.where(lift_sb | fr, h0m, self.lift_h[gi])
            hn = self._ray(x - 0.04 * u[:, 0:1], y - 0.04 * u[:, 1:2], u, self.s_nb + 0.04, clip).amax(-1).view(n, 2, 4).amax(-1)
            obst = (hn - self.lift_h[gi]) > RISE
            ftot = torch.sqrt(Fz[gi, :2] ** 2 + Fxy[gi, :2] ** 2)
            touch_any = ftot > 5.0
            spd = vxy.norm(dim=-1)
            still_ = (spd <= AT.V_SB) & (vz > -AT.VZ_SB)
            loaded = touch_any & (Fz[gi, :2] >= AT.F_LOAD) & still_
            top_now = (hline > self.lift_h[gi] + RISE) & ((lw[..., 2].amin(-1) - hline).abs() < 0.03)
            sw_ = (self.sb_sw[gi] | lift_sb) & ~fr
            ld = torch.where(loaded, self.sb_ld[gi] + 1, torch.zeros_like(self.sb_ld[gi])); self.sb_ld[gi] = ld
            conf = ld >= int(round(AT.SETTLE_S / 0.02))                    # a foothold: loaded + still for 0.15 s (anywhere)
            cand = AT.swing_brush_candidate(sw_, touch_any, obst, loaded, fforce)
            sb_ch, self.sb_pend[gi], self.sb_age[gi], rel = AT.swing_brush_step(self.sb_pend[gi], self.sb_age[gi], cand, conf & top_now & sw_,
                                                                                 AT.swing_brush_value(ftot), self.sb_look,
                                                                                 hold=loaded & ~conf & top_now & sw_)
            first = rel & ~self.sb_flag[gi]
            # POOL>
            if PQ2:                                                        # per-walk crossing quality (all families: compared per route)
                self.pq_step[gi, 8] += ct_.float().sum(-1)
                self.pq_step[gi, 9] += (ct_ & (self.df_lift_a[gi] < (PQ3.BAND_M if PQ3.BAND else 0.15))).float().sum(-1)   # pqv3 (2): fault < 5 cm
                self.pq_step[gi, 10] += (ct_ & fsn_q).float().sum(-1)
                self.pq_step[gi, 11] += (ct_ & (margin[..., 0] < PQ_CLEAR)).float().sum(-1)
                self.pq_step[gi, 12] += first.float().sum(-1)
                # planned vs executed stance before a crossing: the planner's landing target for this foot one step before its last
                # touchdown (plan_w, world, the target the tracker was sent before noise), its distance to the face ahead (same ray as
                # planned_near_face) vs the executed toe-to-face distance at lift-off (df_lift_a, the stance_gap metric's quantity)
                if getattr(self, "pq_pl", None) is None or self.pq_pl.shape[0] != N:
                    self.pq_pl = torch.full((N, 2), INF, device=self.dev); self.pq_dprev = torch.full((N, 2), INF, device=self.dev)
                self.pq_pl[gi] = torch.where(touch, self.pq_dprev[gi], self.pq_pl[gi]); self.pq_dprev[gi] = dpl_q
                # executed: the SAME contact point the planner targets (data.body_points: link origin + Rb @ point) at the touchdown,
                # distance to the face ahead along the same u, same ray (2026-12-01 fix: the first version compared the toe-front lift-off
                # distance df_lift_a with the planned contact point, ~9 cm apart by definition)
                fpt = P[gi, :2] + torch.einsum("nfij,fj->nfi", Rb[gi, :2], self.env.data.point[:2].to(P.dtype))
                dex_, _, hase_ = self._face(self._ray(fpt[..., 0], fpt[..., 1], u, self.s_short, clip), self.s_short)
                if getattr(self, "pq_ex", None) is None or self.pq_ex.shape[0] != N:
                    self.pq_ex = torch.full((N, 2), INF, device=self.dev)
                self.pq_ex[gi] = torch.where(touch, torch.where(hase_, dex_, torch.full_like(dex_, INF)), self.pq_ex[gi])
                # toe with toe (coordinator 2026-12-01): executed toe-to-face at the touchdown (dft_a, the stance-gap measure) vs the planned
                # toe = the planned target point's distance minus TOE_X (the toe sits TOE_X ahead of the target point; foot assumed along u)
                if getattr(self, "pq_ext", None) is None or self.pq_ext.shape[0] != N:
                    self.pq_ext = torch.full((N, 2), INF, device=self.dev)
                self.pq_ext[gi] = torch.where(touch, dft_a.clamp(max=INF), self.pq_ext[gi])
                if getattr(self, "pq_plt", None) is None or self.pq_plt.shape[0] != N:
                    self.pq_plt = torch.full((N, 2), INF, device=self.dev); self.pq_tprev = torch.full((N, 2), INF, device=self.dev)
                self.pq_plt[gi] = torch.where(touch, self.pq_tprev[gi], self.pq_plt[gi]); self.pq_tprev[gi] = dpt_q
                ex_, pl_q = self.pq_ex[gi], self.pq_pl[gi]
                okp = ct_ & (ex_ < 1.0) & (pl_q < 1.0)
                self.pq_step[gi, 13] += (ex_.clamp(max=1.0) * okp).sum(-1)
                self.pq_step[gi, 14] += (pl_q.clamp(-0.2, 1.0) * okp).sum(-1)
                self.pq_step[gi, 15] += ((ex_ - pl_q).abs().clamp(max=1.0) * okp).sum(-1)
                self.pq_step[gi, 16] += okp.float().sum(-1)
                okt = ct_ & (self.pq_ext[gi] < 1.0) & (self.pq_plt[gi] < 1.0)
                self.pq_step[gi, 18] += (self.pq_ext[gi] * okt).sum(-1)
                self.pq_step[gi, 19] += (self.pq_plt[gi] * okt).sum(-1)
                self.pq_step[gi, 20] += okt.float().sum(-1)
                if PQ_PROBE:
                    full = lambda x: torch.zeros((N,) + tuple(x.shape[1:]), dtype=x.dtype, device=self.dev).index_copy_(0, gi, x)
                    self.pq_dbg = dict(ct=full(ct_), gap=full(self.df_lift_a[gi].clamp(max=9.0)), exec_pt_gap=full(ex_.clamp(max=9.0)), fsn=full(fsn_q), sb=full(first), marg=full(margin[..., 0]),
                                       dft=full(dft_a.clamp(max=9.0)), contact=full(contact), lift=full(lift), touch=full(touch),
                                       plan_gap=full(pl_q.clamp(max=9.0)), dpl=full(dpl_q.clamp(max=9.0)), u=full(u), fforce=full(fforce))
            # <POOL
            self.sb_flag[gi] = torch.where(lift_sb, rel, self.sb_flag[gi] | rel)
            self.sb_sw[gi] = sw_ & ~conf
            if AT.SB_ON:                                                   # reward term only when switched on (ACP_SWING_BRUSH)
                if getattr(self, "fam_sb", None) is None:                  # families charged (ACP_SWING_BRUSH_FAMS; empty = all)
                    fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
                    self.fam_sb = torch.tensor([(not SB_FAMS) or f_ in SB_FAMS for f_ in fams_] or [True], device=self.dev)
                sb_ok = self.fam_sb[fam[gi].clamp(max=len(self.fam_sb) - 1)].float()
                self.app_raw["swing_brush"] = torch.zeros(N, device=self.dev); self.app_raw["swing_brush"][gi] = sb_ch.sum(-1) * sb_ok
            okc = ~self.fam_clutter[fam[gi].clamp(max=len(self.fam_clutter) - 1)].unsqueeze(-1)
            self.app_counts[6] += (first & okc).float().sum()
            # POOL>
            if PQ3.EV_ON:                                                  # pqv3 (1, 3): grade each crossing at its landing touchdown
                fr2 = fr.expand(-1, 2)
                rs_ = lift | fr2                                           # per swing latches, reset at the lift-off
                bad_ = self.pq3_bad[gi] & ~rs_; hit_ = self.pq3_hit[gi] & ~rs_; xd_ = self.pq3_xd[gi] & ~rs_
                hit_ = hit_ | ev | trip.unsqueeze(-1)
                bad_ = bad_ | (ct_ & fsn_q) | (ct_ & (margin[..., 0] < PQ3.CLEAR_BAD)) | (cross[..., 1] & (margin[..., 1] < PQ3.CLEAR_BAD)) | first
                nw_ = ct_ & ~xd_                                           # first toe crossing of this swing: clearance, plan gap, face line
                pl3_ = self.pq_plt[gi] if getattr(self, "pq_plt", None) is not None else torch.full_like(dft, INF)
                self.pq3_cl[gi] = torch.where(nw_, margin[..., 0], self.pq3_cl[gi])
                self.pq3_gp[gi] = torch.where(nw_, pl3_, self.pq3_gp[gi])
                if PQ3.LB_ON:                                              # fix31b: lift-off bin of this swing's first crossing
                    if getattr(self, "pq3_lb", None) is None or self.pq3_lb.shape[0] != N:
                        self.pq3_lb = torch.zeros(N, 2, dtype=torch.long, device=self.dev)
                        self.lb_edges = torch.tensor(PQ3.LB_EDGES, device=self.dev)
                        self.lb_stats = torch.zeros(2, len(PQ3.LB_LABELS), device=self.dev)
                    self.pq3_lb[gi] = torch.where(nw_, torch.bucketize(self.df_lift_a[gi].clamp(max=9.0).contiguous(), self.lb_edges), self.pq3_lb[gi])
                self.pq3_line[gi] = torch.where(nw_, al[..., 0], self.pq3_line[gi])
                xd_ = xd_ | ct_
                if getattr(self, "fam_stair3", None) is None:
                    fams_ = list(getattr(getattr(self.env, "data", None), "goal_families", []) or [])
                    self.fam_stair3 = torch.tensor([f_ in PQ_STAIR_FAMS for f_ in fams_] or [False], device=self.dev)
                stf_ = self.fam_stair3[fam[gi].clamp(max=len(self.fam_stair3) - 1)].unsqueeze(-1).expand(-1, 2)
                pg_ = P[gi, :2, :2]                                         # (fix 2026-12-02: P[gi, [1, 0]] mixed two advanced indices)
                sep_ = ((pg_ - pg_.flip(1)) * u[:, None, :]).sum(-1).abs()      # feet apart along u at this step
                giant_ = sep_ > PQ3.GIANT_M
                # POOL> smpf r4 (ACP_PQ3_CLOSE_W0): toe-to-face at lift-off < BAND_M -> BAD (weight 0), no contact needed; not on stairs
                if PQ3.CLOSE_W0:
                    if getattr(self, "pq3_close", None) is None or self.pq3_close.shape[0] != N:
                        self.pq3_close = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)
                    close_ = PQ3.close_latch(self.pq3_close[gi], rs_, ct_, self.df_lift_a[gi]) & ~stf_
                else:
                    close_ = torch.zeros_like(ct_)
                # <POOL
                # POOL> ontop (ACP_PQ3_TOP_OK): stable landing on a 4x4 / log / block top not BAD; edge landing BAD at weight 0
                ok_top_ = torch.zeros_like(on_top)
                if PQ3.TOP_OK:
                    if getattr(self, "top_pts", None) is None:
                        self.top_pts, self.top_foot, self.top_edge = PQ3.top_points(TOE_X, HEEL_X, HALF_Y, SOLE_Z, self.dev)
                    tl_ = land_g & on_top & ~stf_
                    ei_, fi_ = tl_.nonzero(as_tuple=True)
                    if len(ei_):
                        wt_ = P[gi[ei_], fi_][:, None, :] + torch.einsum("kij,pj->kpi", Rb[gi[ei_], fi_], self.top_pts.to(P.dtype))
                        ht_ = self._height(wt_[..., 0], wt_[..., 1], clip[ei_]).view(len(ei_), -1)
                        ok_top_[ei_, fi_] = PQ3.top_stable(ht_, hline[ei_, fi_], self.top_foot, self.top_edge)
                    PQ3.TOP[0] = PQ3.TOP[0] + (tl_ & ok_top_).sum(); PQ3.TOP[1] = PQ3.TOP[1] + (tl_ & ~ok_top_).sum()
                    PQ3.TOP[2] = PQ3.TOP[2] + (land_g & ~stf_).sum()
                    if PQ3.TOP_PEN:                                         # fix31 A: one event per edge landing (foot) on a top
                        self.app_raw["top_edge"][gi] = (tl_ & ~ok_top_).float().sum(-1)
                top_bad_, top_w0_ = PQ3.top_clause(on_top, ok_top_)
                g_bad = torch.where(stf_, hs | giant_, bad_ | hs | top_bad_ | giant_ | close_)          # stair risers: strikes / trips (up rule)
                # <POOL
                self.pq3_g[gi] = torch.where(land_g, torch.where(g_bad, 1, 2), 0)
                if PQ3.STANCE_W0:                                          # smpf r2: weight 0 only for the stance-tied clauses
                    if getattr(self, "pq3_fs", None) is None or self.pq3_fs.shape[0] != N:
                        self.pq3_fs = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)
                    fs_ = (self.pq3_fs[gi] & ~rs_) | (ct_ & fsn_q)            # toe on the face before the lift-off, latched per swing
                    # POOL> ontop: top_w0_ (edge landing under ACP_PQ3_TOP_OK) is all False when the flag is off
                    w0_ = stf_ | fs_ | hs | giant_ | close_ | top_w0_           # smpf r4: close_ is all False unless ACP_PQ3_CLOSE_W0
                    # <POOL
                    self.pq3_g[gi] = torch.where(land_g, torch.where(g_bad, torch.where(w0_, 1, 3), 2), 0)
                    self.pq3_fs[gi] = fs_ & ~land_g
                # fix31b A2: graded planner weight of a top landing (4 stable, 5 edge) unless a weight-0 clause applies
                if PQ3.TOP_GRADED:
                    fsx_ = fs_ if PQ3.STANCE_W0 else (ct_ & fsn_q)
                    tg_ = land_g & on_top & ~stf_ & ~(hs | giant_ | close_ | fsx_)
                    self.pq3_g[gi] = torch.where(tg_, torch.where(ok_top_, 4, 5), self.pq3_g[gi])
                # fix31b: clean step-over (heel past the face line, not on the top, grade clean incl. not giant), progress-latched
                if PQ3.SO_ON:
                    so_ = land_g & ~stf_ & ~on_top & ~g_bad & (pc[..., 1] > self.pq3_line[gi])
                    if getattr(self, "so_d", None) is None or self.so_d.shape[0] != N:
                        self.so_d = torch.full((N,), INF, device=self.dev); self.so_dp = torch.full((N,), INF, device=self.dev)
                        self.so_stats = torch.zeros(2, device=self.dev)
                    sod_ = torch.where(dist > self.so_dp[gi] + 0.5, torch.full_like(dist, INF), self.so_d[gi])   # waypoint switch: new latch
                    pay_ = so_.any(-1) & (dist < sod_ - PQ3.SO_DMIN)
                    self.so_d[gi] = torch.where(pay_, dist, sod_); self.so_dp[gi] = dist
                    self.app_raw["step_over"][gi] = pay_.float()
                    self.so_stats += torch.stack((so_.any(-1).float().sum(), pay_.float().sum()))
                if PQ3.LB_ON:                                              # fix31b: crossings / hits by lift-off bin (4x4 families)
                    lg_ = land_g & ~stf_
                    self.lb_stats[0].index_add_(0, self.pq3_lb[gi][lg_], torch.ones(int(lg_.sum()), device=self.dev))
                    self.lb_stats[1].index_add_(0, self.pq3_lb[gi][lg_ & (hsT if rf_ else hs)], torch.ones(int((lg_ & (hsT if rf_ else hs)).sum()), device=self.dev))
                self.pq3_k[gi] = torch.where(land_g, torch.where(stf_, 3, 0), 0)
                self.pq3_gap[gi] = torch.where(land_g, self.pq3_gp[gi], torch.full_like(dft, INF))
                self.pq3_clr[gi] = torch.where(land_g, self.pq3_cl[gi], torch.zeros_like(dft))
                self.pq3_stp[gi] = torch.where(land_g, sep_, torch.zeros_like(dft))
                if PQ3.CLEAR:                                              # (3) paid at a landing past the face line, not on the top, no hit
                    past_ = pc[..., 1] > self.pq3_line[gi]                 # heel beyond the face line the toe crossed
                    pay_ = land_g & past_ & ~on_top & ~hs
                    sc_ = torch.where(pay_, PQ3.clear_value(self.pq3_cl[gi]), torch.zeros_like(dft)) * PQ3.R_CLEAR
                    self.app_raw["swing_clear"] = torch.zeros(N, device=self.dev); self.app_raw["swing_clear"][gi] = sc_.sum(-1)
                if PQ_PROBE and getattr(self, "pq_dbg", None) is not None:  # smpf (2026-12-02): grades next to the raw state (pool.probe_step)
                    sep_f = torch.zeros(N, 2, device=self.dev).index_copy_(0, gi, sep_)
                    lg_f = torch.zeros(N, 2, dtype=torch.bool, device=self.dev).index_copy_(0, gi, land_g)
                    self.pq_dbg.update(pq3_g=self.pq3_g.clone(), pq3_k=self.pq3_k.clone(), pq3_gap=self.pq3_gap.clamp(max=9.0),
                                       pq3_clr=self.pq3_clr.clone(), pq3_sep=sep_f, pq3_land=lg_f)
                if PQ3.CLOSE_W0:                                           # smpf r4: latch cleared at the landing it graded
                    self.pq3_close[gi] = close_ & ~land_g
                xd_ = xd_ & ~land_g
                self.pq3_bad[gi] = bad_ & ~land_g; self.pq3_hit[gi] = hit_; self.pq3_xd[gi] = xd_
            # <POOL
            if NT.DESC_ON:
                self._descent(gi, n, fam, clip, Rb, P, wp_, lw, h0_s, zs, lift, touch, N, contact)
        self.fresh[gi] = False
        still = (dist > goal_r) & (speed[gi] < 0.1)
        if APPROACH_ON:                                             # grade events of this step for the reward-by-grade log (add_reward)
            near_ = still & (dpv[:, 0] < 0.5)
            st_t = torch.where(near_, self.stall_t[gi] + 1, torch.zeros_like(self.stall_t[gi]))
            stalled = st_t == int(round(2.0 / 0.02))
            self.stall_t[gi] = st_t
            evc = torch.zeros(N, 3, dtype=torch.bool, device=self.dev)
            evc[gi] = torch.stack((g_clean.any(-1) & ~g_low.any(-1), g_low.any(-1), stalled & ~land_g.any(-1)), -1)
            self.ev = evc
        fg = fam[gi]
        ct, chh = cross[..., 0], cross[..., 1]
        emin = self.edge_min[gi]
        lifted_ok = ct & (self.df_lift[gi] < INF)
        tn = touch & has_c
        cols = torch.stack((torch.ones(n, device=self.dev), still.float(), ct.float().sum(-1),
                            (ct & (emin < NEAR[0])).float().sum(-1), (ct & (emin < NEAR[1])).float().sum(-1), (ct & (emin < NEAR[2])).float().sum(-1),
                            (margin[..., 0] * ct).sum(-1), chh.float().sum(-1), (margin[..., 1] * chh).sum(-1), (strikeT if rf_ else strike).float().sum(-1),
                            torch.where(lifted_ok, self.df_lift[gi], torch.zeros_like(df_c)).sum(-1), lifted_ok.float().sum(-1),
                            sw.sum(-1), land.float().sum(-1), tn.float().sum(-1), (tn & (df_c < 0.05)).float().sum(-1), on_top.float().sum(-1),
                            f1.sum(-1), (f1 * rising.float()).sum(-1), f6.sum(-1), (f6 * rising.float()).sum(-1),
                            (grazeT if rf_ else graze).float().sum(-1), (tripT if rf_ else trip).float(), ((strikeT.float() * sevT) if rf_ else (strike.float() * sev)).sum(-1),
                            (g_cleanT if rf_ else g_clean).float().sum(-1), (g_lowT if rf_ else g_low).float().sum(-1), torch.zeros(n, device=self.dev),
                            fired.float().sum(-1), ((strikeT if rf_ else strike) & ~fired).float().sum(-1), ((tripT if rf_ else trip) & self.trip_p[gi]).float(), ((tripT if rf_ else trip) & ~self.trip_p[gi]).float()), -1)
        zf.index_add_(0, fg, cols)
        b_td = (df_c / 0.01).long().clamp(0, NB - 1); b_m = ((margin[..., 0] + 0.10) / 0.01).long().clamp(0, NB - 1)
        b_l = (self.df_lift[gi].clamp(max=0.399) / 0.01).long().clamp(0, NB - 1)
        for f2 in range(2):
            zh[:, 0].index_put_((fg, b_td[:, f2]), tn[:, f2].float(), accumulate=True)
            zh[:, 1].index_put_((fg, b_m[:, f2]), ct[:, f2].float(), accumulate=True)
            zh[:, 2].index_put_((fg, b_l[:, f2]), lifted_ok[:, f2].float(), accumulate=True)
            zh[:, 3].index_put_((fg, (sev[:, f2] / 0.025).long().clamp(0, NB - 1)), strike[:, f2].float(), accumulate=True)
        return pen, zf, zh


def _apply_pert(self, dt_sub):
    """Before each physics substep: the held feet get F = -c v (z <= 0), capped at fmax; other feet 0 (only when ACP_STRIKE_PERT)."""
    xp = self.xpos_t[:, self.fb]
    v = (xp - self.pxp) / dt_sub
    self.pxp = xp.clone()
    if PERT_RELEASE:                                    # foot sliding / pushed up the face: let go this substep (ACP_STRIKE_RELEASE)
        tau = (self.qfa_t - self.qfb_t)[:, self.leg_d]                                     # (N, 2, 6)
        Fp = robot_push(xp, self.xanc_t[:, self.leg_j], self.xaxis_t[:, self.leg_j], tau)
        rel = (self.hold > 0) & (up_slide(v) | up_slide(Fp, vz_min=PERT_REL_F))
        self.hold = torch.where(rel, torch.zeros_like(self.hold), self.hold)
        self.pfree = torch.where(rel, torch.full_like(self.pfree, PERT_REFRACT), self.pfree)
        self.n_released = getattr(self, "n_released", 0) + rel.sum()      # tensor: no host sync per substep
    F = -self.pc.unsqueeze(-1) * v
    F[..., 2] = F[..., 2].clamp(max=0.0)
    nrm = F.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    F = F * (self.pf.unsqueeze(-1) / nrm).clamp(max=1.0)
    F = torch.where((self.hold > 0).unsqueeze(-1), F, torch.zeros_like(F))
    self.xfrc_t[:, self.fb, :3] = F.to(self.xfrc_t.dtype)


Zones.apply_pert = _apply_pert


def _end(self, gm, done, finished, fam, zf):
    """Failed crossings: a goal episode that ends without success while a foot has a face armed (seen within 10 cm, not crossed)."""
    f = gm & done & ~finished & self.arm[..., 0].any(-1)
    if bool(f.any()):
        zf[:, COLS.index("grade_failed")].index_add_(0, fam[f], torch.ones(int(f.sum()), device=zf.device))


Zones.end = _end


def quantile_from_hist(h, q, lo, w):
    """q-quantile of a 1-cm histogram (lower edge lo, bin width w); None when empty."""
    tot = float(h.sum())
    if tot <= 0:
        return None
    c = torch.cumsum(h, 0) / tot
    k = int((c >= q).float().argmax())
    return round(lo + (k + 0.5) * w, 3)


class ZoneSchedule:
    """Stage controller (in train.py, once per iteration). The state persists in <run>/zone_state.json across supervisor restarts."""

    def __init__(self, run, zones, families, it0):
        self.path = os.path.join(run, "zone_state.json")
        self.z, self.fams = zones, list(families)
        self.stairs = [i for i, f in enumerate(self.fams) if "stair" in f]
        self.st = dict(stage=START, stage_start=it0, base=None, base0=None, fails=0, backs={}, cap=len(STAGES) - 1, history=[],
                       hist=None, last_check=it0)
        if os.path.exists(self.path):
            self.st.update(json.load(open(self.path)))
            self.st["stages_file"] = None                              # re-apply zone_stages.txt (if any) after a restart
        self.z.set_stage(self.st["stage"])
        self.win = []

    def _save(self):
        from acp import dist as _D
        if not _D.is_main():                                         # multi-GPU: rank 0 writes the controller state
            return
        tmp = self.path + ".tmp"
        json.dump(self.st, open(tmp, "w")); os.replace(tmp, self.path)

    @staticmethod
    def _rate(rows, a, b):
        sa, sb = sum(r[a] for r in rows), sum(r[b] for r in rows)
        return sa / sb if sb > 0 else None

    def _ctrl(self):
        """<run>/zone_ctrl.txt, re-read live: "stage_it=250 win=100 stage0_it=150" overrides ACP_ZONE_STAGE_IT / ACP_ZONE_WIN (and
        the minimum of stage 0, which only has to give the controller its base reading)."""
        p = os.path.join(os.path.dirname(self.path), "zone_ctrl.txt")
        si, wi = STAGE_IT, WIN
        if os.path.exists(p):
            try:
                kv = dict(x.split("=") for x in open(p).read().split())
                si, wi = int(kv.get("stage_it", si)), int(kv.get("win", wi))
                if self.st["stage"] == 0 and "stage0_it" in kv:
                    si = int(kv["stage0_it"])
            except Exception:
                pass
        return si, min(wi, WIN_MAX)

    def reading(self):
        w = self.win[-self._ctrl()[1]:]
        lv = [r["stair_lvl"] for r in w if r["stair_lvl"] is not None]
        return dict(succ=self._rate(w, "succ", "eps"), stair=self._rate(w, "st_succ", "st_eps"), stair_lvl=sum(lv) / len(lv) if lv else None,
                    still=self._rate(w, "still", "steps"), entry=self._rate(w, "cz", "ct"))

    def _ok(self, c, b, k):
        why = []
        if b is None:
            return True, why
        for key, tol, sign in (("succ", TOL_SUCC, -1), ("stair", TOL_STAIR, -1), ("stair_lvl", TOL_LVL, -1), ("still", TOL_STILL, 1)):
            if c[key] is None or b[key] is None:
                continue
            if sign < 0 and c[key] < b[key] - k * tol:
                why.append(f"{key} {c[key]:.3f} < {b[key]:.3f} - {k * tol:.3f}")
            if sign > 0 and c[key] > b[key] + k * tol:
                why.append(f"{key} {c[key]:.3f} > {b[key]:.3f} + {k * tol:.3f}")
        return not why, why

    def update(self, it, it_fam, zf, zh, goal_eps, goal_succ, g_level, g_fam, gm):
        """it_fam (F, 7) from env info (episodes, successes, ...), zf (F, C) and zh (F, 3, NB) summed over the iteration."""
        st = self.st
        lv = [float(g_level[gm & (g_fam == i)].float().mean()) for i in self.stairs if bool((gm & (g_fam == i)).any())]
        row = dict(eps=goal_eps, succ=goal_succ,
                   st_eps=float(sum(it_fam[i, 0] for i in self.stairs)) if it_fam is not None else 0.0,
                   st_succ=float(sum(it_fam[i, 1] for i in self.stairs)) if it_fam is not None else 0.0,
                   stair_lvl=sum(lv) / len(lv) if lv else None,
                   still=float(zf[:, 1].sum()), steps=float(zf[:, 0].sum()), ct=float(zf[:, 2].sum()), cz=float(zf[:, 4].sum()))
        self.win.append(row); self.win = self.win[-WIN_MAX:]
        h = zh.sum(0).tolist()
        st["hist"] = h if st["hist"] is None else [[a + b for a, b in zip(x, y)] for x, y in zip(st["hist"], h)]
        log = {}
        if it % 10 == 0:
            self._reread(it)
        stage_it, win = self._ctrl()
        if AUTO and len(self.win) >= win and it - st["stage_start"] >= stage_it and it - st["last_check"] >= win:
            st["last_check"] = it
            c = self.reading()
            if st["base"] is None:                                     # first judged window of the first stage = the baseline
                st["base"] = st["base0"] = c
            ok1, why1 = self._ok(c, st["base"], 1.0)
            ok0, why0 = self._ok(c, st["base0"], CUM)
            k = st["stage"]
            if ok1 and ok0:
                if k < st["cap"]:
                    self._go(it, k + 1, "advance", c)
                st["fails"] = 0
            else:
                st["fails"] += 1
                if st["fails"] >= 2 and k > 0:
                    st["backs"][str(k)] = st["backs"].get(str(k), 0) + 1
                    if st["backs"][str(k)] >= 2:
                        st["cap"] = k - 1
                    self._go(it, k - 1, "step back: " + "; ".join(why1 + why0), c)
                else:
                    st["history"].append(dict(it=it, stage=k, action="hold: " + "; ".join(why1 + why0), reading=c))
            self._save()
        elif it % 50 == 0:
            self._save()
        log.update({"zone/stage": self.z.stage, "zone/strike_cost": self.z.S, "zone/SX": self.z.SX, "zone/SZ": self.z.SZ, "zone/W": self.z.W})
        return log

    def _reread(self, it):
        """<run>/zone_stages.txt ("SX:SZ:W,..." as ACP_ZONE_STAGES) replaces the stages NOT yet reached, without a restart; the
        current and earlier stages are kept as they ran. Applied once per change of the file; logged in the history."""
        p = os.path.join(os.path.dirname(self.path), "zone_stages.txt")
        if not os.path.exists(p):
            return
        txt = open(p).read().strip()
        if txt == self.st.get("stages_file"):
            return
        try:
            new = _parse(txt)
        except Exception as e:
            print(f"[zone] iteration {it}: zone_stages.txt not read ({e})", flush=True)
            self.st["stages_file"] = txt
            return
        k = self.st["stage"]
        cur = STAGES[k] if k >= len(new) else (*STAGES[k][:3], new[k][3])   # the current stage keeps its zone, takes the new strike cost
        STAGES[:] = STAGES[:k] + [cur] + new[k + 1:]
        self.z.set_stage(k)
        self.st["stages_file"] = txt
        self.st["cap"] = min(self.st["cap"], len(STAGES) - 1) if self.st["cap"] < len(STAGES) - 1 else len(STAGES) - 1
        self.st["history"].append(dict(it=it, action=f"stages from zone_stages.txt: {STAGES}"))
        print(f"[zone] iteration {it}: stages now {STAGES} (current stage {k} kept)", flush=True)
        self._save()

    def _go(self, it, k, why, c):
        st = self.st
        st["history"].append(dict(it=it, stage_from=st["stage"], stage_to=k, action=why, reading=c))
        print(f"[zone] iteration {it}: stage {st['stage']} -> {k} ({why}); reading {c}", flush=True)
        st["stage"], st["stage_start"], st["fails"] = k, it, 0
        st["base"] = c
        self.z.set_stage(k)


def family_logs(fams, zf, zh):
    """Per-family and overall metric keys for metrics.jsonl."""
    out = {}
    def put(sfx, r, hh):
        g = max(float(r[0]), 1.0); ct = float(r[2]); ch = float(r[7])
        out["zone/still_share" + sfx] = round(float(r[1]) / g, 4)
        out["zone/crossings" + sfx] = int(ct)
        if ct > 0:
            for j, d in enumerate(NEAR):
                out[f"zone/cross_within_{int(d * 100):02d}cm" + sfx] = round(float(r[3 + j]) / ct, 4)
            out["zone/margin_toe_mean" + sfx] = round(float(r[6]) / ct, 4)
            out["zone/margin_toe_p10" + sfx] = quantile_from_hist(hh[1], 0.10, -0.10, 0.01)
            out["zone/margin_toe_p50" + sfx] = quantile_from_hist(hh[1], 0.50, -0.10, 0.01)
            out["zone/strikes_per_crossing" + sfx] = round(float(r[9]) / ct, 4)
            out["zone/grazes_per_crossing" + sfx] = round(float(r[21]) / ct, 4)
            out["zone/trips_per_crossing" + sfx] = round(float(r[22]) / ct, 4)
            out["zone/perturbations_per_crossing" + sfx] = round(float(r[27]) / ct, 4)
        if float(r[27]) > 0:
            out["zone/trip_rate_perturbed" + sfx] = round(float(r[29]) / float(r[27]), 4)      # trips per perturbed strike
        if float(r[28]) > 0:
            out["zone/trip_rate_unperturbed" + sfx] = round(float(r[30]) / float(r[28]), 4)  # trips per strike without one
        if float(r[9]) > 0:
            out["zone/strike_severity_mean" + sfx] = round(float(r[23]) / float(r[9]), 3)
            out["zone/strike_severity_p90" + sfx] = quantile_from_hist(hh[3], 0.90, 0.0, 0.025)
        if ch > 0:
            out["zone/margin_heel_mean" + sfx] = round(float(r[8]) / ch, 4)
        if float(r[11]) > 0:
            out["zone/lift_toe_to_face_mean" + sfx] = round(float(r[10]) / float(r[11]), 4)
            out["zone/lift_toe_to_face_p10" + sfx] = quantile_from_hist(hh[2], 0.10, 0.0, 0.01)
            out["zone/lift_toe_to_face_p50" + sfx] = quantile_from_hist(hh[2], 0.50, 0.0, 0.01)
        if float(r[14]) > 0:
            out["zone/touch_within_05cm" + sfx] = round(float(r[15]) / float(r[14]), 4)
            for q in (0.05, 0.10, 0.50):
                out[f"zone/touch_toe_to_face_p{int(q * 100):02d}" + sfx] = quantile_from_hist(hh[0], q, 0.0, 0.01)
        out["zone/pen_swing_per_step" + sfx] = round(float(r[12]) / g, 5)
        if float(r[13]) > 0:
            out["zone/landed_on_top_share" + sfx] = round(float(r[16]) / float(r[13]), 4)   # crossings that put the foot on the obstacle
            out["zone/landings_after_crossing" + sfx] = int(r[13])
        ng = float(r[24] + r[25] + r[26])
        if ng > 0:
            out["zone/grade_clean" + sfx] = round(float(r[24]) / ng, 4)
            out["zone/grade_low_quality" + sfx] = round(float(r[25]) / ng, 4)
            out["zone/grade_failed" + sfx] = round(float(r[26]) / ng, 4)
        for j, nm in ((17, "first"), (19, "last")):                     # share of the swing field (at the first / last stage size) in
            if float(r[j]) > 0:                                         # the rising part of the swing
                out[f"zone/field_rising_share_{nm}" + sfx] = round(float(r[j + 1]) / float(r[j]), 4)
                out[f"zone/field_per_step_{nm}" + sfx] = round(float(r[j]) / g, 5)
    put("", zf.sum(0), zh.sum(0))
    for i, f in enumerate(fams):
        if float(zf[i, 0]) > 0:
            put("/" + f, zf[i], zh[i])
    return out
