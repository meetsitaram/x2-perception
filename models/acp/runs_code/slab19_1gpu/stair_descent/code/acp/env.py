"""ACP stage-1 environment for the X2 on MuJoCo Warp (arXiv 2610.31608: contact-conditioned tracker, oracle contacts).

Actor (reference-free): 5-step proprioceptive history, 9 x 7 height scan, nine contact targets (body-yaw frame, zero
when invalid), 3-d goal command. Critic V_m (privileged): noise-free proprioception, 17 x 11 scan, base linear
velocity, reference kinematics, reference contact-body positions, reference contact flags. Rewards: Table 3, stage 1.
Resets: Curriculum State Initialization (Table S4). Randomisation: Table S2 (what MuJoCo can express).
"""
from __future__ import annotations

import math
import os
import re

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
# POOL>
from acp import turn_gate as TG                               # TURN_GATE: turn-station heading gate (ACP_TURN_GATE, default off)
# <POOL

from gear_sonic.supermimic.assets import DECIMATION, MJCF_PATH
from gear_sonic.supermimic.kinematics import mtv3, mv3, quat_wxyz_to_mat

from acp.data import Dataset
from acp import arms as ARMS
from acp import prof as PROF
from acp import next_terms as NT    # next-run terms (toe-only contact, capped obstacle reward, turns, stairs down); default off
from acp import zones as ZONES      # privileged approach-side buffer zones (reward and metrics only; ACP_ZONE)
# POOL>
from acp import gait as GAIT        # fix31g: level-ground stride / arm-swing rewards, planner short steps (default off)
from acp import gait_style as GSTY   # ACP_GAIT_STYLE: fixed gait-distance style score (default off; acp/gait_style.py)
from acp import turn_arm as TARM     # ACP_TURN_RATE_CAP / ACP_ARM_SYM: turn-rate cap, shoulder-pitch symmetry (default off; acp/turn_arm.py)
# <POOL
from acp import latency as LAT      # late height maps (ACP_MAP_DELAY, off)
# POOL>
from acp import pool as POOL        # planner pool redesign: per-route quality, route batches, archive (ACP_POOL_*, off)
from acp import pq3_alt as ALT     # partc:imp smpf Part C: alternative contact point at a bad spot (ACP_PQ3_ALT, off)
# <POOL
# PAD>
from acp import pad_routes as PR     # gamepad-style goal routes (ACP_PAD_ROUTES, off)
from acp import fh_log as FH        # Q_stairs: touchdown foothold miss / sole support log (ACP_FH_LOG, off; logging only)
from acp import slab19 as SL       # slab19: tracker quality terms on risers (ACP_SLAB, off; acp/slab19.py)
from acp import stair_descent as SD  # slab19SD: stair descent support / edge stall / edge starts (ACP_SD_*, off; acp/stair_descent.py)
from acp import stair_align as SA  # slab19SA: stair-flight yaw / lateral alignment (ACP_STAIR_ALIGN, off; acp/stair_align.py)
# <PAD

import sys as _sys
_sys.path.insert(0, os.environ.get("ACP_TOOLS_DIR", "/mnt/filesystem-g4/tools"))
from simcheck.episode_end import FaultDetector, contact_depth_per_world  # simulator faults are truncations (TRACK_RULES)

HIST = 5
DT = 0.02
# Table 3 (stage 1)
W = dict(track_base_pos=3.0, track_base_vel=1.0, track_joint_pos=2.5, track_joint_vel=0.5, track_contact_label=5.0,
         track_contact_pos_base=2.0, track_contact_pos_global=1.0, action_rate=-0.1, action_rate_2nd=-5e-2,
         joint_torque=-1e-5, torque_limits=-1e-3, dof_pos_limits=-10.0, dof_vel_limits=-1.0, contact_acc=-0.01)
SIG_P, SIG_R, SIG_V, SIG_W, SIG_Q, SIG_QD, SIG_C = 0.5, 1.0, 1.0, 3.0, 2.0, 10.0, 1.0
# planned-contact sigma (Q_stairs, 2026-12-05; user: "Missing by 1 cm or 10 cm scores about the same -- can we just fix this??"):
# the paper's sigma_c = 1 m (ACP Table 3) makes track_planned_contact nearly flat (5 / 10 / 30 cm miss keep 99.75 / 99.0 / 91 %).
# ACP_SIG_PLANNED_C sets it for that term only (default = SIG_C = 1.0 m: unchanged); 0.10 m -> a 5 / 10 / 20 cm miss keeps 78 / 37 / 2 %.
SIG_PC = float(os.environ.get("ACP_SIG_PLANNED_C", "") or SIG_C)
GOAL_R = 0.3                      # goal scaling radius, reference-following (Table S4)
LOOKAHEAD = (25, 75)              # 0.5-1.5 s
CSI_INIT, CSI_STEP, CSI_DONE, CSI_MAX = 0.9, 0.05, 0.99, 0.99
# paper-silent (our choice): an episode ends early when the base is this far from the reference
TERM_POS, TERM_ROT = 0.5, 1.0     # m, rad
SOFT_LIMIT = 1.0                  # the MJCF joint range (the paper's "configured soft limits" are not given; 0.95 penalised the references themselves)
FALL_H = 0.35                     # m: root this low over the lowest ground under root and feet = a fall (fall_rule)
FORCE_MIN = 1.0                   # N: measured contact
# Stage 3 (goal environments; Table 3 stage 3, Table S4). GOAL_R3 = 0.2 m arrival and goal-scaling radius: the user's eval rule
# (paper: 0.5 m); listed as departure 13 in state/acp.md
G = dict(move2goal=40.0, standatgoal=20.0, track_planned_contact=1.5, flat_orientation=-10.0, stumbling=-10.0, slippage=-10.0,
         ang_vel_xy=-0.1, action_rate=-0.1, action_rate_2nd=-5e-2, joint_torque=-1e-5, torque_limits=-1e-3, dof_pos_limits=-10.0,
         dof_vel_limits=-1.0, contact_acc=-0.01)
if ARMS.ON:                                     # arm command (acp/arms.py): goal environments track the commanded arm pose
    G["track_arm"] = ARMS.ARM_W
# Side hits (user, 2026-11-27: "with minimal stumbles", "we train tough"), on with ACP_SIDEHIT=1, goal environments: the eval's
# side hits in training terms - a foot pushed sideways by the terrain beyond what standing on it explains (horizontal force over
# 0.5 x vertical + 20 N, scaled to 1 at 120 N more), and any terrain contact on a knee / shin link (over 5 N). Per step, summed
# over the two feet and two knees, weight -10 (as stumbling).
SIDEHIT = os.environ.get("ACP_SIDEHIT", "0") == "1"
# Turn in place with a look and an inner step (user, 2026-11-28: "For in place turns we need to introduce a slight torso turn for
# the camera to get a better view of the terrain before taking a in place turn step"; "Training reward but encourage the inner step
# towards the turn before the other steps goes outward into blind terrain exactly in place without any displacement"). On with
# ACP_TURN_LOOK=1, goal environments, only while turning at a station (inside the station disc, heading error over TURN_ON rad):
#   turn_lead   the waist yaw leads the pelvis toward the new heading: exp(-((q_waist_yaw - clip(err, +-LEAD)) / 0.15)^2); the waist
#               camera sits on the waist-yaw link, so this points it at the ground the feet turn onto
#   turn_inner  the first foot to lift after the turn starts: +1 the inner one (left for a left turn), -1 the outer one (event)
#   turn_drift  planar pelvis speed (m/s): the turn stays in place (as Hiking's turn_drift and SSR v14's drift)
#   turn_alt    each later lift-off by the other foot than the last one (event): steps left, right, left ... (user, 2026-11-28:
#               "Basically the robot is spinning around with one foot at fixed place"; pivoting on one planted foot earns nothing)
# Reference contacts for new reference sets (2026-11-28, decided without the user overnight, logged in STATUS): the Pico stepping-stone
# sets finished 1-2 % of their episodes while the turn sets finished 75-89 %. ref_set_diag.py: 91 % of the stone episodes end by
# tracking error midway, at the same point of each clip; renders show the robot stepping into the gaps or staying on the deck while
# the reference moves on. In stage 3 every environment takes the PLANNER's contacts (eta_obs = 1), and the planner learns only from
# the tracker's successes - it has none on stones yet, so it proposes the wrong footholds (chicken and egg). For clips whose name
# contains one of ACP_REF_CONTACT_SETS, the reference's own contacts are used with probability ACP_REF_CONTACT_P (default 0.7):
# the tracker can succeed, the successes go to the planner's buffer, the planner learns the stones. Off when the variable is empty.
REF_CONTACT_SETS = [x for x in os.environ.get("ACP_REF_CONTACT_SETS", "").split(",") if x]
REF_CONTACT_P = float(os.environ.get("ACP_REF_CONTACT_P", "0.7"))
ROUTE_ADAPT = float(os.environ.get("ACP_ROUTE_ADAPT", "0"))    # share of goal-route picks drawn by failure rate (0 = off)
# slab19E (user 2026-12-07 "Yes, add to E"): a share ACP_LEVEL_PIN_P of the goal resets of the families in ACP_LEVEL_PIN ("fam:level,...")
# draw their route at the pinned level (the real 4x4 size: single beams L4, beam fields L6 = 8-9 cm) instead of the env's curriculum level;
# the curriculum skips those episodes (no promote / demote). Unset = unchanged.
LEVEL_PIN = {k: int(v) for k, v in (x.split(":") for x in os.environ.get("ACP_LEVEL_PIN", "").split(",") if x)}
LEVEL_PIN_P = float(os.environ.get("ACP_LEVEL_PIN_P", "0") or 0)
ROUTE_ADAPT_CAP = float(os.environ.get("ACP_ROUTE_ADAPT_CAP", "3"))       # a route's weight is at most this many times the pool mean
ROUTE_ADAPT_GIVEUP = int(os.environ.get("ACP_ROUTE_ADAPT_GIVEUP", "20"))  # failures in a row after which a route goes back to the floor
TURN_LOOK = os.environ.get("ACP_TURN_LOOK", "0") == "1"
TURN_ON, LEAD = 0.3, float(os.environ.get("ACP_TURN_LEAD_RAD", "0.5"))
if TURN_LOOK:
    G.update(turn_lead=float(os.environ.get("ACP_TURN_LEAD_W", "5.0")), turn_inner=float(os.environ.get("ACP_TURN_INNER_W", "50.0")),
             turn_drift=-float(os.environ.get("ACP_TURN_DRIFT_W", "10.0")), turn_alt=float(os.environ.get("ACP_TURN_ALT_W", "25.0")))
# Clean hindsight (user, 2026-11-27: "This penalizes the tracker but it's the contact planner that should learn to give better contact
# points"), on with ACP_CLEAN_HINDSIGHT=1: the planner's hindsight buffer admits a successful episode only if no side hit happened
# in it (the same per-step test as above: a foot pushed sideways by the terrain beyond 0.5 x vertical + 20 N, or a knee / shin
# terrain contact over 5 N). The tracker's reward is untouched; the planner learns its contact points from clean runs only.
CLEAN_HINDSIGHT = os.environ.get("ACP_CLEAN_HINDSIGHT", "0") == "1"
# slab19 (2026-12-05): ACP_SLAB_CLEAN_HS=1 with ACP_CLEAN_HINDSIGHT=1 also refuses walks with a true face / lip hit, a landing under 75 %
# support or a re-step / step-back (acp/slab19.py SlabQ.clean). Unset: the side-hit rule alone, as before.
SLAB_CLEAN_HS = os.environ.get("ACP_SLAB_CLEAN_HS", "0") == "1"
# slab19: ACP_PC_W = weight of track_planned_contact (goal G and the stage-2/3 reference weight 1.5 x eta). Unset: 1.5 (Table 3).
PC_W = float(os.environ.get("ACP_PC_W", "") or 1.5)
G["track_planned_contact"] = PC_W
if SIDEHIT:
    G["side_hit"] = -10.0
if ZONES.ON:                                    # weights set every step from the zone stage (acp/zones.py); stage 0 = 0
    G["zone"] = 0.0
    G["strike"] = 0.0
if SL.ON:                                         # slab19 terms (acp/slab19.py); event terms cost W per event (/ DT)
    if not ZONES.ON:
        raise SystemExit("ACP_SLAB=1 needs ACP_ZONE=1 (its geometry comes from acp/zones.py)")
    G.update({k: (w / DT if k in SL.EVENT_TERMS else w) for k, w in SL.terms().items()})
if ZONES.ON and ZONES.APPROACH_ON:               # approach terms (acp/approach_terms.py); weights from ApproachWeights each step
    for _t in ZONES.AT.TERMS:
        G["app_" + _t] = 0.0
GOAL_R3, GOAL_T, STATION_STEPS = 0.2, 750, 50     # m; 15 s episodes; a station = 1 s inside the arrival disc
H_TOL, PSI_TOL, V_MIN = 0.2, float(os.environ.get("ACP_PSI_TOL", "0.5")), 0.1   # ACP_PSI_TOL (next run 0.17): standatgoal's heading tolerance
if NT.TURN_HEAD:                                 # next_terms (3a): heading along the path while walking, reward per second
    G["turn_head"] = float(os.environ.get("ACP_TURN_HEAD_W", "15.0"))
if SA.ON:                                        # slab19SA: stair alignment (per second) + weight-0 diagnostics
    G.update(SA.weights())
if SD.ON:                                        # slab19SD: descent edge stall (per second); the landing terms come with SL.terms()
    SD.check()
    G.update(SD.weights())
if NT.TURN_PROG:                                 # (3b): heading-error reduction at stations, reward per rad
    G["turn_prog"] = float(os.environ.get("ACP_TURN_PROG_W", "25.0"))
if NT.STABLE_MULT:                               # (6b) diagnostics only (weight 0): stability score, flat-family walking speed shares
    for _k in ("s_walk", "walk", "flat_walk", "flat_vsum", "flat_lt03", "flat_03_05", "flat_05_07", "flat_gt07"):
        G["dbg_" + _k] = 0.0
if NT.STABLE_WALK:                               # next_terms (6): calm walk (level torso, low sway / wobble) while walking, per second
    G["stable_walk"] = float(os.environ.get("ACP_STABLE_WALK_W", "10.0"))
if NT.ARM_STYLE:                                 # next_terms (8)-(10): arm style vs our Pico walks, arm pose band, arm wall contact
    G["arm_style"] = float(os.environ.get("ACP_ARM_STYLE_W", "1.0"))      # per second; the three together at most 5 % of move2goal
if NT.ARM_POSE:
    G["arm_pose"] = -float(os.environ.get("ACP_ARM_POSE_W", "0.5"))
if NT.ARM_WALL:
    G["arm_wall"] = -float(os.environ.get("ACP_ARM_WALL_W", "0.5"))
# POOL>
G.update(GAIT.G_terms())                        # fix31g: gait_stride (8 / s), arm_swing (4 / s), dbg_gait_* (0); empty when off
G.update(GSTY.G_terms())                        # gait_style (ACP_GAIT_STYLE_W / s), dbg_gs_*; empty when off
G.update(TARM.G_terms())                        # turn_rate_cap, arm_sym, arm_fwd (costs); empty when off
# <POOL
# PAD>
if PR.ON:                                        # gamepad-style routes: turn-rate band in pad turn phases; diagnostics (weight 0)
    G["pad_turn"] = PR.W_TURN
    for _k in ("pad", "pad_walk", "pad_stop", "pad_turn_ph", "pad_rate", "pad_v"):
        G["dbg_" + _k] = 0.0
    if PR.SIDEBACK:                              # side / back step phases (ACP_PAD_SIDEBACK): share of envs, speed toward the target
        for _k in ("pad_side", "pad_back", "pad_sb_v"):
            G["dbg_" + _k] = 0.0
# <PAD
# Stage-3 paper rules (env.paper_s3 = True, set by the trainer with --s3-paper; state/acp.md 17k):
S3_SUCC_XY, S3_SUCC_Z = 0.5, 0.1     # success / replay admission: within 0.5 m horizontally and 0.1 m vertically of the goal (Table S4, S5)
S3_CUT = 0.2                         # goal segments recorded only up to the first step within 0.2 m of the goal (Table S5)
S3_YAW = 0.4                         # goal-env reset yaw U(+-0.4 rad) (Table S2)
S3_DEMOTE = 1.0                      # demote when the closest qualifying distance (vertical error < 0.1 m) exceeds 1.0 m (Table S4)
STUMBLE_K, STUMBLE_C = 1.1, 1.0      # Table 3 stumbling: sum over feet 1[F_xy > 1.1 F_z + 1]
SLIP_T, SLIP_V = 0.026, 0.5          # Table 3 slippage: sum over feet 1[contact time > 0.026 s] 1[|v_foot| > 0.5 m/s]


def yaw_mat(R):
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*R.shape[:-2], 3, 3)


def mat_to_quat(R):
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    cand = torch.stack((1 + tr, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22), -1)
    i = cand.argmax(-1, keepdim=True)
    q_w = torch.stack((1 + tr, R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    q_x = torch.stack((R[..., 2, 1] - R[..., 1, 2], 1 + m00 - m11 - m22, R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0]), -1)
    q_y = torch.stack((R[..., 0, 2] - R[..., 2, 0], R[..., 0, 1] + R[..., 1, 0], 1 - m00 + m11 - m22, R[..., 1, 2] + R[..., 2, 1]), -1)
    q_z = torch.stack((R[..., 1, 0] - R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], 1 - m00 - m11 + m22), -1)
    q = torch.gather(torch.stack((q_w, q_x, q_y, q_z), -2), -2, i.unsqueeze(-1).expand(*i.shape[:-1], 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def rot_angle(Ra, Rb):
    tr = (Ra * Rb).sum((-1, -2))
    return torch.acos(((tr - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))


def _grid(nx, ny, x0, dev):
    xs = x0 + 0.1 * torch.arange(nx, device=dev, dtype=torch.float32)
    ys = 0.1 * (torch.arange(ny, device=dev, dtype=torch.float32) - (ny - 1) / 2)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return gx.flatten(), gy.flatten()


PAPER_DR = os.environ.get("ACP_PAPER_DR", "0") == "1"
# Sim-to-real randomisation round 2 (docs/TODO_next_training.md items 1, 3-6; real-X2 findings X7-X14), on with ACP_DR2=1:
# balance-input noise at SONIC's level (gravity +-0.05, angular velocity +-0.2 rad/s) plus a per-episode IMU tilt bias of up to
# 2.5 deg; kp x0.75-1.15 and kd x0.6-1.4 around the deployed gain set (the set itself unchanged); 5 % of control steps repeat the
# previous target (relay gaps; with the 0-20 ms delay up to 40 ms late); a horizontal velocity kick of 0.2-0.6 m/s every 5-10 s.
DR2 = os.environ.get("ACP_DR2", "0") == "1"
# Reset joint noise of goal environments, rad (default 0.2 = Table S2, as the reference environments). ACP_GOAL_RESET_Q=0.05 for the
# next run (user, 2026-11-27, on a robot that fell within 1.5 s of spawning on a stepping-stone deck: "avoid this if you can or
# fix it - we dont want those falls").
GOAL_RESET_Q = float(os.environ.get("ACP_GOAL_RESET_Q", "0.2"))   # data 2h: Table S2 items (state/acp.md 17d)


class AcpEnv:
    def __init__(self, data: Dataset, num_envs: int, seed: int = 0, njmax: int = 300, nconmax: int = 64, eval_mode: bool = False):
        self.data, self.N, self.eval_mode = data, num_envs, eval_mode
        self.motion, self.terrain = data.motion, data.terrain
        dev = self.dev = data.device
        N = num_envs
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        x2 = self.x2 = data.x2
        m = x2.model
        self.NJ = NJ = len(x2.joint_names)
        f32 = dict(device=dev, dtype=torch.float32)
        self.default_q = torch.tensor(x2.default_q, **f32)
        self.alpha = torch.tensor(x2.action_scale, **f32)
        self.kp0, self.kd0 = torch.tensor(x2.kp, **f32), torch.tensor(x2.kd, **f32)
        self.effort = torch.tensor(x2.effort, **f32)
        q_lo, q_hi = torch.tensor(x2.q_lo, **f32), torch.tensor(x2.q_hi, **f32)
        self.q_lo, self.q_hi = q_lo, q_hi
        mid, half = (q_lo + q_hi) / 2, (q_hi - q_lo) / 2
        self.soft_lo, self.soft_hi = mid - SOFT_LIMIT * half, mid + SOFT_LIMIT * half
        urdf = open(str(MJCF_PATH).replace("mjcf/x2_ultra.xml", "urdf/x2_ultra/x2_ultra.urdf").replace("mjcf\\x2_ultra.xml", "urdf/x2_ultra/x2_ultra.urdf")).read()
        vmax = {}
        for jm in re.finditer(r'<joint name="([^"]+)"(.*?)</joint>', urdf, re.S):
            lim = re.search(r'velocity="([-0-9.e]+)"', jm.group(2))
            if lim:
                vmax[jm.group(1)] = float(lim.group(1))
        self.qd_max = torch.tensor([vmax.get(n, 20.0) for n in x2.joint_names], **f32)

        d = mujoco.MjData(m)
        d.qpos[1], d.qpos[2], d.qpos[3], d.qpos[7:] = -50.0, 0.7, 1.0, x2.default_q
        mujoco.mj_forward(m, d)
        batch = {k: N for k in ("geom_friction", "body_ipos", "actuator_gainprm", "actuator_biasprm", "body_mass",
                                "body_inertia", "dof_armature")}
        self.wall_g = None
        self.pslot_g = None
        PK = data.terrain.K if getattr(data.terrain, "world_slots", False) else 0      # stage-1 props as per-world boxes (2026-11-30)
        if getattr(data, "wall_slots", 0) or PK:                          # per-world wall boxes (tall things of the env's own tile)
            batch.update({k: N for k in ("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb")})
        with wp.ScopedDevice(str(dev)):
            self.mm = mjw.put_model(m, batch_sizes=batch)
            self.dd = mjw.put_data(m, d, nworld=N, njmax=njmax, nconmax=nconmax)
        self.qpos, self.qvel, self.ctrl = wp.to_torch(self.dd.qpos), wp.to_torch(self.dd.qvel), wp.to_torch(self.dd.ctrl)
        self.friction = wp.to_torch(self.mm.geom_friction)
        if PK:
            self.pslot_g = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pslot_{i}") for i in range(PK)], device=dev)
        if getattr(data, "wall_slots", 0):
            self.wall_g = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"wslot_{i}") for i in range(data.wall_slots)], device=dev)
        if getattr(data, "wall_slots", 0) or PK:
            self.geom_pos, self.geom_quat, self.geom_size = wp.to_torch(self.mm.geom_pos), wp.to_torch(self.mm.geom_quat), wp.to_torch(self.mm.geom_size)
            # MuJoCo Warp (3.17) computes the world pose of world-body geoms once: a moved slot keeps colliding at its old place
            # (2026-11-28: a ball fell through a slot moved under it; the robot fell through stepping stones and, since 2026-11-27,
            # through every wall slot). The reset writes geom_xpos / geom_xmat of the slots as well.
            self.geom_xpos, self.geom_xmat = wp.to_torch(self.dd.geom_xpos), wp.to_torch(self.dd.geom_xmat)
            self.geom_rbound, self.geom_aabb = wp.to_torch(self.mm.geom_rbound), wp.to_torch(self.mm.geom_aabb)
        self.body_ipos = wp.to_torch(self.mm.body_ipos)
        self.gainprm, self.biasprm = wp.to_torch(self.mm.actuator_gainprm), wp.to_torch(self.mm.actuator_biasprm)
        self.body_mass, self.body_inertia = wp.to_torch(self.mm.body_mass), wp.to_torch(self.mm.body_inertia)
        self.dof_arm = wp.to_torch(self.mm.dof_armature)
        # simcheck (docs/TRACK_RULES.md "Simulator checks"): NaN, |qvel| > 200, a contact deeper than 5 cm or a body speed jump
        # over 20 m/s is a simulator fault: the episode is truncated (bootstrapped), not terminated
        root = int(m.body_rootid[1])
        self.robot_b = torch.tensor([b for b in range(1, m.nbody) if int(m.body_rootid[b]) == root], device=dev)
        self.fault_det = FaultDetector(N, dev, qvel_max=200.0, control_dt=m.opt.timestep * DECIMATION)
        # contacts (shared arrays over all worlds)
        c = self.dd.contact
        self.c_world, self.c_geom, self.c_frame = wp.to_torch(c.worldid), wp.to_torch(c.geom), wp.to_torch(c.frame)
        self.c_addr, self.efc_force, self.nacon = wp.to_torch(c.efc_address), wp.to_torch(self.dd.efc.force), wp.to_torch(self.dd.nacon)
        self.c_index = torch.arange(self.c_world.shape[0], device=dev)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        geom_body = torch.tensor(m.geom_bodyid, device=dev, dtype=torch.long)
        is_env_body = torch.tensor((m.body_mocapid >= 0) | (torch.arange(m.nbody).numpy() == 0), device=dev)
        self.geom_is_env = is_env_body[geom_body]
        # each geom -> which of the nine contact bodies it belongs to (-1: none). hands = the three wrist links
        nine = {"left_ankle_roll_link": 0, "right_ankle_roll_link": 1, "left_knee_link": 2, "right_knee_link": 3,
                "left_wrist_roll_link": 4, "left_wrist_pitch_link": 4, "left_wrist_yaw_link": 4, "right_wrist_roll_link": 5,
                "right_wrist_pitch_link": 5, "right_wrist_yaw_link": 5, "left_elbow_link": 6, "right_elbow_link": 7, "pelvis": 8}
        b2n = torch.full((m.nbody,), -1, dtype=torch.long, device=dev)
        for name, k in nine.items():
            if bid(name) >= 0:
                b2n[bid(name)] = k
        self.geom_nine = b2n[geom_body]
        # foot parts for the next-run terms (acp/next_terms.py): 0/1 = left/right toe tip, 2/3 = left/right heel + rear sole, -1 other;
        # contact_forces() then also fills F_part_xy / F_part_z (N, 4) when ACP_TOE_ONLY or ACP_DESCENT is on
        self.part_on = NT.TOE_ONLY or NT.DESC_ON
        gp = torch.full((m.ngeom,), -1, dtype=torch.long, device=dev)
        for k_, nm_ in enumerate(("left_ankle_roll_link", "right_ankle_roll_link")):
            b_ = bid(nm_)
            for g_ in range(m.ngeom):
                if int(m.geom_bodyid[g_]) == b_ and int(m.geom_contype[g_]) | int(m.geom_conaffinity[g_]):
                    pt_ = int(NT.foot_part(float(m.geom_pos[g_, 0])))
                    if pt_ >= 0:
                        gp[g_] = k_ + 2 * pt_
        self.geom_part = gp
        # POOL>
        self.ring_all = os.environ.get("ACP_RING_FACE_ALL", "0") == "1"     # fix31r: ring geoms (any label) -> foot 0 / 1
        self.F_ring_xy = torch.zeros(N, 2, device=dev)
        if self.ring_all:
            gr_ = torch.full((m.ngeom,), -1, dtype=torch.long, device=dev)
            for g_ in range(m.ngeom):
                nm_ = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or ""
                if "_ring_" in nm_ and (nm_.startswith("left_") or nm_.startswith("right_")):
                    gr_[g_] = 0 if nm_.startswith("left_") else 1
            if int((gr_ >= 0).sum()) != (22 if os.environ.get("ACP_TOE_CAP", "0") == "1" else 20):   # slab19: + 2 toe caps
                raise RuntimeError(f"ACP_RING_FACE_ALL=1 needs the foot ring (ACP_FOOT_RING=1): {int((gr_ >= 0).sum())} ring geoms")
            self.geom_ring = gr_
            self.geom_ring_toe = torch.tensor(["_ring_toe_" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or "")   # fix31m
                                               for g_ in range(m.ngeom)], dtype=torch.bool, device=dev)
            from gear_sonic.supermimic.assets import ring_geometry as _rgeo
            _rr, _ri = _rgeo()
            self.ring_true_d = -(float(_ri[0][1]) + float(_rr) - 0.148) + 0.002   # true contact: the outline at the face (2 mm tol.)
            self.c_dist = wp.to_torch(self.dd.contact.dist)
            self.F_ring_z = torch.zeros(N, 2, device=dev); self.F_true_xy = torch.zeros(N, 2, device=dev)
            self.F_true_z = torch.zeros(N, 2, device=dev); self.F_ring_toe_xy = torch.zeros(N, 2, device=dev)
            self.F_true_toe_xy = torch.zeros(N, 2, device=dev)
        # <POOL
        # POOL>
        self.pool_toe = POOL.ring_toe_parts(m, bid, dev) if POOL.Q_ON else None   # foot-ring toe spheres (ACP_POOL_Q contact events)
        self.F_ring, self.pool_ev, self.pool_batch = None, None, None
        # <POOL
        self.F_part_xy = torch.zeros(N, 4, device=dev); self.F_part_z = torch.zeros(N, 4, device=dev)
        self.torso = bid("torso_link")
        # arm terms (acp/next_terms.py 8-10): Pico arm library, Pico ranges, forearm bodies, gait-phase state, arm-trunk self-contact
        self.arm_terms = NT.ARM_STYLE or NT.ARM_POSE or NT.ARM_WALL
        if self.arm_terms:
            import json as _json
            import numpy as _np
            _jn = list(x2.joint_names)
            self.arm_ji = torch.tensor([_jn.index(n_) for n_ in ARMS.ARM_NAMES], device=dev)
            _lib = _np.load(NT.arm_data_path("arm_style_reference.npz"))
            assert [str(x_) for x_ in _lib["arm_joints"]] == ARMS.ARM_NAMES, "arm library joint order"
            _ap = _lib["arms_phase"]
            self.arm_tab = torch.tensor(NT.arm_table(_ap, _lib["step_feat_speed_yawrate_dur"][:, 0], _lib["lead_foot"]), device=dev)
            self.arm_w = torch.tensor([NT.W_PITCH if "shoulder_pitch" in n_ else 1.0 for n_ in ARMS.ARM_NAMES], device=dev)
            with open(NT.arm_data_path("arm_pico_ranges.json")) as fh_:
                _lo, _hi, _mg, self.arm_pi, _phi = NT.arm_ranges(_json.load(fh_), ARMS.ARM_NAMES, _ap)
            self.arm_lo, self.arm_hi, self.arm_m, self.arm_phi = (torch.tensor(x_, device=dev) for x_ in (_lo, _hi, _mg, _phi))
            self.arm_elb = [bid("left_elbow_link"), bid("right_elbow_link")]
            self.arm_wrp = [bid("left_wrist_pitch_link"), bid("right_wrist_pitch_link")]
            self.geom_trunk = (geom_body == self.torso) | (geom_body == bid("pelvis"))
            self.as_t = torch.zeros(N, device=dev); self.as_T = torch.full((N,), NT.STEP_T0, device=dev)
            self.as_lead = torch.zeros(N, dtype=torch.long, device=dev)
            self.F_arm_self = torch.zeros(N, 2, device=dev)
        robot_geom = torch.tensor((m.geom_bodyid > 0) & (m.body_mocapid[m.geom_bodyid] < 0), device=dev)
        self.robot_geom_ids = robot_geom.nonzero().squeeze(-1)
        self.friction[:, ~robot_geom, 0] = 1.0 if eval_mode else 0.3   # max-combined: the robot's value decides
        if self.terrain.num_slots:
            slot_ids = [bid(f"prop_slot_{i}") for i in range(self.terrain.num_slots)]
            self.slot_mocap = torch.tensor([int(m.body_mocapid[b]) for b in slot_ids], device=dev, dtype=torch.long)
            self.mocap_pos, self.mocap_quat = wp.to_torch(self.dd.mocap_pos), wp.to_torch(self.dd.mocap_quat)
        self._reset_mask = wp.zeros(N, dtype=bool, device=str(dev))
        self._reset_mask_t = wp.to_torch(self._reset_mask)
        self._graph = None

        # ---- domain randomisation, sampled once per environment (Table S2)
        u = self._u
        self.calib = torch.zeros(N, NJ, device=dev)
        self.delay = torch.zeros(N, 1, device=dev)
        if not eval_mode:
            self.friction[:, self.robot_geom_ids, 0] = u(N, 1, lo=0.3, hi=1.2)
            if PAPER_DR:
                mu = (self.friction[:, self.robot_geom_ids[:1], 0] + 1.0) * 0.5
                self.friction[:, self.robot_geom_ids, 0] = mu
                self.friction[:, ~robot_geom, 0] = mu
            leg = [bid(n) for n in x2_leg_bodies(m)]
            ms = u(N, len(leg), lo=0.85, hi=1.15)
            self.body_mass[:, leg] = self.body_mass[:, leg] * ms
            self.body_inertia[:, leg] = self.body_inertia[:, leg] * ms.unsqueeze(-1)
            add = u(N, lo=-2.0, hi=4.0)
            m0 = self.body_mass[:, self.torso].clone()
            self.body_mass[:, self.torso] = m0 + add
            self.body_inertia[:, self.torso] = self.body_inertia[:, self.torso] * ((m0 + add) / m0).unsqueeze(-1)
            self.body_ipos[:, self.torso] += torch.stack((u(N) * 0.025, u(N) * 0.05, u(N) * 0.05), -1)
            ankle = torch.tensor(["ankle" in n for n in x2.joint_names], device=dev)
            self.calib = u(N, NJ) * torch.where(ankle, 0.03, 0.01)
            self.dof_arm[:, 6:] = self.dof_arm[:, 6:] * u(N, NJ, lo=0.9, hi=1.1)
            kp, kd = self.kp0 * u(N, NJ, lo=0.9, hi=1.1), self.kd0 * u(N, NJ, lo=0.9, hi=1.1)
            if DR2:
                kp, kd = self.kp0 * u(N, NJ, lo=0.75, hi=1.15), self.kd0 * u(N, NJ, lo=0.6, hi=1.4)
            self.gainprm[:, :, 0] = kp
            self.biasprm[:, :, 1] = -kp
            self.biasprm[:, :, 2] = -kd
            self.delay = torch.randint(0, DECIMATION + 1, (N, 1), device=dev, generator=self.gen).float()  # 0..20 ms
        self.kp, self.kd = self.gainprm[:, :, 0].clone(), -self.biasprm[:, :, 2].clone()

        # ---- bookkeeping
        self.f = torch.zeros(N, dtype=torch.long, device=dev)
        self.goal_f = torch.zeros(N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(N, NJ, device=dev)
        self.a_prev2 = torch.zeros(N, NJ, device=dev)
        self.ctrl_prev = torch.zeros(N, NJ, device=dev)
        self.v_prev = torch.zeros(N, 9, 3, device=dev)
        self.c_prev = torch.ones(N, 9, dtype=torch.bool, device=dev)     # measured contact at the previous step
        self.tgt_prev = torch.zeros(N, 9, 3, device=dev)                 # commanded contact target (world) at the previous step
        self.occ_prev = torch.zeros(N, 9, dtype=torch.bool, device=dev)
        self.scan_off = torch.zeros(N, 1, device=dev)
        self.imu_bias = torch.zeros(N, 3, device=dev)                    # DR2: per-episode tilt bias added to the gravity input
        self.push_t = torch.full((N,), 10 ** 9, dtype=torch.long, device=dev)   # DR2: control steps until the next kick
        self.ep_hits = torch.zeros(N, dtype=torch.long, device=dev)      # clean hindsight: side-hit steps in the episode so far
        self.odo_off = torch.zeros(N, 3, device=dev)
        self.phase = torch.full((N,), CSI_INIT, device=dev)       # Curriculum State Initialization, per environment
        self.PROP = 6 + 3 * NJ
        self.hist = torch.zeros(N, HIST, self.PROP, device=dev)
        self.gx_a, self.gy_a = _grid(9, 7, -0.2, dev)             # tracker scan 0.8 x 0.6 m
        self.gx_c, self.gy_c = _grid(17, 11, -0.8, dev)           # planner / critic scan 1.6 x 1.0 m
        self.actor_dim = HIST * self.PROP + 63 + 27 + 3
        self.critic_dim = self.PROP + 187 + 3 + (6 + 2 * NJ) + 27 + 9
        self.csi = True
        self.fall_rule = False
        # stage 2 (set by the trainer): contact planner in the loop, input / reward schedules, hindsight recorder
        self.planner, self.rec, self.eta_obs, self.eta_rew = None, None, 0.0, 0.0
        self.plan_w = torch.zeros(N, 9, 3, device=dev)                   # planner targets (world), noise-free
        self.plan_m = torch.zeros(N, 9, dtype=torch.bool, device=dev)    # m_b: occupancy-gated, non-zero planner target
        self.tgt_held = torch.zeros(N, 9, 3, device=dev)                 # the commanded target before its last change
        self.held_ok = torch.zeros(N, 9, dtype=torch.bool, device=dev)
        self.air = torch.zeros(N, 9, dtype=torch.long, device=dev)       # control steps since the body's last measured contact
        self.plan_stats = torch.zeros(4, device=dev)                     # sums: target-vs-reference error, its count, fed share, steps
        self.stats = {}
        # stage 3: goal environments (set by setup_goals); per env: family, curriculum level and EMA, waypoint index, steps
        # inside the disc, success latch, closest approach to the final waypoint
        self.goal_env = torch.zeros(N, dtype=torch.bool, device=dev)
        self.g_fam = torch.zeros(N, dtype=torch.long, device=dev)
        self.g_level = torch.zeros(N, dtype=torch.long, device=dev)
        self.g_ema = torch.zeros(N, device=dev)
        self.g_wp = torch.zeros(N, dtype=torch.long, device=dev)
        self.g_stand = torch.zeros(N, dtype=torch.long, device=dev)
        # POOL>
        self.g_tst = torch.zeros(N, dtype=torch.long, device=dev)          # TURN_GATE: steps since entering the current turn station's disc
        self.tg_tmo, self.tg_tmo_last = None, None
        # <POOL
        self.turn_lifted = torch.zeros(N, dtype=torch.bool, device=dev)       # TURN_LOOK: a foot has lifted since this turn began
        self.rt_fail = torch.full((len(self.motion.names),), 0.5, device=dev)   # ROUTE_ADAPT: recent failure rate per goal route (EMA, starts at 0.5)
        self.rt_stats = torch.zeros(4, device=dev)                             # adaptive picks, their failure rates, the pool's mean, picks
        self.rt_run = torch.zeros(len(self.motion.names), device=dev)          # failures in a row per route
        self.rt_giveups = torch.zeros(len(self.motion.names), device=dev)      # times a route was sent back to the floor (a list of suspects)
        self.ref_contact_clip = (torch.tensor([any(k in n for k in REF_CONTACT_SETS) for n in self.motion.names], device=dev)
                                 if REF_CONTACT_SETS else None)
        self.turn_last = torch.full((N,), -1, dtype=torch.long, device=dev)    # TURN_LOOK: the foot that lifted last in this turn (-1 none)
        self.turn_last_err = torch.full((N,), 9.0, device=dev)                 # ACP_TURN_ALT_PROG: |heading error| at the last turn lift-off
        self.tp_err = torch.zeros(N, device=dev); self.tp_ok = torch.zeros(N, dtype=torch.bool, device=dev)   # ACP_TURN_PROG: last step
        self.tp_wp = torch.zeros(N, dtype=torch.long, device=dev)
        self.flat_fi = [i for i, f_ in enumerate(self.data.goal_families) if f_ in ("flat_turns", "corridor")]   # ACP_STABLE_MULT diagnostics
        self.gc_s = torch.zeros(N, dtype=torch.long, device=dev); self.gc_i = torch.zeros(N, dtype=torch.long, device=dev)   # ACP_GOAL_STAND_CAP counters
        self.i_wy = list(x2.joint_names).index("waist_yaw_joint") if "waist_yaw_joint" in x2.joint_names else -1
        self.g_reached = torch.zeros(N, dtype=torch.bool, device=dev)
        self.g_best = torch.full((N,), 1e3, device=dev)
        self.g_ptgt = torch.zeros(N, 9, 3, device=dev)
        self.goal_critic_dim = self.PROP + 3 + 187 + 3 + 3 + 27
        self.critic_goal = None
        self.paper_s3 = False                                         # stage-3 paper rules (S3_* above); off = previous behaviour
        self.g_succ = torch.zeros(N, dtype=torch.bool, device=dev)    # paper success latch (0.5 m / 0.1 m)
        self.c_steps = torch.zeros(N, 9, dtype=torch.long, device=dev)  # consecutive measured-contact steps per body (slippage)
        # PAD>
        self.pad = PR.PadState(N, dev, self.gen, self.data.goal_wp.shape[1]) if (PR.ON and not eval_mode and hasattr(self.data, "goal_wp")) else None
        self.pad_fi = [i for i, f_ in enumerate(self.data.goal_families) if f_ in PR.FAMS]
        # <PAD
        self.arm = None
        if ARMS.ON:                                                   # arm command: 28 more inputs for the actor and both critics
            self.arm = ARMS.ArmCommand(list(x2.joint_names), self.default_q, q_lo, q_hi, N, self.gen, dev, self.body_mass,
                                       [bid("left_wrist_yaw_link"), bid("right_wrist_yaw_link")], eval_mode)
            self.actor_dim += ARMS.DIM; self.critic_dim += ARMS.DIM; self.goal_critic_dim += ARMS.DIM
        self.foot_bids = [bid("left_ankle_roll_link"), bid("right_ankle_roll_link")]
        self.zones = ZONES.Zones(self) if ZONES.ON else None          # never an input: reward and metrics of goal envs only
        self.fh = (FH.FHLog(N, dev, self.zones._height if self.zones is not None else self.terrain.height)   # Q_stairs log only
                   if FH.ON else None)
        self.slq = SL.SlabQ(N, dev, self.zones._height) if (SL.ON and self.zones is not None) else None   # slab19: never an input
        self.sa = SA.StairAlign(self, N, dev) if (SA.ON and not eval_mode and hasattr(self.data, "goal_wp")) else None   # slab19SA
        if SD.ON:                                                     # slab19SD (acp/stair_descent.py)
            self.sd_dn = torch.zeros(N, dtype=torch.bool, device=dev)
            self.sd_st = SD.Stall(N, dev) if (SD.STALL and self.sa is not None) else None
            self.sd_fi = [i_ for i_, f_ in enumerate(self.data.goal_families) if f_ in SD.EDGE_FAMS] if hasattr(self.data, "goal_families") else []
            self.sd_n_edge = 0
            self.sd_moved = torch.zeros(N, dtype=torch.bool, device=dev)   # this episode started at a descent edge (logs / smoke)
        if self.slq is not None:
            self.slq.setup(self)                                      # scripted footholds per clip (tile info), source draw
        # POOL>
        self.gait = GAIT.Gait(self, x2.joint_names, N, dev) if GAIT.ON else None   # fix31g: never an input
        self.gsty = GSTY.GaitStyle(self, x2.joint_names, N, dev, self.default_q) if (GSTY.ON and self.gait is not None) else None   # never an input
        if GSTY.ON and self.gait is None:
            raise RuntimeError('ACP_GAIT_STYLE needs acp/gait.py on (its level-walking mask)')
        self.tarm = TARM.TurnArm(x2.joint_names, N, dev) if TARM.ON else None   # never an input
        # <POOL
        self.app_w = ZONES.AT.ApproachWeights() if (ZONES.ON and ZONES.APPROACH_ON) else None
        self.mdelay = LAT.MapDelay(N, dev, self.gen) if (LAT.ON and not eval_mode) else None

    def setup_goals(self, share):
        """Stage 3: a share of the environments (spread evenly over the ids, so the recorder's first ids hold both kinds)
        become goal environments; families round-robin; levels start at 0."""
        assert bool(self.data.is_goal.any()), "the data cfg has no goal tiles"
        id0 = getattr(self, "id0", 0)                                    # multi-GPU (acp/dist.py): global id of env 0, layout = slice of 1 GPU's
        i = torch.arange(self.N, device=self.dev, dtype=torch.float64) + id0
        self.goal_env = torch.floor((i + 1) * share) > torch.floor(i * share)
        k = torch.cumsum(self.goal_env.long(), 0) - 1 + (int(torch.floor(torch.tensor(float(id0), dtype=torch.float64) * share)) if id0 else 0)
        # Focus (ACP_GOAL_FAM_W="family:weight,..", integers, default 1 each; user, 2026-11-28, the forked focus run): a family with
        # weight w gets w turns in the repeating family pattern (interleaved, so the recorder's first envs still hold every family)
        fams = list(self.data.goal_families); wts = {f: 1 for f in fams}
        for kv in [x for x in os.environ.get("ACP_GOAL_FAM_W", "").split(",") if x]:
            f_, w_ = kv.split(":"); assert f_ in wts, f"ACP_GOAL_FAM_W: no family {f_}"; wts[f_] = int(w_)
        pat = [fi for r in range(max(wts.values())) for fi, f_ in enumerate(fams) if wts[f_] > r]
        pat_t = torch.tensor(pat, device=self.dev)
        self.g_fam = torch.where(self.goal_env, pat_t[k.clamp(min=0) % len(pat)], torch.zeros_like(k))

    # ------------------------------------------------------------ helpers
    def _u(self, *shape, lo=-1.0, hi=1.0):
        return torch.rand(*shape, device=self.dev, generator=self.gen) * (hi - lo) + lo

    def state(self):
        quat = self.qpos[:, 3:7]
        R = quat_wxyz_to_mat(quat / quat.norm(dim=-1, keepdim=True))
        return (self.qpos[:, :3].clone(), R, self.qvel[:, :3].clone(), mv3(R, self.qvel[:, 3:6]), self.qpos[:, 7:].clone(),
                self.qvel[:, 6:].clone())

    def _physics(self, ctrl_new):
        with PROF.sec("sim/physics"):
            self._physics_inner(ctrl_new)

    def _physics_inner(self, ctrl_new):
        k = self.delay
        if self.dev.type == "cpu":                                       # no captured graph on the CPU (small checks only)
            for j in range(DECIMATION):
                self.ctrl[:] = torch.where(j >= k, ctrl_new, self.ctrl_prev)
                if self.zones is not None and ZONES.PERT_ON:
                    self.zones.apply_pert(DT / DECIMATION)
                mjw.step(self.mm, self.dd)
            self.ctrl_prev.copy_(ctrl_new)
            return
        for j in range(DECIMATION):
            self.ctrl[:] = torch.where(j >= k, ctrl_new, self.ctrl_prev)
            if self.zones is not None and ZONES.PERT_ON:               # strike perturbation: foot force per substep (outside the graph)
                self.zones.apply_pert(DT / DECIMATION)
            if self._graph is None:
                with wp.ScopedDevice(str(self.dev)):
                    mjw.step(self.mm, self.dd)
                    with wp.ScopedCapture() as cap:
                        mjw.step(self.mm, self.dd)
                self._graph = cap.graph
                continue
            wp.capture_launch(self._graph)
        self.ctrl_prev.copy_(ctrl_new)

    def contact_forces(self):
        """(N, 9) vertical and horizontal contact force on each of the nine bodies from the terrain (floor, props,
        raster): normal force of every active robot-terrain contact (pyramidal cone: the sum of its rows)."""
        n = self.nacon[0]
        act = self.c_index < n
        g = self.c_geom.long()
        env0, env1 = self.geom_is_env[g[:, 0]], self.geom_is_env[g[:, 1]]
        nine = torch.where(env0, self.geom_nine[g[:, 1]], self.geom_nine[g[:, 0]])
        ok = act & (env0 ^ env1) & (nine >= 0)
        w = self.c_world.long().clamp(0, self.N - 1)
        addr = self.c_addr.long()
        fn = (self.efc_force[w.unsqueeze(-1), addr.clamp(min=0)] * (addr >= 0)).sum(-1)
        nrm = self.c_frame[:, 0, :]
        fz = (fn * nrm[:, 2]).abs() * ok
        fxy = (fn.unsqueeze(-1) * nrm[:, :2]).norm(dim=-1) * ok
        idx = w * 9 + nine.clamp(min=0)
        Fz = torch.zeros(self.N * 9, device=self.dev).index_add_(0, idx, fz).view(self.N, 9)
        Fxy = torch.zeros(self.N * 9, device=self.dev).index_add_(0, idx, fxy).view(self.N, 9)
        if self.part_on:                                                # toe tip / heel forces per foot (next_terms)
            rg = torch.where(env0, g[:, 1], g[:, 0])
            part = self.geom_part[rg]
            okp = (ok & (part >= 0)).float()
            ip = w * 4 + part.clamp(min=0)
            self.F_part_z = torch.zeros(self.N * 4, device=self.dev).index_add_(0, ip, fz * okp).view(self.N, 4)
            self.F_part_xy = torch.zeros(self.N * 4, device=self.dev).index_add_(0, ip, fxy * okp).view(self.N, 4)
        # POOL>
        if self.ring_all:                                               # fix31r: horizontal force on all ring spheres per foot
            rg2_ = self.geom_ring[torch.where(env0, g[:, 1], g[:, 0])]
            okr2_ = (ok & (rg2_ >= 0)).float()
            self.F_ring_xy = torch.zeros(self.N * 2, device=self.dev).index_add_(0, w * 2 + rg2_.clamp(min=0), fxy * okr2_).view(self.N, 2)
            ix2_ = w * 2 + rg2_.clamp(min=0)                            # fix31m: padded z, true-size (deep) contacts, toe spheres
            deep_ = okr2_ * (self.c_dist <= self.ring_true_d).float()
            toe2_ = self.geom_ring_toe[torch.where(env0, g[:, 1], g[:, 0])].float()
            z2_ = lambda v_: torch.zeros(self.N * 2, device=self.dev).index_add_(0, ix2_, v_).view(self.N, 2)   # noqa: E731
            self.F_ring_z, self.F_true_xy, self.F_true_z = z2_(fz * okr2_), z2_(fxy * deep_), z2_(fz * deep_)
            self.F_ring_toe_xy, self.F_true_toe_xy = z2_(fxy * okr2_ * toe2_), z2_(fxy * deep_ * toe2_)
        # <POOL
        if self.arm_terms and NT.ARM_POSE:                              # arm pressed to the body: forearm / hand vs torso / pelvis
            t0, t1 = self.geom_trunk[g[:, 0]], self.geom_trunk[g[:, 1]]
            armn = torch.where(t1, self.geom_nine[g[:, 0]], self.geom_nine[g[:, 1]])
            oks = (act & ~env0 & ~env1 & (t0 ^ t1) & (armn >= 4) & (armn <= 7)).float()
            ia = w * 2 + (armn.clamp(min=4) - 4) % 2                          # 4, 6 -> left; 5, 7 -> right
            self.F_arm_self = torch.zeros(self.N * 2, device=self.dev).index_add_(0, ia, fn.abs() * oks).view(self.N, 2)
        # POOL>
        if getattr(self, "pool_toe", None) is not None:                 # foot-ring toe spheres vs terrain: total contact force per foot
            rt_ = self.pool_toe[torch.where(env0, g[:, 1], g[:, 0])]
            okr = (ok & (rt_ >= 0)).float()
            self.F_ring = torch.zeros(self.N * 2, device=self.dev).index_add_(0, w * 2 + rt_.clamp(min=0), (fz + fxy) * okr).view(self.N, 2)
        # <POOL
        return Fz, Fxy

    def _scan(self, p, R, gx, gy):
        with PROF.sec("env/height_scan"):
            return self._scan_inner(p, R, gx, gy)

    def _scan_inner(self, p, R, gx, gy):
        heading = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        c, s = torch.cos(heading), torch.sin(heading)
        wx = p[:, :1] + c[:, None] * gx - s[:, None] * gy
        wy = p[:, 1:2] + s[:, None] * gx + c[:, None] * gy
        return (self.terrain.height(wx, wy, self.motion.clip_id[self.f], seen=True) - p[:, 2:3]).clamp(-2.0, 2.0)   # seen: ACP_SEEN_FOOTMAX

    # ------------------------------------------------------------ resets

    def _put_slots(self, ids, g, Wb):
        """Write per-world static box slots g (K geom ids) of worlds ids from Wb (n, K, 10: centre, half extents, quat wxyz)."""
        ix = ids.unsqueeze(-1)
        self.geom_pos[ix, g] = Wb[..., :3]
        self.geom_size[ix, g] = Wb[..., 3:6]
        self.geom_quat[ix, g] = Wb[..., 6:10]
        self.geom_rbound[ix, g] = Wb[..., 3:6].norm(dim=-1)
        self.geom_aabb[ix, g, 0] = 0.0
        self.geom_aabb[ix, g, 1] = Wb[..., 3:6]
        qw, qx, qy, qz = Wb[..., 6], Wb[..., 7], Wb[..., 8], Wb[..., 9]          # wxyz -> rotation matrix, world pose of the slots
        Rw = torch.stack((torch.stack((1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)), -1),
                          torch.stack((2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)), -1),
                          torch.stack((2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)), -1)), -2)
        # MuJoCo Warp computes world-body geom poses once: write geom_xpos / xmat too (see __init__)
        self.geom_xpos[ix, g] = Wb[..., :3]
        self.geom_xmat[ix, g] = Rw.to(self.geom_xmat.dtype)
    def reset(self, ids):
        n, m = len(ids), self.motion
        if n == 0:
            return
        clip = torch.multinomial(self.data.clip_w, n, replacement=True, generator=self.gen)
        gsel = self.goal_env[ids]
        if bool(gsel.any()):                                         # stage 3: a tile of the env's family at its level
            gi = ids[gsel]
            fam, lvl = self.g_fam[gi], self.g_level[gi]
            if LEVEL_PIN and LEVEL_PIN_P > 0:                        # slab19E: pinned-level episodes (real 4x4 size)
                if getattr(self, "pin_lvl", None) is None:
                    fl_ = list(self.data.goal_families)
                    self.pin_lvl = torch.tensor([min(LEVEL_PIN.get(f_, -1), int(self.data.goal_nlev[i_]) - 1) for i_, f_ in enumerate(fl_)], device=self.dev)
                    self.g_pin = torch.zeros(self.N if hasattr(self, "N") else len(self.g_level), dtype=torch.bool, device=self.dev)
                pl_ = self.pin_lvl[fam]
                pin_ = (pl_ >= 0) & (torch.rand(len(gi), device=self.dev, generator=self.gen) < LEVEL_PIN_P)
                lvl = torch.where(pin_, pl_, lvl)
                self.g_pin[gi] = pin_
            cnt = self.data.goal_pool_n[fam, lvl]
            k = (torch.rand(len(gi), device=self.dev, generator=self.gen) * cnt).long().clamp(max=cnt - 1)
            clip = clip.clone()
            clip[gsel] = self.data.goal_pool[fam, lvl, k]
            if ROUTE_ADAPT > 0:                                      # priority to failing routes (user, 2026-11-28: "give priority (some
                # percent of routes using the adaptive sampling) to routes that are failing a lot rather than picking up already
                # successful routes again and again"): a share ROUTE_ADAPT of the picks draws the route within the robot's family
                # and level in proportion to its recent failure rate (floor 0.05, so a mastered route is still seen); the rest stay
                # uniform. Whole routes only; nothing inside a route or a clip is cut.
                pool = self.data.goal_pool[fam, lvl]                                  # (n, P) route (clip) ids, valid up to cnt
                w = self.rt_fail[pool].clamp(min=0.05)
                w = w * (torch.arange(pool.shape[1], device=self.dev)[None, :] < cnt[:, None]).float()
                # as SONIC's max_prob_per_motion ("prevents a single broken / impossible motion from dominating"): no route gets more
                # than ROUTE_ADAPT_CAP times the pool's mean weight
                w = torch.minimum(w, ROUTE_ADAPT_CAP * w.sum(-1, keepdim=True) / cnt[:, None].float())
                ka = torch.multinomial(w, 1, generator=self.gen).squeeze(-1)
                use_a = torch.rand(len(gi), device=self.dev, generator=self.gen) < ROUTE_ADAPT
                picked = torch.where(use_a, pool.gather(1, ka.unsqueeze(-1)).squeeze(-1), clip[gsel])
                self.rt_stats += torch.stack((use_a.float().sum(), self.rt_fail[picked].sum(), (self.rt_fail[pool] * (w > 0)).sum(-1).div(cnt.float()).sum(), torch.tensor(float(len(gi)), device=self.dev)))
                clip[gsel] = picked
        # POOL>
        if getattr(self, "pool_batch", None) is not None and bool(gsel.any()):   # ACP_POOL_BATCH: most goal resets on batch routes
            clip = clip.clone()
            lv_pb = torch.where(self.g_pin[ids[gsel]], self.pin_lvl[self.g_fam[ids[gsel]]], self.g_level[ids[gsel]]) if getattr(self, "g_pin", None) is not None else self.g_level[ids[gsel]]
            clip[gsel] = self.pool_batch.pick(self.g_fam[ids[gsel]], lv_pb, clip[gsel], self.gen,
                                              rec=(ids[gsel] < self.rec.n) if self.rec is not None else None)
        # <POOL
        fc_ = getattr(self, "force_clip", None)                    # harvest: the route of each env is fixed (inert unless set)
        if fc_ is not None and bool(gsel.any()):
            clip = clip.clone(); clip[gsel] = fc_[ids[gsel]]
        if self.eval_mode:
            ph = torch.zeros(n, device=self.dev)
        elif self.csi:
            ph = self.phase[ids]
        else:
            ph = self._u(n, lo=0.0, hi=0.98)
            if self.rec is not None:                                 # recorder environments start in the first 10 % (paper:
                ph = torch.where(ids < self.rec.n, ph * (0.1 / 0.98), ph)   # only such episodes enter the hindsight buffer)
        ph = torch.where(gsel, torch.zeros_like(ph), ph)
        if self.paper_s3:                                            # Table S2: initial phase fixed at 0 in stage 3 (all envs)
            ph = torch.zeros_like(ph)
        frames = m.clip_start[clip] + (ph * (m.clip_len[clip] - 1).float()).long()
        frames = torch.minimum(frames, m.clip_end[clip] - 1)
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.paper_s3 and (not self.eval_mode or getattr(self, "harvest_yaw", False)) and bool(gsel.any()):  # Table S2: goal-env reset yaw U(+-0.4 rad) about the spawn
            dy = torch.where(gsel, self._u(n) * S3_YAW, torch.zeros(n, device=self.dev))
            cz, sz, o, z = dy.cos(), dy.sin(), torch.ones_like(dy), torch.zeros_like(dy)
            Rz = torch.stack((torch.stack((cz, -sz, z), -1), torch.stack((sz, cz, z), -1), torch.stack((z, z, o), -1)), -2)
            R, v, w = Rz @ R, (Rz @ v.unsqueeze(-1)).squeeze(-1), (Rz @ w.unsqueeze(-1)).squeeze(-1)
        if getattr(self, "sa", None) is not None and SA.SIDE_P > 0 and bool(gsel.any()):   # slab19SA: rail-side starts on stair flights
            p = self.sa.side_shift(p, clip, gsel, self.gen)
        if SD.EDGE_P > 0 and getattr(self, "sa", None) is not None and bool(gsel.any()):   # slab19SD: descent starts at the top edge
            esel = torch.zeros_like(gsel)
            for fi_ in self.sd_fi:
                esel = esel | (gsel & (self.g_fam[ids] == fi_))
            p, emv_, _ = SD.edge_shift(self.sa, p, R, clip, esel, self.gen, self.data.goal_wp[clip, 0, :2])
            self.sd_n_edge = int(emv_.sum())
            self.sd_moved[ids] = emv_
        if not self.eval_mode:
            qn = self._u(n, self.NJ) * 0.2                         # Table S2: reset joint position
            if GOAL_RESET_Q < 0.2:                                 # goal envs spawn standing on small decks and stones: +-0.2 rad on
                qn = torch.where(gsel.unsqueeze(-1), qn * (GOAL_RESET_Q / 0.2), qn)   # every joint tipped some over at once (2026-11-27)
            q = q + qn
            p[:, 2] += self._u(n, lo=0.0, hi=0.05)                 # reset base height
        q = torch.maximum(torch.minimum(q, self.q_hi), self.q_lo)
        self._reset_mask_t.zero_()
        self._reset_mask_t[ids] = True
        mjw.reset_data(self.mm, self.dd, self._reset_mask)
        self.qpos[ids, :3], self.qpos[ids, 3:7], self.qpos[ids, 7:] = p, mat_to_quat(R), q
        self.qvel[ids, :3] = v
        self.qvel[ids, 3:6] = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        self.qvel[ids, 6:] = qd
        if self.terrain.num_slots:
            pos, quat = self.terrain.mocap(clip)
            self.mocap_pos[ids.unsqueeze(-1), self.slot_mocap] = pos
            self.mocap_quat[ids.unsqueeze(-1), self.slot_mocap] = quat
        if self.wall_g is not None:                                   # this world's tall boxes: the walls, rails, posts of its tile
            self._put_slots(ids, self.wall_g, self.data.goal_walls[clip])     # (n, K, 10): centre, half extents, quaternion wxyz
        if self.pslot_g is not None:                                  # this world's clip props: every box, full rotation (2026-11-30)
            self._put_slots(ids, self.pslot_g, self.terrain.world_boxes(clip))
        self.ctrl[ids] = q + self.calib[ids]
        self.ctrl_prev[ids] = self.ctrl[ids]
        self.f[ids], self.ep_step[ids] = frames, 0
        # POOL>
        if getattr(self, 'gait', None) is not None:                  # fix31g
            self.gait.reset(ids)
        if getattr(self, 'gsty', None) is not None:                  # gait style: windows restart with the episode
            self.gsty.reset(ids)
        if getattr(self, 'tarm', None) is not None:                  # turn cap / arm symmetry: filters restart with the episode
            self.tarm.reset(ids)
        # <POOL
        if self.zones is not None:
            self.zones.reset(ids)
        if getattr(self, "slq", None) is not None:                   # slab19: per-episode latches, foothold source of the episode
            self.slq.reset(ids)
            if getattr(self, "sd_st", None) is not None:              # slab19SD: edge-stall timer
                self.sd_st.reset(ids)
            if getattr(self, "goal_env", None) is not None:
                self.slq.draw_source(ids, self.goal_env, self.g_fam)
        # POOL>
        if getattr(self, "zones_ref", None) is not None:             # smpf r4: reference-env grading instance
            self.zones_ref.reset(ids)
        # <POOL
        self.tp_ok[ids] = False; self.turn_last_err[ids] = 9.0
        self.gc_s[ids] = 0; self.gc_i[ids] = 0
        if self.arm_terms:
            self.as_t[ids] = 0.0; self.as_T[ids] = NT.STEP_T0; self.as_lead[ids] = 0
        if self.mdelay is not None:
            self.mdelay.reset(ids)
        look = torch.randint(LOOKAHEAD[0], LOOKAHEAD[1] + 1, (n,), device=self.dev, generator=self.gen)
        self.goal_f[ids] = look                                     # per-episode lookahead (frames)
        self.a_prev[ids], self.a_prev2[ids] = 0.0, 0.0
        self.scan_off[ids] = 0.0 if self.eval_mode else self._u(n, 1) * 0.1
        if DR2 and not self.eval_mode:
            tilt = math.radians(2.5) * self._u(n, 2)                    # small-angle roll / pitch bias of the IMU
            self.imu_bias[ids] = torch.cat((tilt, torch.zeros(n, 1, device=self.dev)), -1)
            self.push_t[ids] = torch.randint(250, 501, (n,), device=self.dev, generator=self.gen)
        if PAPER_DR and not self.eval_mode:
            rr = 0.05 * ((self._u(n, 1) + 1.0) * 0.5).sqrt(); th = self._u(n, 1) * math.pi
            self.odo_off[ids] = torch.cat((rr * th.cos(), rr * th.sin(), self._u(n, 1) * 0.05), -1)
        S = tuple(x[ids] for x in self.state())
        self.v_prev[ids] = self.data.body_points(S)[1]
        self.c_prev[ids] = True
        self.tgt_prev[ids], self.occ_prev[ids], self.held_ok[ids], self.plan_m[ids] = 0.0, False, False, False
        self.air[ids] = 0
        self.g_wp[ids], self.g_stand[ids], self.g_reached[ids], self.g_best[ids] = 0, 0, False, 1e3
        # POOL>
        self.g_tst[ids] = 0                                                # TURN_GATE
        # <POOL
        self.g_succ[ids], self.c_steps[ids] = False, 0
        self.ep_hits[ids] = 0
        if self.rec is not None:
            cl = self.motion.clip_id[self.f[ids]]
            d0 = None
            if self.paper_s3:                                         # initial horizontal distance to the goal (eviction quality):
                d = self.data                                         # goal envs: spawn -> final waypoint; reference envs: start -> clip end
                fin = d.goal_wp[cl, (d.goal_n[cl] - 1).clamp(min=0)]
                d0 = torch.where(gsel, (fin[:, :2] - p[:, :2]).norm(dim=-1), (m.root_p[m.clip_end[cl]][:, :2] - p[:, :2]).norm(dim=-1))
            self.rec.start(ids, cl, d0)                               # source clip, for balanced replay sampling
            # POOL>
            if getattr(self, "pool_ev", None) is not None:
                self.pool_ev.reset(ids[ids < self.rec.n])
            # <POOL
        # PAD>
        if getattr(self, "pad", None) is not None:                    # gamepad-style route: drawn per episode among eligible goal envs
            cl_ = self.motion.clip_id[self.f[ids]]
            el = gsel & (self.g_level[ids] <= PR.LEVEL_MAX)
            for fi_ in self.pad_fi:
                el = el | (gsel & (self.g_fam[ids] == fi_))
            if fc_ is not None:
                el = el & False                                       # harvest: fixed routes, never pad-driven
            pm_ = self.pad.reset(ids, el, self.data.goal_wp[cl_], self.data.goal_n[cl_], p, torch.atan2(R[:, 1, 0], R[:, 0, 0]))
            if self.rec is not None:                                  # flag the episodes being recorded (state 1 = just started)
                if not hasattr(self.rec, "pad"):
                    self.rec.pad = torch.zeros(self.rec.n, dtype=torch.bool, device=self.dev)
                mr = ids < self.rec.n
                ir = ids[mr]
                st_ = self.rec.state[ir] == 1
                self.rec.pad[ir[st_]] = pm_[mr][st_]
        # <PAD
        self.hist[ids] = self._proprio(S, self.a_prev[ids], ids, noise=not self.eval_mode).unsqueeze(1).expand(-1, HIST, -1)
        if self.arm is not None:
            self.arm.reset(ids, gsel)
        if hasattr(self, "fault_det"):                                # every reset clears the simcheck detector (tools reset envs
            self.fault_det.reset(ids)                                   # directly; the trainer also does it after its own reset)

    def reset_all(self):
        self.reset(torch.arange(self.N, device=self.dev))

    # ------------------------------------------------------------ observations
    def _proprio(self, S, a_prev, ids=None, noise=True):
        p, R, v, w, q, qd = S
        calib = self.calib if ids is None else self.calib[ids]
        wb = mtv3(R, w)
        grav = -R[..., 2, :]                                         # R^T (0, 0, -1)
        dq = q - self.default_q + calib
        if noise and DR2:
            n = q.shape[0]
            wb = wb + self._u(n, 3) * 0.2
            grav = grav + self._u(n, 3) * 0.05 + (self.imu_bias if ids is None else self.imu_bias[ids])
            dq = dq + self._u(n, self.NJ) * 0.01
            qd = qd + self._u(n, self.NJ) * 1.5
        elif noise:
            n = q.shape[0]
            wb = wb + self._u(n, 3) * 0.05
            grav = grav + self._u(n, 3) * 0.0125
            dq = dq + self._u(n, self.NJ) * 0.01
            qd = qd + self._u(n, self.NJ) * 1.5
        return torch.cat((wb, grav, dq, qd, a_prev), -1)

    def observe(self):
        """(actor obs, critic obs) for the current state."""
        S = self.state()
        p, R, v, w, q, qd = S
        f, m, d = self.f, self.motion, self.data
        H = yaw_mat(R)
        noise = not self.eval_mode
        # contact targets: reference-derived next contacts, body-yaw frame, zero when none
        occ = d.occ[f]
        ref_w = d.next[f]
        p_o = p + self.odo_off if (noise and PAPER_DR) else p      # odometry estimate (Table S2)
        tgt = mtv3(H.unsqueeze(1), ref_w - p_o.unsqueeze(1))
        # goal command: bounded direction to the reference root 0.5-1.5 s ahead + relative heading
        g = torch.minimum(f + self.goal_f, m.clip_end[m.clip_id[f]])
        dxy = mtv3(H, m.root_p[g] - p_o)[:, :2]
        dxy = dxy / dxy.norm(dim=-1, keepdim=True).clamp(min=GOAL_R)
        Rg = m.root_R[g]
        dpsi = torch.atan2(Rg[:, 1, 0], Rg[:, 0, 0]) - torch.atan2(R[:, 1, 0], R[:, 0, 0])
        dpsi = torch.remainder(dpsi + math.pi, 2 * math.pi) - math.pi
        goal = torch.cat((dxy, dpsi.unsqueeze(-1)), -1)
        gm = self.goal_env
        if bool(gm.any()):                                           # stage 3: towards the current waypoint, its heading
            wpt, dist, gxy = self._waypoint(p)
            gd = mtv3(H, torch.cat((gxy, torch.zeros_like(dist).unsqueeze(-1)), -1))[:, :2] / dist.clamp(min=GOAL_R3).unsqueeze(-1) * getattr(self, "goal_scale", 1.0)   # harvest: goal length
            gpsi = torch.remainder(wpt[:, 3] - torch.atan2(R[:, 1, 0], R[:, 0, 0]) + math.pi, 2 * math.pi) - math.pi
            goal = torch.where(gm.unsqueeze(-1), torch.cat((gd, gpsi.unsqueeze(-1)), -1), goal)
            # PAD>
            if getattr(self, "pad", None) is not None:                # pad envs (not yet at the route end): PadGoal's (gx, gy, dpsi)
                pg_, pa_ = self.pad.obs_goal(p, torch.atan2(R[:, 1, 0], R[:, 0, 0]))
                goal = torch.where(pa_.unsqueeze(-1), pg_ * getattr(self, "goal_scale", 1.0), goal)
            # <PAD
        goal_clean = goal.clone()
        scan = self._scan(p, R, self.gx_a, self.gy_a)
        if self.mdelay is not None:                                  # late map (ACP_MAP_DELAY): before the noise, as a real late frame
            scan = self.mdelay("tracker", scan)
        if noise:
            tgt = tgt + self._u(self.N, 9, 3) * 0.1
            goal = goal + self._u(self.N, 3) * 0.2
            # paper: per-step Gaussian noise and a per-episode elevation offset; Table S2 gives U(-0.1, 0.1) m for the
            # tracker scan: read here as the per-episode offset, with the planner's N(0, 0.03) as the per-step noise
            if PAPER_DR:
                scan = scan + self.scan_off + self._u(*scan.shape) * 0.1
            else:
                scan = scan + self.scan_off + torch.randn(scan.shape, device=self.dev, generator=self.gen) * 0.03
        tgt = tgt * occ.unsqueeze(-1)
        cmd_w, cmd_ok = ref_w, occ
        if self.planner is not None:                                 # stage 2: planner contacts with probability eta_obs
            scan17 = self._scan(p, R, self.gx_c, self.gy_c)
            if self.mdelay is not None:
                scan17 = self.mdelay("planner", scan17)
            if noise:
                scan17 = scan17 + torch.randn(scan17.shape, device=self.dev, generator=self.gen) * 0.03
            # POOL>
            if ALT.ON:                                                # partc:kc decode also keeps the feet's top-KC points
                self.planner.alt_kc = ALT.KC
            # <POOL
            with torch.no_grad(), PROF.sec("planner/forward"):
                ptgt, pocc = self.planner.decode(self.hist.flatten(1), goal, scan17)
            # POOL>
            if ALT.ON:                                                # partc:apply rank-2 point for feet at a stored bad spot
                ptgt = ALT.env_apply(self, ptgt, pocc, p, H)
            # <POOL
            pm = pocc > 0.5
            if getattr(self, "slq", None) is not None and not self.eval_mode and bool(gm.any()):   # slab19: foothold sources
                _src0 = self.slq.src.clone()
                if SL.JIT:                                            # raw planner episodes: per-episode foothold jitter
                    ptgt = self.slq.jitter(ptgt, pm, p, H, self.goal_env & (_src0 == SL.SRC_RAW), self.g_fam, list(self.data.goal_families),
                                           self.motion.clip_id[self.f])
                _u = torch.stack((H[:, 0, 0], H[:, 1, 0]), -1)       # walking direction for the cleanup: the heading
                ptgt, pm = self.slq.override(ptgt, pm, p, H, self.goal_env, self.motion.clip_id[self.f], _u)
            self.plan_w, self.plan_m = p.unsqueeze(1) + mv3(H.unsqueeze(1), ptgt), pm
            self.g_ptgt = ptgt * pm.unsqueeze(-1)                      # stage 3: plan input of V_fs
            # diagnostic (user, 2026-11-28: "It should be impossible for the planner to suggest to take a contact point in mid air in
            # between the stepping stones. Which suggests it is not getting the height map input correctly"): per goal env, how many
            # planned FOOT targets there are and how many lie on ground more than 0.25 m below the current waypoint's surface (a pit
            # or gap floor), and how many float more than 0.10 m above the terrain under them (mid-air)
            if bool(gm.any()):
                fw = self.plan_w[:, :2]                                              # (N, 2, 3) world
                gz = self.terrain.height(fw[..., 0], fw[..., 1], m.clip_id[f])       # terrain under each planned foot target
                wz = self._waypoint(p)[0][:, 2:3]
                okf = pm[:, :2] & gm.unsqueeze(-1)
                self.tgt_stats = torch.stack((okf.float().sum(-1), (okf & (gz < wz - 0.25)).float().sum(-1), (okf & (fw[..., 2] - gz > 0.10)).float().sum(-1)), -1)
            use = torch.rand(self.N, device=self.dev, generator=self.gen) < self.eta_obs
            if getattr(self, "probe", None) is not None:              # probe envs: planner contacts always (2026-11-12)
                use = use | self.probe
            if self.ref_contact_clip is not None:                      # REF_CONTACT: listed reference sets keep their own contacts
                rc = self.ref_contact_clip[self.motion.clip_id[self.f]] & (torch.rand(self.N, device=self.dev, generator=self.gen) < REF_CONTACT_P)
                use = use & ~rc
            use = use | gm                                            # stage 3 goal envs: planner contacts only (none in stage 2)
            # POOL>
            if ALT.ON and getattr(self, "alt", None) is not None:   # partc:used substitutions that reach a commanded step
                self.alt.used(use, self.ep_step)
            # <POOL
            ptgt_o = ptgt + self._u(self.N, 9, 3) * 0.1 * pm.unsqueeze(-1).float() if (noise and PAPER_DR) else ptgt
            tgt = torch.where(use[:, None, None], ptgt_o, tgt)     # the complete command is switched, not interpolated
            cmd_w, cmd_ok = torch.where(use[:, None, None], self.plan_w, ref_w), torch.where(use[:, None], pm, occ)
            both = pm & occ
            self.plan_stats += torch.stack((((self.plan_w - ref_w).norm(dim=-1) * both).sum(), both.float().sum(), use.float().mean(),
                                            torch.ones((), device=self.dev)))
            if self.rec is not None:
                with PROF.sec("planner/recorder"):
                    self.rec.observe(self, S, goal, scan17)
        # commanded target per body (world), and the one before its last change, for the contact placement error
        changed = self.occ_prev & ((cmd_w - self.tgt_prev).norm(dim=-1) > 0.05)
        self.tgt_held = torch.where(changed.unsqueeze(-1), self.tgt_prev, self.tgt_held)
        self.held_ok = self.held_ok | changed
        self.tgt_prev, self.occ_prev = cmd_w, cmd_ok
        actor = torch.cat((self.hist.flatten(1), scan, tgt.flatten(1), goal), -1)
        # critic
        rp, rR, rv, rw, rq, rqd = m.ref_state(f)
        ref_pts = d.body_points((rp, rR, rv, rw, rq, rqd))[0]
        ref_rel = mtv3(H.unsqueeze(1), ref_pts - p.unsqueeze(1))
        scan17c = self._scan(p, R, self.gx_c, self.gy_c)
        critic = torch.cat((self._proprio(S, self.a_prev, noise=False), scan17c, mtv3(R, v),
                            mtv3(H, rv), mtv3(H, rw), rq - self.default_q, rqd, ref_rel.flatten(1), d.contact[f].float()), -1)
        ao = None
        if self.arm is not None:                                     # arm command, appended at the end of each input
            ao = self.arm.update(q, rq, gm)
            actor, critic = torch.cat((actor, ao), -1), torch.cat((critic, ao), -1)
        if bool(gm.any()):                                           # V_fs (stage 3): no reference; goal, distance, height, time, plan
            wpt, dist, _ = self._waypoint(p)
            dz = p[:, 2] - (wpt[:, 2] + d.stand_root_h)
            # PAD>
            if getattr(self, "pad", None) is not None:                # pad envs: remaining route length, time net of stop / turn phases
                dist = torch.where(self.pad.mask, (self.pad.tot() - self.pad.s).clamp(min=0.0), dist)
            # <PAD
            self.critic_goal = torch.cat((self._proprio(S, self.a_prev, noise=False), mtv3(R, v), scan17c, goal_clean,
                                          torch.stack((dist, dz, self.ep_step.float() / d.goal_T[m.clip_id[self.f]].float()), -1), self.g_ptgt.flatten(1)), -1)
            # PAD>
            if getattr(self, "pad", None) is not None:
                tf_ = (self.ep_step - self.pad.extra).float() / d.goal_T[m.clip_id[self.f]].float()
                self.critic_goal[:, self.PROP + 3 + 187 + 3 + 2] = torch.where(self.pad.mask, tf_, self.critic_goal[:, self.PROP + 3 + 187 + 3 + 2])
            # <PAD
            if ao is not None:
                self.critic_goal = torch.cat((self.critic_goal, ao), -1)
        return actor, critic

    def _waypoint(self, p):
        """Current waypoint (N, 5) of the goal environments, horizontal distance to it and the world vector to it."""
        cid = self.motion.clip_id[self.f]
        wpt = self.data.goal_wp[cid, self.g_wp.clamp(max=self.data.goal_wp.shape[1] - 1)]
        gxy = wpt[:, :2] - p[:, :2]
        # PAD>
        if getattr(self, "pad", None) is not None:                    # pad envs: the moving target / the stop or turn anchor
            pw_, pa_ = self.pad.waypoint(p)
            wpt = torch.where(pa_.unsqueeze(-1), pw_, wpt)
            gxy = wpt[:, :2] - p[:, :2]
        # <PAD
        return wpt, gxy.norm(dim=-1), gxy

    # ------------------------------------------------------------ step
    # POOL>
    def _ref_fam_table(self, dev):
        """smpf r4: per data set -> (goal family index used to grade its walks, source 1 harvest / 2 other reference)."""
        import os as _os
        fams = list(self.data.goal_families)
        blk = fams.index("blocks") if "blocks" in fams else 0
        stair = next((fams.index(f) for f in ("ext_stairs", "stairs_up", "stairs_down") if f in fams), blk)
        tbl, src = [], []
        for nm in self.data.set_names:
            base, _, f_ = nm.partition("@")
            b_ = _os.path.basename(base).lower()
            if "harvest" in b_ and f_ in fams:
                tbl.append(fams.index(f_)); src.append(1)
            else:
                tbl.append(stair if (b_.startswith("gs") or "stair" in b_) else blk); src.append(2)
        return torch.tensor(tbl, dtype=torch.long, device=dev), torch.tensor(src, dtype=torch.long, device=dev)

    def _ref_marks_step(self, gm, p, R, Rb9, P9, c_meas, Fz, Fxy, dist, gxy, v):
        """smpf r4 (ACP_PQ3_REF_MARKS): step a second Zones instance on the recorded reference envs (not goal envs) for the step marks only.
        Its return values, rewards, strike cost, approach terms and metrics are discarded and its perturbation is never applied (apply_pert
        is called on self.zones only); walking direction = pelvis heading (dist / gxy zero)."""
        N = p.shape[0]
        if getattr(self, "zones_ref", None) is None:
            self.zones_ref = ZONES.Zones(self)
            self._ref_fam_set, st_ = self._ref_fam_table(p.device)
            cs_ = self.data.clip_set.to(p.device).clamp(min=0)
            self.rec.src_tbl = torch.where(self.data.is_goal.to(p.device), torch.zeros_like(cs_), st_[cs_]).long()
        self.zones_ref.stage = self.zones.stage
        rm = torch.zeros(N, dtype=torch.bool, device=p.device)
        rm[: self.rec.n] = True
        rm &= ~gm
        self._ref_mask = rm
        cl = self.motion.clip_id[self.f]
        fam = torch.where(rm, self._ref_fam_set[self.data.clip_set[cl].clamp(min=0)], self.g_fam)
        self.zones_ref.step(rm, p, R, Rb9, P9, c_meas > 0.5, self.c_prev, self.air, Fz, Fxy, torch.zeros_like(dist), torch.zeros_like(gxy),
                            v[:, :2].norm(dim=-1), fam, len(self.data.goal_families), self.ep_step, GOAL_R3, v=v)
    # <POOL
    def step(self, a):
        N, m, d = self.N, self.motion, self.data
        a = a.clamp(-20.0, 20.0)
        q_tgt = self.default_q + self.calib + self.alpha * a
        if DR2 and not self.eval_mode:
            hold = torch.rand(N, device=self.dev, generator=self.gen) < 0.05     # a relay gap: the previous target again
            q_tgt = torch.where(hold.unsqueeze(-1), self.ctrl_prev, q_tgt)
            self.push_t -= 1
            kick = self.push_t <= 0
            if bool(kick.any()):
                ki = kick.nonzero().squeeze(-1); th = self._u(len(ki)) * math.pi; sp = self._u(len(ki), lo=0.2, hi=0.6)
                self.qvel[ki, 0] += sp * th.cos(); self.qvel[ki, 1] += sp * th.sin()
                self.push_t[ki] = torch.randint(250, 501, (len(ki),), device=self.dev, generator=self.gen)
            self.kick_age = torch.where(kick, torch.zeros_like(self.push_t), getattr(self, "kick_age", torch.full_like(self.push_t, 99)) + 1).clamp(max=99)   # zones: a trip window with a push is not a trip
        self._physics(q_tgt)
        bad, why = self.fault_det.update(self.qpos, self.qvel, wp.to_torch(self.dd.xpos)[:, self.robot_b],
                                         contact_depth_per_world(self.dd, N))     # was: NaN or |qvel| > 200 only
        if bool(bad.any()):                                           # diverged worlds: park them, end the episode
            ids = bad.nonzero().squeeze(-1)
            self.qpos[ids] = 0.0
            self.qpos[ids, 2], self.qpos[ids, 3] = 1.0, 1.0
            self.qvel[ids] = 0.0
        S = self.state()
        p, R, v, w, q, qd = S
        gm = self.goal_env
        c_last = m.clip_end[m.clip_id[self.f]]
        self.f = f = torch.where(gm, torch.minimum(self.f + 1, c_last), self.f + 1)   # goal clips are short standing clips: hold
        self.ep_step += 1
        rp, rR, rv, rw, rq, rqd = m.ref_state(f)
        pts, vel, Rb9, P9 = d.body_points(S)
        rpts = d.body_points((rp, rR, rv, rw, rq, rqd))[0]
        H, rH = yaw_mat(R), yaw_mat(rR)
        mov = (rv.norm(dim=-1) > 0.1).float()
        e_pos = (p - rp).norm(dim=-1)
        th = rot_angle(R, rR)
        Fz, Fxy = self.contact_forces()
        c_meas = (Fz > FORCE_MIN).float()
        if CLEAN_HINDSIGHT:
            hit_now = ((Fxy[:, :2] - 0.5 * Fz[:, :2] - 20.0) > 0).any(-1) | ((Fxy[:, 2:4] + Fz[:, 2:4]) > 5.0).any(-1)
            self.ep_hits += hit_now.long()
        c_ref = d.contact[f].float()
        pb = mtv3(H.unsqueeze(1), pts - p.unsqueeze(1))
        rpb = mtv3(rH.unsqueeze(1), rpts - rp.unsqueeze(1))
        acc = ((vel - self.v_prev) / DT).norm(dim=-1).sum(-1)
        tau = self.kp * (q_tgt - q) - self.kd * qd
        tau_app = torch.maximum(torch.minimum(tau, self.effort), -self.effort)
        t = {
            "track_base_pos": torch.exp(-mov * e_pos**2 / SIG_P**2 - th**2 / SIG_R**2),
            "track_base_vel": torch.exp(-((v - rv) ** 2).sum(-1) / SIG_V**2 - ((w - rw) ** 2).sum(-1) / SIG_W**2),
            "track_joint_pos": torch.exp(-((q - rq) ** 2).sum(-1) / SIG_Q**2),
            "track_joint_vel": torch.exp(-((qd - rqd) ** 2).sum(-1) / SIG_QD**2),
            "track_contact_label": (c_meas * (2 * c_ref - 1)).mean(-1),
            "track_contact_pos_base": torch.exp(-((pb - rpb) ** 2).sum((-1, -2)) / SIG_C**2),
            "track_contact_pos_global": torch.exp(-mov * ((pts - rpts) ** 2).sum((-1, -2)) / SIG_C**2),
            "action_rate": ((a - self.a_prev) ** 2).sum(-1),
            "action_rate_2nd": ((a - 2 * self.a_prev + self.a_prev2) ** 2).sum(-1),
            "joint_torque": (tau_app**2).sum(-1),
            "torque_limits": (tau - tau_app).abs().sum(-1),
            "dof_pos_limits": (torch.relu(self.soft_lo - q) + torch.relu(q - self.soft_hi)).sum(-1).clamp(max=30.0),
            "dof_vel_limits": torch.relu(qd.abs() - 0.9 * self.qd_max).clamp(max=1.0).sum(-1),
            "contact_acc": acc.clamp(max=1e4),
        }
        mb = self.plan_m.float()                                      # Table 3 track_planned_contact (stage 2: weight 1.5 eta_rew)
        t["track_planned_contact"] = torch.exp(-(mb * ((pts - self.plan_w) ** 2).sum(-1)).sum(-1) / (SIG_PC**2 * mb.sum(-1).clamp(min=1.0)))
        wts = self.weights()
        r = DT * sum(wts[k] * x for k, x in t.items())
        term_pos, term_rot = (e_pos > TERM_POS) & ~bad, (th > TERM_ROT) & ~bad
        if self.fall_rule or bool(gm.any()):
            fx = torch.cat((p[:, None, :2], pts[:, :2, :2]), 1)
            ground = self.terrain.height(fx[..., 0], fx[..., 1], m.clip_id[f]).amin(-1)   # lowest ground under root and feet
            fall_pos, fall_rot = ((p[:, 2] - ground) < FALL_H) & ~bad, (R[:, 2, 2] < 0.5) & ~bad   # tilted more than 60 degrees
        if self.fall_rule:                                            # evaluation of planner-driven runs: a failure is a fall, not
            term_pos, term_rot = fall_pos, fall_rot                   # a distance from the reference (the robot may be early or late)
        tg = {}
        if bool(gm.any()):                                            # ---- stage 3 goal environments (Table 3, stage 3)
            cid = m.clip_id[f]
            # PAD>
            pad_ = getattr(self, "pad", None)
            if pad_ is not None and PR.NEAR_P > 0 and getattr(self, "slq", None) is not None and getattr(pad_, "near_d", None) is not None:
                pad_.near = self.slq.d_stance.amin(-1) <= pad_.near_d         # slab19D: stop next to a face (pad_routes NEAR_P)
            if pad_ is not None:                                      # phases, projection, target refresh; waypoint index = progress
                pids_ = pad_.update(p, torch.atan2(R[:, 1, 0], R[:, 0, 0]))
                if pids_ is not None:
                    self.g_wp[pids_] = pad_.wp_index(pids_)
            # <PAD
            wpt, dist, gxy = self._waypoint(p)
            u = gxy / dist.clamp(min=1e-6).unsqueeze(-1)
            _sd_goal = (wpt, dist, u)                                 # slab19D: the goal before later terms reuse these names
            v_to, speed = (v[:, :2] * u).sum(-1), v[:, :2].norm(dim=-1)
            g_xy = (dist < GOAL_R3).float()
            if NT.SPEED_BAND:                                         # next_terms (5): smooth band, 1 on 0.3-0.5 m/s, 0 from 0.7
                g_v = NT.speed_band(v_to, speed, d.goal_vmax[cid])
                if NT.FT_R < 1.0:                                     # FT> finetune ramp: old step term -> band
                    g_v = NT.FT_R * g_v + (1 - NT.FT_R) * ((v_to > V_MIN) & (speed <= d.goal_vmax[cid])).float()   # <FT
            else:
                g_v = ((v_to > V_MIN) & (speed <= d.goal_vmax[cid])).float()
            last = self.g_wp >= d.goal_n[cid] - 1
            station = (wpt[:, 4] > 0.5) | last
            g_h = ((p[:, 2] - (wpt[:, 2] + d.stand_root_h)).abs() < H_TOL).float()
            psi = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            g_psi = ((torch.remainder(wpt[:, 3] - psi + math.pi, 2 * math.pi) - math.pi).abs() < PSI_TOL).float()
            d_foot = (1 - c_meas[:, :2]).mean(-1)
            d_tilt = 1 - R[:, 2, 2] ** 2
            d_q = (q - self.default_q).abs().mean(-1)
            foot_v = vel[:, :2, :2]
            if self.paper_s3:                                         # Table 3, summed over the feet
                cst = torch.where(c_meas[:, :2] > 0.5, self.c_steps[:, :2] + 1, torch.zeros_like(self.c_steps[:, :2]))
                stumbling = (Fxy[:, :2] > STUMBLE_K * Fz[:, :2] + STUMBLE_C).float().sum(-1)
                slippage = ((cst * DT > SLIP_T) & (foot_v.norm(dim=-1) > SLIP_V)).float().sum(-1)
            else:
                stumbling = (Fxy[:, :2] > 5 * Fz[:, :2]).any(-1).float()
                slippage = ((foot_v ** 2).sum(-1) * c_meas[:, :2]).sum(-1)
            sag = g_xy * g_h * g_psi * torch.exp(-(d_foot + d_tilt + d_q) / 3) * station.float()
            pay = torch.ones_like(g_xy)
            if NT.GOAL_STAND_CAP:                                     # next_terms (7): at the final waypoint, at-goal rewards for 2 s of stable stand
                pay, self.gc_s, self.gc_i = NT.stand_cap(self.gc_s, self.gc_i, gm & last, (g_h * g_psi) > 0.5, g_xy > 0.5)
                self.cap_last = (gm & last & (g_xy > 0.5), pay)                         # preflight only
                if NT.FT_R < 1.0:                                     # FT> finetune ramp: uncapped -> capped
                    pay = NT.FT_R * pay + (1 - NT.FT_R)               # <FT
            # PAD>
            if pad_ is not None:                                      # stop phase: at-goal pay ends after 2 s of stable stand in the phase
                pst_ = pad_.active() & (pad_.phase == PR.STOP)
                pad_.still = torch.where((c_meas[:, :2] > 0.5).all(-1), pad_.still + 1, torch.zeros_like(pad_.still))
                pay_s, pad_.sc = PR.stop_cap(pad_.sc, pst_, (g_h * g_psi) > 0.5, g_xy > 0.5, pad_.still)
                pay = torch.where(pst_, pay_s, pay)
                if PR.SIDEBACK:                                       # side / back phase: slow band, heading held, no yaw rate
                    psb_ = pad_.sideback()
                    g_v = torch.where(psb_, PR.slow_term(v_to, speed, pad_.hold - psi, w[:, 2]), g_v)
            # <PAD
            mult = torch.ones_like(g_xy)
            if NT.STABLE_MULT or NT.STABLE_WALK:                      # torso_link roll / pitch / rate, pelvis sideways speed
                Rt = wp.to_torch(self.dd.xmat)[:, self.torso].reshape(-1, 3, 3)
                t_roll, t_pitch = NT.torso_roll_pitch(Rt)
                w_t = wp.to_torch(self.dd.cvel)[:, self.torso, :2].norm(dim=-1)      # world angular velocity, horizontal part
                v_lat = v[:, 0] * -u[:, 1] + v[:, 1] * u[:, 0]
                walking_ = (g_xy < 0.5) & (dist > 0.3)
                if NT.STABLE_MULT:                                    # next_terms (6b): progress and stand rewards x (0.5 + 0.5 s)
                    s_st = NT.stab_score(t_roll, t_pitch, w_t, torch.where(g_xy > 0.5, speed, v_lat.abs()))
                    mult = NT.stab_mult(s_st)
                    if NT.FT_R < 1.0:                                 # FT> finetune ramp: x1 -> x(0.5 + 0.5 s)
                        mult = NT.FT_R * mult + (1 - NT.FT_R)         # <FT
                self.wq_last = (speed, v_to, t_roll, t_pitch, w_t, v_lat, gm & walking_)   # preflight only
            tg = dict(move2goal=((1 - g_xy) * g_v + g_xy * pay) * mult,
                      standatgoal=sag * pay * mult,
                      track_planned_contact=t["track_planned_contact"],
                      flat_orientation=R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2,
                      stumbling=stumbling,
                      slippage=slippage,
                      ang_vel_xy=(mtv3(R, w)[:, :2] ** 2).sum(-1),
                      **{k: t[k] for k in ("action_rate", "action_rate_2nd", "joint_torque", "torque_limits", "dof_pos_limits",
                                           "dof_vel_limits", "contact_acc")})
            # POOL>
            tst_ = torch.zeros_like(gm)                               # TURN_GATE: at a turn station the at-station pay needs the heading
            if TG.ON:                                                 # within the gate (else standing short of the turn pays as facing)
                tst_ = TG.turn_station(gm, station, last, pad_.active() if pad_ is not None else None)
                hok_ = TG.heading_ok(wpt[:, 3], psi)
                pay_h = TG.pay_gate(tst_, hok_)
                tg["move2goal"] = ((1 - g_xy) * g_v + g_xy * pay * pay_h) * mult
                tg["standatgoal"] = sag * pay_h * pay * mult
            # <POOL
            if self.arm is not None:
                tg["track_arm"] = self.arm.reward(q)
            if TURN_LOOK:
                err = torch.remainder(wpt[:, 3] - psi + math.pi, 2 * math.pi) - math.pi
                turning = gm & station & (dist < GOAL_R3) & (err.abs() > TURN_ON)
                # PAD>
                if pad_ is not None:                                  # pad turn phase: the turn-style terms apply in the anchor disc
                    turning = turning | (pad_.active() & (pad_.phase == PR.TURN) & (dist < GOAL_R3))
                # <PAD
                lead_t = err.clamp(-LEAD, LEAD)
                q_wy = q[:, self.i_wy] if self.i_wy >= 0 else torch.zeros_like(err)
                tg["turn_lead"] = torch.exp(-((q_wy - lead_t) / 0.15) ** 2) * turning.float()
                lift = self.c_prev[:, :2] & ~(c_meas[:, :2] > 0.5)                # (N, 2) left, right: lift-off this step
                inner = torch.where(err > 0, 0, 1)                                  # left turn (err > 0): the left foot is inner
                first = turning & ~self.turn_lifted & lift.any(-1)
                inner_up = lift.gather(1, inner.unsqueeze(-1)).squeeze(-1)
                tg["turn_inner"] = torch.where(first, torch.where(inner_up, 1.0, -1.0), 0.0)
                which = torch.where(lift[:, 0], 0, torch.where(lift[:, 1], 1, -1))   # the foot lifting now (left first if both)
                alt = turning & self.turn_lifted & (which >= 0) & (self.turn_last >= 0) & (which != self.turn_last)
                if NT.TURN_ALT_PROG:                                        # (3c) only when the error shrank since the last turn lift-off
                    alt = alt & NT.alt_progress(err, self.turn_last_err)
                    self.turn_last_err = torch.where(turning, torch.where(which >= 0, err.abs(), self.turn_last_err), torch.full_like(err, 9.0))
                tg["turn_alt"] = alt.float()
                # PAD>
                if pad_ is not None:                                  # pad turn: the error never shrinks; alternate while yawing the asked way
                    ptn_ = pad_.active() & (pad_.phase == PR.TURN)
                    alt_p = turning & self.turn_lifted & (which >= 0) & (self.turn_last >= 0) & (which != self.turn_last) & (w[:, 2] * torch.sign(pad_.b) > 0.2)
                    tg["turn_alt"] = torch.where(ptn_, alt_p, alt).float()
                # <PAD
                self.turn_last = torch.where(turning, torch.where(which >= 0, which, self.turn_last), torch.full_like(self.turn_last, -1))
                self.turn_lifted = torch.where(turning, self.turn_lifted | lift.any(-1), torch.zeros_like(self.turn_lifted))
                tg["turn_drift"] = v[:, :2].norm(dim=-1) * turning.float()
            if NT.TURN_HEAD:                                          # (3a) body heading along the path to the waypoint while walking
                e_h = NT.wrap(torch.atan2(gxy[:, 1], gxy[:, 0]) - psi)
                tg["turn_head"] = NT.heading_track(e_h, (g_v > 0.5) & (g_xy < 0.5) & (dist > 0.3))
            if getattr(self, "sa", None) is not None:                 # slab19SA: stair-flight alignment (acp/stair_align.py)
                _pa = pad_.active() if pad_ is not None else torch.zeros_like(gm)
                _int = torch.where(_pa.unsqueeze(-1), pad_.carrot[:, :2] - p[:, :2], gxy) if pad_ is not None else gxy
                _gate = gm & ~(station & (dist < GOAL_R3))
                _pb = torch.zeros_like(dist)
                if pad_ is not None:
                    _gate = _gate & (~_pa | (pad_.phase == PR.WALK))
                    if PR.STYLE:                                      # an operator pulse in progress: |b| (a turn from SA.B_TURN)
                        _pb = torch.where(_pa & pad_.pon, pad_.ub.abs(), _pb)
                sa_ = self.sa.step(cid, p[:, :2], psi, _int, _gate, _pb)
                tg["stair_yaw"], tg["stair_lat"] = sa_["yaw"], sa_["lat"]
                tg.update(sa_["dbg"])
                if SD.ON:                                             # slab19SD: intent down the flight (read by slab19 at landings)
                    _dn, _k = SD.intent(self.sa, cid, p[:, :2], _int, _gate & (_pb < SA.B_TURN))
                    self.sd_dn = _dn & gm
                    if getattr(self, "sd_st", None) is not None:
                        tg.update(self.sd_st.step(self.sa, cid, P9[:, :2], Rb9[:, :2], p[:, :2], self.sd_dn, _k))
                if SA.HEAD and NT.TURN_HEAD:                          # turn_head measures to the flight axis in the gated zone
                    tg["turn_head"] = torch.where(sa_["head"], NT.heading_track(sa_["e"], (g_v > 0.5) & (g_xy < 0.5) & (dist > 0.3)),
                                                  tg["turn_head"])
                if pad_ is not None:                                  # pad stair pulses (pad_routes ACP_STAIR_PULSE) read these next step
                    pad_.sa_zone, pad_.sa_e, pad_.sa_l = sa_["act"], sa_["e"], sa_["lt"]
            if self.arm_terms:                                        # (8)-(10) arms: style vs Pico, pose band, wall contact
                qa = q[:, self.arm_ji]
                if NT.ARM_STYLE:
                    td = (c_meas[:, :2] > 0.5) & ~self.c_prev[:, :2]          # touchdown this step (left, right)
                    any_td = td.any(-1)
                    self.as_T = torch.where(any_td, self.as_t.clamp(NT.STEP_T_MIN, NT.STEP_T_MAX), self.as_T)
                    lead_new = torch.where(td[:, 0] & ~td[:, 1], 0, torch.where(td[:, 1] & ~td[:, 0], 1, 1 - self.as_lead))
                    self.as_lead = torch.where(any_td, lead_new, self.as_lead)
                    self.as_t = torch.where(any_td, torch.zeros_like(self.as_t), self.as_t + DT)
                    kph = NT.gait_phase(self.as_t, self.as_T, self.arm_tab.shape[2]).long()
                    tg["arm_style"] = NT.arm_style(qa, self.arm_tab, self.as_lead, NT.speed_bin(speed).long(), kph, self.arm_w) \
                        * g_v * (g_xy < 0.5).float()
                if NT.ARM_POSE:
                    xp_ = wp.to_torch(self.dd.xpos)
                    Rt_ = wp.to_torch(self.dd.xmat)[:, self.torso].reshape(-1, 3, 3)
                    fa_ = mtv3(Rt_.unsqueeze(1), xp_[:, self.arm_wrp] - xp_[:, self.arm_elb])      # forearm in the torso frame
                    fwd_x = fa_[..., 0] / fa_.norm(dim=-1).clamp(min=1e-6)
                    tg["arm_pose"] = NT.arm_pose(qa, self.arm_lo, self.arm_hi, self.arm_m, self.arm_pi, self.arm_phi, fwd_x,
                                                 self.F_arm_self > NT.F_PRESS)
                if NT.ARM_WALL:
                    tg["arm_wall"] = NT.arm_wall((Fz[:, 4:8] ** 2 + Fxy[:, 4:8] ** 2).sqrt())
            if NT.STABLE_WALK:                                        # (6) calm walk: torso roll / pitch / rate, pelvis velocity across the path
                tg["stable_walk"] = NT.stable_walk(t_roll, t_pitch, w_t, v_lat, g_v, walking_)
            if NT.STABLE_MULT:                                        # diagnostics (weight 0): stability score while walking, and the
                fl = torch.zeros_like(gm)                             # walking-speed distribution on the flat families (flat_turns, corridor)
                for fi_ in self.flat_fi:
                    fl = fl | (self.g_fam == fi_)
                wk_ = (walking_ & gm).float(); wf_ = wk_ * fl.float()
                tg["dbg_s_walk"] = s_st * wk_
                tg["dbg_walk"] = wk_
                tg["dbg_flat_walk"] = wf_
                tg["dbg_flat_vsum"] = speed * wf_
                tg["dbg_flat_lt03"] = (speed < 0.3).float() * wf_
                tg["dbg_flat_03_05"] = ((speed >= 0.3) & (speed <= 0.5)).float() * wf_
                tg["dbg_flat_05_07"] = ((speed > 0.5) & (speed <= 0.7)).float() * wf_
                tg["dbg_flat_gt07"] = (speed > 0.7).float() * wf_
            if NT.TURN_PROG:                                          # (3b) heading-error reduction at a station (potential-based)
                e_s = NT.wrap(wpt[:, 3] - psi)
                at_st = gm & station & (dist < GOAL_R3)
                ok_ = at_st & self.tp_ok & (self.tp_wp == self.g_wp)
                tg["turn_prog"] = NT.heading_progress(self.tp_err, e_s, ok_, DT)
                self.tp_err, self.tp_ok, self.tp_wp = e_s, at_st, self.g_wp.clone()
            # PAD>
            if pad_ is not None:                                      # turn-rate band (pad turn phases only) and pad diagnostics
                pa_ = pad_.active() & gm
                ptn_ = pa_ & (pad_.phase == PR.TURN)
                tg["pad_turn"] = PR.turn_term(w[:, 2], pad_.b, ptn_)
                tg["dbg_pad"] = (pad_.mask & gm).float()
                tg["dbg_pad_walk"] = (pa_ & (pad_.phase == PR.WALK)).float()
                tg["dbg_pad_stop"] = (pa_ & (pad_.phase == PR.STOP)).float()
                tg["dbg_pad_turn_ph"] = ptn_.float()
                tg["dbg_pad_rate"] = w[:, 2] * torch.sign(pad_.b) * ptn_.float()
                tg["dbg_pad_v"] = speed * (pa_ & (pad_.phase == PR.WALK)).float()
                if PR.SIDEBACK:
                    tg["dbg_pad_side"] = (pa_ & (pad_.phase == PR.SIDE)).float()
                    tg["dbg_pad_back"] = (pa_ & (pad_.phase == PR.BACK)).float()
                    tg["dbg_pad_sb_v"] = v_to * (pa_ & pad_.sideback()).float()
            # <PAD
            if SIDEHIT:
                foot = ((Fxy[:, :2] - 0.5 * Fz[:, :2] - 20.0) / 100.0).clamp(0.0, 1.0).sum(-1)
                knee = ((Fxy[:, 2:4] + Fz[:, 2:4]) > 5.0).float().sum(-1)
                tg["side_hit"] = foot + knee
            if self.zones is not None:                               # buffer-zone field (terrain truth; nothing here is observed)
                tg["zone"], zone_fam, zone_hist = self.zones.step(gm, p, R, Rb9, P9, c_meas > 0.5, self.c_prev, self.air, Fz, Fxy, dist, gxy, v[:, :2].norm(dim=-1),
                                                                  self.g_fam, len(self.data.goal_families), self.ep_step, GOAL_R3, v=v)
                # POOL>
                if POOL.PQ3.REF_MARKS and POOL.PQ3.EV_ON and self.paper_s3 and self.rec is not None:   # smpf r4: grades of the reference envs
                    self._ref_marks_step(gm, p, R, Rb9, P9, c_meas, Fz, Fxy, dist, gxy, v)
                # <POOL
                G["zone"] = self.zones.W
                # strike / trip events (user, 2026-11-29: "the strike and trip has to be penalized"; "this term cannot just be in evals -
                # it has to go into training"): an event term, cost S reward units for a strike of severity 1 (graze half, trip S)
                tg["strike"] = self.zones.strike_pen if self.zones.strike_pen is not None else torch.zeros_like(p[:, 0])
                G["strike"] = -self.zones.S / DT
                if self.app_w is not None and self.zones.app_raw is not None:   # approach terms (raw values; signed weights in G)
                    for _t, _v in self.zones.app_raw.items():
                        tg["app_" + _t] = _v
                    G.update(self.app_w.weights(DT))
                # POOL>
                if POOL.PQ3.BUMP != 1.0:                              # pqv3 (4): bump multiplier on face contact + strike (default 1.0 = off)
                    bm_ = 1.0 + (POOL.PQ3.BUMP - 1.0) * POOL.PQ3.R_CLEAR    # ramped like swing_clear (ACP_PQ3_CLEAR_RAMP from ACP_PQ3_IT0)
                    G["strike"] = G["strike"] * bm_
                    if "app_face_contact_any_phase" in G:
                        G["app_face_contact_any_phase"] = G["app_face_contact_any_phase"] * bm_
                # <POOL
            if getattr(self, "slq", None) is not None:                # slab19: toe gate, face contact (+ logged support / speed / re-steps)
                if SL.D_ON:                                           # slab19D: log groups route / pad / pad with a start stop
                    self.slq.grp = (pad_.mask.long() + (pad_.mask & pad_.sstop).long()) if pad_ is not None else torch.zeros_like(self.slq.grp)
                tg.update(self.slq.step(gm, self.g_fam, len(self.data.goal_families), self.motion.clip_id[self.f], P9[:, :2], Rb9[:, :2], vel[:, :2],
                                       rem_s=(d.goal_T[m.clip_id[f]] - self.ep_step).clamp(min=0).float() * DT))
                if SL.D_ON:                                           # slab19D: zero-goal motion, steps away from the goal, backward lean
                    _w, _dd, _u = _sd_goal
                    _z = torch.zeros_like(gm)
                    _pon = pad_.active() if pad_ is not None else _z
                    _pst = (_pon & (pad_.phase == PR.STOP)) if pad_ is not None else _z
                    _pex = (_pon & ((pad_.phase == PR.SIDE) | (pad_.phase == PR.BACK) | (pad_.phase == PR.TURN))) if pad_ is not None else _z
                    _st = (_w[:, 4] > 0.5) | (self.g_wp >= d.goal_n[cid] - 1)
                    _zg = _pst | (~_pon & _st & (_dd < GOAL_R3))
                    _anc = torch.where(_pst.unsqueeze(-1), pad_.anchor[:, :2], _w[:, :2]) if pad_ is not None else _w[:, :2]
                    _Rt = wp.to_torch(self.dd.xmat)[:, self.torso].reshape(-1, 3, 3)
                    _pitch = NT.torso_roll_pitch(_Rt)[1]
                    tg.update(self.slq.step_d(gm, self.g_fam, len(self.data.goal_families), _zg, _anc, p, v, _u, _pex, _pitch,
                                              c_meas[:, :2] > 0.5, self.c_prev[:, :2], P9[:, :2, :2], Fz=Fz, Fxy=Fxy, P9=P9[:, :2],
                                              clip=self.motion.clip_id[self.f]))
            # POOL>
            if self.gait is not None:                                 # fix31g: stride / arm swing on level ground (acp/gait.py)
                lv_gs = self.gait.step(tg, gm, p, q, P9, c_meas[:, :2] > 0.5, self.c_prev[:, :2], g_v, (g_xy < 0.5) & (dist > 0.3),
                               lambda x_, y_, gi_: self.zones._height(x_, y_, self.motion.clip_id[self.f[gi_]]) if self.zones is not None
                               else self.terrain.height(x_, y_, self.motion.clip_id[self.f[gi_]]))
                if getattr(self, 'gsty', None) is not None:           # gait style score on level-walking steps (acp/gait_style.py)
                    self.gsty.step(tg, gm, lv_gs, g_v, S, P9)
            # <POOL
            if getattr(self, 'tarm', None) is not None:               # turn-rate cap at stations, arm symmetry on all goal steps (acp/turn_arm.py)
                self.tarm.step(tg, gm, station & (dist < TARM.NEAR), w[:, 2], q)
            r = torch.where(gm, DT * sum(G[k] * NT.ft_w(k) * x for k, x in tg.items()), r)   # FT: ft_w = 1 unless ACP_FT_RAMP
            self.tg_last = tg                                         # raw goal terms of this step (preflight / diagnostics only)
            if self.zones is not None:
                self.zones.add_reward(r, gm, self.g_fam)
            # waypoints: a pass-through point is reached on entering the disc; a station after 1 s inside; the last one is
            # the goal (success latched once it has been held for a station's time)
            inside = dist < GOAL_R3
            # POOL>
            tmo_ = torch.zeros_like(gm)                               # TURN_GATE: a turn station's 1 s hold counts only while faced;
            if TG.ON:                                                 # time-out TMAX s after entering its disc
                self.g_tst, tmo_ = TG.timer(self.g_tst, gm, tst_, inside, int(round(TG.TMAX_S * STATION_STEPS)))
                inside = TG.hold_inside(inside, tst_, hok_)
            # <POOL
            self.g_stand = torch.where(gm & inside, self.g_stand + 1, torch.zeros_like(self.g_stand))
            held = self.g_stand >= STATION_STEPS
            self.g_reached = self.g_reached | (gm & last & held)
            nxt = gm & ~last & inside & (~station | held)
            # PAD>
            if pad_ is not None:
                nxt = nxt & ~pad_.mask
            # <PAD
            self.g_wp = self.g_wp + nxt.long()
            self.g_stand = torch.where(nxt, torch.zeros_like(self.g_stand), self.g_stand)
            # POOL>
            if TG.ON:                                                 # TURN_GATE
                self.g_tst = torch.where(nxt, torch.zeros_like(self.g_tst), self.g_tst)
                self.tg_tmo = tmo_ & ~nxt
            # <POOL
            fin = d.goal_wp[cid, (d.goal_n[cid] - 1).clamp(min=0)]
            if self.paper_s3:                                         # Table S4 / S5: goal = final waypoint; success within 0.5 m
                d_fin = (fin[:, :2] - p[:, :2]).norm(dim=-1)          # horizontally and 0.1 m vertically, at some point (latched);
                dz_fin = (p[:, 2] - (fin[:, 2] + d.stand_root_h)).abs()   # the earlier waypoints must have been passed (last)
                qual = gm & (dz_fin < S3_SUCC_Z)                      # demotion distance counts only while the height is right
                self.g_best = torch.where(qual, torch.minimum(self.g_best, d_fin), self.g_best)
                self.g_succ = self.g_succ | (gm & last & (d_fin < S3_SUCC_XY) & (dz_fin < S3_SUCC_Z))
                if self.rec is not None:                              # goal segment ends at the first step within 0.2 m of the goal
                    nr = self.rec.n
                    self.rec.mark_cut((gm & last & (d_fin < S3_CUT))[:nr])
            else:
                self.g_best = torch.where(gm, torch.minimum(self.g_best, (fin[:, :2] - p[:, :2]).norm(dim=-1)), self.g_best)
            term_pos = torch.where(gm, fall_pos, term_pos)            # goal envs end only by a fall or the time limit
            term_rot = torch.where(gm, fall_rot, term_rot)
        term = term_pos | term_rot                                    # simulator faults (bad) are truncations, below
        if SL.GATE_FAIL and getattr(self, "slq", None) is not None:  # slab19: a toe / heel gate miss ends the episode as a failure
            term = term | (self.slq.gate_fail & gm & ~bad)            # (like a fall: no bootstrap, counted in goal_fall)
        # POOL>
        self.tg_tmo_last = None                                       # TURN_GATE: a turn station never faced ends the episode as a
        if TG.ON and self.tg_tmo is not None:                         # failure (eval: "stalled"); termination, no bootstrap
            self.tg_tmo_last = self.tg_tmo & ~bad
            term = term | self.tg_tmo_last
            self.tg_tmo = None
        # <POOL
        # contact placement error (paper, Results 0.3): commanded vs realised contact position at contact onset
        c_now = c_meas > 0.5
        # the commanded target switches to the following step around touchdown, so the realised contact is compared with the
        # nearer of the current command and the one before its last change
        big = torch.full_like(e_pos, 1e3).unsqueeze(-1)
        dmin = torch.minimum(torch.where(self.occ_prev, (pts - self.tgt_prev).norm(dim=-1), big),
                             torch.where(self.held_ok, (pts - self.tgt_held).norm(dim=-1), big))
        # a contact event = touchdown after at least 0.1 s without contact (re-contacts within a stance are not events)
        onset = c_now & ~self.c_prev & (self.air >= 5) & (self.occ_prev | self.held_ok) & (self.ep_step > 1).unsqueeze(-1)
        place = dmin * onset
        self.air = torch.where(c_now, torch.zeros_like(self.air), self.air + 1)
        self.c_steps = torch.where(c_now, self.c_steps + 1, torch.zeros_like(self.c_steps))
        self.c_prev = c_now
        if self.paper_s3 and self.rec is not None:                    # positive mechanical work of the recorded episodes (eviction)
            self.rec.add_work((torch.relu(tau_app * qd).sum(-1) * DT)[: self.rec.n])
        # POOL>
        if POOL.Q_ON and self.paper_s3 and self.rec is not None:     # per-walk contact events and stability of the recorded envs
            self.rec.pool_step(*POOL.step_events(self, Fz, Fxy, c_meas, R, self.rec.n))
            if POOL.QV2_ON and getattr(self, "pool_p2", None) is not None:   # v2 score parts (pool.step_events)
                self.rec.pool_step2(self.pool_p2)
                if POOL.PROBE_K:
                    POOL.probe_step(self, Fz, Fxy)
            z3_ = self.zones
            if POOL.PQ3.EV_ON and z3_ is not None and getattr(z3_, "pq3_g", None) is not None and getattr(self.rec, "pxg", None) is not None:
                n3_ = self.rec.n                                      # pqv3: crossing / stair-landing grades per foot (acp/pq3.py)
                zr_ = getattr(self, "zones_ref", None)
                if zr_ is not None and getattr(zr_, "pq3_g", None) is not None:   # smpf r4: reference rows from zones_ref (disjoint masks)
                    rg_ = self._ref_mask[:n3_]; r2_ = rg_.unsqueeze(-1)
                    self.rec.pool_step3(torch.where(r2_, zr_.pq3_g[:n3_], z3_.pq3_g[:n3_]), torch.where(r2_, zr_.pq3_k[:n3_], z3_.pq3_k[:n3_]),
                                        torch.where(r2_, zr_.pq3_gap[:n3_], z3_.pq3_gap[:n3_]), torch.where(r2_, zr_.pq3_clr[:n3_], z3_.pq3_clr[:n3_]),
                                        torch.where(r2_, zr_.pq3_stp[:n3_], z3_.pq3_stp[:n3_]), vmask=~rg_)
                else:
                    self.rec.pool_step3(z3_.pq3_g[:n3_], z3_.pq3_k[:n3_], z3_.pq3_gap[:n3_], z3_.pq3_clr[:n3_], z3_.pq3_stp[:n3_])
            if getattr(self.rec, "p2g", None) is not None and getattr(self, "slq", None) is not None and getattr(self.slq, "p2_ev", None) is not None:
                self.rec.p2_step(self.slq.p2_ev[: self.rec.n])                 # slab19P2: landing grades of the recorded envs (acp/phase2.py)
        # <POOL
        # POOL>
        if ALT.ON:                                                    # partc:step stance per foot, bad spots from the step marks
            ALT.env_step(self, pts, c_now)
        # <POOL
        clip = m.clip_id[f]
        timeout = (torch.where(gm, self.ep_step >= self.data.goal_T[clip], f >= m.clip_end[clip]) | bad) & ~term   # per-route time (data.goal_T; 750 by default)
        # PAD>
        if getattr(self, "pad", None) is not None:                    # pad envs: stop / turn time is added to the route's time
            timeout = (torch.where(gm, (self.ep_step - torch.where(self.pad.mask, self.pad.extra, torch.zeros_like(self.pad.extra))) >= self.data.goal_T[clip],
                                   f >= m.clip_end[clip]) | bad) & ~term
        # <PAD
        r = torch.where(bad, torch.zeros_like(r), r)                  # the step was computed on a broken state
        done = term | timeout
        ph = (f - m.clip_start[clip]).float() / (m.clip_len[clip] - 1).float().clamp(min=1)
        g_ok = self.g_succ if self.paper_s3 else self.g_reached       # goal success: paper 0.5 m / 0.1 m, or our station rule
        finished = done & ~term & ~bad & torch.where(gm, g_ok, ph >= CSI_DONE)
        if bool(gm.any()) and not self.eval_mode:                     # curriculum (Table S4): EMA of success; promote on a success
            gd = done & gm & ~bad                                     # with EMA > 0.5, demote when the closest approach was > 1 m
            if getattr(self, "g_pin", None) is not None:              # slab19E: pinned-level episodes leave the curriculum alone
                gd = gd & ~self.g_pin
            ok = g_ok & ~term
            self.g_ema = torch.where(gd, 0.8 * self.g_ema + 0.2 * ok.float(), self.g_ema)
            up, down = gd & ok & (self.g_ema > 0.5), gd & ~ok & (self.g_best > S3_DEMOTE)
            self.g_level = torch.minimum((self.g_level + up.long() - down.long()).clamp(min=0), self.data.goal_nlev[self.g_fam] - 1)   # 0-9, stepping stones 0-19
        if self.csi and not self.eval_mode:                           # Table S4: -0.05 after reaching phase 0.99, +0.05 otherwise
            self.phase = torch.where(done & ~bad, (self.phase + torch.where(finished, -CSI_STEP, CSI_STEP)).clamp(0.0, CSI_MAX), self.phase)
        self.a_prev2, self.a_prev = self.a_prev, a.clone()
        self.v_prev = vel
        self.hist = torch.cat((self.hist[:, 1:], self._proprio(S, self.a_prev, noise=not self.eval_mode).unsqueeze(1)), 1)
        rm = (~gm).float(); rn = rm.sum().clamp(min=1.0); gmf = gm.float(); gn = gmf.sum().clamp(min=1.0)
        terms = {k: (x * rm).sum() / rn for k, x in t.items()}        # reference terms over the reference envs only
        terms.update({"goal/" + k: (x * gmf).sum() / gn for k, x in tg.items()})
        info = {"terms": terms, "e_pos": e_pos.mean(), "e_rot": th.mean(),
                "e_joint": (q - rq).abs().mean(), "e_contact_pos": (pb - rpb).norm(dim=-1).mean(),
                "contact_match": ((c_meas > 0.5) == (c_ref > 0.5)).float().mean(),
                "term": term.float().sum(), "done": done.float().sum(), "finished": finished.float().sum(),
                "bad": bad.float().sum(), "sim_fault": {k: x.float().sum() for k, x in why.items()}, "done_mask": done, "term_mask": term, "finished_mask": finished,
                "term_pos": term_pos.float().sum(), "term_rot": term_rot.float().sum(), "timeout": timeout.float().sum(),
                "place_sum": place.sum(), "place_n": onset.float().sum(), "place": place, "onset": onset,
                "phase": ph, "e_pos_env": e_pos, "reward_max": DT * sum(v for v in wts.values() if v > 0),
                "c_ref_frac": c_ref[:, :2].mean(), "c_meas_frac": c_meas[:, :2].mean(), "speed": v[:, :2].norm(dim=-1).mean(),
                "ref_speed": rv[:, :2].norm(dim=-1).mean(),
                "set": self.data.clip_set[clip],
                "goal_mask": gm, "goal_done": (done & gm).float().sum(), "goal_success": (finished & gm).float().sum(),
                "goal_fall": (term & gm).float().sum(), "goal_level": self.g_level, "goal_wp": (self.g_wp.float() * gmf).sum() / gn}
        # POOL>
        if TG.ON and self.tg_tmo_last is not None:                    # TURN_GATE: time-outs are failures, not falls
            info["goal_fall"] = info["goal_fall"] - (self.tg_tmo_last & gm).float().sum()
            info["goal_turn_tmo"] = (self.tg_tmo_last & gm).float().sum()
        # <POOL
        if ROUTE_ADAPT > 0 and bool((done & gm & ~bad).any()):         # a route's failure rate: EMA over its finished episodes (faults do not count)
            dg_ = (done & gm & ~bad).nonzero().squeeze(-1); cl_ = clip[dg_]; fail_ = (~finished[dg_]).float()
            order = torch.randperm(len(dg_), device=self.dev, generator=self.gen)       # several robots on one route in a step: one of them updates it
            self.rt_fail[cl_[order]] = 0.9 * self.rt_fail[cl_[order]] + 0.1 * fail_[order]
            # a route that keeps failing is not tried for ever (user, 2026-11-28: SONIC "will reset such failures and send them back to
            # the distribution instead of trying to succeed for ever"): after ROUTE_ADAPT_GIVEUP failures in a row its rate goes back
            # to the floor, so it is drawn like a mastered route (uniform share + floor) until results move it again
            self.rt_run[cl_[order]] = torch.where(fail_[order] > 0.5, self.rt_run[cl_[order]] + 1, torch.zeros_like(fail_[order]))
            gu = self.rt_run >= ROUTE_ADAPT_GIVEUP
            if bool(gu.any()):
                self.rt_fail[gu] = 0.05; self.rt_run[gu] = 0; self.rt_giveups[gu] += 1
        if bool(gm.any()):                                            # per goal family (user, 2026-11-28: "We need to evaluate progress - how
            F_ = len(self.data.goal_families); dg = done & gm         # far did the robot make it in the route"): episodes, successes, falls,
            prog = torch.where(finished, torch.ones_like(e_pos), self.g_wp.float() / self.data.goal_n[clip].clamp(min=1).float())   # share of the route's waypoints reached
            fs = torch.zeros(F_, 7, device=self.dev)
            fs[:, 0].index_add_(0, self.g_fam[dg], torch.ones_like(prog[dg])); fs[:, 1].index_add_(0, self.g_fam[dg], (finished & dg)[dg].float())
            fs[:, 2].index_add_(0, self.g_fam[dg], term[dg].float()); fs[:, 3].index_add_(0, self.g_fam[dg], prog[dg])
            # POOL>
            if TG.ON and self.tg_tmo_last is not None:                # TURN_GATE: time-outs are not falls
                fs[:, 2].index_add_(0, self.g_fam[dg], -self.tg_tmo_last[dg].float())
            # <POOL
            ts = getattr(self, "tgt_stats", None)
            if ts is not None:
                for j in range(3):
                    fs[:, 4 + j].index_add_(0, self.g_fam[gm], ts[gm, j])
            info["goal_fam"] = fs
            if self.fh is not None:                                    # Q_stairs: touchdown miss / support per family (log only)
                info["fh_fam"] = self.fh.step(gm, done, c_meas[:, :2], pts[:, :2], self.plan_w[:, :2], self.plan_m[:, :2], P9[:, :2],
                                              Rb9[:, :2], self.g_fam, self.motion.clip_id[self.f], F_)
            if getattr(self, "slq", None) is not None:                # slab19: per-family quality sums (train.py "slab/*")
                info["sl_fam"] = self.slq.end(gm, done, finished, self.g_fam, F_)
            if self.zones is not None:
                self.zones.end(gm, done, finished, self.g_fam, zone_fam)         # crossing grades: failed = ended before getting over
                info["zone_fam"], info["zone_hist"] = zone_fam, zone_hist
        ids = done.nonzero().squeeze(-1)
        if self.rec is not None:                                      # hindsight buffer admission: reached 90 % of the clip
            adm = done & ~term & torch.where(gm, g_ok, ph >= 0.9)
            if CLEAN_HINDSIGHT:
                info["hs_adm"] = adm.float().sum()                    # successful episodes, and the clean ones among them
                adm = adm & (self.ep_hits == 0)
                if SLAB_CLEAN_HS and getattr(self, "slq", None) is not None:   # slab19: no face / lip hit, no edge landing, no re-step
                    adm = adm & self.slq.clean()
                info["hs_clean"] = adm.float().sum()
            with PROF.sec("planner/recorder"):
                self.rec.end(done, adm & ~bad if self.paper_s3 else adm)   # stage 3: a simulator fault never enters the buffer
        if not self.eval_mode:
            with PROF.sec("env/reset"):
                self.reset(ids)
            self.fault_det.reset(ids)
        return r, term, timeout, info


def _weights(self):
    """Reward weights of the current stage (Table 3): stage 2 moves the three reference-contact terms to the planner term."""
    w = dict(W)
    e = float(self.eta_rew) if self.planner is not None else 0.0
    for k in ("track_contact_label", "track_contact_pos_base", "track_contact_pos_global"):
        w[k] = W[k] * (1.0 - e)
    w["track_planned_contact"] = PC_W * e                           # slab19: ACP_PC_W (default 1.5, Table 3)
    return w


AcpEnv.weights = _weights


def x2_leg_bodies(m):
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    return [n for n in names if n and any(k in n for k in ("hip_", "knee_", "ankle_"))]
