"""ACP track adapter: the contact-conditioned tracker (and, from stage 2 on, its contact planner).

Written 2026-11-11 against the track's stage-1 code (run s1_v1, `code_snapshot/acp/env.py` and `train.py`), before any
route-walking checkpoint exists. NOT yet run with a real checkpoint: the layout below is read from that code and must be
re-checked against the stage the checkpoint comes from (the track's adapter card).

Actor input, in order (env.observe):
  1. proprioception history, 5 steps, oldest first; each step = base angular velocity in the body frame (3), projected
     gravity (3), joint position minus default (NJ), joint velocity (NJ), previous action (NJ); NJ = 31, MJCF joint order
  2. height scan, 9 x 7 points at 0.1 m in the heading frame, x from -0.2 m, y centred, x-major: terrain height minus
     root height, clipped to +-2 m (floor raster only, as in training: walls are not in the scan)
  3. nine contact targets (feet, knees, hands, elbows, pelvis), each a 3-vector in the body-yaw frame, zero when none
  4. goal command: direction to the goal in the heading frame, d / max(|d|, r), and the heading still to turn (rad)
Action: joint targets = default pose + action_scale * clip(action, +-20); 50 Hz; PD at the plant gains (kp, kd from the
export file). The policy mean is used (no sampling). Observation noise, delay and calibration offsets are training-only.

ACP is a pair: a contact planner (where each body touches next) and a tracker that executes those contacts. The tracker
always needs contact targets; only their SOURCE changes: reference clips in stage-1 training, the planner on a route (as
in the 2026-11-02 baseline, 13 of 50 on our apparatus: planner_v2_hist1 + tracker acp3_v2). So the adapter takes a
pluggable `ContactSource`, called every control step:
  NoContacts        zeros ("nothing planned"): a plumbing test only, never a result
  FootMlpPlanner    the earlier pipeline's stage-2 MLP planner for the two feet (gwbc-v6 scripts/acp/stage2/planner.py and
                    eval/pico_rollout_planner.py), from its weights exported to npz, with that eval's decode options. It was
                    trained on SuperMimic-tracker rollouts, so it serves the baseline re-run, not this round's ACP policies.
  (to come)         the track's attention planner for nine bodies, as ONNX, when the track exports it; or an interim
                    non-learned source if the ACP agent provides one (same interface)
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np

from .base import Adapter, Command, View
from .common import History, NpMLP, Normaliser, bounded_goal, heading_grid, heading_of, to_world

HIST = 5
SCAN = heading_grid(9, 7, -0.2)           # tracker scan, 0.8 x 0.6 m
PLAN_SCAN = heading_grid(17, 11, -0.8)    # this round's planner / critic scan, 1.6 x 1.0 m
NINE = ("left foot", "right foot", "left knee", "right knee", "left hand", "right hand", "left elbow", "right elbow", "pelvis")
HORIZON = 1.5                             # s: how far ahead a contact is planned


class ContactSource:
    """Where the tracker's contact targets come from. Called once per control step, before the tracker.

    Returns a dict for the nine bodies (order NINE): `target` (9, 3) next contact point in the body-yaw frame (x forward,
    y left, z up, relative to the root), `valid` (9,) a contact is coming within HORIZON, `dt` (9,) seconds until it,
    `contact` (9,) in contact now. Bodies a source does not plan stay invalid."""
    name = "none"

    def reset(self, view: View, rng):
        pass

    def __call__(self, view: View, cmd: Command) -> dict:
        return dict(target=np.zeros((9, 3)), valid=np.zeros(9, bool), dt=np.full(9, HORIZON), contact=np.zeros(9, bool))


class NoContacts(ContactSource):
    name = "no planner (zeros)"


class OnnxPlanner(ContactSource):
    """This round's ACP planner as the track exports it (planner_mlp.onnx): inputs the tracker's own proprioception history
    (495, un-normalised) and goal command (3), and a 17 x 11 scan (x -0.8 .. 0.8 m, y -0.5 .. 0.5 m, heading frame, height
    minus root height); outputs contact_targets (1, 9, 3) in the body-yaw frame and occupancy (1, 9). A target is valid
    when its occupancy is over 0.5. Used as exported (no latch, no edge mask) unless the card's options are switched on."""

    def __init__(self, onnx_path, latch=0.0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.name = "the track's planner %s (as exported%s)" % (os.path.basename(str(onnx_path)), ", target latch %.1f s" % latch if latch else "")
        self.adapter = None
        self.last = None

    def run(self, hist, goal, scan):
        t, o = self.sess.run(["contact_targets", "occupancy"], {"proprio_history": np.asarray(hist, np.float32)[None], "goal_command": np.asarray(goal, np.float32)[None],
                                                                "scan_17x11": np.asarray(scan, np.float32)[None]})
        return t[0].astype(float), o[0].astype(float)

    def __call__(self, view: View, cmd: Command) -> dict:
        ad = self.adapter
        p, _, R = view.body_pose("pelvis")
        scan = np.clip(view.height_scan(to_world(PLAN_SCAN, p[:2], heading_of(R))) - p[2], -2.0, 2.0)
        t, o = self.run(ad.hist.flat(), ad.goal_now, scan)
        self.last = dict(scan=scan, targets=t, occupancy=o)
        out = ContactSource.__call__(self, view, cmd)
        out["target"], out["valid"] = t, o > 0.5
        return out


class FootMlpPlanner(ContactSource):
    """The 2026-11-02 baseline's foot planner. Input (204): 17 x 11 scan (x -0.3 .. 1.3, y -0.5 .. 0.5, 0.1 m, heading
    frame, height minus root height), goal (direction in the heading frame, d / max(|d|, 1 m), capped at `goal_mag`;
    cos and sin of the heading still to turn), and 13 numbers of the current state (ankles xy in the heading frame,
    ankles z minus root z, root height over the ground, velocity in the heading frame, the root's z axis). Output per
    foot: weights over the 187 scan points, occupancy, time to contact, contact now.
    Decode as that eval ran it: `mode` (the strongest point, refined by the weights within 0.11 m), `step_mask` (no
    candidate whose surroundings, +-6 cm, step by more than this), `latch` (a target is frozen in the world once its
    touchdown is within this many seconds). NOT yet checked against the original code's outputs."""

    def __init__(self, npz, decode="mode", step_mask=0.03, latch=0.3, goal_mag=0.5, dt=0.02, floor=None):
        self.keep_mag = False            # True: the goal keeps its full length on the way to a waypoint that is not a station
        self.floor = floor               # the original terrain code never returns less than its floor (0): the ground below
        #                                  the deck around our apparatus (-0.108 m in the raster) read as 0 there
        z = np.load(npz, allow_pickle=True)
        self.name = "foot MLP planner: %s (decode %s, step mask %.2f, latch %.1f s)" % (str(z["source"]) if "source" in z else npz, decode, step_mask, latch)
        self.w = [(np.asarray(z["body_0_weight"], float), np.asarray(z["body_0_bias"], float)), (np.asarray(z["body_2_weight"], float), np.asarray(z["body_2_bias"], float))]
        self.ww, self.wb = np.asarray(z["w_weight"], float), np.asarray(z["w_bias"], float)
        self.hw, self.hb = np.asarray(z["head_weight"], float), np.asarray(z["head_bias"], float)
        self.mu, self.sd, self.pts = np.asarray(z["mu"], float), np.asarray(z["sd"], float), np.asarray(z["pts"], float)
        self.hd = int(z["hist_dim"])
        assert self.hd == 13, "only the current-step planner (--hist1) is ported; this file has a %d-number history" % self.hd
        self.decode, self.mask, self.latch, self.goal_mag, self.dt = decode, step_mask, latch, goal_mag, dt
        self.ankles = ("left_ankle_roll_link", "right_ankle_roll_link")

    def reset(self, view, rng):
        self.lt, self.lrem = np.zeros((2, 3)), np.zeros(2)

    def __call__(self, view: View, cmd: Command) -> dict:
        from .common import elu
        p, _, R = view.body_pose("pelvis")
        yaw = heading_of(R)
        c, s_ = math.cos(yaw), math.sin(yaw)
        W = to_world(self.pts, p[:2], yaw)
        hs = (lambda q: np.maximum(view.height_scan(q), self.floor)) if self.floor is not None else view.height_scan
        scan = hs(W) - p[2]
        d = bounded_goal(cmd.target_xy, p[:2], yaw, 1.0)
        n = float(np.linalg.norm(d))
        if self.goal_mag > 0 and (n > self.goal_mag or (self.keep_mag and not cmd.station and n > 1e-6)):
            d = d * self.goal_mag / n
        a = math.atan2(d[1], d[0])
        if cmd.target_heading is not None:
            a = math.atan2(math.sin(cmd.target_heading - yaw), math.cos(cmd.target_heading - yaw))
        goal = np.array([d[0], d[1], math.cos(a), math.sin(a)])
        A = np.array([view.body_pose(b)[0] for b in self.ankles])
        rel = A[:, :2] - p[:2]
        hx, hy = c * rel[:, 0] + s_ * rel[:, 1], -s_ * rel[:, 0] + c * rel[:, 1]
        v = view.d.qvel[:3]
        feat = np.concatenate(([hx[0], hy[0], hx[1], hy[1]], A[:, 2] - p[2], [p[2] - float(hs(p[None, :2])[0])],
                               [c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1], v[2]], R[2, :]))
        h = (np.concatenate((scan, goal, feat)) - self.mu) / self.sd
        for w, b in self.w:
            h = elu(w @ h + b)
        logits = (self.ww @ h + self.wb).reshape(2, -1)
        o = (self.hw @ h + self.hb).reshape(2, 3)
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
        if self.mask > 0:                                   # foothold scoring on the scanned terrain
            off = np.array([[0, 0], [0.06, 0], [-0.06, 0], [0, 0.06], [0, -0.06]])
            hh = np.stack([hs(W + np.array([c * o_[0] - s_ * o_[1], s_ * o_[0] + c * o_[1]])) for o_ in off], 1)
            ok = (hh.max(1) - hh.min(1)) <= self.mask
            if ok.any():
                logits = np.where(ok[None], logits, -1e9)
        w = np.exp(logits - logits.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        if self.decode == "mode":
            best = self.pts[w.argmax(1)]
            near = np.linalg.norm(self.pts[None] - best[:, None], axis=-1) <= 0.11
            w = w * near
            w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
        tgt = np.concatenate((w @ self.pts, (w * scan[None]).sum(1, keepdims=True)), 1)       # (2, 3) heading frame, z rel root
        po, pdt, pc = sig(o[:, 0]), sig(o[:, 1]) * HORIZON, sig(o[:, 2])
        if self.latch > 0:                                  # commit to a foothold shortly before touchdown
            wt = np.stack((p[0] + c * tgt[:, 0] - s_ * tgt[:, 1], p[1] + s_ * tgt[:, 0] + c * tgt[:, 1], p[2] + tgt[:, 2]), 1)
            new = (po > 0.5) & (pdt < self.latch) & (self.lrem <= 0)
            self.lt = np.where(new[:, None], wt, self.lt)
            self.lrem = np.where(new, pdt + 0.15, self.lrem)
            on = self.lrem > 0
            rx, ry = self.lt[:, 0] - p[0], self.lt[:, 1] - p[1]
            lt = np.stack((c * rx + s_ * ry, -s_ * rx + c * ry, self.lt[:, 2] - p[2]), 1)
            tgt = np.where(on[:, None], lt, tgt)
            pdt, po = np.where(on, np.maximum(self.lrem, 0.0), pdt), np.where(on, 1.0, po)
            self.lrem = self.lrem - self.dt
        out = ContactSource.__call__(self, view, cmd)
        out["target"][:2], out["valid"][:2], out["dt"][:2], out["contact"][:2] = tgt, po > 0.5, pdt, pc > 0.5
        return out


class ACPAdapter(Adapter):
    name = "acp"
    control_dt = 0.02
    vmax = 0.8                           # not used by the policy (it is goal-driven); kept for the record
    goal_r = 0.3                         # stage 1: 0.3 m; stage 3 goal terrains: 0.5 m (set from the adapter card)
    observes = ("proprioception history (5 x 50 Hz), 9 x 7 height scan of the floor (0.1 m), goal direction and heading; "
                "contact targets from the planner (zeros if no planner is loaded)")

    contact_feat = 3                     # per body in the tracker input: 3 = target * valid (this round's PPO tracker);
    #                                      6 = target * valid, dt / 1.5 (1 if none), valid, in contact (the earlier pipeline)

    def __init__(self, contacts: ContactSource | None = None):
        self.z = None
        self.contacts = contacts or NoContacts()
        self.contacts.adapter = self
        self.debug = {}
        self.plan_log = []               # per step: the planned foot targets in the world (for renders and checks)

    def load(self, path):
        """`path`: the .npz written by tools/export_actor.py (actor layers, normaliser, action scale, default pose, gains)."""
        z = self.z = np.load(path, allow_pickle=True)
        self.actor = NpMLP(z, "actor")
        self.norm = Normaliser(z["norm_mean"], z["norm_var"])
        self.nj = int(self.actor.out_dim)
        base = HIST * (6 + 3 * self.nj) + 63 + 9 * self.contact_feat + 3
        # arm command (models/acp/code/acp/arms.py, 2026-11-27): 28 more inputs at the end; mode from ACP_ARM_MODE (default swing)
        self.arm_cmd = self.actor.in_dim == base + 28
        assert self.actor.in_dim == base or self.arm_cmd, "actor input %d does not match the stage-1 layout" % self.actor.in_dim
        self.scale, self.q0 = np.asarray(z["action_scale"], float), np.asarray(z["default_q"], float)
        self.joints = [str(n) for n in z["joint_names"]]
        if "goal_r" in z:
            self.goal_r = float(z["goal_r"])
        # eval variants (coordinator 2026-11-12), off by default: ACP_GOAL_R overrides the goal's shrink radius; ACP_LOOKAHEAD (m)
        # moves the target of a non-station waypoint that far beyond it, on the line from the robot through it
        self.lookahead = float(os.environ.get("ACP_LOOKAHEAD", "0") or 0)
        variant = []
        if os.environ.get("ACP_GOAL_R"):
            self.goal_r = float(os.environ["ACP_GOAL_R"])
            variant.append("goal_r %.2f m (eval variant)" % self.goal_r)
        if self.lookahead > 0:
            variant.append("lookahead %.2f m past non-station waypoints (eval variant)" % self.lookahead)
        self.turnwalk = os.environ.get("ACP_GOAL", "") == "turnwalk"
        if self.turnwalk:
            variant.append("TURNWALK (eval variant): bearing > 1.5 rad within 1.0 m -> 0.3 m goal at the bearing clipped to 1 rad, until under 1 rad")
        self.checkpoint = "%s | contacts from: %s" % (str(z["source"]) if "source" in z else path, self.contacts.name)
        self.variant = ", ".join(variant)
        if variant:
            self.checkpoint += " | " + self.variant
        self.observes = self.observes.replace("contact targets from the planner (zeros if no planner is loaded)", "contact targets from: " + self.contacts.name)

    ARM = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")]
    ARM_POSE_L = dict(tucked=(-0.25, 0.12, 0.35, -1.45, 0.0, 0.0, 0.0), carry=(-0.55, 0.18, 0.15, -1.55, -0.3, 0.0, 0.0))   # as arms.py
    ARM_MIRROR = (1, -1, -1, 1, -1, 1, -1)

    def _arm_obs(self, view):
        """The 28 arm-command inputs as arms.py builds them in a goal environment (no jitter): commanded offsets, masks."""
        ai = [self.joints.index(n) for n in self.ARM]
        if not hasattr(self, "_arm_rng"):
            jr = np.array([view.m.joint(n).range for n in self.ARM]); self._arm_rng = (jr[:, 0], jr[:, 1])
        d0 = self.q0[ai]; q = view.q(); mode = os.environ.get("ACP_ARM_MODE", "swing")
        swing = d0.copy()
        hl, hr = self.joints.index("left_hip_pitch_joint"), self.joints.index("right_hip_pitch_joint")
        swing[0] = d0[0] + 0.7 * (q[hr] - self.q0[hr]); swing[7] = d0[7] + 0.7 * (q[hl] - self.q0[hl])
        pose = lambda k: np.array(list(self.ARM_POSE_L[k]) + [v * m for v, m in zip(self.ARM_POSE_L[k], self.ARM_MIRROR)])
        cmd = {"swing": swing, "tucked": pose("tucked"), "carry": pose("carry"),
               "carry_l": np.r_[pose("carry")[:7], swing[7:]], "carry_r": np.r_[swing[:7], pose("carry")[7:]]}[mode]
        cmd = np.clip(cmd, *self._arm_rng)
        return np.r_[cmd - d0, np.ones(14)]

    def plant(self, joint_names):
        assert self.joints == list(joint_names), "the export's joint order differs from the eval model's"
        return dict(kp=np.asarray(self.z["kp"], float), kd=np.asarray(self.z["kd"], float), default_q=self.q0)

    def _proprio(self, view: View):
        _, _, R = view.body_pose("pelvis")
        w_body = view.d.qvel[3:6].copy()                            # free joint: angular velocity in the body frame
        return np.concatenate((w_body, -R[2, :], view.q() - self.q0, view.qd(), self.a_prev))

    def reset(self, view: View, rng):
        self.tw_on, self.tw_steps = False, 0
        self.a_prev = np.zeros(self.nj)
        self.hist = History(HIST)
        self.hist.reset(self._proprio(view))
        self.hold_yaw, self.hold_wp, self.hold_head = None, None, False
        self.contacts.reset(view, rng)
        self.plan_log = []

    def act(self, view: View, cmd: Command) -> np.ndarray:
        p, _, R = view.body_pose("pelvis")
        yaw = heading_of(R)
        # holding on a waypoint with no heading (a route's last stand): facing the bearing of the point swings wildly once the robot
        # stands on it - ACP span 200-490 deg at the end of courses (FINDINGS B-acp1, 2026-11-16) and s3_v5 27,500 stalled on 5 of 6
        # routes (2026-11-27). Within 0.15 m keep the arrival heading, as acp_depth.py has since 2026-11-16 (user approved for the
        # shared adapter, 2026-11-27). ACP_HOLD_HEADING=0 restores the old behaviour.
        # 2026-12-03 (user: "Fix the eval bug"; docs/findings/C_TURNS_STANDING_33000.md): the hold heading was dropped whenever the
        # robot drifted back over 0.15 m, so the command turned to the bearing of the point (120-160 deg behind it) and the robot spun
        # beside a block until it fell (homes end stations). Now the heading is latched once, when the robot first comes within
        # 0.15 m of a heading-less hold waypoint, and kept for that whole station; it is cleared only when the waypoint changes.
        # ACP_HOLD_LATCH=0 restores the 2026-11-27 behaviour.
        # 2026-12-04 (user, 2026-12-03: "Fix them"; docs/findings/RENDER_REVIEW_C_APP_20261203.md): latch version 2 (the default) also
        # covers stations WITH a heading. Once the robot has held at such a station and drifts out of its 0.20 m disc (the harness
        # drops hold), the command keeps the station's heading while it walks back (the "face" branch below) instead of turning to
        # the bearing of the point, about 160 deg away at B1 on the down ramp (vary seed 2006: 26 s there, 16 hold flips).
        # ACP_HOLD_LATCH=1 is the 2026-12-03 latch (heading-less stations only), 0 the 2026-11-27 behaviour.
        latch_v = os.environ.get("ACP_HOLD_LATCH", "1")
        latch = latch_v != "0"
        wp = tuple(np.round(np.asarray(cmd.target_xy, float), 4))
        if getattr(self, "hold_wp", None) != wp:
            self.hold_yaw, self.hold_wp, self.hold_head = None, wp, False
        if cmd.hold and cmd.target_heading is not None:
            self.hold_head = True
        elif (latch_v == "2" and getattr(self, "hold_head", False) and cmd.station and cmd.target_heading is not None
              and not cmd.face and cmd.pad is None):
            cmd = dataclasses.replace(cmd, face=True)
        # 2026-12-05 (eval monitor, persistent apparatus failures at the B1/B2 ramp turn stations, eval/out/station_rule_20261205/):
        # latch version 3 (opt-in) = a hysteresis band for the COMMAND only. Once the robot has been inside a heading station's
        # 0.20 m disc on this waypoint, a drift out to ACP_HOLD_HYST m (default 0.35) keeps the in-disc hold command (heading
        # target = the station's heading, goal toward the centre, pad turn replaced by the plain hold goal so it re-centres); the
        # goal's length is scaled by ACP_HOLD_HYST instead of goal_r, so the walk back is a slow step (|goal| <= dist / 0.35), not
        # a full-speed walk backward up the ramp as with latch 2. Beyond the band the command is latch 1's (turn to the bearing).
        # Scoring is unchanged: the harness still counts the station only inside the 0.20 m disc, within the heading tolerance,
        # for the full hold time.
        band_r = None
        if (latch_v == "3" and getattr(self, "hold_head", False) and cmd.station and cmd.target_heading is not None
                and not cmd.hold and not cmd.face and cmd.dist < float(os.environ.get("ACP_HOLD_HYST", "0.35"))):
            band_r = float(os.environ.get("ACP_HOLD_BAND_GOAL", os.environ.get("ACP_HOLD_HYST", "0.35")))
            band_r = max(self.goal_r, band_r)                # ACP_HOLD_BAND_GOAL=0.2 (= goal_r): full-strength step back, as in the disc
            cmd = dataclasses.replace(cmd, hold=True, pad=None)
            self.band_steps = getattr(self, "band_steps", 0) + 1
        if os.environ.get("ACP_HOLD_HEADING", "1") == "1" and cmd.hold and cmd.target_heading is None and (
                cmd.dist < 0.15 or (latch and getattr(self, "hold_yaw", None) is not None)):
            if getattr(self, "hold_yaw", None) is None:
                self.hold_yaw = yaw
            cmd = dataclasses.replace(cmd, target_heading=self.hold_yaw)
        elif latch and getattr(self, "hold_yaw", None) is not None and cmd.target_heading is None:
            # drifted out of the disc on the same waypoint (the harness drops hold): walk back with the latched heading
            # (the back-up "face" branch below: goal points to the waypoint, heading held) instead of turning to the bearing
            cmd = dataclasses.replace(cmd, target_heading=self.hold_yaw, face=True)
        elif not latch:
            self.hold_yaw = None
        self.hist.push(self._proprio(view))
        scan = np.clip(view.height_scan(to_world(SCAN, p[:2], yaw)) - p[2], -2.0, 2.0)
        txy = np.asarray(cmd.target_xy, float)
        if getattr(self, "turnwalk", False) and not cmd.hold and cmd.total:
            # ACP_GOAL=turnwalk (eval variant specified by the ACP track, 2026-11-12): a waypoint far off to the side or behind
            # and close by gets a short goal turned at most 1 rad from the heading, until the bearing is under 1 rad
            bearing = (math.atan2(txy[1] - p[1], txy[0] - p[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(bearing) > 1.5 and cmd.dist < 1.0:
                self.tw_on = True
            elif abs(bearing) < 1.0:
                self.tw_on = False
            if self.tw_on:
                b = float(np.clip(bearing, -1.0, 1.0))
                goal = np.array([math.cos(b), math.sin(b), b])      # a 0.3 m goal (over goal_r: unit length), dpsi = b (clipped)
                self.tw_steps += 1
                return self._finish(view, cmd, p, yaw, scan, goal)
        if getattr(cmd, "pad", None) == "back":                  # PadGoal back stick: (-1, 0, held-heading error clamped to +-1 rad)
            e = float(np.clip((cmd.target_heading - yaw + math.pi) % (2 * math.pi) - math.pi, -1.0, 1.0))
            return self._finish(view, cmd, p, yaw, scan, np.array([-1.0, 0.0, e]))
        if getattr(cmd, "face", False) and cmd.target_heading is not None:   # back-up waypoint: the goal points back, the heading held
            e = (cmd.target_heading - yaw + math.pi) % (2 * math.pi) - math.pi
            return self._finish(view, cmd, p, yaw, scan, np.concatenate((bounded_goal(txy, p[:2], yaw, self.goal_r), [e])))
        if getattr(cmd, "pad", None) == "walk":                  # APP_PAD (opt-in): deploy PadGoal walk goal (cos b, sin b, b), b clamped
            from route_v2 import PadDriver                      # to +-1 rad (models/acp/code/acp/pad_routes.py obs_goal)
            return self._finish(view, cmd, p, yaw, scan, PadDriver.goal(cmd.target_xy, p[:2], yaw))
        if getattr(cmd, "pad", None) == "turn":                  # PadGoal turning: (0, 0, b), b = heading error clamped to +-1 rad
            b = float(np.clip((cmd.target_heading - yaw + math.pi) % (2 * math.pi) - math.pi, -1.0, 1.0))
            return self._finish(view, cmd, p, yaw, scan, np.array([0.0, 0.0, b]))
        if getattr(self, "lookahead", 0.0) > 0 and not cmd.station and not cmd.hold and cmd.dist > 1e-6:
            txy = txy + (txy - p[:2]) / cmd.dist * self.lookahead
        want = cmd.target_heading if (cmd.hold and cmd.target_heading is not None) else math.atan2(txy[1] - p[1], txy[0] - p[0])
        dpsi = (want - yaw + math.pi) % (2 * math.pi) - math.pi
        goal = np.concatenate((bounded_goal(txy, p[:2], yaw, self.goal_r if band_r is None else band_r),
                               [dpsi if cmd.dist > 0.05 or cmd.hold else 0.0]))
        return self._finish(view, cmd, p, yaw, scan, goal)

    def _finish(self, view, cmd, p, yaw, scan, goal):
        gs = float(os.environ.get("ACP_GOAL_SCALE", "1") or 1)       # 2026-11-29: a shorter goal vector = "the goal is near":
        if gs != 1.0 and not cmd.hold:                               # does the pair walk slower, and cross a 4x4 cleaner?
            goal = np.concatenate((goal[:2] * gs, goal[2:]))
        self.goal_now = goal
        self.last_command = goal                       # for the harness's stop record: (goal x, goal y, dpsi) in the heading frame
        cs = self.contacts(view, cmd)
        ok = np.asarray(cs["valid"], float)
        tgt = np.asarray(cs["target"], float) * ok[:, None]
        if self.contact_feat == 6:
            tgt = np.concatenate((tgt, np.where(ok > 0, np.asarray(cs["dt"], float) / HORIZON, 1.0)[:, None], ok[:, None],
                                  np.asarray(cs["contact"], float)[:, None]), 1)
        c_, s_ = math.cos(yaw), math.sin(yaw)
        self.plan_log.append([(p[0] + c_ * t[0] - s_ * t[1], p[1] + s_ * t[0] + c_ * t[1], p[2] + t[2], bool(v)) for t, v in zip(cs["target"][:2], cs["valid"][:2])])
        obs = np.concatenate((self.hist.flat(), scan, tgt.ravel(), goal))
        if getattr(self, "arm_cmd", False):
            obs = np.concatenate((obs, self._arm_obs(view)))
        a = np.clip(self.actor(self.norm(obs)), -20.0, 20.0)
        self.a_prev = a
        self.debug = dict(obs=obs, action=a, scan=scan, goal=goal)
        q_tgt = self.q0 + self.scale * a
        if getattr(self, "arm_cmd", False):                          # arm targets inside the joint range (the real robot got -105 deg)
            ai = [self.joints.index(n) for n in self.ARM]
            q_tgt[ai] = np.clip(q_tgt[ai], *self._arm_rng)
        return q_tgt


class ACPBaselinePlannerTest(ACPAdapter):
    """Plumbing test: this round's tracker layout (random or real weights) with the baseline foot planner as the contact
    source. `--checkpoint tracker.npz` and the planner npz in the environment variable ACP_PLANNER_NPZ."""

    def __init__(self):
        import os
        super().__init__(FootMlpPlanner(os.environ["ACP_PLANNER_NPZ"]))


class ACPHandover(ACPAdapter):
    """A tracker + planner pair as the ACP track hands it over (a folder with actor.npz, planner_mlp.onnx and
    adapter_card.json): ACP_HANDOVER_DIR. ACP_LATCH (s) switches the card's optional target latch on (not implemented
    yet: 0 only)."""

    def __init__(self):
        d = os.environ["ACP_HANDOVER_DIR"]
        import glob
        pf = [f for f in ("planner_mlp.onnx", "planner_attn.onnx") if os.path.exists(os.path.join(d, f))] or [os.path.basename(f) for f in glob.glob(os.path.join(d, "planner_*.onnx"))]
        super().__init__(OnnxPlanner(os.path.join(d, pf[0])))          # stage 1: planner_mlp.onnx; stage 2: planner_attn.onnx (same inputs and outputs)
        self.load(os.path.join(d, "actor.npz"))
        import json
        card = json.load(open(os.path.join(d, "adapter_card.json")))
        missing = [k for k in ("plant", "kp", "kd") if not card.get(k)]
        if missing:
            raise ValueError("hand-over refused: adapter_card.json does not state %s (a policy is run under the plant it was trained "
                             "with, named in its card with per-joint kp and kd)" % ", ".join(missing))
        assert np.allclose(card["kp"], self.z["kp"]) and np.allclose(card["kd"], self.z["kd"]), "the card's gains differ from actor.npz"
        self.plant_name = str(card["plant"])
        self.trained_model = card.get("trained_model", "MuJoCo Warp, X2 MJCF sha256 4f6a4f5b (pelvis - hip_roll hull contact ACTIVE)")
        self.checkpoint = "ACP %s, iteration %s (stage %s) + %s" % (os.path.basename(d.rstrip("/\\")), card.get("iteration"), card.get("stage"), self.contacts.name)
        if getattr(self, "variant", ""):
            self.checkpoint += " | " + self.variant
        self.label = card.get("label")

    def plant(self, joint_names):
        z = self.z
        assert self.joints == list(joint_names)
        import json
        card = json.load(open(os.path.join(os.environ["ACP_HANDOVER_DIR"], "adapter_card.json")))
        return dict(kp=np.asarray(z["kp"], float), kd=np.asarray(z["kd"], float), default_q=self.q0, effort=np.asarray(card["effort"], float),
                    armature=np.asarray(card["armature"], float))
