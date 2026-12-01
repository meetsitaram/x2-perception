"""Arm command for ACP (coordinator, 2026-11-27; on with ACP_ARM_CMD=1, off = previous behaviour, byte for byte).

Why: on the real X2 (course_20261120 black box) the policy commanded odd arm poses (elbows -14 / -24 deg against a default of
-34, shoulder yaw to 108 deg, shoulder roll targets of -105 deg the joint could not reach). In goal mode nothing rewarded any
arm pose while walking, so the arms kept what the clearance-shifted references left (docs/FINDINGS.md 2026-11-27). The user asked
for arms that swing as in a normal walk, or stay tucked in front of the hips, or hold an object with both or one hand.

What: the actor (and both critics) get 28 more inputs: per arm joint (14: shoulder pitch / roll / yaw, elbow, wrist yaw / pitch /
roll, left then right) the commanded angle as an offset from the default pose, and a 0 / 1 mask (1 = track it). Goal
environments draw a mode per episode:
  swing      shoulder pitch follows the opposite hip pitch (x SWING_K), the rest at the default pose          (40 %)
  tucked     forearms forward and in, hands in front of the hips                                              (20 %)
  carry      both forearms forward, as holding a box; 0-3 kg split over the two hands                          (20 %)
  carry_l    left as carry with 0-3 kg in the left hand, right arm swing                                       (10 %)
  carry_r    the mirror                                                                                         (10 %)
Each pose gets U(+-POSE_JITTER) per joint so the policy follows any nearby command, not five fixed poses. Swing and tucked may
switch to each other mid-episode (on average every 5 s); a carry mode holds for the episode (its payload is set at reset).
Reward in goal environments: ARM_W * exp(-mean over masked joints of (q - q_cmd)^2 / SIG_A^2). Reference environments (stages 1-2
and the stage-3 reference share) get the reference's own arm angles as the command with every mask 1 and no extra reward: the
reference terms already track them, so the input means the same thing in both kinds of environment.
Deploy: the operator picks the mode (default swing); the node builds the same 28 numbers. Arm targets are also clipped to the
joint range there (the -105 deg roll target).
"""
from __future__ import annotations

import os

import torch

ON = os.environ.get("ACP_ARM_CMD", "0") == "1"
# goal families the extended_v5 import added (tools/import_extended_v5.py), for carrying curriculum levels from older checkpoints
NEW_V5_FAMILIES = {"ext_" + t for t in ("stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes")}
ARM_NAMES = [f"{s}_{j}_joint" for s in ("left", "right")
             for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")]
DIM = 2 * len(ARM_NAMES)                 # offsets + masks
ARM_W, SIG_A = 3.0, 0.35                 # reward weight (per second, as the other G terms) and tolerance (rad)
SWING_K = 0.7                            # shoulder pitch offset per rad of the opposite hip pitch offset
POSE_JITTER = 0.15                       # rad, per joint and episode
MODES = ("swing", "tucked", "carry", "carry_l", "carry_r")
MODE_P = tuple(float(v) for v in os.environ.get("ACP_ARM_MODE_P", "0.4,0.2,0.2,0.1,0.1").split(","))   # e.g. "0,1,0,0,0": tucked only
PAYLOAD_MAX = 3.0                        # kg
SWITCH_P = float(os.environ.get("ACP_ARM_SWITCH_P", str(1.0 / 250)))   # per control step (50 Hz): swing <-> tucked about every 5 s (0: never)
# poses as absolute angles (rad), left arm; the right arm mirrors roll, yaw and wrist yaw / roll. Shoulder pitch < 0 lifts the arm
# forward, elbow < 0 bends it, shoulder roll > 0 opens the left arm outwards (X2 joint ranges, x2_ultra.xml).
TUCKED_L = dict(shoulder_pitch=-0.25, shoulder_roll=0.12, shoulder_yaw=0.35, elbow=-1.45, wrist_yaw=0.0, wrist_pitch=0.0, wrist_roll=0.0)
CARRY_L = dict(shoulder_pitch=-0.55, shoulder_roll=0.18, shoulder_yaw=0.15, elbow=-1.55, wrist_yaw=-0.3, wrist_pitch=0.0, wrist_roll=0.0)
MIRROR = dict(shoulder_pitch=1, shoulder_roll=-1, shoulder_yaw=-1, elbow=1, wrist_yaw=-1, wrist_pitch=1, wrist_roll=-1)


class ArmCommand:
    def __init__(self, joint_names, default_q, q_lo, q_hi, n, gen, dev, body_mass=None, hand_bodies=None, eval_mode=False):
        self.idx = torch.tensor([joint_names.index(j) for j in ARM_NAMES], device=dev)
        self.hip = (joint_names.index("left_hip_pitch_joint"), joint_names.index("right_hip_pitch_joint"))
        self.sp = (ARM_NAMES.index("left_shoulder_pitch_joint"), ARM_NAMES.index("right_shoulder_pitch_joint"))
        self.d0, self.lo, self.hi = default_q[self.idx], q_lo[self.idx], q_hi[self.idx]
        self.default_q, self.n, self.gen, self.dev, self.eval_mode = default_q, n, gen, dev, eval_mode
        self.tucked, self.carry = self._pose(TUCKED_L), self._pose(CARRY_L)
        self.mode = torch.zeros(n, dtype=torch.long, device=dev)
        self.jit = torch.zeros(n, len(ARM_NAMES), device=dev)
        self.cmd = self.d0.expand(n, -1).clone()                    # absolute commanded angles
        self.mask = torch.ones(n, len(ARM_NAMES), device=dev)
        self.body_mass, self.hands = body_mass, hand_bodies
        self.m0 = None if body_mass is None else body_mass[:, hand_bodies].clone()
        self.payload = torch.zeros(n, 2, device=dev)

    def _pose(self, left):
        v = [left[k] for k in MIRROR] + [left[k] * MIRROR[k] for k in MIRROR]
        return torch.tensor(v, device=self.dev).clamp(self.lo, self.hi)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def reset(self, ids, goal):
        """New mode, jitter and payload for the environments ids (goal: bool per id, goal environment or not)."""
        k = len(ids)
        if k == 0:
            return
        mode = torch.multinomial(torch.tensor(MODE_P, device=self.dev), k, replacement=True, generator=self.gen)
        self.mode[ids] = torch.where(goal, mode, torch.zeros_like(mode))
        self.jit[ids] = 0.0 if self.eval_mode else (self._rand(k, len(ARM_NAMES)) * 2 - 1) * POSE_JITTER
        if self.body_mass is not None:
            m = self.mode[ids]; w = self._rand(k) * PAYLOAD_MAX * (0.0 if self.eval_mode else 1.0)
            pl = torch.stack((torch.where(m == 2, w / 2, torch.where(m == 3, w, torch.zeros_like(w))),
                              torch.where(m == 2, w / 2, torch.where(m == 4, w, torch.zeros_like(w)))), -1)
            self.payload[ids] = pl
            self.body_mass[ids.unsqueeze(-1), self.hands] = self.m0[ids] + pl

    def update(self, q, ref_q, goal):
        """The command for this step. q: measured joints (N, NJ); ref_q: reference joints (N, NJ); goal: (N,) bool."""
        if not self.eval_mode:                                       # swing <-> tucked switches inside an episode
            flip = goal & (self.mode <= 1) & (self._rand(self.n) < SWITCH_P)
            self.mode = torch.where(flip, 1 - self.mode, self.mode)
        swing = self.d0.expand(self.n, -1).clone()
        for side in (0, 1):                                          # arm opposite the leg
            dh = q[:, self.hip[1 - side]] - self.default_q[self.hip[1 - side]]
            swing[:, self.sp[side]] = self.d0[self.sp[side]] + SWING_K * dh
        half = len(ARM_NAMES) // 2
        carry_l = torch.cat((self.carry[:half].expand(self.n, -1), swing[:, half:]), -1)
        carry_r = torch.cat((swing[:, :half], self.carry[half:].expand(self.n, -1)), -1)
        poses = torch.stack((swing, self.tucked.expand(self.n, -1), self.carry.expand(self.n, -1), carry_l, carry_r), 1)
        cmd = poses[torch.arange(self.n, device=self.dev), self.mode] + self.jit
        self.cmd = torch.where(goal.unsqueeze(-1), cmd, ref_q[:, self.idx]).clamp(self.lo, self.hi)
        self.mask = torch.ones_like(self.cmd)
        return self.obs()

    def obs(self):
        return torch.cat((self.cmd - self.d0, self.mask), -1)

    def reward(self, q):
        e = ((q[:, self.idx] - self.cmd) ** 2 * self.mask).sum(-1) / self.mask.sum(-1).clamp(min=1.0)
        return torch.exp(-e / SIG_A ** 2)


def widen(state, key, new_in):
    """Checkpoint surgery for a wider input (the 28 arm inputs appended at the end): the first layer's new columns start at zero
    and the normaliser's new entries at mean 0, variance 1, so the widened network computes exactly what the old one did."""
    w = state[key + ".0.weight"]
    if w.shape[1] == new_in:
        return False
    pad = new_in - w.shape[1]
    assert pad > 0, (key, w.shape, new_in)
    state[key + ".0.weight"] = torch.cat((w, torch.zeros(w.shape[0], pad, dtype=w.dtype, device=w.device)), 1)
    return pad
