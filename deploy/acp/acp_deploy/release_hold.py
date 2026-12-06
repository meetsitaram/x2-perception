"""Release hold (deploy candidate, 2026-12-05, default OFF; node.py --release-hold). NOT installed on the robot.

Robot test 2026-12-05 (docs/findings/ROBOT_LIVE_C39_20261205.md): both falls began within 0.5 s of the operator releasing the stick
with one foot up a block step; the node then sends the zero walk goal (stand) with the feet about 0.2 m apart in height.
This keeps the last walk goal after a release while the two feet are at different heights (one foot up a step), until they are
level again or a timeout, instead of switching to the stand goal at once.

    rh = ReleaseHold(dz_on=0.08, dz_off=0.03, timeout=3.0)
    goal = rh(goal, now, R_pelvis, q_by_name, turning)     # every policy step, after PadGoal (turning: turn stick out of its dead zone)

Rules: a walk goal (|g_xy| > 0) is remembered. When the goal turns to zero (stick released) and the ankle heights differ by more than
dz_on (world z, from leg kinematics and the pelvis orientation), the remembered walk goal is kept until they differ by less than
dz_off, or timeout s after the release. One hold per release; a new walk goal re-arms it. A turn goal (stick sideways only) is
never overridden, only a plain release (goal xy = 0).
Leg kinematics: X2 MJCF (x2_ultra.xml), pelvis -> hip_pitch (y) -> hip_roll (x) -> hip_yaw (z) -> knee (y) -> ankle_pitch (y)
-> ankle_roll (x), identity body rotations; the offsets below are the MJCF body positions (checked against MuJoCo in
eval/tools/block_step_test.py --check-fk).
"""
import math

import numpy as np

_CHAIN = {   # (joint suffix, axis, body offset from its parent in the parent frame)
    "left": [("hip_pitch", 1, (0.0, 0.07135, 0.0)), ("hip_roll", 0, (-0.00058, 0.0657, 0.0)), ("hip_yaw", 2, (0.00058, 0.0, -0.13685)),
             ("knee", 1, (-0.00766, 0.00022, -0.1831)), ("ankle_pitch", 1, (-0.01, -0.00012, -0.282)), ("ankle_roll", 0, (-0.00175, 0.0, 0.0))],
    "right": [("hip_pitch", 1, (0.0, -0.07135, 0.0)), ("hip_roll", 0, (0.0, -0.0657, 0.0)), ("hip_yaw", 2, (0.0, 0.0, -0.13685)),
              ("knee", 1, (-0.00766, -0.00022, -0.1831)), ("ankle_pitch", 1, (-0.01, 0.00012, -0.282)), ("ankle_roll", 0, (-0.00175, 0.0, 0.0))],
}


def _rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ankle_in_pelvis(side, q_by_name):
    """ankle_roll_link origin in the pelvis frame."""
    R, p = np.eye(3), np.zeros(3)
    for j, ax, off in _CHAIN[side]:
        p = p + R @ np.asarray(off)
        R = R @ _rot(ax, float(q_by_name["%s_%s_joint" % (side, j)]))
    return p


def ankle_dz(R_pelvis, q_by_name):
    """left minus right ankle height (m, world z) from the pelvis orientation and the leg joints."""
    R = np.asarray(R_pelvis, float)
    return float((R @ ankle_in_pelvis("left", q_by_name))[2] - (R @ ankle_in_pelvis("right", q_by_name))[2])


class ReleaseHold:
    def __init__(self, dz_on=0.08, dz_off=0.03, timeout=3.0):
        self.dz_on, self.dz_off, self.timeout = dz_on, dz_off, timeout
        self.reset()

    def reset(self):
        self.last_walk, self.t_rel, self.active, self.armed = None, None, False, False
        self.events = []                                 # (t, "on" / "off: level" / "off: timeout", dz)

    def __call__(self, goal, now, R_pelvis, q_by_name, turning=False):
        g = np.asarray(goal, float)
        if turning:                                      # turn stick deflected: the operator's turn goal, never overridden
            if self.active:
                self.active = False
                self.events.append((now, "off: turn stick", 0.0))
            self.armed = False
            return g
        if float(np.hypot(g[0], g[1])) > 1e-6:           # walking: remember, re-arm
            self.last_walk, self.t_rel, self.armed = g.copy(), None, True
            if self.active:
                self.active = False
                self.events.append((now, "off: walk goal again", 0.0))
            return g
        if self.last_walk is None:
            return g
        if self.t_rel is None:
            self.t_rel = now
        dz = abs(ankle_dz(R_pelvis, q_by_name))
        if self.active:
            if dz < self.dz_off:
                self.active = False
                self.events.append((now, "off: level", dz))
            elif now - self.t_rel > self.timeout:
                self.active = False
                self.events.append((now, "off: timeout", dz))
        elif self.armed and dz > self.dz_on and now - self.t_rel <= self.timeout:
            self.active, self.armed = True, False
            self.events.append((now, "on", dz))
        if self.active:                                  # b (g[2]) stays PadGoal's held heading error
            return np.array([self.last_walk[0], self.last_walk[1], g[2]])
        return g
