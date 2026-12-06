"""ACP deploy node (rclpy): pad -> goal -> ACP (fine depth student + planner + tracker) -> /aima/hal/joint/*/command.
Same node in sim and on the robot; the state machine, safety and command writer are Hiking's (hiking_deploy/node.py).

    python3 -m acp_deploy.node --acp DIR --student student.pt [--cam-pitch 0 --cam-roll 0]

Depth: /x2_acp/depth (sensor_msgs/Image 32FC1, 80 x 45 z-depth in metres, 0 / inf / nan = no return, 25 Hz); each new
frame goes through the student once, the scans are reused in between (as in the eval). Pad (SONIC layout, pad.py): ACP is
goal-driven, so the stick becomes the goal the eval gives on the way to a waypoint at bearing b: goal = (cos b, sin b) and
heading still to turn = b. Left stick up (vx over --v-walk) = walk: a unit goal (ACP sets its own pace: a goal shorter than 1
means "arrived" and it stops, seen in sim 2026-11-17); sideways = turn: b = wz / WZ_MAX x --bearing-max rad. Turn stick
released: b holds the heading it was released at (torso IMU yaw; without it ACP drifted 0.2 rad over 5 m). No walk: goal 0
and the same turn / heading hold (turn in place, or stand).
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "hiking"))
from hiking_deploy import node as hnode  # noqa: E402
from hiking_deploy.pad import WZ_MAX  # noqa: E402

from . import core  # noqa: E402
from .release_hold import ReleaseHold  # noqa: E402


class PadGoal:
    """(vx, vy, wz) from the pad + the pelvis yaw -> ACP goal (gx, gy, dpsi) in the heading frame."""

    def __init__(self, v_walk=0.05, bearing_max=1.0, turn_dead=0.05, goal_len=1.0, sideback=False):
        self.v_walk, self.bmax, self.dead, self.glen = v_walk, bearing_max, turn_dead, goal_len
        self.expo = 1.0
        # sideback (--pad-sideback, default off = unchanged): lateral stick -> (0, +-L, held error), backward stick -> (-L, 0, held
        # error), the training mapping of ACP_PAD_SIDEBACK=1 models (models/acp/code/acp/pad_routes.pad_goal; priority turn >
        # forward > side > back > stand). Only for a model trained with it; sim + dry run before any live use (RULES.md 4).
        self.sideback = sideback
        self.hold = None

    def reset(self):
        self.hold = None

    def __call__(self, cmd, yaw):
        vx, vy, wz = (float(c) for c in cmd)
        u = max(-1.0, min(1.0, wz / WZ_MAX))
        if self.expo != 1.0:                       # 2026-12-03 (user: turn too sensitive): u -> sign(u) |u|^expo, gentle near centre
            u = math.copysign(abs(u) ** self.expo, u)
        if abs(u) > self.dead or self.hold is None:
            self.hold = yaw
        if abs(u) > self.dead:
            b = u * self.bmax
        else:
            e = math.atan2(math.sin(self.hold - yaw), math.cos(self.hold - yaw))
            b = max(-self.bmax, min(self.bmax, e))
        if self.sideback and abs(u) <= self.dead and vx <= self.v_walk:
            if abs(vy) > self.v_walk:
                return np.array([0.0, math.copysign(self.glen, vy), b])
            if vx < -self.v_walk:
                return np.array([-self.glen, 0.0, b])
        n = self.glen if vx > self.v_walk else 0.0
        return np.array([n * math.cos(b), n * math.sin(b), b])


class ACPNode(hnode.HikingNode):
    NODE = "x2_acp_deploy"

    def setup_policy(self, a):
        self.core = core.ACPCore(a.acp, a.student, threads=a.threads, accel=a.accel,
                                 planner_accel=a.planner_accel)
        c = self.core
        self.jo = c.joints
        self.q0 = dict(zip(c.joints, c.q0))
        self.kp, self.kd = dict(zip(c.joints, c.kp)), dict(zip(c.joints, c.kd))
        self.cam = (a.cam_pitch, a.cam_roll)
        self.pad_goal = PadGoal(a.v_walk, a.bearing_max, turn_dead=a.turn_dead, goal_len=a.goal_len, sideback=a.pad_sideback)
        self.pad_goal.expo = a.turn_expo
        self.goal_near = tuple(float(v) for v in a.goal_near.split(",")) if a.goal_near else None
        self.goal_pause = tuple(float(v) for v in a.goal_pause.split(",")) if a.goal_pause else None
        self.pause_until, self.pause_armed = 0.0, True
        # --release-hold (2026-12-05, default off, sim-tested only): keep the last walk goal after a stick release while one foot is up
        # a step (ankles > DZ_ON apart in height) until level (< DZ_OFF) or TIMEOUT s; release_hold.py. Not for the robot before a dry run.
        self.release_hold = ReleaseHold(*(float(v) for v in a.release_hold.split(","))) if a.release_hold else None
        self.seq_used = 0
        self.goal_now = np.zeros(3)
        self.truth, self.true_scans = a.truth_scans, None
        self.goal_from_pad = a.goal_from_pad
        # the student in its own thread (user, 2026-11-19): the control step only reads the newest scans, so a slow student
        # (about 20 ms on PC2's CPU) never delays the joint targets
        self.student_hz, self.idle_hz = a.student_hz, a.student_idle_hz
        self.student_reset = False
        self.sstats = dict(ms=[], age=[])
        threading.Thread(target=self.student_loop, daemon=True, name="acp-student").start()
        if a.truth_scans:
            from std_msgs.msg import Float32MultiArray
            self.create_subscription(Float32MultiArray, "/x2_acp/true_scans", self.on_true_scans, hnode.qos_profile_sensor_data)
        from acp_deploy import core as acore
        return "ACP %s + student %s: camera %s (%s, %.1f deg down), offset pitch %+.1f roll %+.1f deg, %d thread(s), planner on %s, " \
               "tracker %s, student on %s (own thread, %.0f Hz in the policy, %.0f Hz outside)" % (
            os.path.basename(os.path.abspath(a.acp)), os.path.basename(a.student), acore.CAM_MOUNT, acore.CAM_BODY, acore.CAM_DOWN,
            *self.cam, a.threads,
            c.providers["planner"], c.providers["tracker"], c.providers["student"], a.student_hz, a.student_idle_hz)

    def on_true_scans(self, m):
        v = np.asarray(m.data, float)
        self.true_scans = (v[:187], v[187:])

    def prep_depth(self, z):
        z = np.nan_to_num(np.asarray(z, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if z.shape != (45, 80):
            raise ValueError("ACP depth must be 80 x 45, got %s" % (z.shape[::-1],))
        return z

    def reset_policy(self):
        self.core.reset(keep_scans=True)     # the policy's own state; the student thread restarts its memory at the next frame
        self.student_reset = True
        self.pad_goal.reset()
        if self.release_hold is not None:
            self.release_hold.reset()

    def policy_fields(self):
        n = len(self.core.joints)
        return ([f"a{i}" for i in range(n)] + ["goal_x", "goal_y", "goal_dpsi"] + [f"tg{i}" for i in range(27)]
                + [f"occ{i}" for i in range(9)] + [f"plan{i}" for i in range(187)] + [f"track{i}" for i in range(63)]
                + [f"prop{i}" for i in range(len(self.core.q0) * 3 + 6)] + ["scan_age_ms", "planner_ms", "tracker_ms"])

    def student_loop(self):
        """The student on the newest camera frame with the joint / IMU state of that moment: about --student-hz in the policy
        (25 Hz, the trained camera rate, from the D435's 30 Hz), --student-idle-hz outside it (the face screen only). Its
        memory restarts when the policy starts, as in the eval."""
        c, seq, next_t, last_log = self.core, 0, 0.0, time.monotonic()
        while not hasattr(self, "bb"):                   # the node's __init__ finishes after setup_policy starts this thread
            time.sleep(0.01)
        while True:
            time.sleep(0.003)
            in_policy = self.state in ("STAND", "WALK")
            with self.lock:
                depth, imu = self.depth, self.imu
                q, qd = dict(self.q), dict(self.qd)
            now = time.monotonic()
            if depth is None or imu is None or depth[2] == seq or now - depth[1] > hnode.STALE_DEPTH_S \
                    or any(n not in q for n in c.joints):
                continue
            period = 1.0 / (self.student_hz if in_policy else self.idle_hz)
            if now < next_t - 0.5 / 30.0:                # half a 30 Hz frame early is still this slot
                continue
            next_t = max(next_t + period, now) if now - next_t < period else now + period
            seq = depth[2]
            if self.student_reset:
                self.student_reset = False
                c.h = None
            if self.truth and self.true_scans is not None and in_policy:
                c.scans = self.true_scans                # diagnostic (sim): the scene's scans instead of the student's
                continue
            t0 = time.monotonic()
            try:
                c.perceive(imu[0], imu[1], q, qd, depth[0], *self.cam)
            except Exception as e:                       # noqa: BLE001 -- the policy keeps the last scans; logged
                self.get_logger().warning("student failed: %s" % e, throttle_duration_sec=5.0)
                continue
            t1 = time.monotonic()
            self.sstats["ms"].append(1e3 * (t1 - t0))
            self.sstats["age"].append(1e3 * (t1 - depth[1]))
            self.scan_t = depth[1]
            if t1 - last_log > 5.0:
                ms, age = np.array(self.sstats["ms"]), np.array(self.sstats["age"])
                self.get_logger().info("student %.1f Hz: run p50 %.1f p99 %.1f ms, map age at publish p50 %.0f p99 %.0f ms" % (
                    len(ms) / (t1 - last_log), np.percentile(ms, 50), np.percentile(ms, 99), np.percentile(age, 50),
                    np.percentile(age, 99)))
                self.sstats = dict(ms=[], age=[])
                last_log = t1

    def policy(self, imu, q, qd, cmd, depth, now):
        R_t = imu[0]
        goal = self.pad_goal(cmd, math.atan2(R_t[1, 0], R_t[0, 0]))     # torso yaw: the heading hold needs only its change
        if self.release_hold is not None:
            u = max(-1.0, min(1.0, float(cmd[2]) / WZ_MAX))
            turning = abs(u) ** self.pad_goal.expo > self.pad_goal.dead
            iw = [q[n] for n in core.WAIST], [qd[n] for n in core.WAIST]
            R_p, _ = core.pelvis_from_torso(imu[0], imu[1], *iw)
            goal = self.release_hold(goal, now, R_p, q, turning)
            ev = self.release_hold.events
            if ev and ev[-1] is not getattr(self, "_rh_last", None):
                self._rh_last = ev[-1]
                self.get_logger().info("release-hold %s (ankle dz %.3f m)" % (ev[-1][1], ev[-1][2]))
        g = self.pad.get("goal") if self.goal_from_pad else None
        if g is not None and self.pad.get("deadman"):                  # sim test: the eval's own goal (route_pad.py --eval-goal)
            goal = np.asarray(g, float)
        if self.goal_pause is not None and float(np.hypot(goal[0], goal[1])) > 1e-6 and self.core.scans is not None:
            # SIM EXPERIMENT (user, 2026-11-30: "like I would take off my finger from the gamepad to be cautious and then command it
            # again"): when a 5 cm+ step up first comes within DIST m ahead in the planner map, the walk goal is 0 for T s, then back
            # to normal; re-armed once nothing is within DIST again
            S = np.asarray(self.core.scans[0], float).reshape(17, 11)
            floor = float(np.median(S[7:10, 3:8]))
            ahead = np.where((S[9:17, 3:8] - floor > 0.05).any(1))[0]
            near = len(ahead) > 0 and 0.1 * (ahead[0] + 1) <= self.goal_pause[0]
            if near and self.pause_armed:
                self.pause_until, self.pause_armed = now + self.goal_pause[1], False
                self.get_logger().info("goal-pause: step up %.1f m ahead -> goal 0 for %.1f s" % (0.1 * (ahead[0] + 1), self.goal_pause[1]))
                self.stats["pauses"] = self.stats.get("pauses", 0) + 1
            elif not near:
                self.pause_armed = True
            if now < self.pause_until:
                goal = np.array([0.0, 0.0, goal[2]])
        if self.goal_near is not None and float(np.hypot(goal[0], goal[1])) > 1e-6 and self.core.scans is not None:
            # SIM EXPERIMENT (user, 2026-11-30: "near the obstacles reduce the waypoint value and see if the robot takes cautious steps"):
            # the walk goal is shortened to --goal-near LEN while the planner's map shows a step up of 5 cm or more within DIST m ahead
            # (17 x 11 planner scan, x -0.8..0.8, y -0.5..0.5 m; rows 9..16 = 0.1..0.8 m ahead, columns 3..7 = +-0.2 m). With
            # --truth-scans the map is the scene's own (privileged); with the student it is what the robot would see.
            S = np.asarray(self.core.scans[0], float).reshape(17, 11)
            floor = float(np.median(S[7:10, 3:8]))
            ahead = np.where((S[9:17, 3:8] - floor > 0.05).any(1))[0]
            near = len(ahead) > 0 and 0.1 * (ahead[0] + 1) <= self.goal_near[1]
            if near != getattr(self, "_near_was", False):
                self.get_logger().info("goal-near: %s (goal length %.2f)" % ("obstacle within %.1f m" % self.goal_near[1] if near else "clear", self.goal_near[0] if near else 1.0))
                self._near_was = near
            if near:
                goal = np.array([goal[0] * self.goal_near[0], goal[1] * self.goal_near[0], goal[2]])
            self.stats["near"] = self.stats.get("near", 0) + int(near)
        # the scans come from the student thread (student_loop); before its first map the core falls back to one inline run
        targets, info = self.core.step(imu[0], imu[1], q, qd, goal, depth=None, cam_pitch=self.cam[0], cam_roll=self.cam[1])
        self.goal_now = goal
        self.bb_policy = np.concatenate((info["action"], goal, info["targets"].ravel(), info["occ"], info["plan"], info["track"],
                                         info["prop"], [1e3 * (now - getattr(self, "scan_t", now)), info["planner_ms"],
                                                        info["tracker_ms"]]))
        self.stats["amax"] = max(self.stats["amax"], float(np.abs(info["action"]).max()))
        if self.debug and now - self.walk_t0 < 3.0:
            self.get_logger().info("dbg t %.2f goal %s |a| %.1f plan h [%.2f %.2f] targets %d" % (
                now - self.walk_t0, np.round(goal, 2), np.abs(info["action"]).max(), info["plan"].min(), info["plan"].max(),
                int((info["occ"] > 0.5).sum())))
        return dict(zip(self.jo, targets)), info["R_pelvis"]


def _args(ap):
    ap.add_argument("--acp", required=True, help="ACP hand-over folder (actor.npz, planner_attn.onnx)")
    ap.add_argument("--student", required=True, help="fine depth student, TorchScript (models/acp_depth)")
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="mounted camera's pitch offset from the trained pose (deg, + = down)")
    ap.add_argument("--cam-roll", type=float, default=0.0)
    ap.add_argument("--v-walk", type=float, default=0.05, help="pad vx (m/s) over which ACP walks (at its own pace)")
    ap.add_argument("--goal-len", type=float, default=1.0,
                    help="walk goal length for stick forward (default 1.0 as trained; training saw ~0.8-1.2 through its noise). SIM TEST "
                         "2026-11-30: shorter = slower approach. Not for the robot before a sim run and a dry run")
    ap.add_argument("--goal-pause", default="",
                    help="SIM EXPERIMENT 'DIST,T': when a 5 cm+ step up first comes within DIST m ahead, goal 0 for T s (finger off the "
                         "stick), then walk again (2026-11-30). Not for the robot before a sim run and a dry run")
    ap.add_argument("--goal-near", default="",
                    help="SIM EXPERIMENT 'LEN,DIST': walk goal shortened to LEN while the planner map shows a 5 cm+ step up within DIST m "
                         "ahead (2026-11-30). Not for the robot before a sim run and a dry run")
    ap.add_argument("--bearing-max", type=float, default=1.0, help="goal bearing (rad) at full turn stick")
    ap.add_argument("--turn-expo", type=float, default=1.0, help="turn stick curve: bearing = sign(u) |u|^expo x bearing-max (1 = linear)")
    ap.add_argument("--turn-dead", type=float, default=0.05, help="turn stick dead zone (fraction of full deflection)")
    ap.add_argument("--pad-sideback", action="store_true", help="lateral / backward stick -> side / back step goals (only for models "
                    "trained with ACP_PAD_SIDEBACK=1; default off = the old mapping; sim + dry run before live use)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--goal-from-pad", action="store_true",
                    help="SIM TEST only: a pad packet's 'goal' (gx, gy, dpsi, as the eval computes it) replaces the stick mapping")
    ap.add_argument("--truth-scans", action="store_true",
                    help="DIAGNOSTIC, sim only: ACP on the scene's true scans (/x2_acp/true_scans) instead of the student")
    ap.add_argument("--accel", choices=("cpu", "cuda", "trt"), default="cpu",
                    help="planner and ONNX student on the CPU, CUDA or TensorRT (falls back to what onnxruntime offers; logged)")
    ap.add_argument("--planner-accel", choices=("cpu", "cuda", "trt"), default="cpu",
                    help="the planner's own choice (default cpu: sharing the GPU with the student thread slowed the policy to "
                         "19 Hz on PC2, 2026-11-19)")
    ap.add_argument("--student-hz", type=float, default=25.0, help="student rate in the policy (the trained camera rate)")
    ap.add_argument("--student-idle-hz", type=float, default=25.0,
                    help="student rate outside the policy (default the trained 25 Hz too: the screen shows what the policy would get)")
    ap.add_argument("--release-hold", default="",
                    help="SIM TEST 'DZ_ON,DZ_OFF,TIMEOUT' (e.g. 0.08,0.03,3.0): after a stick release with the ankles more than DZ_ON m apart "
                         "in height, keep the last walk goal until they are within DZ_OFF or TIMEOUT s (2026-12-05; release_hold.py). "
                         "Default off. Not for the robot before a sim run and a dry run")
    ap.set_defaults(depth_topic="/x2_acp/depth")


def main():
    hnode.main(ACPNode, _args)


if __name__ == "__main__":
    main()
