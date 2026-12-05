"""Sidecar trail recorder for the gamepad sim (runs in its own container on the sim's ROS domain; never touches the sim).

A trail opens when the deploy node enters STAND/WALK (after ASSIST, i.e. after every reset) and closes at the next reset
(node state INIT/ASSIST, or the bridge's sim time jumping back). Records at 50 Hz: ground-truth pelvis pose (ZMQ robot_pose),
all joint states, torso IMU, node state + command (/x2_hiking/status); pad lines (tail of pad.log) as they arrive; waist depth
images at up to 15 Hz. Writes <TRAILS>/<id>.npz + .json every 15 s while open and at close, then rewrites index.txt.

    python3 trail_rec.py --pad-log <session>/pad.log [--deploy-log <session>/deploy.log]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import zmq
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String
from aimdk_msgs.msg import JointStateArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trail_lib as L  # noqa: E402

POLICY = ("STAND", "WALK")
STATES = ["?", "INIT", "DAMP", "SAFE", "ASSIST", "STAND", "WALK"]
CMD_RE = re.compile(r"cmd ([-+]?\d+\.\d+) ([-+]?\d+\.\d+) ([-+]?\d+\.\d+)")
EV_RE = re.compile(r"\[(\d+\.\d+)\] \[\w+\]: (\w+ -> \w+.*)$")


class Rec(Node):
    def __init__(self, a):
        super().__init__("x2_trail_recorder")
        self.a = a
        self.lock = threading.Lock()
        self.joints, self.jvel, self.imu = {}, {}, [np.nan] * 7
        self.state, self.cmd = "?", [0.0, 0.0, 0.0]
        self.root, self.simt = None, None
        self.depth = None
        self.pad = []          # (t, vals) since the trail opened
        self.events = []       # (t, text) node transitions from deploy.log
        self.cur = None
        self.last_save = 0.0
        self.floor = L.Floor()
        self.ts = L.tiles()
        for g in ("leg", "waist", "arm", "head"):
            self.create_subscription(JointStateArray, "/aima/hal/joint/%s/state" % g, self.on_js, qos_profile_sensor_data)
        self.create_subscription(Imu, "/aima/hal/imu/torso/state", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(String, "/x2_hiking/status", self.on_status, 10)
        self.create_subscription(Image, "/x2_acp/depth", self.on_depth, qos_profile_sensor_data)
        threading.Thread(target=self.zmq_loop, daemon=True).start()
        threading.Thread(target=self.tail, args=(a.pad_log, self.on_pad), daemon=True).start()
        if a.deploy_log:
            threading.Thread(target=self.tail, args=(a.deploy_log, self.on_dlog), daemon=True).start()
        self.create_timer(0.02, self.tick)
        self.get_logger().info("trail recorder up; trails -> %s" % L.TRAILS)

    # ---- inputs
    def on_js(self, m):
        with self.lock:
            for j in m.joints:
                self.joints[j.name] = j.position
                self.jvel[j.name] = getattr(j, "velocity", np.nan)

    def on_imu(self, m):
        o, w = m.orientation, m.angular_velocity
        self.imu = [o.w, o.x, o.y, o.z, w.x, w.y, w.z]

    def on_status(self, m):
        s = m.data.split("|", 1)[0].strip()
        self.state = s
        c = CMD_RE.search(m.data)
        if c:
            self.cmd = [float(c.group(i)) for i in (1, 2, 3)]

    def on_depth(self, m):
        if self.cur is None:
            return
        t = time.time()
        if self.cur["depth_t"] and t - self.cur["depth_t"][-1] < 1 / 15.0:
            return
        try:
            img = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width).astype(np.float16)
        except Exception:
            return
        self.cur["depth_t"].append(t)
        self.cur["depth"].append(img)

    def zmq_loop(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"robot_pose")
        s.connect("tcp://<public-ip>:%d" % self.a.port)
        while True:
            if s.poll(1000):
                p = json.loads(s.recv().split(b" ", 1)[1])
                self.root, self.simt = p["pelvis_qpos_wxyz"], p["sim_time"]

    def tail(self, path, cb):
        while not os.path.exists(path):
            time.sleep(1)
        with open(path, errors="replace") as f:
            f.seek(0, 2)
            buf = ""
            while True:
                ch = f.read()
                if not ch:
                    time.sleep(0.02)
                    continue
                buf += ch
                *lines, buf = buf.split("\n")
                for ln in lines:
                    cb(time.time(), ln)

    def on_pad(self, t, ln):
        r = L.parse_pad(ln)
        if r and self.cur is not None:
            self.cur["pad_t"].append(t)
            self.cur["pad"].append(r[1])

    def on_dlog(self, t, ln):
        m = EV_RE.search(ln)
        if m:
            self.events.append((float(m.group(1)), m.group(2)))
            self.events = self.events[-200:]

    # ---- trail bookkeeping
    def tick(self):
        if self.root is None or not self.joints:
            return
        now = time.time()
        st, simt = self.state, self.simt
        if self.cur is not None:
            c = self.cur
            reset = (simt is not None and c["sim_t"] and simt < c["sim_t"][-1] - 0.5) or st in ("INIT", "ASSIST")
            if reset:
                self.close()
            else:
                self.sample(now)
                if now - self.last_save > 15:
                    self.flush(open_=True)
                return
        if st in POLICY:
            with self.lock:
                names = sorted(self.joints)
            self.cur = dict(id=L.trail_id(now), jnames=names, t=[], sim_t=[], root=[], q=[], dq=[], imu=[], state=[], cmd=[],
                            pad_t=[], pad=[], depth_t=[], depth=[])
            self.last_save = now
            self.get_logger().info("trail %s opened (%s)" % (self.cur["id"], st))
            self.sample(now)

    def sample(self, now):
        c = self.cur
        with self.lock:
            q = [self.joints.get(n, np.nan) for n in c["jnames"]]
            dq = [self.jvel.get(n, np.nan) for n in c["jnames"]]
        c["t"].append(now)
        c["sim_t"].append(self.simt)
        c["root"].append(list(self.root))
        c["q"].append(q)
        c["dq"].append(dq)
        c["imu"].append(list(self.imu))
        c["state"].append(STATES.index(self.state) if self.state in STATES else 0)
        c["cmd"].append(list(self.cmd))

    def flush(self, open_=False):
        c = self.cur
        if c is None or len(c["t"]) < 10:
            return
        self.last_save = time.time()
        t = np.array(c["t"])
        root = np.array(c["root"], float)
        arr = dict(t=t, sim_t=np.array(c["sim_t"], float), root=root, jnames=np.array(c["jnames"]), q=np.array(c["q"], np.float32),
                   dq=np.array(c["dq"], np.float32), imu=np.array(c["imu"], np.float32), state=np.array(c["state"], np.int8),
                   state_names=np.array(STATES), cmd=np.array(c["cmd"], np.float32),
                   pad_t=np.array(c["pad_t"]), pad=np.array(c["pad"], np.float32).reshape(-1, 9),
                   depth_t=np.array(c["depth_t"]), depth=np.array(c["depth"], np.float16) if c["depth"] else np.zeros((0, 45, 80), np.float16))
        meta = L.analyse(t, root, events=self.events, floor=self.floor, ts=self.ts)
        meta.update(source="live", open=open_, pose_only=False, samples=len(t))
        L.save(c["id"], arr, meta)
        L.write_index()
        return meta

    def close(self):
        m = self.flush(open_=False)
        self.get_logger().info("trail %s closed: %s" % (self.cur["id"], json.dumps(m)[:300] if m else "too short, dropped"))
        if m is None:
            for ext in (".npz", ".json"):
                p = L.TRAILS / (self.cur["id"] + ext)
                if p.exists():
                    p.unlink()
            L.write_index()
        self.cur = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad-log", required=True)
    ap.add_argument("--deploy-log")
    ap.add_argument("--port", type=int, default=5570)
    a = ap.parse_args()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    n = Rec(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if n.cur is not None:
            n.close()


if __name__ == "__main__":
    main()
