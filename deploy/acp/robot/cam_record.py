"""PC2: record the robot's cameras while the stack runs, for reviewing walks next to the black box (user, 2026-11-19: "capture the
whole obstacle course walk"). Each stream an mp4 plus a CSV of frame times (time.monotonic(), the black box's clock):
  stereo_left / orbbec  head cameras: the left stereo IMX900 (2064 x 1552, kept at 516 x 388) and the Orbbec colour (1280 x 720,
        kept at 640 x 360), 10 fps each, from their compressed ROS topics (already JPEG: no USB load added); see --head. Was:
        /aima/hal/sensor/rgbd_head_front/rgb_image/compressed (already JPEG; needs the vendor's orbbec_camera app running)
  waist_colour the D435's colour camera (on the waist mount since 2026-11-27; the stream was named "chest" before), straight from V4L2 at a small size (it shares the D435's USB 2 link with the depth
        stream: 424 x 240 at 15 fps is about 25 Mbit/s; full colour would be about 150)
  depth_<k>.npz  the depth image as the deploy node receives it (DepthLog)
The node's state is read from the black box's tick.csv (flushed once a second), not from ROS, and the depth frames are taken by
a child process without the vendor's DDS profile: this process needs that profile for the head camera, and under it our own
topics (/x2_hiking/status, /x2_acp/depth) never arrive (2026-11-29: a whole session sat at "waiting for a walk").
Only walks are recorded (user, 2026-11-29: "we can't keep recording all the time when the model is active.. only when we initiate
a walk, and stop if idle for more than 30 seconds"): a segment starts when the node's state (/x2_hiking/status) becomes WALK, with
the 3 s before it, and is closed 30 s after the last WALK. Each segment is its own folder walk_<HHMMSS> under the run folder with
finished files, so a walk can be copied while the recorder keeps running. --idle-s 0 records all the time (the old behaviour).
A new run folder per start under --out. Subscribes / reads only; commands nothing. Ends cleanly on SIGINT / SIGTERM.

    python3 cam_record.py --out /home/run/x2-perception/log/video
"""
import argparse
import collections
import glob
import os
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

STOP = threading.Event()


class Stream:
    def __init__(self, folder, name, fps):
        self.path, self.fps, self.wr = os.path.join(folder, name + ".mp4"), fps, None
        self.csv = open(os.path.join(folder, name + "_frames.csv"), "w", buffering=1)
        self.csv.write("frame,t_mono\n")
        self.n, self.last_flush, self.t_last = 0, time.monotonic(), 0.0

    def write(self, img, t):
        """Constant frame rate on the wall clock: frame k of the file is the newest image at t0 + k / fps (an image is repeated
        when frames come slower, skipped when faster). 2026-11-19: the head cameras arrived at ~6 fps into a file marked 10 fps
        and played 1.6x too fast; the CSV keeps each written frame's real capture time."""
        if self.wr is None:
            h, w = img.shape[:2]
            self.wr = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self.t0, self.last = t, img
        target = int(round((t - self.t0) * self.fps))       # this image's slot
        while self.n < target:                              # fill the slots before it with the previous image
            self.wr.write(self.last)
            self.csv.write("%d,%.4f\n" % (self.n, self.t_last))
            self.n += 1
        if self.n == target:
            self.wr.write(img)
            self.csv.write("%d,%.4f\n" % (self.n, t))
            self.n += 1
        self.last, self.t_last = img, t

    def close(self):
        if self.wr is not None:
            self.wr.release()
        self.csv.close()


class DepthLog:
    """The depth image exactly as the deploy node receives it (/x2_acp/depth, 32FC1 metres, 80 x 45, 25 Hz), every frame with
    its time.monotonic() (the black box's clock), so a walk can be replayed through the student and the planner on the desktop
    (user, 2026-11-29: "better to have depth view recorded next time. so we can replay the same in sim"). Chunks of 250 frames
    (10 s) as depth_<k>.npz: d uint16 millimetres (0 = no return), t float64. About 5 MB per minute."""

    def __init__(self, folder):
        self.folder, self.d, self.t, self.k, self.n = folder, [], [], 0, 0

    def add_z(self, z_mm, t):
        self.d.append(z_mm); self.t.append(t); self.n += 1
        if len(self.d) >= 250:
            self.flush()

    def flush(self):
        if self.d:
            np.savez_compressed(os.path.join(self.folder, "depth_%04d.npz" % self.k), d=np.stack(self.d), t=np.array(self.t))
            self.d, self.t, self.k = [], [], self.k + 1


# recording on / off from the pad (user, 2026-12-08: "d-pad up to enable recording, d-pad down to disable recording - if the
# compute is tight"): pad.py creates this file on D-pad down and removes it on D-pad up. While it exists the open segment is
# closed, no head frame is decoded, waist colour and depth frames are dropped (nothing encoded or written). The colour camera
# stays open: the model's depth (/dev/video11, d435_pub.py) shares its USB 2 link, and this switch must never touch that link
# (user, 2026-12-08: "make sure these dont clash with the model's access to the depth cam feed"). It persists across restarts (the start log and the voice say so).
REC_OFF = os.environ.get("X2P_REC_OFF", os.path.expanduser("~/x2-perception/log/rec_off"))
_OFF = dict(v=False, t=-1e9)


def rec_off():
    t = time.monotonic()
    if t - _OFF["t"] > 0.5:
        _OFF["t"], _OFF["v"] = t, os.path.exists(REC_OFF)
    return _OFF["v"]


class Recorder:
    """Gates every stream on the node's state: frames wait in a short ring (the pre-roll) until a walk starts, then go to the
    segment's files; the segment is closed idle_s after the last WALK. One lock: the colour thread and the ROS thread both write."""

    def __init__(self, root, fps, idle_s, pre_s, depth_on):
        self.root, self.fps, self.idle_s, self.pre_s, self.depth_on = root, fps, idle_s, pre_s, depth_on
        self.lock, self.ring = threading.Lock(), collections.deque()
        self.seg, self.t_walk, self.n_seg, self.state = None, None, 0, "?"
        self.count = collections.Counter()
        self.was_off = None
        if idle_s <= 0:
            self.open(time.monotonic())

    def open(self, t):
        folder = os.path.join(self.root, "walk_t%09.1f" % t) if self.idle_s > 0 else self.root   # t: the tick row that opened it
        os.makedirs(folder, exist_ok=True)
        self.seg = dict(folder=folder, streams={}, depth=DepthLog(folder) if self.depth_on else None)
        self.n_seg += 1
        say("segment %d -> %s (state %s)" % (self.n_seg, folder, self.state))
        ring, self.ring = self.ring, collections.deque()
        for name, item, ti in ring:                       # the pre-roll, in arrival order
            self._put(name, item, ti)

    def close(self):
        if self.seg is None:
            return
        for st in self.seg["streams"].values():
            st.close()
        if self.seg["depth"]:
            self.seg["depth"].flush()
        say("segment %d closed: %s" % (self.n_seg, ", ".join("%s %d" % (k, v.n) for k, v in self.seg["streams"].items())
                                       + (", depth %d" % self.seg["depth"].n if self.seg["depth"] else "")))
        self.seg = None

    def _put(self, name, item, t):
        if name == "depth":
            self.seg["depth"].add_z(item, t)
            return
        st = self.seg["streams"].get(name)
        if st is None:
            st = self.seg["streams"][name] = Stream(self.seg["folder"], name, self.fps[name])
        st.write(item, t)

    def add(self, name, item, t):
        if rec_off():
            return
        with self.lock:
            self.count[name] += 1
            if self.seg is not None:
                self._put(name, item, t)
            else:
                self.ring.append((name, item, t))
                while self.ring and t - self.ring[0][2] > self.pre_s:
                    self.ring.popleft()

    def on_state(self, state, t):
        with self.lock:
            self.state = state
            if self.idle_s <= 0:
                return
            if rec_off():
                return
            if state == "WALK":
                self.t_walk = t
                if self.seg is None:
                    self.open(t)

    def tick(self, t):
        with self.lock:
            off = rec_off()
            if off != getattr(self, "was_off", None):
                if self.was_off is None and off:
                    say("recording OFF at start (rec_off flag left by D-pad down; D-pad up turns it on)")
                elif self.was_off is not None:
                    say("recording %s (D-pad %s)" % (("OFF", "down") if off else ("ON", "up")))
                self.was_off = off
            if off and self.seg is not None:
                self.close()
                return
            if self.idle_s > 0 and self.seg is not None and t - self.t_walk > self.idle_s:
                self.close()


def state_loop(bb_root, rec):
    """Follow the newest black box's tick.csv (t, state, ...): every new row gives the node's state. A newer run folder (a
    restart of the node) is picked up within 2 s. Rows carry time.monotonic() of the node: the same clock as our frames."""
    path, f, buf, t_scan = None, None, "", 0.0
    while not STOP.is_set():
        now = time.monotonic()
        if now - t_scan > 2.0:
            t_scan = now
            runs = sorted(glob.glob(os.path.join(bb_root, "run_*", "tick.csv")), key=os.path.getmtime)
            if runs and runs[-1] != path:
                path = runs[-1]
                if f:
                    f.close()
                f = open(path, "r")
                f.seek(0, os.SEEK_END)
                buf = ""
                say("state from %s" % path)
        if f is None:
            time.sleep(0.5)
            continue
        chunk = f.read()
        if not chunk:
            rec.tick(time.monotonic())                  # no rows (node stopped): close by our own clock
            time.sleep(0.2)
            continue
        buf += chunk
        lines = buf.split("\n")
        buf = lines.pop()
        for ln in lines:
            c = ln.split(",", 2)
            if len(c) < 2:
                continue
            try:
                t = float(c[0])
            except ValueError:
                continue
            rec.on_state(c[1], t)
            rec.tick(t)


def colour_loop(dev, size, fps, rec):
    W, H = (int(v) for v in size.split("x"))
    while not STOP.is_set():
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if not cap.isOpened():
            print("waist colour camera %s not available; retrying in 3 s" % dev, flush=True)
            time.sleep(3.0)
            continue
        while not STOP.is_set():
            ok, img = cap.read()                            # kept open while recording is off (frames dropped in rec.add): the
                                                            # D435's depth for the model shares this USB 2 link, and opening /
                                                            # closing the colour stream mid-run is not proven safe for it
            if not ok:
                print("waist colour camera read failed; reopening", flush=True)
                break
            rec.add("waist_colour", img, time.monotonic())
        cap.release()
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    # head cameras as name=topic:reduce (JPEG decode at 1/reduce size, cheap). The robot's own topics need AgiBot's DDS profile
    # to be discovered (FASTRTPS_DEFAULT_PROFILES_FILE, set by the launch script). rgb_head_front_center is out of focus (user,
    # 2026-11-19: "head cam is blurry"); the left stereo IMX900 (2064 x 1552) and the Orbbec colour (1280 x 720) are sharp.
    # Left stereo only by default; add "orbbec=/aima/hal/sensor/rgbd_head_front/rgb_image/compressed:2" or the right stereo /
    # rear camera with --head
    ap.add_argument("--head", default="stereo_left=/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed:4")
    ap.add_argument("--head-fps", type=float, default=10.0, help="frames kept per second per head camera")
    ap.add_argument("--colour-dev", default="/dev/video15", help="the D435's colour node ('' = no colour recording)")
    ap.add_argument("--colour-size", default="424x240")
    ap.add_argument("--colour-fps", type=int, default=15)
    ap.add_argument("--depth-topic", default="/x2_acp/depth", help="the stack's depth image, saved frame by frame ('' = off)")
    ap.add_argument("--blackbox", default=None, help="the node's black box root (default: <out>/../blackbox); state is read from its tick.csv")
    ap.add_argument("--depth-only", default=None, metavar="RUN_FOLDER",
                    help="internal: the child that records only the depth frames into RUN_FOLDER (started without the DDS profile)")
    ap.add_argument("--idle-s", type=float, default=30.0, help="close a segment this long after the last WALK; 0 = record all the time")
    ap.add_argument("--pre-s", type=float, default=3.0, help="seconds kept from before the walk started")
    a = ap.parse_args()
    child_mode = a.depth_only is not None
    folder = a.depth_only if child_mode else os.path.join(a.out, time.strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    bb_root = a.blackbox or os.path.join(os.path.dirname(os.path.abspath(a.out)), "blackbox")
    if child_mode:
        a.head, a.colour_dev = "", ""
    print(("depth child: " if child_mode else "") + "recording to %s (%s)" % (folder, "walks only, closed %.0f s after the last WALK" % a.idle_s if a.idle_s > 0 else "all the time"), flush=True)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: STOP.set())
    heads, fps = {}, {"waist_colour": a.colour_fps}
    for spec in [x for x in a.head.split(",") if x]:
        name, rest = spec.split("=", 1)
        topic, red = rest.rsplit(":", 1)
        heads[name] = (topic, {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                               8: cv2.IMREAD_REDUCED_COLOR_8}[int(red)])
        fps[name] = a.head_fps
    rec = Recorder(folder, fps, a.idle_s, a.pre_s, child_mode and bool(a.depth_topic))
    threading.Thread(target=state_loop, args=(bb_root, rec), daemon=True).start()
    child = None
    if not child_mode and a.depth_topic:                # our own topic: only reachable without the vendor's DDS profile
        env = {k: v for k, v in os.environ.items() if k != "FASTRTPS_DEFAULT_PROFILES_FILE"}
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--out", a.out, "--depth-only", folder,
                                  "--depth-topic", a.depth_topic, "--idle-s", str(a.idle_s), "--pre-s", str(a.pre_s),
                                  "--blackbox", bb_root], env=env)
    if a.colour_dev:
        threading.Thread(target=colour_loop, args=(a.colour_dev, a.colour_size, a.colour_fps, rec), daemon=True).start()
    rclpy.init()
    n = Node("x2p_cam_record_depth" if child_mode else "x2p_cam_record")
    last_head = {name: 0.0 for name in heads}

    def on_head(m, name):
        t = time.monotonic()
        if rec_off() or t - last_head[name] < 0.8 / a.head_fps:      # decode only the frames that are kept
            return
        last_head[name] = t
        img = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), heads[name][1])
        if img is not None:
            rec.add(name, img, t)

    def on_depth(m):
        if rec_off():
            return
        z = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
        z = np.where(np.isfinite(z) & (z > 0), z, 0.0)
        rec.add("depth", np.clip(np.round(z * 1000.0), 0, 65535).astype(np.uint16), time.monotonic())

    for name, (topic, _) in heads.items():
        n.create_subscription(CompressedImage, topic, lambda m, name=name: on_head(m, name), qos_profile_sensor_data)
    if child_mode and a.depth_topic:
        n.create_subscription(Image, a.depth_topic, on_depth, qos_profile_sensor_data)
    try:
        run_loop(n, rec)
    finally:                                            # always finalise the mp4s (2026-11-19: a broken log pipe skipped this,
        STOP.set()                                      # leaving files without an index; recovered by hand)
        with rec.lock:
            rec.close()
        rclpy.try_shutdown()
        if child is not None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except Exception:                           # noqa: BLE001
                child.kill()
        say("%sstopped: %d segment(s) in %s" % ("depth child " if child_mode else "", rec.n_seg, folder))


def say(msg):
    try:
        print(msg, flush=True)
    except Exception:                                   # noqa: BLE001 -- a closed log pipe must never stop the recording
        pass


def run_loop(n, rec):
    t_log, ppid = time.monotonic(), os.getppid()
    while not STOP.is_set() and rclpy.ok() and os.getppid() == ppid:    # a child whose parent is gone stops too
        rclpy.spin_once(n, timeout_sec=0.05)
        t = time.monotonic()
        if t - t_log > 30:
            say(("depth child: " if rec.depth_on else "") + "state %s, %s, frames seen: %s" % (rec.state, "recording" if rec.seg else "waiting for a walk",
                                                   ", ".join("%s %d" % kv for kv in sorted(rec.count.items()))))
            t_log = t


if __name__ == "__main__":
    main()
