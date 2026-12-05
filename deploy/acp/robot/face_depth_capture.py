#!/usr/bin/env python3
"""PC2: the depth camera image (/x2_acp/depth, 32FC1 metres), coloured by height above the floor, as a colour mp4 for the robot's
face screen. Only the camera view is shown: the student's height map was removed from the screen (user, 2026-11-29).

The face UI on PC3 only plays video files (PlayVideo, looped), as gear-sonic/interact/face_camera_feed.sh uses for the head
camera: so the feed is short clips, a slideshow with a few seconds of delay. Colours as our renders: red near, blue far
(0.3-3.5 m), black = no return.

    python3 face_depth_capture.py --seconds 3 --out /tmp/x2p_face/live_0.mp4

Runs under gear-sonic/venv (cv2 + numpy) with the ROS paths exported; never pip install into that venv.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

NEAR, FAR = 0.3, 3.5
STYLE = os.environ.get("X2P_FACE_STYLE", "height")     # height: height above the floor, Turbo (user, 2026-11-27); distance: the old colours
HF, VF = 87.0, 58.0


def _turbo(x):
    """Google's Turbo colour map (polynomial fit), x in 0..1 -> RGB 0..1 (as eval/overlays._turbo)."""
    x = np.clip(x, 0.0, 1.0)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.stack([r, g, b], -1), 0.0, 1.0)


def colour_height(z, rng=np.random.default_rng(0)):
    """Height above the floor plane fitted in this frame (RANSAC on the upper part of the view), Turbo from -0.03 m (dark blue)
    through the floor (blue) to 0.30 m and above (dark red); no return black. None if no floor is found."""
    H, W = z.shape
    fx, fy = W / 2 / np.tan(np.radians(HF / 2)), H / 2 / np.tan(np.radians(VF / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    P = np.stack([z, -(u - W / 2) / fx * z, -(v - H / 2) / fy * z], -1)
    cand = P[(z > NEAR) & (z < FAR) & (v < 0.65 * H)]
    if len(cand) < 50:
        return None
    best, bn = 0, None
    for _ in range(60):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n /= L; d0 = -n @ a
        k = int((np.abs(cand @ n + d0) < 0.02).sum())
        if k > best: best, bn = k, (n, d0)
    if bn is None or best < 0.3 * len(cand):
        return None
    n, d0 = bn
    if d0 < 0: n, d0 = -n, -d0                         # the camera (origin) above the floor: positive height
    hgt = P @ n + d0
    rgb = _turbo((hgt + 0.03) / 0.33)
    rgb[(z < NEAR * 0.5) | (z > 6.0) | (z <= 0)] = 0
    return (rgb[..., ::-1] * 255).astype(np.uint8)


def colour(z):
    if STYLE == "height" and z.ndim == 2:
        c = colour_height(z)
        if c is not None:
            return c
    u = np.clip((z - NEAR) / (FAR - NEAR), 0, 1)
    v = 1.0 - u                                          # near warm, far cool (jet reversed), as eval/overlays._cmap
    rgb = np.stack([np.clip(1.5 - np.abs(4 * v - k), 0, 1) for k in (3, 2, 1)], -1)
    rgb[(z < NEAR) | (z > 6.0)] = 0
    return (rgb[..., ::-1] * 255).astype(np.uint8)       # BGR for OpenCV


class Grab(Node):
    def __init__(self, topic):
        super().__init__("x2p_face_depth")
        self.frames = []
        self.create_subscription(Image, topic, self.cb, qos_profile_sensor_data)

    def cb(self, m):
        self.frames.append(np.frombuffer(m.data, np.float32).reshape(m.height, m.width).copy())


def _bar(img, x, y0, y1, colours, top, bottom, unit):
    """A vertical colour bar (colours: BGR rows, top first) with its end labels and unit."""
    img[y0:y1, x:x + 18] = cv2.resize(colours[:, None], (18, y1 - y0), interpolation=cv2.INTER_LINEAR)
    for t, y in ((top, y0 + 16), (bottom, y1 - 4)):
        cv2.putText(img, t, (x + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(img, unit, (x - 30, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


def compose(z, W, H):
    """The full-screen panel: the depth camera image with its colour bar. Colours are for the screen only."""
    img = np.zeros((H, W, 3), np.uint8)
    dw, dh = W - 120, (W - 120) * 9 // 16
    img[50:50 + dh, :dw] = cv2.resize(colour(z), (dw, dh), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, ("height above floor" if STYLE == "height" else "depth camera"), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if STYLE == "height":                                 # the height scale: -0.03 m (bottom) .. 0.30 m (top)
        ramp = (_turbo(np.linspace(0, 1, 256))[:, ::-1] * 255).astype(np.uint8)
        _bar(img, dw + 20, 50, 50 + dh, ramp, "-0.03", "0.30", "m above floor")
    else:
        ramp = colour(np.linspace(NEAR, FAR, 256))
        _bar(img, dw + 20, 50, 50 + dh, ramp, "%.1f" % NEAR, "%.1f" % FAR, "m from cam")
    return img


def write_still(path, z, W, H, frames):
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    img = compose(z, W, H)
    for _ in range(frames):
        wr.write(img)
    wr.release()


def pc3_password():
    """PC3's login for the copy: X2_PC3_PASSWORD, else ~/.x2_pc3_password on PC2 (kept out of the repo)."""
    pw = os.environ.get("X2_PC3_PASSWORD")
    if pw is None:
        with open(os.path.expanduser("~/.x2_pc3_password")) as f:
            pw = f.read().strip()
    return pw


def loop(a):
    """Newest frame -> 1 s still -> PC3 -> PlayVideo (looped until the next replaces it), as fast as that round trip goes."""
    W, H = (int(v) for v in a.size.split("x"))
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    g = Grab(a.topic)
    threading.Thread(target=rclpy.spin, args=(g,), daemon=True).start()
    dest, slot, n, t0 = "/opt/x2_interact/media", 0, 0, time.monotonic()
    while True:
        if not g.frames:
            time.sleep(0.05)
            continue
        z = g.frames[-1]
        del g.frames[:-1]
        slot = 1 - slot
        local = os.path.join(a.out, "x2p_depth_%d.mp4" % slot)
        write_still(local, z, W, H, max(1, int(a.hold * 10)))
        r = subprocess.run(["sshpass", "-p", pc3_password(), "scp", "-o", "StrictHostKeyChecking=no", "-q", local,
                            "run@%s:%s/" % (a.pc3, dest)], capture_output=True)
        if r.returncode:
            time.sleep(1.0)
            continue
        body = json.dumps(dict(video_path="%s/x2p_depth_%d.mp4" % (dest, slot), mode=2, priority=100)).encode()
        try:
            urllib.request.urlopen(urllib.request.Request("http://%s:18080/PlayVideo" % a.pc3, body,
                                                          {"Content-Type": "application/json"}), timeout=3).read()
        except Exception as e:                           # noqa: BLE001 -- the screen is best-effort
            print("PlayVideo failed: %s" % e, flush=True)
        n += 1
        if time.monotonic() - t0 > 10.0:
            print("%.1f updates/s" % (n / (time.monotonic() - t0)), flush=True)
            n, t0 = 0, time.monotonic()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/x2_acp/depth")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="clip length; 0 (default) = the newest frame only, as a short still (the screen shows what the "
                         "camera sees now, not a replay seconds old)")
    ap.add_argument("--hold", type=float, default=1.0, help="still length (s) for --seconds 0; the next one replaces it")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--size", default="800x450", help="output size (the 80 x 45 depth scaled up, nearest)")
    ap.add_argument("--out", required=True, help="output mp4 (with --loop: a directory for the alternating stills)")
    ap.add_argument("--loop", action="store_true",
                    help="stay running: keep the newest frame and push it to the face screen as fast as copy + play allow "
                         "(no per-update process start or ROS discovery: the screen lags about the copy + play time)")
    ap.add_argument("--pc3", default=None, help="PC3's address (default: X2_PC3_HOST, else ~/.x2_pc3_host on PC2)")
    a = ap.parse_args()
    if a.pc3 is None:
        a.pc3 = os.environ.get("X2_PC3_HOST") or open(os.path.expanduser("~/.x2_pc3_host")).read().strip()
    if a.loop:
        return loop(a)
    W, H = (int(v) for v in a.size.split("x"))
    rclpy.init()
    g = Grab(a.topic)
    if a.seconds <= 0:                                   # the newest frame: wait for one, then take the latest that came
        t_end = time.monotonic() + 2.0
        while not g.frames and time.monotonic() < t_end:
            rclpy.spin_once(g, timeout_sec=0.02)
        rclpy.spin_once(g, timeout_sec=0.0)
        g.frames = g.frames[-1:] * max(1, int(a.hold * a.fps))
        a.seconds = a.hold
    else:
        t_end = time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            rclpy.spin_once(g, timeout_sec=0.05)
    rclpy.try_shutdown()
    if not g.frames:
        print("no depth frames on %s" % a.topic, file=sys.stderr)
        sys.exit(1)
    step = max(1, len(g.frames) // int(a.seconds * a.fps))
    wr = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    for z in g.frames[::step]:
        img = cv2.resize(colour(z), (W, H), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, ("height above floor" if STYLE == "height" else "depth camera"), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        wr.write(img)
    wr.release()


if __name__ == "__main__":
    main()
