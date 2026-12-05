"""The sim's picture for a web page (user, 2026-11-27: "why can't we have the sim view in the webpage??"): mirrors the bridge's
state as mirror_view.py does, renders it off screen on the GPU (MUJOCO_GL=egl) and serves it as a motion-JPEG stream.

    python3 web_view.py --scene DIR/scene.xml [--port 8768] [--fps 20] [--size 960x540]

  GET /stream            the picture (multipart/x-mixed-replace; an <img> shows it live)
  GET /cam?daz=&del=&zoom=&follow=    turn the camera (deg), zoom (factor on the distance), follow=1 eases back behind the robot
The camera tracks the pelvis; left alone it eases in behind the robot, as the desktop viewer does. It takes no robot commands.
run_sim.sh starts it in its own container (x2hiking_web); spawn_page.py shows it beside the map.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np
import rclpy
from PIL import Image
from rclpy.node import Node
from std_msgs.msg import String

from depth_pub import Mirror


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--pose-port", type=int, default=5570)
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    rclpy.init()
    node = Node("x2_hiking_web_view")
    mir = Mirror(node, a.scene, a.pose_port)
    status = ["NO DEPLOY|deploy node not running|", 0.0]
    node.create_subscription(String, "/x2_hiking/status", lambda m: status.__setitem__(slice(0, 2), [m.data, time.monotonic()]), 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    mir.m.vis.global_.offwidth, mir.m.vis.global_.offheight = max(W, mir.m.vis.global_.offwidth), max(H, mir.m.vis.global_.offheight)
    ren = mujoco.Renderer(mir.m, H, W)
    opt = mujoco.MjvOption()
    for g in (4, 5):
        opt.geomgroup[g] = 1
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, mir.m.body("pelvis").id
    cam.distance, cam.elevation, cam.azimuth = 3.5, -15.0, 150.0
    SIDE = os.environ.get("WEB_VIEW_CAM", "") == "side"
    side = mujoco.MjvCamera(); side.type = mujoco.mjtCamera.mjCAMERA_FREE
    frame = [b""]; cond = threading.Condition(); touched = [0.0]; lock = threading.Lock()
    ray_groups = np.zeros(6, np.uint8); ray_groups[4] = ray_groups[5] = 1   # terrain and walls
    ray_gid = np.zeros(1, np.int32); pelvis_body = mir.m.body("pelvis").id

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/cam":
                q = {k: float(v[0]) for k, v in parse_qs(u.query).items()}
                with lock:
                    cam.azimuth += q.get("daz", 0.0)
                    cam.elevation = float(np.clip(cam.elevation + q.get("del", 0.0), -85.0, -2.0))
                    cam.distance = float(np.clip(cam.distance * q.get("zoom", 1.0), 1.2, 40.0))
                    touched[0] = 0.0 if q.get("follow") else time.monotonic()
                self.send_response(200); self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
                return
            if u.path == "/state":
                body = status[0].encode() if time.monotonic() - status[1] < 1.5 else b"NO DEPLOY|deploy node not responding|"
                self.send_response(200); self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            if u.path != "/stream":
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            try:
                while True:
                    with cond:
                        cond.wait(1.0); b = frame[0]
                    if b:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    threading.Thread(target=ThreadingHTTPServer(("<public-ip>", a.port), Hd).serve_forever, daemon=True).start()
    print("web view: http://localhost:%d/stream (%dx%d, %.0f fps)" % (a.port, W, H, a.fps), flush=True)
    last = time.monotonic()
    while True:
        t = time.monotonic()
        if mir.update():
            mujoco.mj_comPos(mir.m, mir.d)
        with lock:
            dt = min(t - last, 0.1)
            try:                                                        # the pad's right stick turns the camera, as in the desktop viewer
                st = status[0].split("|"); pad = json.loads(st[4]) if len(st) > 4 and st[4].startswith("{") and t - status[1] < 1.0 else {}
            except ValueError:
                pad = {}
            rx, ry = pad.get("rx", 0.0), pad.get("ry", 0.0)
            rx, ry = (rx if abs(rx) > 0.15 else 0.0), (ry if abs(ry) > 0.15 else 0.0)
            if rx or ry:
                touched[0] = t
                cam.azimuth -= 120.0 * rx * dt
                cam.elevation = float(np.clip(cam.elevation + 60.0 * ry * dt, -85.0, -2.0))
            elif t - touched[0] > 2.5 and mir.root is not None:         # idle: ease in behind the robot
                w, qx, qy, qz = mir.root[3:7]
                yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
                cam.azimuth += ((yaw - cam.azimuth + 180.0) % 360.0 - 180.0) * min(1.0, 1.5 * dt)
            # keep the camera out of walls and terrain (a tracking camera has no collision: inside a wall the picture is a blank
            # blur): if something stands between the robot and the camera, come in to just before it and look from higher up
            want = cam.distance
            if mir.root is not None:
                a_, e_ = math.radians(cam.azimuth), math.radians(cam.elevation)
                back = -np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
                p0 = np.array(mir.root[:3], float) + np.array([0.0, 0.0, 0.25])
                hit = mujoco.mj_ray(mir.m, mir.d, p0, back, ray_groups, 1, pelvis_body, ray_gid)
                if 0 <= hit < want + 0.3:
                    cam.distance = max(0.7, hit - 0.25)
                    if hit < 1.6 and not (rx or ry):
                        cam.elevation = float(max(cam.elevation - 40.0 * dt, -70.0))     # squeezed: rise above the obstacle
            if SIDE and mir.root is not None:     # WEB_VIEW_CAM=side: locked on the robot's right side at foot height (2026-11-30)
                w, qx, qy, qz = mir.root[3:7]
                yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
                side.lookat[:] = [mir.root[0], mir.root[1], mir.root[2] - 0.55]      # foot height under the pelvis (follows a ramp)
                side.azimuth, side.elevation, side.distance = yaw + 90.0, -5.0, 1.3   # looking along the robot's left: from its right side
                ren.update_scene(mir.d, camera=side, scene_option=opt)
            else:
                ren.update_scene(mir.d, camera=cam, scene_option=opt)
            cam.distance = want
        last = t
        buf = io.BytesIO(); Image.fromarray(ren.render()).save(buf, "JPEG", quality=78)
        with cond:
            frame[0] = buf.getvalue(); cond.notify_all()
        time.sleep(max(0.0, 1.0 / a.fps - (time.monotonic() - t)))


if __name__ == "__main__":
    main()
