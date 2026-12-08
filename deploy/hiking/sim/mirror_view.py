"""Sim viewer in its own process: mirrors the bridge's state (as depth_pub does) and draws it at 30 fps, so drawing never slows
the physics (the bridge's own --viewer ran the park at 0.56x real time; headless it runs at 1.00x).

    python3 mirror_view.py --scene DIR/scene.xml [--fps 30]

Spectator cameras (user, 2026-12-06): --cams FILE (cams_nist.json) adds fixed cameras that stand still at a person's eye height and
turn to keep the robot in view; camera 0 stays the chase camera. L1 tap = next camera, R1 tap = previous (pad.py with
PAD_SIM_CAMS=1 counts the taps in its hud's "cam" field). The file is re-read when it changes.

Shows the deploy node's state and hint (/x2_hiking/status) top left and the gamepad (pad_hud.py) bottom left. It takes no commands: key callbacks in this viewer
arrive late and in bursts (they run on MuJoCo's render thread and wait for the GIL), so the pad is pad.py.
"""
from __future__ import annotations

import argparse
import math
import json
import os
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from depth_pub import Mirror
import pad_hud

class Cams:
    """Fixed spectator cameras from a JSON file (cams_nist.json): x, y in the frame of the scene tile named by 'tile' (its shift from
    scene.json), eye h metres above that tile's floor ('floor_z', default -0.14: the floor around the official apparatus' deck)."""

    def __init__(self, path, scene_xml):
        self.path, self.mtime, self.cams, self.next_check = path, None, [], 0.0
        self.tiles = []
        sj = os.path.join(os.path.dirname(scene_xml), "scene.json")
        if os.path.isfile(sj):
            with open(sj) as f:
                self.tiles = json.load(f).get("tiles", [])

    def poll(self, t):
        if not self.path or t < self.next_check:
            return
        self.next_check = t + 1.0
        try:
            mt = os.path.getmtime(self.path)
            if mt == self.mtime:
                return
            self.mtime = mt
            with open(self.path) as f:
                cfg = json.load(f)
            sh = [0.0, 0.0, 0.0]
            if cfg.get("tile"):
                names = [cfg["tile"]] + list(cfg.get("tile_also", []))     # ours_v4 (NIST r3) / ours_v3 / ours_v2: the same frame (camera positions only)
                hit = [tl["shift"] for tl in self.tiles if tl["course"] in names]
                if not hit:
                    print("cams: tile %r not in this scene; cameras off" % cfg["tile"], flush=True)
                    self.cams = []
                    return
                sh = hit[0]
            fz = float(cfg.get("floor_z", -0.14))
            self.cams = [dict(name=c.get("name", "cam %d" % (i + 1)), eye=np.array([c["x"] + sh[0], c["y"] + sh[1], sh[2] + fz + c.get("h", 1.6)]))
                         for i, c in enumerate(cfg.get("cams", []))]
            print("cams: %d fixed cameras from %s (shift %s)" % (len(self.cams), self.path, np.round(sh, 3).tolist()), flush=True)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print("cams: cannot read %s: %s (keeping %d cameras)" % (self.path, e, len(self.cams)), flush=True)


HUD_FLIP = os.environ.get("HUD_FLIP", "0") == "1"   # set_images takes the image top row first (checked 2026-11-15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--pose-port", type=int, default=5570)
    ap.add_argument("--cams", default=os.environ.get("SIM_CAMS_FILE", ""), help="spectator cameras JSON (cams_nist.json)")
    a = ap.parse_args()
    rclpy.init()
    node = Node("x2_hiking_mirror_view")
    mir = Mirror(node, a.scene, a.pose_port)
    status = ["NO DEPLOY|deploy node not running|", 0.0]

    def on_status(m):
        status[0], status[1] = m.data, time.monotonic()
    node.create_subscription(String, "/x2_hiking/status", on_status, 10)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    hud_t, cam_t = [0.0, 0.0], [time.monotonic(), 0.0]
    SIDE = os.environ.get("WEB_VIEW_CAM", "") == "side"   # cam_t: last frame, last right-stick use
    with mujoco.viewer.launch_passive(mir.m, mir.d, show_left_ui=False, show_right_ui=False) as v:
        for g in (4, 5):        # terrain and walls (eval/x2.py groups); the viewer shows only groups 0-2 by default
            v.opt.geomgroup[g] = 1
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = mir.m.body("pelvis").id
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.5, -15.0, 150.0
        # walls between the camera and the robot turn see-through (user, 2026-12-05: "make walls translucent if they come in my
        # view"): wall-group geoms (group 5) whose bounding sphere comes within 0.4 m of the camera-robot line are drawn with alpha
        # 0.15 and no texture; everything else keeps its look. Only this viewer's copy of the model changes (physics unaffected).
        wall = np.where(mir.m.geom_group == 5)[0]
        wall_rgba, wall_mat = mir.m.geom_rgba[wall].copy(), mir.m.geom_matid[wall].copy()
        wall_col = mir.m.mat_rgba[np.maximum(wall_mat, 0), :3] * (wall_mat >= 0)[:, None] + wall_rgba[:, :3] * (wall_mat < 0)[:, None]
        cams = Cams(a.cams, a.scene)
        sel = dict(i=0, seen=None, chase=None, look=None)   # i: 0 = chase, k = cams.cams[k - 1]; seen: last pad 'cam' count
        cam_off = [0.0]      # the user's chosen camera angle relative to the robot's heading (R1 + right stick); kept until changed
        while v.is_running():
            t = time.monotonic()
            with v.lock():
                if mir.update():
                    mujoco.mj_comPos(mir.m, mir.d)   # the tracking camera follows subtree_com, which kinematics alone leaves at 0
            st = status[0].split("|") if t - status[1] < 1.0 else ["NO DEPLOY", "deploy node not responding"]
            body = "  ".join(st[1:4])
            hud = st[4] if len(st) > 4 else ""
            try:
                pad = json.loads(hud) if hud.startswith("{") else None
            except ValueError:
                pad = None
            dt = min(t - cam_t[0], 0.1)
            rx, ry = (pad.get("rx", 0.0), pad.get("ry", 0.0)) if pad is not None else (0.0, 0.0)
            rx, ry = (rx if abs(rx) > 0.15 else 0.0), (ry if abs(ry) > 0.15 else 0.0)
            cams.poll(t)
            n_cam = 1 + len(cams.cams)
            if pad is not None and isinstance(pad.get("cam"), int):
                if sel["seen"] is not None and pad["cam"] != sel["seen"]:
                    i_new = (sel["i"] + pad["cam"] - sel["seen"]) % n_cam
                    if sel["i"] == 0 and i_new != 0:         # leaving the chase camera: keep its angle and distance for the way back
                        sel["chase"] = (v.cam.elevation, v.cam.distance)
                    elif i_new == 0:
                        with v.lock():
                            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                            v.cam.trackbodyid = mir.m.body("pelvis").id
                            v.cam.elevation, v.cam.distance = sel["chase"] or (-15.0, 3.5)
                    sel["i"], sel["look"] = i_new, None
                    print("cams: camera %d of %d (%s)" % (i_new, n_cam - 1, "chase" if i_new == 0 else cams.cams[i_new - 1]["name"]), flush=True)
                sel["seen"] = pad["cam"]
            if sel["i"] >= n_cam:                            # the file lost cameras
                sel["i"] = 0
            if sel["i"] > 0 and mir.root is not None:       # fixed spectator camera: stands still, turns to the robot
                eye = cams.cams[sel["i"] - 1]["eye"]
                tgt = np.array(mir.root[:3], float) - [0.0, 0.0, 0.25]   # mid-body
                sel["look"] = tgt if sel["look"] is None else sel["look"] + (tgt - sel["look"]) * min(1.0, 8.0 * dt)
                d = sel["look"] - eye
                dist = max(float(np.linalg.norm(d)), 0.3)
                with v.lock():
                    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    v.cam.lookat[:] = sel["look"]
                    v.cam.distance = dist
                    v.cam.azimuth = math.degrees(math.atan2(d[1], d[0]))
                    v.cam.elevation = math.degrees(math.asin(max(-1.0, min(1.0, d[2] / dist))))
            elif rx or ry:                     # right stick: orbit the camera around the robot (still tracking it)
                cam_t[1] = t
                with v.lock():
                    v.cam.azimuth -= 120.0 * rx * dt
                    v.cam.elevation = float(np.clip(v.cam.elevation + 60.0 * ry * dt, -85.0, -2.0))
                if mir.root is not None:     # remember the angle relative to the robot, so the chase keeps it (user, 2026-12-05)
                    w, qx, qy, qz = mir.root[3:7]
                    cam_off[0] = v.cam.azimuth - math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
            elif SIDE and mir.root is not None:              # WEB_VIEW_CAM=side: locked on the robot's right side at foot height (2026-11-30)
                w, qx, qy, qz = mir.root[3:7]
                yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
                with v.lock():
                    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    v.cam.lookat[:] = [mir.root[0], mir.root[1], mir.root[2] - 0.55]      # foot height under the pelvis (follows a ramp)
                    v.cam.azimuth, v.cam.elevation, v.cam.distance = yaw + 90.0, -5.0, 1.3
            elif t - cam_t[1] > 1.5 and mir.root is not None:   # idle: ease in behind the robot, as in games
                w, qx, qy, qz = mir.root[3:7]
                yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
                err = (yaw + cam_off[0] - v.cam.azimuth + 180.0) % 360.0 - 180.0
                with v.lock():
                    v.cam.azimuth += err * min(1.0, 1.5 * dt)
            cam_t[0] = t
            if len(wall) and mir.root is not None:
                az, el = math.radians(v.cam.azimuth), math.radians(v.cam.elevation)
                look = np.array(mir.d.subtree_com[v.cam.trackbodyid]) if v.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING else np.array(v.cam.lookat)
                eye = look - v.cam.distance * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                ab = look - eye
                c = mir.d.geom_xpos[wall]
                tt = np.clip((c - eye) @ ab / (ab @ ab), 0.0, 1.0)
                occ = np.linalg.norm(eye + tt[:, None] * ab - c, axis=1) < mir.m.geom_rbound[wall] * 0.5 + 0.4
                occ &= tt < 0.97
                with v.lock():
                    mir.m.geom_matid[wall] = np.where(occ, -1, wall_mat)
                    mir.m.geom_rgba[wall, :3] = np.where(occ[:, None], wall_col, wall_rgba[:, :3])
                    mir.m.geom_rgba[wall, 3] = np.where(occ, 0.15, wall_rgba[:, 3])
            if t - hud_t[1] > 5.0:
                hud_t[1] = t
                print("hud: status age %.1f s, fields %d, pad %s" % (t - status[1], len(st), "parsed" if pad else repr(hud[:40])), flush=True)
            if t - hud_t[0] > 1 / 15:       # the pad picture, 15 Hz
                hud_t[0] = t
                img = pad_hud.draw(pad)
                v.set_images((mujoco.MjrRect(12, 12, img.shape[1], img.shape[0]), img[::-1].copy() if HUD_FLIP else img))
            if pad is not None:
                hud = ""
            cam_txt = "chase" if sel["i"] == 0 else cams.cams[sel["i"] - 1]["name"]
            v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, st[0], body),
                         (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "cam %d/%d" % (sel["i"], len(cams.cams)),
                          cam_txt + ("   L1 next  R1 prev" if cams.cams else "")),
                         (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "", hud)])
            v.sync()
            time.sleep(max(0.0, 1.0 / a.fps - (time.monotonic() - t)))
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
