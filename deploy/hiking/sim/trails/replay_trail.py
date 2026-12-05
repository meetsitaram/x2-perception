"""MuJoCo replay of a recorded gamepad-sim trail (kinematic: recorded root pose + joint positions put into the same scene).

    MUJOCO_GL=egl python replay_trail.py <trail id> [--full] [--before 10] [--after 2] [--out DIR]

Full-state trails (recorder): left chase view, right close-up at the feet from the robot's 2 o'clock, low; waist depth image the
student saw as an inset top right. Pose-only trails (recovered from pose.csv): the robot's joints were not recorded, so no robot is
drawn: a pelvis marker (box, heading arrow) and its path, chase view + side view. Red border from the fall on.
The student's planner / tracker maps are not published by the node, so there is no map overlay.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trail_lib as L  # noqa: E402

W, H, FPS = 640, 480, 25
LABEL = "MuJoCo replay of the gamepad sim, not the training simulator"


def add_geom(scn, typ, size, pos, mat, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_line(scn, a, b, rgba, w=0.02):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tid")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--before", type=float, default=10.0)
    ap.add_argument("--after", type=float, default=2.0)
    ap.add_argument("--out", default=str(L.TRAILS / "renders"))
    a = ap.parse_args()
    meta = json.load(open(L.TRAILS / (a.tid + ".json")))
    d = np.load(L.TRAILS / (a.tid + ".npz"))
    t, root, q = d["t"], d["root"], d["q"]
    jn = [str(x) for x in d["jnames"]]
    cmd, state, sn = d["cmd"], d["state"], [str(x) for x in d["state_names"]]
    pose_only = q.shape[1] == 0
    fall = meta.get("fall_time")
    if a.full:
        t0, t1 = t[0], t[-1]
    elif fall:
        t0, t1 = max(t[0], fall - a.before), min(t[-1], fall + a.after)
    else:
        t0, t1 = max(t[0], t[-1] - a.before), t[-1]

    m = mujoco.MjModel.from_xml_path(str(L.SCENE / "scene.xml"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    dd = mujoco.MjData(m)
    root_body = m.jnt_bodyid[0]
    robot_geoms = np.where(m.body_rootid[m.geom_bodyid] == root_body)[0]
    if pose_only:
        m.geom_rgba[robot_geoms, 3] = 0.0
    qadr = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
    jmap = [(k, qadr[n]) for k, n in enumerate(jn) if n in qadr]
    foot_bodies = [b for b in range(m.nbody) if m.body_rootid[b] == root_body and ("ankle_roll" in m.body(b).name or "foot" in m.body(b).name)]
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]   # scene visuals/solids are groups 4-5; robot collision (3) hidden
    ts = L.tiles()
    floor = L.Floor()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / ("%s%s.mp4" % (a.tid, "_full" if a.full else ""))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (2 * W, H + 60),
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(mp4)], stdin=subprocess.PIPE)
    yaw_s = None
    path = root[(t >= t0 - 2) & (t <= t1)][:, :3]
    path = path[:: max(1, len(path) // 300)]
    dt_, dimg = d["depth_t"], d["depth"]
    for tf in np.arange(t0, t1, 1.0 / FPS):
        i = min(int(np.searchsorted(t, tf)), len(t) - 1)
        rq = root[i]
        dd.qpos[:7] = rq
        for k, adr in jmap:
            dd.qpos[adr] = q[i, k]
        mujoco.mj_kinematics(m, dd)
        yaw = 2 * np.arctan2(rq[6], rq[3])
        yaw_s = yaw if yaw_s is None else yaw_s + 0.08 * np.remainder(yaw - yaw_s + np.pi, 2 * np.pi) - 0.08 * np.pi
        fz = floor(rq[0], rq[1], rq[2] + 1.0)
        views = []
        for v in range(2):
            cam = mujoco.MjvCamera()
            if v == 0:      # chase, raised
                cam.lookat[:] = (rq[0], rq[1], rq[2] - 0.2)
                cam.distance, cam.azimuth, cam.elevation = 3.2, np.degrees(yaw_s), -22
            elif pose_only:  # side view, to see the stair profile
                cam.lookat[:] = (rq[0], rq[1], rq[2] - 0.3)
                cam.distance, cam.azimuth, cam.elevation = 3.5, np.degrees(yaw_s) + 90, -8
            else:           # feet close-up from the robot's 2 o'clock, low
                fp = np.mean([dd.xpos[b] for b in foot_bodies], 0) if foot_bodies else rq[:3] - (0, 0, 0.55)
                cam.lookat[:] = fp + (0, 0, 0.1)
                cam.distance, cam.azimuth, cam.elevation = 1.8, np.degrees(yaw_s) + 120, -20
            r.update_scene(dd, cam, scene_option=opt)
            scn = r.scene
            for a_, b_ in zip(path[:-1], path[1:]):
                add_line(scn, a_ - (0, 0, 0.55), b_ - (0, 0, 0.55), (0.1, 0.6, 1.0, 0.8), 0.015)
            if pose_only:
                R = quat_mat(rq[3:7])
                add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, (0.10, 0.16, 0.08), rq[:3], R, (1.0, 0.55, 0.1, 1))
                add_line(scn, rq[:3], rq[:3] + R[:, 0] * 0.45, (1, 0.2, 0.1, 1), 0.02)
                add_line(scn, rq[:3], (rq[0], rq[1], fz), (1.0, 0.55, 0.1, 0.6), 0.01)
            img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            views.append(img)
        if len(dt_) and not pose_only:
            k = max(0, int(np.searchsorted(dt_, tf)) - 1)
            dep = np.nan_to_num(dimg[k].astype(np.float32), nan=0.0)
            dep = cv2.applyColorMap((np.clip(dep / 3.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            dep = cv2.resize(dep, (160, 90), interpolation=cv2.INTER_NEAREST)
            v = views[1]
            v[8:98, W - 168:W - 8] = dep
            cv2.putText(v, "waist depth", (W - 168, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        frame = np.concatenate(views, 1)
        falling = fall is not None and tf >= fall
        if falling:
            cv2.rectangle(frame, (0, 0), (2 * W - 1, H - 1), (0, 0, 255), 8)
        bar = np.full((60, 2 * W, 3), 30, np.uint8)
        st = sn[state[i]] if 0 <= state[i] < len(sn) else "?"
        rel = ("t-fall %+5.1f s" % (tf - fall)) if fall else ("t %5.1f s" % (tf - t[0]))
        cv2.putText(bar, LABEL + ("  |  POSE ONLY (joints not recorded): pelvis marker" if pose_only else ""), (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
        s2 = "%s  %s  %s  cmd vx %+.2f vy %+.2f wz %+.2f  pelvis %.2f m above floor  %s" % (
            a.tid, rel, st, cmd[i, 0], cmd[i, 1], cmd[i, 2], rq[2] - fz, L.tile_at(rq[0], rq[1], ts))
        if len(d["pad_t"]):
            k = max(0, int(np.searchsorted(d["pad_t"], tf)) - 1)
            p = d["pad"][k]
            s2 += "  pad lx %+.2f ly %+.2f L2 %.0f" % (p[0], p[1], p[4])
        cv2.putText(bar, s2, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255) if falling else (230, 230, 230), 1)
        ff.stdin.write(np.concatenate([frame, bar], 0).tobytes())
    ff.stdin.close()
    ff.wait()
    print(mp4)


if __name__ == "__main__":
    main()
