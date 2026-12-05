"""Gamepad-sim trails (user, 2026-12-03: "record my trails and replay them - anything that starts after a reset and that falls down").

Shared by the recorder (trail_rec.py, runs in a sidecar container beside the sim), the recovery of older runs (trail_recover.py,
pose.csv + deploy.log) and the replay renderer (replay_trail.py).

Trail file: <TRAILS>/<id>.npz plus <id>.json (meta, read by the index without loading the arrays).
  t, sim_t (N)      wall time (unix s), bridge sim time
  root (N,7)        pelvis free-joint qpos x y z qw qx qy qz (ground truth from the bridge's ZMQ robot_pose)
  jnames (J), q, dq (N,J)   joint positions / velocities from /aima/hal/joint/*/state (J = 0 for pose-only recovered trails)
  imu (N,7)         torso IMU qw qx qy qz gx gy gz (NaN if not recorded)
  state (N) int, state_names     deploy node state (index into state_names), cmd (N,3) the command the node sends to ACP
  pad_t (M), pad (M,9)           gamepad lines as they arrived: lx ly rx ry l2 r2 target_vx target_vy target_wz
  depth_t (K), depth (K,H,W) f2  the waist depth image the student saw (/x2_acp/depth); the student's maps are not published
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
TRAILS = SIM.parent / "logs" / "trails"
SCENE = SIM / "scenes" / "park_all"
TILE = 8.0
FALL_H = 0.40       # pelvis height above the floor under it (standing ~0.66 m)
FALL_TILT = 50.0    # deg, pelvis tilt
PACIFIC = "America/Los_Angeles"


def pacific(t):
    try:
        from zoneinfo import ZoneInfo
        return datetime.datetime.fromtimestamp(t, ZoneInfo(PACIFIC))
    except Exception:
        return datetime.datetime.fromtimestamp(t)


def trail_id(t):
    return pacific(t).strftime("%Y%m%d_%H%M%S")


def tiles(scene_dir=SCENE):
    return json.load(open(Path(scene_dir) / "scene.json"))["tiles"]


def tile_at(x, y, ts):
    for t in ts:
        if t["x_from"] <= x < t["x_to"] and abs(y - t["lane_y"]) < TILE / 2:
            return t["course"].strip()
    return "flat"


def tilt_deg(q):
    """q (...,4) wxyz -> angle between the pelvis z axis and world up."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zz = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))


def yaw_quat(yaw):
    return np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)


class Floor:
    """Height of the scene's floor under (x, y), robot moved out of the way (MuJoCo ray from above)."""

    def __init__(self, scene_dir=SCENE):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(Path(scene_dir) / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        if self.m.njnt and self.m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            a = self.m.jnt_qposadr[0]
            self.d.qpos[a:a + 3] = (-500.0, -500.0, -50.0)
        mujoco.mj_kinematics(self.m, self.d)
        self.gid = np.zeros(1, np.int32)

    def __call__(self, x, y, top=None):
        top = 20.0 if top is None else top
        d = self.mj.mj_ray(self.m, self.d, np.array([x, y, top], float), np.array([0, 0, -1.0]), None, 1, -1, self.gid)
        return top - d if d >= 0 else 0.0


def analyse(t, root, state_names=None, state=None, events=(), floor=None, ts=None, quat_real=True):
    """Fall and families for one trail. events: [(wall, text)] from the deploy log (e.g. 'WALK -> SAFE (tilt)')."""
    ts = ts if ts is not None else tiles()
    n = len(t)
    step = max(1, n // 2000)
    idx = np.arange(0, n, step)
    fz = np.array([floor(root[i, 0], root[i, 1], root[i, 2] + 1.0) for i in idx]) if floor else np.zeros(len(idx))
    h = root[idx, 2] - fz
    tilt = tilt_deg(root[idx, 3:7]) if quat_real else np.zeros(len(idx))
    bad = (h < FALL_H) | (tilt > FALL_TILT)
    fall_t, why = None, None
    # sustained 0.3 s
    dts = float(np.median(np.diff(t[idx]))) if len(idx) > 1 else 0.02
    K = max(1, int(math.ceil(0.3 / max(dts, 1e-3))))
    for k in range(len(idx)):
        if bad[k:k + K].all() and len(bad[k:k + K]) == K:
            fall_t = float(t[idx[k]])
            why = "pelvis %.2f m above floor, tilt %.0f deg" % (h[k], tilt[k])
            break
    for (te, txt) in events:
        if "(tilt)" in txt and t[0] <= te <= t[-1] + 1 and (fall_t is None or te < fall_t):
            fall_t, why = float(te), "node: " + txt.strip()
    fams = []
    for i in idx:
        f = tile_at(root[i, 0], root[i, 1], ts)
        if not fams or fams[-1] != f:
            fams.append(f)
    meta = dict(start=float(t[0]), end=float(t[-1]), duration=float(t[-1] - t[0]), families=fams,
                dist=float(np.sum(np.hypot(np.diff(root[idx, 0]), np.diff(root[idx, 1])))),
                min_height=float(h.min()) if len(h) else None, fell=fall_t is not None)
    if fall_t is not None:
        i = int(np.searchsorted(t, fall_t))
        i = min(i, n - 1)
        meta.update(fall_time=fall_t, fall_into=float(fall_t - t[0]), fall_why=why, fall_xy=[float(root[i, 0]), float(root[i, 1])],
                    fall_tile=tile_at(root[i, 0], root[i, 1], ts))
    return meta


def save(tid, arrays, meta, out=TRAILS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (tid + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out / (tid + ".npz"))
    meta = dict(meta, id=tid, file=str(out / (tid + ".npz")))
    with open(out / (tid + ".json.tmp"), "w") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(out / (tid + ".json.tmp"), out / (tid + ".json"))


def write_index(out=TRAILS):
    out = Path(out)
    rows = []
    for p in sorted(out.glob("*.json")):
        try:
            m = json.load(open(p))
        except Exception:
            continue
        rows.append(m)
    rows.sort(key=lambda m: m["start"])
    lines = ["# gamepad-sim trails (MuJoCo gamepad sim, park_all). start (Pacific) | duration | source | families crossed | fell | file",
             "# fall = pelvis < %.2f m above the floor or tilt > %.0f deg for 0.3 s, or the node's SAFE (tilt)" % (FALL_H, FALL_TILT)]
    for m in rows:
        fell = "no"
        if m.get("fell"):
            fell = "YES at +%.1f s on %s (%.1f, %.1f)" % (m["fall_into"], m["fall_tile"], *m["fall_xy"])
        if m.get("open"):
            fell += " [recording]"
        lines.append("%s | %6.1f s | %-9s | %s | %s | %s" % (pacific(m["start"]).strftime("%Y-%m-%d %H:%M:%S"), m["duration"],
                     m.get("source", "?"), " > ".join(m["families"]), fell, os.path.basename(m["file"])))
    tmp = out / "index.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / "index.txt")
    return lines


PAD_RE = re.compile(r"^- (\w+) .*?cmd ([-+]?\d+\.\d+) ([-+]?\d+\.\d+) ([-+]?\d+\.\d+).*?(\{.*\}) \| target vx ([-+]?\d+\.?\d*) vy ([-+]?\d+\.?\d*) wz ([-+]?\d+\.?\d*)")


def parse_pad(line):
    m = PAD_RE.search(line)
    if not m:
        return None
    try:
        j = json.loads(m.group(5))
    except Exception:
        return None
    return m.group(1), [j.get(k, math.nan) for k in ("lx", "ly", "rx", "ry", "l2", "r2")] + [float(m.group(i)) for i in (6, 7, 8)]
