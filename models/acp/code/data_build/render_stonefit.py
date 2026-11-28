"""Render clips made by gen_stonefit.py on their fitted stones, for visual review (kinematic playback in MuJoCo, not the
training simulator). Mirrored copies (*_M) are skipped.

    MUJOCO_GL=egl python render_stonefit.py OUT_PREFIX OUT_DIR [N_VIDEOS=4]
Writes OUT_DIR/sheet_<k>.jpg (one row per clip: 4 frames, the stones from above in the last panel) and OUT_DIR/<clip>.mp4."""
import math, os, sys
import numpy as np
import joblib
import mujoco
import imageio
from PIL import Image, ImageDraw

PRE, OUT = sys.argv[1], sys.argv[2]
NV = int(sys.argv[3]) if len(sys.argv) > 3 else 4
RD = os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
os.makedirs(OUT, exist_ok=True)
clips = joblib.load(PRE + ".pkl")
import json
props = json.load(open(PRE + "_props.json"))
W, Hh = 640, 400
rows = []
for ci, (name, c) in enumerate((k, v) for k, v in clips.items() if not k.endswith("_M")):
    spec = mujoco.MjSpec.from_file(os.path.join(RD, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(RD, "urdf", "x2_ultra", "meshes")
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.rgba = [0.18, 0.2, 0.24, 1]                                  # the pit floor
    for k, bx in enumerate(props[name]):
        col = [0.55, 0.42, 0.28, 1] if bx["kind"] == "deck" else [0.62, 0.62, 0.6, 1]
        y = bx["yaw"]
        spec.worldbody.add_geom(name="b%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=bx["half"], pos=bx["center"],
                                quat=[math.cos(y / 2), 0, 0, math.sin(y / 2)], rgba=col, contype=0, conaffinity=0)
    r = np.asarray(c["root_trans_offset"]); q = np.asarray(c["root_rot"]); dof = np.asarray(c["dof"])
    mid = r[:, :2].mean(0)
    spec.worldbody.add_light(pos=[mid[0], mid[1], 6], dir=[0.3, 0.2, -1], diffuse=[0.75, 0.75, 0.75], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, Hh
    m = spec.compile(); d = mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[j] for j in range(1, m.njnt)])
    rd = mujoco.Renderer(m, Hh, W); cam = mujoco.MjvCamera()
    T = len(r); travel = r[-1, :2] - r[0, :2]
    yaw0 = math.atan2(travel[1], travel[0]) if np.linalg.norm(travel) > 0.3 else 0.0
    H = props[name][0]["half"][2] * 2
    frames = []
    for t in range(0, T, 2):
        d.qpos[:3] = r[t]; d.qpos[3:7] = [q[t, 3], q[t, 0], q[t, 1], q[t, 2]]; d.qpos[qadr] = dof[t]; mujoco.mj_forward(m, d)
        cam.lookat[:] = [r[t, 0], r[t, 1], H + 0.35]; cam.distance, cam.elevation, cam.azimuth = 3.0, -22, math.degrees(yaw0) + 100
        rd.update_scene(d, camera=cam); im = Image.fromarray(rd.render()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 34], fill=(0, 0, 0))
        dr.text((6, 3), "%s | stones %.2f m tall" % (name.replace("stonefit_", "")[:60], H), fill=(255, 255, 255))
        dr.text((6, 18), "kinematic playback in MuJoCo (not the training simulator) | t %.2f s" % (t / 50), fill=(255, 255, 255))
        frames.append(np.asarray(im))
    # top view of the whole clip with the stones
    cam.lookat[:] = [mid[0], mid[1], H]; cam.distance = max(2.5, 1.6 * float(np.ptp(r[:, :2], 0).max()) + 1.5); cam.elevation, cam.azimuth = -89, 90
    d.qpos[:3] = r[T // 2]; d.qpos[3:7] = [q[T // 2, 3], q[T // 2, 0], q[T // 2, 1], q[T // 2, 2]]; d.qpos[qadr] = dof[T // 2]; mujoco.mj_forward(m, d)
    rd.update_scene(d, camera=cam); top = Image.fromarray(rd.render())
    if ci < NV:
        imageio.mimsave(os.path.join(OUT, name + ".mp4"), frames, fps=25, quality=7)
    pick = [frames[int(f * (len(frames) - 1))] for f in (0.0, 0.5, 1.0)] + [np.asarray(top)]
    rows.append(np.concatenate([np.asarray(Image.fromarray(p).resize((400, 250))) for p in pick], 1))
    rd.close(); print(name, T, flush=True)
for s in range(0, len(rows), 7):
    Image.fromarray(np.concatenate(rows[s:s + 7], 0)).save(os.path.join(OUT, "sheet_%d.jpg" % (s // 7)), quality=85)
print("clips rendered", len(rows))
