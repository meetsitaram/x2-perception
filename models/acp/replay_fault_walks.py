"""Replay walks recorded by code/tools/fault_by_family.py (the last 5 s of training-simulator episodes that ended in a simulator
fault or a fall) on the training height map itself, for visual review (user, 2026-11-27: "render some of these failed walks").

    MUJOCO_GL=egl PYTHONPATH=<imageio> python models/acp/replay_fault_walks.py WALKS.npz HMAP.npz OUT_DIR [ROBOT_DIR]

Per walk: OUT_DIR/<family>_<kind>_L<level>_<n>.mp4 (camera beside the robot, real time) and one row of four frames (start, two
between, the last recorded state) in OUT_DIR/sheet.jpg. The ground is the training raster (4 cm cells, 6 x 6 m around the walk):
what the trainer's physics and height scan use, walls and rails included. Joint states are replayed, not simulated."""
import math, os, sys
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw

walks_f, hmap_f, out = sys.argv[1:4]
RD = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description")
os.makedirs(out, exist_ok=True)
Wz = np.load(walks_f, allow_pickle=True); walks = list(Wz["walks"]); jn = [str(n) for n in Wz["joint_names"]]
Hz = np.load(hmap_f); G = np.maximum(np.nan_to_num(Hz["grid"]), 0); x0, y0, res = float(Hz["x0"]), float(Hz["y0"]), float(Hz["res"])
rows, count = [], {}
for w in walks:
    q = w["qpos"]; n = len(q)
    if n < 20:
        continue
    key = (w["family"], w["kind"]); count[key] = count.get(key, 0) + 1
    if count[key] > 2:
        continue
    c = q[:, :2].mean(0); H = 75                                      # 6 x 6 m patch
    i0, j0 = int((c[0] - x0) / res) - H, int((c[1] - y0) / res) - H
    i0, j0 = max(i0, 0), max(j0, 0); sub = G[i0:i0 + 2 * H + 1, j0:j0 + 2 * H + 1]
    spec = mujoco.MjSpec.from_file(os.path.join(RD, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(RD, "urdf", "x2_ultra", "meshes")
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.rgba = [0.25, 0.3, 0.4, 1]
    top = max(float(sub.max()), 1e-3); nx, ny = sub.shape
    hf = spec.add_hfield(name="t", nrow=ny, ncol=nx, size=[(nx - 1) * res / 2, (ny - 1) * res / 2, top, 0.02])
    hf.userdata = (sub.T / top).astype(np.float32).ravel().tolist()
    spec.worldbody.add_geom(name="t", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="t", rgba=[0.78, 0.72, 0.6, 1],
                            pos=[x0 + (i0 + (nx - 1) / 2) * res, y0 + (j0 + (ny - 1) / 2) * res, 0], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[c[0], c[1], 6], dir=[0.3, 0.2, -1], diffuse=[0.7, 0.7, 0.7], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540
    m = spec.compile(); d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(nm).id] for nm in jn]
    r = mujoco.Renderer(m, 540, 960); cam = mujoco.MjvCamera(); frames = []
    yaw0 = math.atan2(q[-1, 1] - q[0, 1], q[-1, 0] - q[0, 0]) if np.linalg.norm(q[-1, :2] - q[0, :2]) > 0.3 else 0.0
    for k in range(0, n, 2):
        d.qpos[:7] = q[k, :7]; d.qpos[adr] = q[k, 7:7 + len(adr)]; mujoco.mj_forward(m, d)
        cam.lookat[:] = [q[k, 0], q[k, 1], max(q[k, 2] - 0.15, 0.3)]; cam.distance, cam.elevation, cam.azimuth = 3.2, -18, math.degrees(yaw0) + 115
        r.update_scene(d, camera=cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 960, 38], fill=(0, 0, 0))
        dr.text((8, 4), "ACP training simulator replay (s3_v5 28,250) | %s level %d | ended by: %s %s" % (w["family"], w["level"], w["kind"], ",".join(w["why"])), fill=(255, 255, 255))
        dr.text((8, 20), "t %.2f s before the end | pelvis z %.2f m | ground = the training height map (4 cm)" % ((n - 1 - k) * 0.02, q[k, 2]), fill=(255, 255, 255))
        frames.append(np.asarray(im))
    name = "%s_%s_L%d_%d" % (w["family"], w["kind"], w["level"], count[key])
    imageio.mimsave(os.path.join(out, name + ".mp4"), frames, fps=25, quality=7)
    pick = [frames[int(f * (len(frames) - 1))] for f in (0.0, 0.5, 0.85, 1.0)]
    rows.append(np.concatenate([np.asarray(Image.fromarray(p).resize((480, 270))) for p in pick], 1))
    print(name, n, "steps", flush=True)
    r.close()
for s in range(0, len(rows), 8):
    Image.fromarray(np.concatenate(rows[s:s + 8], 0)).save(os.path.join(out, "sheet_%d.jpg" % (s // 8)), quality=85)
print("walks rendered", len(rows))
