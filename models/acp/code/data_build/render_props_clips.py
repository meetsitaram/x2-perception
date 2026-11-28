"""Videos + a contact sheet of reference clips on their props (boxes drawn as solids), MuJoCo's default look.

    MUJOCO_GL=egl python render_props_clips.py OUT_DIR SET.pkl:CLIP[:LABEL] [SET.pkl:CLIP[:LABEL] ...]

Props come from SET_props.json next to the pkl. Per clip: OUT_DIR/<n>_<clip>.mp4 (real time, camera beside the robot) and four
frames in OUT_DIR/sheet.jpg. Every frame says which clip, set and time it is; contacts between the feet and a box are not drawn.
"""
import json, math, os, sys
import numpy as np, joblib, mujoco, imageio
from PIL import Image, ImageDraw

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
RD = os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
COL = {"stone": [0.75, 0.62, 0.45, 1], "deck": [0.6, 0.6, 0.62, 1], "beam": [0.72, 0.5, 0.28, 1], "board": [0.85, 0.7, 0.4, 1]}
rows = []
for k, arg in enumerate(sys.argv[2:]):
    f, clip, *lab = arg.split(":"); lab = lab[0] if lab else clip
    c = joblib.load(f)[clip]; props = json.load(open(f[:-4] + "_props.json")).get(clip, [])
    spec = mujoco.MjSpec.from_file(RD + "/mjcf/x2_ultra.xml"); spec.meshdir = RD + "/urdf/x2_ultra/meshes"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3],
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.8, 0.8, 0.8], width=300, height=300)
    mat = spec.add_material(name="grid", texrepeat=[5, 5], reflectance=0.2); mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.material = "grid"; g.rgba = [1, 1, 1, 1]
    for b in props:
        y = b["yaw"]
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=b["half"], pos=b["center"], quat=[math.cos(y / 2), 0, 0, math.sin(y / 2)],
                                rgba=COL.get(b["kind"], [0.7, 0.6, 0.5, 1]), contype=0, conaffinity=0)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540
    m = spec.compile(); d = mujoco.MjData(m)
    P, Q, D = c["root_trans_offset"], c["root_rot"], c["dof"]; n = len(P)
    r = mujoco.Renderer(m, 540, 960); cam = mujoco.MjvCamera(); frames = []
    trav = P[-1, :2] - P[0, :2]; yaw0 = math.atan2(trav[1], trav[0]) if np.linalg.norm(trav) > 0.3 else 0.0
    for t in range(0, n, 2):
        d.qpos[:3] = P[t]; d.qpos[3:7] = [Q[t, 3], *Q[t, :3]]; d.qpos[7:] = D[t]; mujoco.mj_forward(m, d)
        cam.lookat[:] = [P[t, 0], P[t, 1], P[t, 2] - 0.25]; cam.distance, cam.elevation, cam.azimuth = 3.0, -25, math.degrees(yaw0) + 110
        r.update_scene(d, camera=cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 960, 22], fill=(0, 0, 0))
        dr.text((8, 5), "%s | %s | t %.1f / %.1f s | Pico 2026-11-28 on X2, props solid in training" % (lab, clip, t / 50, n / 50), fill=(255, 255, 255))
        frames.append(np.asarray(im))
    r.close()                                       # one EGL context at a time (a second open one failed)
    name = "%02d_%s" % (k, lab.replace(" ", "_").replace("/", "-").replace(",", ""))
    imageio.mimsave(os.path.join(OUT, name + ".mp4"), frames, fps=25, quality=7, macro_block_size=1)
    rows.append([frames[int(i)] for i in np.linspace(0, len(frames) - 1, 4)])
    print(name, n / 50, "s,", len(props), "boxes")
sheet = np.concatenate([np.concatenate(rw, 1) for rw in rows], 0)
Image.fromarray(sheet).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(os.path.join(OUT, "sheet.jpg"), quality=88)
