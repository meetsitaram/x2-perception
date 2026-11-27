"""Does the camera see the robot's own feet while it steps onto stairs? Pelvis mount (60 deg) vs the chest mount (61.6 deg).
Left leg steps onto a 20 cm stair; three moments: standing at the stair, foot in the air over the first tread, foot planted on it.

    X2_ASSETS=<dir with mjcf/ and urdf/> MUJOCO_GL=egl python eval_feet_on_stairs.py      # writes feet_on_stairs.png
"""
import json, math, os
import numpy as np
import mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("X2_ASSETS", "assets/robot")
S = json.load(open(os.path.join(HERE, "pelvis_mount_summary.json")))
VF, HF, W, H = 58.0, 87.0, 424, 240
CAMS = [("chest 61.6 deg (today)", "torso_link", (0.131, 0.0, 0.259), 61.6),
        ("pelvis %.0f deg (new mount)" % S["pitch_deg"], "pelvis", tuple(np.array(S["depth_origin_pelvis_mm"]) / 1000), S["pitch_deg"])]
RISE, TREAD = 0.20, 0.28

def stand(m, d):
    dp = {"hip_pitch": -0.136, "knee": 0.379, "ankle_pitch": -0.114, "shoulder_pitch": 0.2, "elbow": -0.6}
    for j in range(m.njnt):
        nm = m.joint(j).name
        for k, v in dp.items():
            if k + "_joint" in nm: d.qpos[m.jnt_qposadr[j]] = v
        if nm == "left_shoulder_roll_joint": d.qpos[m.jnt_qposadr[j]] = 0.2
        if nm == "right_shoulder_roll_joint": d.qpos[m.jnt_qposadr[j]] = -0.2
    mujoco.mj_forward(m, d); phi = 0.0
    for _ in range(6):
        Rf = d.xmat[m.body("left_ankle_roll_link").id].reshape(3, 3); phi -= np.arctan2(Rf[0, 2], Rf[2, 2])
        d.qpos[3:7] = [np.cos(phi / 2), 0.0, np.sin(phi / 2), 0.0]; mujoco.mj_forward(m, d)
    za = min(d.xpos[m.body(n).id][2] for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
    d.qpos[2] += 0.073 - za; mujoco.mj_forward(m, d)

def build(stair_x):
    spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
    for i, (nm, body, pos, pit) in enumerate(CAMS):
        t = math.radians(pit)
        spec.body(body).add_camera(name="c%d" % i, pos=list(pos), xyaxes=[0, -1, 0, math.sin(t), 0, math.cos(t)], fovy=VF)
    wb = spec.worldbody
    wb.add_geom(name="fl", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.45, 0.47, 0.5, 1], contype=0, conaffinity=0)
    if stair_x is not None:
        for k in range(4):
            wb.add_geom(name="st%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=[TREAD / 2, 0.6, RISE * (k + 1) / 2],
                        pos=[stair_x + TREAD * (k + 0.5), 0, RISE * (k + 1) / 2], rgba=[0.75, 0.62, 0.45, 1], contype=0, conaffinity=0)
    wb.add_light(pos=[0.3, 0.4, 2.5], dir=[0, -0.1, -1], diffuse=[0.6, 0.6, 0.6])
    m = spec.compile(); d = mujoco.MjData(m); stand(m, d); return m, d

m, d = build(None)
toe = max(d.xpos[m.body(n).id][0] for n in ("left_ankle_roll_link", "right_ankle_roll_link")) + 0.12
stair_x = toe + 0.06                                   # first riser 6 cm ahead of the toes
m, d = build(stair_x); q0 = d.qpos.copy()
lf, rf = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
foot0 = d.xpos[lf].copy(); sole_sum = -0.136 + 0.379 - 0.114
def setj(n, v): d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
def leg(hp, kn):                                       # left leg, sole kept flat
    d.qpos[:] = q0; setj("left_hip_pitch_joint", hp); setj("left_knee_joint", kn); setj("left_ankle_pitch_joint", sole_sum - hp - kn); mujoco.mj_forward(m, d)
def solve(dx, dz):                                     # hip, knee putting the left ankle dx ahead and dz above where it stands
    best = None
    for hp in np.arange(-1.6, 0.0, 0.02):
        for kn in np.arange(0.2, 2.2, 0.02):
            leg(hp, kn); e = np.hypot(d.xpos[lf][0] - foot0[0] - dx, d.xpos[lf][2] - foot0[2] - dz)
            if best is None or e < best[0]: best = (e, hp, kn)
    return best
POSES = [("standing at the stair", None), ("left foot in the air over the first tread", (0.20, RISE + 0.08)), ("left foot planted on the first tread", (0.24, RISE))]
r = mujoco.Renderer(m, H, W)
fig, ax = plt.subplots(len(CAMS), len(POSES) + 1, figsize=(4.4 * (len(POSES) + 1), 2.9 * len(CAMS)))
wb_of = np.concatenate((m.geom_bodyid, [0]))
print("%-28s %-44s %12s %12s" % ("camera", "pose", "left foot", "right foot"))
for pi, (pn, tgt) in enumerate(POSES):
    if tgt is None: d.qpos[:] = q0; mujoco.mj_forward(m, d)
    else:
        e, hp, kn = solve(*tgt); leg(hp, kn)
        if pi and CAMS: print("   (%s: hip pitch %.2f, knee %.2f rad, ankle placed within %.0f mm)" % (pn, hp, kn, e * 1000))
    if pi == len(POSES) - 1:                           # a side view of the last pose, for orientation
        cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 270, -8, 2.3; cam.lookat[:] = [stair_x + 0.1, 0, 0.55]
        rr = mujoco.Renderer(m, 480, 640); rr.update_scene(d, camera=cam); side = rr.render().copy()
    for ci, (nm, *_ ) in enumerate(CAMS):
        cid = m.camera("c%d" % ci).id; o = d.cam_xpos[cid]; R = d.cam_xmat[cid].reshape(3, 3)
        r.update_scene(d, camera="c%d" % ci); rgb = r.render().copy()
        r.enable_segmentation_rendering(); r.update_scene(d, camera="c%d" % ci); seg = r.render()[:, :, 0].copy(); r.disable_segmentation_rendering()
        bod = wb_of[seg]; out = []
        for b in (lf, rf):
            # share of the foot's mesh vertices that fall inside the image, and its visible pixels
            P = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1:
                    mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    P.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
            P = (np.concatenate(P) - o) @ R; zc = -P[:, 2]
            inside = (zc > 0.02) & (np.abs(P[:, 0] / zc) < math.tan(math.radians(HF / 2))) & (np.abs(P[:, 1] / zc) < math.tan(math.radians(VF / 2)))
            out.append((100 * inside.mean(), 100 * (bod == b).mean()))
        print("%-28s %-44s %5.0f%% in view %5.0f%% in view" % (nm, pn, out[0][0], out[1][0]))
        img = rgb.astype(float) / 255; msk = (bod == lf) | (bod == rf); img[msk] = 0.4 * img[msk] + 0.6 * np.array([1.0, 0.2, 0.2])
        a_ = ax[ci, pi]; a_.imshow(img); a_.axis("off")
        a_.set_title("%s\n%s\nleft foot %.0f%% in view, right foot %.0f%%" % (nm, pn, out[0][0], out[1][0]), fontsize=8)
for ci in range(len(CAMS)):
    ax[ci, -1].axis("off")
ax[0, -1].imshow(side); ax[0, -1].set_title("side view of the last pose (20 cm risers)", fontsize=8)
fig.suptitle("Own feet in the camera image while stepping onto a 20 cm stair (sim; feet tinted red)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "feet_on_stairs.png"), dpi=80)
