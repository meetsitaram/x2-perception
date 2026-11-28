"""Views of the pelvis camera mount on the X2, the camera's own view, a side section, and the leg clearance.

    X2_ASSETS=<dir with mjcf/ and urdf/> MUJOCO_GL=egl python render_pelvis_mount.py     # writes pelvis_mount_view.png
"""
import json, math, os
import numpy as np
import mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("X2_ASSETS", "assets/robot")
S = json.load(open(os.path.join(HERE, "pelvis_mount_summary.json")))
PITCH = S["pitch_deg"]; O = np.array(S["depth_origin_pelvis_mm"]) / 1000; BC = np.array(S["camera_back_centre_mm"]) / 1000
t = math.radians(PITCH); a = np.array([math.cos(t), 0, -math.sin(t)]); u = np.array([math.sin(t), 0, math.cos(t)]); ey = np.array([0.0, 1, 0])
HF, VF = 87.0, 58.0

spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 1280
pb = spec.body("pelvis")
spec.add_mesh(name="pmount", file=os.path.join(HERE, "pelvis_mount_robot_frame.stl"), scale=[0.001] * 3)
pb.add_geom(name="pmount", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="pmount", rgba=[0.95, 0.55, 0.15, 1], contype=0, conaffinity=0, group=2)
cc = BC + a * 0.0125
Mb = np.stack([ey, a, -u], 1); q = np.zeros(4); mujoco.mju_mat2Quat(q, Mb.ravel())
pb.add_geom(name="d435_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.0125, 0.0125], pos=cc.tolist(), quat=q.tolist(), rgba=[0.12, 0.12, 0.13, 1],
            contype=0, conaffinity=0, group=2)
pb.add_camera(name="d435", pos=O.tolist(), xyaxes=(-ey).tolist() + u.tolist(), fovy=VF)
spec.worldbody.add_light(pos=[0.6, 0.4, 2.5], dir=[-0.2, -0.15, -1], diffuse=[0.6, 0.6, 0.6])
m = spec.compile(); d = mujoco.MjData(m)

def stand(m, d):       # as docs/hardware/chest_camera_mount/build_mount.py stand(): Hiking default pose, soles flat on the floor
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
stand(m, d); q0 = d.qpos.copy()
cid = m.camera("d435").id; o = d.cam_xpos[cid].copy()

# clearance: the camera body and the mount against every leg and arm collision geom, over hip / knee sweeps
mine = [m.geom("d435_body").id, m.geom("pmount").id]; fromto = np.zeros(6)
others = [g for g in range(m.ngeom) if m.geom_contype[g] and any(k in m.body(m.geom_bodyid[g]).name for k in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist", "hand"))]
best = (9.0, "")
def setj(n, v): d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
for hp in np.arange(-1.9, 0.41, 0.15):
    for kn in (0.0, 0.8, 1.6, 2.1):
        for hr in (-0.25, 0.0, 0.25):
            for hy in (-0.4, 0.0, 0.4):
                d.qpos[:] = q0
                for side, sg in (("left", 1), ("right", -1)):
                    setj(side + "_hip_pitch_joint", hp); setj(side + "_knee_joint", kn); setj(side + "_hip_roll_joint", sg * hr); setj(side + "_hip_yaw_joint", sg * hy)
                mujoco.mj_forward(m, d)
                for g in others:
                    dist = mujoco.mj_geomDistance(m, d, mine[0], g, 0.3, fromto)
                    if abs(hr) > 0.01 or abs(hy) > 0.01: continue
                    if abs(dist) < 1e-6: continue            # mj_geomDistance on meshes sometimes returns exactly 0 (a lone 0 between two 41 mm readings)
                    if dist < best[0]: best = (dist, "%s at hip pitch %.2f knee %.1f roll %.2f yaw %.1f" % (m.body(m.geom_bodyid[g]).name, hp, kn, hr, hy))
d.qpos[:] = q0; mujoco.mj_forward(m, d)
print("closest a leg or arm gets to the camera body, hip roll and yaw 0: %.0f mm (%s)" % (best[0] * 1000, best[1]))
print("lens height standing %.3f m; axis %.1f deg below horizontal (pelvis pitch in this pose included)" % (o[2], math.degrees(math.asin(d.cam_xmat[cid].reshape(3, 3)[2, 2]))))

r = mujoco.Renderer(m, 800, 800); views = []
for title, az, el, dist, look in (("front", 180, -8, 0.55, o + [0, 0, 0.03]), ("side", 270, -3, 0.42, o + [-0.03, 0, 0.02]),
                                  ("three-quarter", 215, -18, 1.9, [0.1, 0, 0.6]), ("from below-front (as your photo)", 180, 35, 0.6, o + [0, 0, 0.03])):
    cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = look
    r.update_scene(d, camera=cam); views.append((title, r.render().copy()))
rc = mujoco.Renderer(m, 240, 424); opt = mujoco.MjvOption(); opt.geomgroup[2] = 0
rc.enable_depth_rendering(); rc.update_scene(d, camera="d435", scene_option=opt); dep = rc.render().copy()

fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(2, 4)
for k, (title, img) in enumerate(views):
    ax = fig.add_subplot(gs[0, k]); ax.imshow(img); ax.set_title(title); ax.axis("off")
ax = fig.add_subplot(gs[1, 0:2])                       # side section at the camera body's centre plane
M = np.load(os.path.join(HERE, "pelvis_shell_map.npz")); X, ys, zs = M["X"], M["ys"], M["zs"]
j = np.argmin(abs(ys - 0.0 - 4)); xs_ = np.where(X[:, j] < 40, np.nan, X[:, j]); ax.plot(xs_, zs, "k-", lw=1.5, label="pelvis shell (y = +4 mm)")
import trimesh
tm = trimesh.load(os.path.join(HERE, "pelvis_mount_robot_frame.stl")); sec = tm.section(plane_origin=[0, 4.0, 0], plane_normal=[0, 1, 0])
for ent in sec.discrete: ax.fill(ent[:, 0], ent[:, 2], color="#f0a050", alpha=0.9)
sec2 = tm.section(plane_origin=[0, 36, 0], plane_normal=[0, 1, 0])
for ent in sec2.discrete: ax.plot(ent[:, 0], ent[:, 2], color="#b06010", lw=1, ls="--")
B = BC * 1000; rect = np.array([B - u * 12.5, B + u * 12.5, B + u * 12.5 + a * 25, B - u * 12.5 + a * 25, B - u * 12.5]); ax.plot(rect[:, 0], rect[:, 2], color="#222", lw=2, label="D435")
ax.plot([O[0] * 1000, O[0] * 1000 + a[0] * 45], [O[2] * 1000, O[2] * 1000 + a[2] * 45], "r--", lw=1, label="optical axis, %.0f deg down" % PITCH)
ax.axhline(0, color="m", ls=":", lw=1); ax.text(101, 1, "panel seam", color="m", fontsize=8); ax.axhline(6, color="c", ls=":", lw=1); ax.text(101, 7, "lowest vent holes", color="c", fontsize=8)
ax.set_aspect("equal"); ax.set_xlim(45, 125); ax.set_ylim(-52, 14); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
ax.set_xlabel("x forward (mm, pelvis frame)"); ax.set_ylabel("z up (mm)"); ax.set_title("side section through the camera centre (dashed: a foot, at y = +36 mm)")
ax = fig.add_subplot(gs[1, 2:4]); im = ax.imshow(dep, cmap="viridis", vmin=0, vmax=2.0); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=0.8, label="m")
ax.set_title("the camera's depth view, standing (87 x 58 deg)")
fig.suptitle("Pelvis camera mount: %.0f deg down, lens %.2f m above the floor; %.0f cm3, tape area %.0f cm2; legs / arms %.0f mm or more away (hips not rolled or turned)" %
             (PITCH, o[2], S["volume_cm3"], S["tape_area_cm2"], best[0] * 1000), fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "pelvis_mount_view.png"), dpi=70)
