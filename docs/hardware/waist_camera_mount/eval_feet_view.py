"""How much of the feet and of the floor beside them the waist cam sees, by tilt (user, 2026-11-27: "Can it be tilted a bit down
to get some view near the feet and not just the toe tip?").

    X2_ASSETS=<dir with mjcf/ and urdf/> MUJOCO_GL=egl python eval_feet_view.py      # prints the table, writes feet_view.png

Per tilt and pose: share of each foot's upper surface in the picture and not hidden by the robot (points of the ankle_roll_link
mesh that face up); the nearest floor seen on the centre line and on each foot's line (x in the pelvis frame; the toe tip is at
about +0.15 m, the heel at -0.07 m); how far ahead the view reaches on the centre line; share of the picture taken by the robot."""
import os, sys, math
import numpy as np
import mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ.get("X2_ASSETS", "assets/robot")
src = open(os.path.join(HERE, "..", "chest_camera_mount", "build_mount.py")).read()
ns = {"np": np}; exec(src[src.index("def stand(m, d):"):src.index("def body_points")], ns); stand = ns["stand"]
HF, VF = 87.0, 58.0; O = (0.0947, 0.0175, 0.0180); TILTS = (60, 65, 70, 75, 80)
spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
for p in TILTS:
    t = math.radians(p); spec.body("waist_yaw_link").add_camera(name="c%d" % p, pos=list(O), xyaxes=[0, -1, 0, math.sin(t), 0, math.cos(t)], fovy=VF)
spec.worldbody.add_geom(name="study_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m); stand(m, d); q0 = d.qpos.copy()
POSES = [("standing", {}), ("mid-swing (left leg)", {"left_hip_pitch_joint": -0.55, "left_knee_joint": 0.95, "left_ankle_pitch_joint": -0.3}),
         ("stepping up 20 cm (left)", {"left_hip_pitch_joint": -1.15, "left_knee_joint": 1.45, "left_ankle_pitch_joint": -0.3})]
th, tv = math.tan(math.radians(HF / 2)), math.tan(math.radians(VF / 2)); gid = np.zeros(1, np.int32)


def foot_pts(side):
    b = m.body(side + "_ankle_roll_link").id
    g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1)
    mid = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]; Nn = m.mesh_normal[m.mesh_normaladr[mid]:m.mesh_normaladr[mid] + m.mesh_normalnum[mid]]
    Rg = d.geom_xmat[g].reshape(3, 3); P = d.geom_xpos[g] + V @ Rg.T
    up = (Nn @ Rg.T)[:, 2] > 0.3 if len(Nn) == len(V) else P[:, 2] > np.median(P[:, 2])
    return P[up][::max(1, up.sum() // 400)], b


def seen(cid, P, own=None):
    o = d.cam_xpos[cid]; R = d.cam_xmat[cid].reshape(3, 3); v = (P - o) @ R; zc = -v[2]
    if zc < 0.02 or abs(v[0] / zc) > th or abs(v[1] / zc) > tv: return False
    ray = P - o; dist = np.linalg.norm(ray); hit = mujoco.mj_ray(m, d, o, ray / dist, None, 1, -1, gid)
    return not (0 <= hit < dist - 0.012 and m.geom_bodyid[gid[0]] != 0 and m.geom_bodyid[gid[0]] != own)


rd = mujoco.Renderer(m, 180, 320); rd.enable_segmentation_rendering(); rc = mujoco.Renderer(m, 270, 480)
fig, ax = plt.subplots(len(POSES), len(TILTS), figsize=(3.6 * len(TILTS), 2.3 * len(POSES)))
print("%-26s %5s %10s %10s %12s %12s %12s %10s %9s" % ("pose", "tilt", "L foot", "R foot", "floor centre", "floor L line", "floor R line", "reach", "own body"))
for pi, (pn, js) in enumerate(POSES):
    d.qpos[:] = q0
    for k, v in js.items(): d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
    mujoco.mj_forward(m, d); pel = d.xpos[m.body("pelvis").id]
    feet = {s: foot_pts(s) for s in ("left", "right")}
    for ti, p in enumerate(TILTS):
        cid = m.camera("c%d" % p).id
        fs = {s: np.mean([seen(cid, q, own=b) for q in P]) for s, (P, b) in feet.items()}
        near = {}
        for nm, y in (("c", 0.0), ("l", 0.10), ("r", -0.10)):
            xs = [x for x in np.arange(-0.3, 2.5, 0.01) if seen(cid, np.array([pel[0] + x, pel[1] + y, 0.0]))]
            near[nm] = (min(xs), max(xs)) if xs else (float("nan"), float("nan"))
        rd.update_scene(d, camera="c%d" % p); seg = rd.render()[:, :, 0]
        own = np.mean([(m.geom_bodyid[g] != 0) if g >= 0 else False for g in seg.ravel()])
        print("%-26s %5d %9.0f%% %9.0f%% %11.2fm %11.2fm %11.2fm %9.2fm %8.0f%%" % (pn, p, 100 * fs["left"], 100 * fs["right"], near["c"][0], near["l"][0], near["r"][0], near["c"][1], 100 * own))
        rc.update_scene(d, camera="c%d" % p); a_ = ax[pi, ti]; a_.imshow(rc.render()); a_.axis("off")
        a_.set_title("%s, %d deg\nfeet seen %.0f%% / %.0f%%, reach %.1f m" % (pn, p, 100 * fs["left"], 100 * fs["right"], near["c"][1]), fontsize=8)
fig.suptitle("What the waist cam sees (colour picture from the depth camera's place) by tilt below horizontal", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "feet_view.png"), dpi=80)
P, _ = foot_pts("left"); d.qpos[:] = q0; mujoco.mj_forward(m, d); P, _ = foot_pts("left"); pel = d.xpos[m.body("pelvis").id]
print("standing: left foot spans x %.2f .. %.2f m in the pelvis frame; lens at x %.2f" % (P[:, 0].min() - pel[0], P[:, 0].max() - pel[0], d.cam_xpos[m.camera("c60").id][0] - pel[0]))
