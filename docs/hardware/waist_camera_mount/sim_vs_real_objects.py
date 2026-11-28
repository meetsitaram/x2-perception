"""The real waist-camera captures with the box and the paver, rebuilt in the simulator (user, 2026-11-27: "place them the same way
in sim, and show me how those views look compared to real depth views").

    python sim_vs_real_objects.py   -> ~/x2_waist_captures/sim_vs_real_objects.png, numbers on stdout

Per capture: the X2 in the captured pose (joint angles + torso IMU; pelvis from the IMU through the waist joints, yaw removed,
lowest sole on z = 0: deploy/hiking/tools/compare_mount.sim_view), the object as a box of its true size at the place the real
depth measured it (floor frame of the camera: forward = optical axis on the floor, left, from under the lens), the waist camera
(waist_mount_summary.json) ray-cast through pixel centres at 480 x 270 and at the student's 80 x 45 (87 x 58 deg). The real depth
is sampled at the same pixel centres. Shown: real, sim, real - sim (m).
"""
import json, math, os, sys
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "deploy", "hiking")); sys.path.insert(0, os.path.join(REPO, "deploy", "hiking", "tools"))
from hiking_deploy import core  # noqa: E402
import compare_mount as C  # noqa: E402

CAP = os.path.expanduser("~/x2_waist_captures")
S = json.load(open(os.path.join(HERE, "waist_mount_summary.json")))
CAM_POS = np.array(S["depth_origin_waist_yaw_mm"]) / 1000
PITCH_OFF = float(os.environ.get("PITCH_OFF", "0"))           # deg, + = further down: the measured mount offset (-2.0 on 27 Nov)
TILT = math.radians(S["pitch_deg"] + PITCH_OFF)
HF, VF = 87.0, 58.0
# objects measured in the real depth (docs/FINDINGS.md 2026-11-27), true sizes from the user: (centre forward, centre left,
# size along forward, size sideways, height) in metres, floor frame of the camera
CASES = [("box on its edge (18.4 x 6.35 x 18.4 cm)", "box_1127_162858", "depth848x480.raw", (0.03 + 0.092, -0.150, 0.184, 0.0635, 0.184)),
         ("paver flat (30 x 9.5 x 7.75 cm)", "block2_1127_163651", "depth848x480_x10.raw", (0.217 + 0.0475, 0.015, 0.095, 0.30, 0.0775))]


def rays(W, H):
    fx, fy = W / 2 / math.tan(math.radians(HF / 2)), H / 2 / math.tan(math.radians(VF / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    r = np.stack([np.ones_like(u), -(u - W / 2) / fx, -(v - H / 2) / fy], -1).reshape(-1, 3)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def real_at(z, W, H):
    iu = ((np.arange(W) + 0.5) * z.shape[1] / W).astype(int); iv = ((np.arange(H) + 0.5) * z.shape[0] / H).astype(int)
    return z[iv][:, iu]


def scene_with(obj, state):
    sc = os.path.join(REPO, "deploy", "hiking", "sim", "scenes", "flat", "scene.xml")
    # first pass: the robot in the captured pose, to place the object relative to the camera
    v = C.sim_view(sc, os.path.expanduser("~/x2_waist_captures/card_waist"), state)
    spec = mujoco.MjSpec.from_file(sc)
    m0 = spec.compile(); d0 = mujoco.MjData(m0)
    return sc, v


def pose_robot(m, d, state):
    q = state["q"]
    R_t = C.quat_xyzw_to_mat(*state["imu"]["xyzw"])
    R_p, _ = core.pelvis_from_torso(R_t, np.zeros(3), [q[n] for n in core.WAIST], np.zeros(3))
    yaw = math.atan2(R_p[1, 0], R_p[0, 0]); c, s = math.cos(-yaw), math.sin(-yaw)
    R_p = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R_p
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R_p.ravel()); d.qpos[3:7] = quat
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name in q:
            d.qpos[m.jnt_qposadr[j]] = q[m.joint(j).name]
    soles = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link") and m.geom_contype[g]
             and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    d.qpos[:3] = 0.0; mujoco.mj_kinematics(m, d)
    d.qpos[2] = -min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in soles); mujoco.mj_kinematics(m, d)


def cam_pose(m, d):
    b = m.body("waist_yaw_link").id; Rb = d.xmat[b].reshape(3, 3)
    Rc = Rb @ np.array([[math.cos(TILT), 0, math.sin(TILT)], [0, 1, 0], [-math.sin(TILT), 0, math.cos(TILT)]])
    return d.xpos[b] + Rb @ CAM_POS, Rc


def cast(m, d, p, R, W, H):
    r = rays(W, H); dirs = np.ascontiguousarray(r @ R.T); n = len(dirs)
    gid, dist = np.zeros(n, np.int32), np.zeros(n); gg = np.zeros(6, np.uint8); gg[[1, 2, 4]] = 1
    mujoco.mj_multiRay(m, d, p, dirs.ravel(), gg, 1, -1, gid, dist, None, n, 6.0)
    return np.where(gid >= 0, dist * r[:, 0], 0.0).reshape(H, W)


sc = os.path.join(REPO, "deploy", "hiking", "sim", "scenes", "flat", "scene.xml")
fig, axs = plt.subplots(2 * len(CASES), 3, figsize=(17, 6.2 * len(CASES)))
for k, (title, cap, dfile, (cx, cy, lx, ly, hz)) in enumerate(CASES):
    sf = os.path.join(CAP, cap, "x2_state.json")
    if not os.path.exists(sf):                       # the paver-alone capture has no state: the one taken minutes before (robot unmoved)
        sf = os.path.join(CAP, "block_1127_163318", "x2_state.json")
    state = json.load(open(sf))
    # robot alone: where is the camera, which way is "forward on the floor"
    spec = mujoco.MjSpec.from_file(sc); m = spec.compile(); d = mujoco.MjData(m); pose_robot(m, d, state); p, R = cam_pose(m, d)
    f = R[:, 0].copy(); f[2] = 0; f /= np.linalg.norm(f); l = np.array([-f[1], f[0], 0.0])
    c_world = np.array([p[0], p[1], 0.0]) + cx * f + cy * l
    spec = mujoco.MjSpec.from_file(sc)
    yaw = math.atan2(f[1], f[0])
    spec.worldbody.add_geom(name="obj", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, ly / 2, hz / 2], pos=[c_world[0], c_world[1], hz / 2],
                            quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], group=4, rgba=[0.8, 0.6, 0.3, 1])
    m = spec.compile(); d = mujoco.MjData(m); pose_robot(m, d, state); p, R = cam_pose(m, d)
    z = np.fromfile(os.path.join(CAP, cap, dfile), np.uint16)
    z = z.reshape(-1, 480, 848).astype(float); z[z == 0] = np.nan; z = np.nan_to_num(np.nanmedian(z, 0)) / 1000.0
    for row, (W, H) in enumerate(((480, 270), (80, 45))):
        sim = cast(m, d, p, R, W, H); real = real_at(z, W, H)
        both = (sim > 0) & (real > 0)
        diff = np.where(both, real - sim, np.nan)
        objpix = both & (sim < np.percentile(sim[sim > 0], 30))
        print("%s, %d x %d: camera %.3f m up; real - sim over all pixels: median %+.1f mm, 90 %% within %.1f mm; valid real %.0f %%, sim %.0f %%"
              % (title, W, H, p[2], 1000 * np.nanmedian(diff), 1000 * np.nanpercentile(np.abs(diff), 90), 100 * (real > 0).mean(), 100 * (sim > 0).mean()))
        r_ = 2 * k + row
        for ax, img, t, cm, lim in ((axs[r_, 0], real, "real", "turbo", (0.2, 1.6)), (axs[r_, 1], sim, "sim (same pose and object)", "turbo", (0.2, 1.6)),
                                    (axs[r_, 2], diff, "real - sim (m)", "coolwarm", (-0.08, 0.08))):
            im = ax.imshow(np.where(img != 0, img, np.nan) if cm == "turbo" else img, cmap=cm, vmin=lim[0], vmax=lim[1], interpolation="nearest")
            ax.set_title("%s | %s | %d x %d" % (title, t, W, H), fontsize=9); ax.axis("off"); ax.set_facecolor("k"); plt.colorbar(im, ax=ax, fraction=0.03)
fig.suptitle("Waist D435: the real captures vs the same scene in the simulator (robot in the captured pose, objects at the measured places)", fontsize=12)
plt.tight_layout(); out = os.path.join(CAP, "sim_vs_real_objects%s.png" % ("" if PITCH_OFF == 0 else "_pitch%+.1f" % PITCH_OFF)); plt.savefig(out, dpi=80); print(out)
