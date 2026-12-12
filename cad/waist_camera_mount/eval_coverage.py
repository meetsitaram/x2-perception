"""Coverage and depth resolution of the waist-ring depth camera vs the chest camera and the pelvis-front position, on what ACP actually reads:
planner scan 17 x 11 (x -0.8..0.8, y +-0.5 m, 0.1 m) and tracker scan 9 x 7 (x -0.2..0.6, y +-0.3 m), heading frame at the pelvis.
Only the points ahead (x >= 0) are judged: the ones behind come from the student's memory with either camera."""
import os, sys, math
import numpy as np
import mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

A = os.environ.get("X2_ASSETS", "assets/robot")
MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chest_camera_mount")
src = open(os.path.join(MD, "build_mount.py")).read()
ns = {"np": np}; exec(src[src.index("def stand(m, d):"):src.index("def body_points")], ns); stand = ns["stand"]
HF, VF = 87.0, 58.0
SW, SH = 80, 45                                    # the student's input image
FX_NATIVE, BASE, SUBPX = 848 / 2 / math.tan(math.radians(HF / 2)), 0.050, 0.08   # D435 at 848 x 480: depth RMS = z^2 * subpx / (f * B)
PELVIS_O = (0.0913, 0.0175, -0.0288)
WAIST_O = (0.0947, 0.0175, 0.0180)                 # waist_yaw_link frame (waist_mount_summary.json)
CAMS = [("chest 61.6", "torso_link", (0.131, 0.0, 0.259), 61.6), ("pelvis front 60", "pelvis", PELVIS_O, 60.0),
        ("waist ring 75", "waist_yaw_link", WAIST_O, 75.0), ("waist ring 60", "waist_yaw_link", WAIST_O, 60.0), ("waist ring 70", "waist_yaw_link", WAIST_O, 70.0)]

def build(box):
    spec = mujoco.MjSpec.from_file(os.path.join(A, "mjcf", "x2_ultra.xml")); spec.meshdir = os.path.join(A, "urdf", "x2_ultra", "meshes")
    for i, (nm, body, pos, pit) in enumerate(CAMS):
        t = math.radians(pit)
        spec.body(body).add_camera(name="c%d" % i, pos=list(pos), xyaxes=[0, -1, 0, math.sin(t), 0, math.cos(t)], fovy=VF)
    if box:      # a 35 x 30 x 25 cm box carried in front of the belly / chest
        spec.body("torso_link").add_geom(name="carried", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.125, 0.175, 0.15], pos=[0.26, 0, 0.13],
                                         rgba=[0.7, 0.5, 0.3, 1], contype=0, conaffinity=0)
    spec.worldbody.add_geom(name="study_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], contype=0, conaffinity=0)
    m = spec.compile(); d = mujoco.MjData(m); stand(m, d); return m, d

def grid(nx, ny, x0):
    xs = x0 + 0.1 * np.arange(nx); ys = 0.1 * (np.arange(ny) - (ny - 1) / 2)
    gx, gy = np.meshgrid(xs, ys, indexing="ij"); return np.stack((gx.ravel(), gy.ravel()), 1)
PLAN, TRACK = grid(17, 11, -0.8), grid(9, 7, -0.2)
POSES = [("standing", {}, False),
         ("mid-swing", {"left_hip_pitch_joint": -0.55, "left_knee_joint": 0.95, "left_ankle_pitch_joint": -0.3}, False),
         ("stepping up 20 cm", {"left_hip_pitch_joint": -1.15, "left_knee_joint": 1.45, "left_ankle_pitch_joint": -0.3}, False),
         ("waist turned 20 deg", {"waist_yaw_joint": 0.35}, False),
         ("standing, carrying a box", {"left_shoulder_pitch_joint": -0.9, "right_shoulder_pitch_joint": -0.9, "left_elbow_joint": -1.2, "right_elbow_joint": -1.2}, True)]

def judge(m, d, ci, pts):
    """per point: 0 = out of the image, 1 = hidden by the robot / the carried box, 2 = seen. Also depth z, height error, px per cell."""
    cid = m.camera("c%d" % ci).id; o = d.cam_xpos[cid].copy(); R = d.cam_xmat[cid].reshape(3, 3)
    pel = d.xpos[m.body("pelvis").id]; Rp = d.xmat[m.body("pelvis").id].reshape(3, 3); yaw = math.atan2(Rp[1, 0], Rp[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    th, tv = math.tan(math.radians(HF / 2)), math.tan(math.radians(VF / 2))
    out = np.zeros(len(pts), int); zd = np.full(len(pts), np.nan); herr = np.full(len(pts), np.nan); ppc = np.full(len(pts), np.nan)
    gid = np.zeros(1, np.int32)
    def pix(P):
        v = (P - o) @ R; zc = -v[2]
        return (v[0] / zc / th, v[1] / zc / tv, zc) if zc > 0.02 else (9, 9, zc)
    for k, (x, y) in enumerate(pts):
        P = np.array([pel[0] + c * x - s * y, pel[1] + s * x + c * y, 0.0])
        u, w, zc = pix(P)
        if abs(u) > 1 or abs(w) > 1: continue
        ray = P - o; dist = np.linalg.norm(ray); hit = mujoco.mj_ray(m, d, o, ray / dist, None, 1, -1, gid)
        if 0 <= hit < dist - 0.01 and m.geom_bodyid[gid[0]] != 0: out[k] = 1; continue
        out[k] = 2; zd[k] = zc
        sig = zc * zc * SUBPX / (FX_NATIVE * BASE)                       # RMS error of the z-depth
        herr[k] = sig * abs(ray[2] / dist) / (zc / dist)                 # its vertical part: the point slides along its ray
        u2, w2, _ = pix(P + np.array([c * 0.1, s * 0.1, 0])); u3, w3, _ = pix(P + np.array([-s * 0.1, c * 0.1, 0]))
        ppc[k] = abs(w2 - w) * SH / 2 * abs(u3 - u) * SW / 2             # student pixels (80 x 45) per 10 cm x 10 cm floor cell
    return out, zd, herr, ppc

fig, ax = plt.subplots(len(CAMS), len(POSES), figsize=(3.6 * len(POSES), 3.3 * len(CAMS)))
print("%-22s %-26s %9s %9s %8s %8s %8s" % ("camera", "pose", "plan seen", "trk seen", "z med", "h err", "px/cell"))
models = {False: build(False), True: build(True)}
for pi, (pn, js, box) in enumerate(POSES):
    m, d = models[box]; q0 = d.qpos.copy()
    for k, v in js.items(): d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
    mujoco.mj_forward(m, d)
    for ci, (nm, *_ ) in enumerate(CAMS):
        fp, ft = PLAN[:, 0] >= -1e-6, TRACK[:, 0] >= -1e-6
        op, zp, hp, pp = judge(m, d, ci, PLAN); ot, zt, ht, pt = judge(m, d, ci, TRACK)
        print("%-22s %-26s %8.0f%% %8.0f%% %7.2fm %6.1fmm %8.1f" % (nm, pn, 100 * (op[fp] == 2).mean(), 100 * (ot[ft] == 2).mean(),
              np.nanmedian(zt[ft]), 1000 * np.nanmedian(ht[ft]), np.nanmedian(pt[ft])))
        a_ = ax[ci, pi]; col = np.array(["#bdbdbd", "#d62728", "#2ca02c"])[op]
        a_.scatter(-PLAN[fp, 1], PLAN[fp, 0], c=col[fp], s=46, marker="s")
        a_.scatter(-TRACK[ft, 1], TRACK[ft, 0], facecolors="none", edgecolors="k", s=70, marker="s", linewidths=0.6)
        a_.set_xlim(-0.6, 0.6); a_.set_ylim(-0.08, 0.88); a_.set_aspect("equal"); a_.tick_params(labelsize=6)
        a_.set_title("%s | %s\nplanner %.0f%%, tracker %.0f%% seen" % (nm, pn, 100 * (op[fp] == 2).mean(), 100 * (ot[ft] == 2).mean()), fontsize=8)
    d.qpos[:] = q0; mujoco.mj_forward(m, d)
fig.suptitle("ACP scan points ahead of the pelvis (top view, forward up; m): green = seen, red = hidden by the robot's own body or a carried box, grey = outside the image. Black outline = tracker scan.", fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=80)

# depth error and sampling vs distance ahead, centre line, standing
m, d = models[False]
print("\ncentre line, standing: distance ahead of the pelvis -> z-depth (m), height error RMS (mm), student pixels per 10 cm cell")
line = np.stack((np.arange(0.2, 0.85, 0.1), np.zeros(7)), 1)
for cidx in (0, 1, 3):
    nm = CAMS[cidx][0]
    o_, z_, h_, p_ = judge(m, d, cidx, line)
    print("%-22s " % nm + "  ".join("%.1fm: %.2f/%.1f/%.1f" % (x, z, 1000 * h, p) if s == 2 else "%.1fm: -" % x for x, z, h, p, s in zip(line[:, 0], z_, h_, p_, o_)))
