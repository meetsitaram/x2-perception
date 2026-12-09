"""(2nd version: floor height refitted at every offset, fair to -2.) Waist camera pitch / roll, leg-mask method: the robot posed from joint_pos + IMU (pelvis) at standing frames, its visual meshes (group 1)
ray-cast from the camera at each offset plus a floor plane (height from floorfit.py); mask = pixels < 0.85 m whose back-projected point is
2-15 cm above the floor (feet / lower shins), same rule on real and sim depth at the same offset. IoU summed over frames."""
import glob, math, os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import floorfit as F            # runs the floor fit (prints) and gives frames, poses, rays, helpers
core = F.core
M = mujoco.MjModel.from_xml_path(os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")); D = mujoco.MjData(M)
qadr = {M.joint(i).name: M.jnt_qposadr[i] for i in range(M.njnt)}
fz = float(np.load(os.path.expanduser("~/acp_local/student_S/realdepth/calib_floor.npz"))["floor_z"])
frames = F.sel[:: max(1, len(F.sel) // 8)]
geomgroup = np.array([0, 1, 0, 0, 0, 0], np.uint8)
def pose_robot(k):
    i = np.argmin(np.abs(F.I[:, 0] - F.ft[k])); j = np.argmin(np.abs(F.jt - F.ft[k])); Rp = F.R_of(F.I[i, 1:5]); qw = F.JQ[j, F.iw]
    h = math.atan2(Rp[1, 0], Rp[0, 0]); ch, sh = math.cos(h), math.sin(h); Rh = np.array([[ch, sh, 0], [-sh, ch, 0], [0, 0, 1]]); Rhp = Rh @ Rp
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rhp.ravel()); D.qpos[:] = 0; D.qpos[3:7] = q
    for n, a in zip(F.jh, F.JQ[j]):
        if n in qadr: D.qpos[qadr[n]] = a
    mujoco.mj_kinematics(M, D); return Rp, qw
def masks(depth, Rc, pc, fl):
    dz = depth.ravel(); pts = (dz[:, None] * F.r) @ Rc.T + pc; hgt = pts[:, 2] - fl
    return ((dz > 0) & (dz < 0.85) & (hgt > 0.02) & (hgt < 0.15)).reshape(F.H, F.W)
res = {}; keep = {}
for k in frames:
    Rp, qw = pose_robot(k)
    for p in np.arange(-6, 10.01, 1.0):
        for ro in np.arange(-4, 4.01, 1.0):
            c = core.cam_T(Rp, qw, p, ro); Rc, pc = c[:9].reshape(3, 3), c[9:]
            dirs = F.r @ Rc.T; nrm = np.linalg.norm(dirs, axis=1); un = dirs / nrm[:, None]
            dist = np.full(len(un), -1.0); gid = np.zeros(len(un), np.int32)
            mujoco.mj_multiRay(M, D, pc.astype(float), un.ravel().astype(float), geomgroup, 1, -1, gid, dist, None, len(un), 10.0)
            zr = np.where(dist > 0, dist / nrm, np.inf)                                  # z-depth of the robot hit
            rz = F.fr[k].ravel(); far = rz > 0.85                                        # floor refit at this offset (plane z = a x + b y + c)
            P3 = (rz[far, None] * F.r[far]) @ Rc.T + pc; cf = np.linalg.lstsq(np.c_[P3[:, :2], np.ones(len(P3))], P3[:, 2], rcond=None)[0]
            fl = float(np.median(P3[:, 2]))
            tf = np.where(dirs[:, 2] < -1e-6, (fl - pc[2]) / dirs[:, 2], np.inf)         # sim floor at that height
            sim = np.minimum(zr, tf); sim[~np.isfinite(sim)] = 0
            ms = masks(sim.reshape(F.H, F.W), Rc, pc, fl); mr = masks(F.fr[k], Rc, pc, fl)
            a = res.setdefault((p, ro), [0, 0]); a[0] += (ms & mr).sum(); a[1] += (ms | mr).sum()
            if (p, ro) in ((-2.0, 0.0),) or k == frames[0]: keep[(k, p, ro)] = (mr, ms)
iou = {k: v[0] / max(v[1], 1) for k, v in res.items()}; b = max(iou, key=iou.get)
print("leg-mask IoU at the bundle offset (-2 / 0): %.3f; best pitch %+.0f roll %+.0f: IoU %.3f (%d frames)" % (iou[(-2.0, 0.0)], b[0], b[1], iou[b], len(frames)))
print("IoU by pitch (roll at best): " + " ".join("%+.0f:%.2f" % (p, iou[(p, b[1])]) for p in np.arange(-6, 10.01, 1.0)))
print("IoU by roll (pitch at best): " + " ".join("%+.0f:%.2f" % (r_, iou[(b[0], r_)]) for r_ in np.arange(-4, 4.01, 1.0)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
k0 = frames[0]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
ax[0].imshow(np.where(F.fr[k0] > 0, F.fr[k0], np.nan), cmap="viridis", vmin=0.2, vmax=2.5); ax[0].set_title("real depth, standing frame"); ax[0].axis("off")
for a, (p, ro), ttl in ((ax[1], (-2.0, 0.0), "bundle -2 / 0"), (ax[2], b, "best %+.0f / %+.0f" % b)):
    mr, ms = keep[(k0, p, ro)]
    rgb = np.zeros((F.H, F.W, 3)); rgb[mr, 0] = 1; rgb[ms, 1] = 1
    a.imshow(rgb); a.set_title("%s: real mask red, sim green, overlap yellow (IoU all frames %.2f)" % (ttl, iou[(p, ro)]), fontsize=8); a.axis("off")
out = os.path.expanduser("~/acp_local/student_S/realdepth/calib_legs.png"); fig.savefig(out, dpi=110, bbox_inches="tight"); print(out)
