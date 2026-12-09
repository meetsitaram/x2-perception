"""Waist camera pitch / roll from a standing capture (2026-12-08 calib): floor-plane method. Standing frames (joints still), real depth
back-projected with cam_T (IMU on the pelvis + waist joints, ACP waist model 65 deg down + offset) for offsets pitch -6..+10, roll -4..+4;
floor pixels = farther than 0.85 m (no legs); plane z = a x + b y + c fitted; best offset = smallest tilt (|a|, |b|). Also prints the
plane height and residual."""
import glob, math, os, sys, numpy as np
REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"; sys.path.insert(0, REPO + "/deploy/acp")
os.environ["X2P_CAM_MOUNT"] = "waist"
from acp_deploy import core
C = os.path.expanduser("~/acp_robot_logs/20261208_calib"); BB = C + "/run_20261209_015327"
fr, ft = [], []
for f in sorted(glob.glob(C + "/walk_t0006508.9/depth_*.npz")):
    z = np.load(f); fr.append(z["d"]); ft.append(z["t"])
fr = np.concatenate(fr).astype(np.float32) / 1000.0; ft = np.concatenate(ft)
def csv(f, t0, t1):
    rows = []
    with open(f) as fh:
        h = fh.readline().strip().split(",")
        for line in fh:
            t = float(line[:line.index(",")])
            if t < t0: continue
            if t > t1: break
            rows.append([float(v) for v in line.split(",")])
    return h, np.array(rows)
ih, I = csv(BB + "/imu.csv", ft[0] - 1, ft[-1] + 1); jh, J = csv(BB + "/joint_pos.csv", ft[0] - 1, ft[-1] + 1); jh = jh[1:]
iw = [jh.index(n) for n in ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")]
legs = [jh.index(n) for n in jh if any(k in n for k in ("hip", "knee", "ankle"))]
# standing: frames whose leg joints move < 0.01 rad over +-0.25 s
jt = J[:, 0]; JQ = J[:, 1:]
def still(t):
    m = (jt > t - 0.25) & (jt < t + 0.25); return m.sum() > 5 and np.ptp(JQ[m][:, legs], 0).max() < 0.01
st = np.array([still(t) for t in ft]); idx = np.where(st)[0]
print("frames %d, standing %d (t %.1f-%.1f)" % (len(ft), len(idx), ft[idx[0]] - ft[0] if len(idx) else -1, ft[idx[-1]] - ft[0] if len(idx) else -1))
def R_of(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
W, H = 80, 45; fx, fy = W / 2 / math.tan(math.radians(87 / 2)), H / 2 / math.tan(math.radians(58 / 2))
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
r = np.stack([np.ones_like(u), -(u - W / 2) / fx, -(v - H / 2) / fy], -1).reshape(-1, 3)   # z-depth ray: point = depth * r
sel = idx[:: max(1, len(idx) // 40)]
poses = []
for k in sel:
    i = np.argmin(np.abs(I[:, 0] - ft[k])); j = np.argmin(np.abs(jt - ft[k])); poses.append((R_of(I[i, 1:5]), JQ[j, iw], fr[k]))
best = None; table = {}
for p in np.arange(-6, 10.01, 0.5):
    for ro in np.arange(-4, 4.01, 0.5):
        A_, B_ = [], []
        for Rp, qw, img in poses:
            c = core.cam_T(Rp, qw, p, ro); Rc, pc = c[:9].reshape(3, 3), c[9:]
            dz = img.ravel(); m = dz > 0.85
            pts = (dz[m, None] * r[m]) @ Rc.T + pc
            A_.append(np.c_[pts[:, 0], pts[:, 1], np.ones(m.sum())]); B_.append(pts[:, 2])
        A_ = np.concatenate(A_); B_ = np.concatenate(B_); coef, *_ = np.linalg.lstsq(A_, B_, rcond=None)
        res = np.sqrt(np.mean((A_ @ coef - B_) ** 2)); tilt = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
        table[(round(p, 1), round(ro, 1))] = (tilt, coef, res)
        if best is None or tilt < best[0]: best = (tilt, p, ro, coef, res)
t2 = table[(-2.0, 0.0)]
print("floor plane at the bundle offset (-2.0 / 0.0): tilt %.2f deg (slope x %.3f, y %.3f), floor z %.3f m, rms %.1f cm" % (t2[0], t2[1][0], t2[1][1], t2[1][2], 100 * t2[2]))
print("best: pitch %+.1f roll %+.1f deg: tilt %.2f deg (slope x %.3f, y %.3f), floor z %.3f m, rms %.1f cm" % (best[1], best[2], best[0], best[3][0], best[3][1], best[3][2], 100 * best[4]))
np.savez(os.path.expanduser("~/acp_local/student_S/realdepth/calib_floor.npz"), sel=sel, best=np.array([best[1], best[2]]), floor_z=best[3][2])
