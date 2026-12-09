"""Real depth vs the depth a flat floor would give at the same camera pose (cam_T from the recorded IMU + waist joints at -2 deg, floor at
the logged map's median height). Per image row: median (real - flat-floor) over valid real pixels that are not the robot's legs
(real > 0.7 x flat). A far-field bias shows as rising ground ahead in the student's map."""
import glob, math, os, sys, numpy as np
REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
sys.path.insert(0, REPO + "/deploy/acp"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acp_deploy import core
import load
PITCH = float(sys.argv[1]) if len(sys.argv) > 1 else -2.0
O = os.path.expanduser("~/acp_local/student_S/realdepth"); z = np.load(O + "/bb_cache.npz"); it, IQ, jt, JQ = z["it"], z["IQ"], z["jt"], z["JQ"]; jh = list(z["jh"])
iw = [jh.index(n) for n in ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")]
D = os.path.expanduser("~/acp_robot_logs/20261208_S4_38000/video/run_20261209_015317/walk_t0001094.7")
fr, ft = [], []
for f in sorted(glob.glob(D + "/depth_*.npz")):
    q = np.load(f); fr.append(q["d"]); ft.append(q["t"])
fr = np.concatenate(fr).astype(np.float32) / 1000.0; ft = np.concatenate(ft)
d = load.load(); pt = d["t"]; P = d["plan"]; walk = np.linalg.norm(d["goal"][:, :2], axis=1) > 0.5
W, H, HF, VF = 80, 45, 87.0, 58.0
fx, fy = W / 2 / math.tan(math.radians(HF / 2)), H / 2 / math.tan(math.radians(VF / 2))
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
r = np.stack([np.ones_like(u), -(u - W / 2) / fx, -(v - H / 2) / fy], -1).reshape(-1, 3); xcos = 1 / np.linalg.norm(r, axis=1); rn = r * xcos[:, None]
def R_of(q):
    w, x, y, zz = q
    return np.array([[1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)], [2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)], [2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)]])
res, rel = [], []
for k in range(0, len(ft), 3):
    t = ft[k]; p = min(np.searchsorted(pt, t), len(pt) - 1)
    if not walk[p]: continue
    i = min(np.searchsorted(it, t), len(it) - 1); j = min(np.searchsorted(jt, t), len(jt) - 1)
    c = core.cam_T(R_of(IQ[i]), JQ[j, iw], PITCH, 0.0); Rc, pc = c[:9].reshape(3, 3), c[9:]
    f = np.median(P[p]); dirs = rn @ Rc.T; tt = (f - pc[2]) / dirs[:, 2]
    flat = np.where((dirs[:, 2] < -1e-3) & (tt > 0), tt * xcos, np.nan).reshape(H, W); flat[flat > 6] = np.nan
    real = fr[k]; ok = (real > 0) & np.isfinite(flat) & (real > 0.7 * flat)
    res.append(np.where(ok, real - flat, np.nan)); rel.append(np.where(ok, real / flat, np.nan))
res = np.array(res); rel = np.array(rel)
print("walking frames used %d" % len(res))
print("row : median real-flat (cm), median real/flat, flat-floor depth (m, last frame)")
for row in range(0, 45, 4):
    print("%2d : %+6.1f  %.3f" % (row, 100 * np.nanmedian(res[:, row]), np.nanmedian(rel[:, row])))
np.savez(O + "/floor_fit.npz", res_rows=np.nanmedian(res, (0, 2)), rel_rows=np.nanmedian(rel, (0, 2)))
