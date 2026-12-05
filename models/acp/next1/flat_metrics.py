"""Flat-ground metrics of one deploy-sim walk with pad flat_check.txt (script times: walk vx 0.5 6-30 s, stand 30-33, wz +0.8 33-41,
stand 41-44, wz -0.8 44-52, stand 52-55, walk 55-66 with wz +0.8 59-61, stand 66-69). Segments are placed relative to the walk onset
(first time the pelvis speed passes 0.15 m/s = script 6 s).   python3 flat_metrics.py REC_DIR [SCENE_XML] -> json line
2026-11-30 late (next1 scoring; copied from ~/acp_robot_candidates/s4x4_025250/regcheck): + torso tilt (torso_link z axis from
vertical, deg; median / p95) in the walk and the two turns in place, from a forward-kinematics replay of SCENE_XML (if given)."""
import glob, json, sys
import numpy as np

d = sys.argv[1]
fs = sorted(glob.glob(d + "/sim_record_*.npz"))
t = np.concatenate([np.load(f)["t"] for f in fs]); q = np.concatenate([np.load(f)["qpos"] for f in fs])
cf = np.concatenate([np.load(f)["c_floor"] for f in fs])
o = np.argsort(t); t, q, cf = t[o], q[o], cf[o]
dt = np.median(np.diff(t)); xy = q[:, :2].astype(float); z = q[:, 2]
w, x, y, zz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
yaw = np.unwrap(np.arctan2(2 * (w * zz + x * y), 1 - 2 * (y * y + zz * zz)))
n1 = max(1, int(round(1.0 / dt)))
v = np.r_[np.zeros(n1), np.linalg.norm(xy[n1:] - xy[:-n1], axis=1)] / 1.0      # 1 s window speed
on = int(np.argmax(v > 0.15)); T0 = t[on] - 1.0          # v lags by the window: onset ~ 1 s earlier
def idx(s): return int(np.searchsorted(t, T0 + (s - 6.0)))
def seg(a, b): return slice(idx(a), idx(b))
zw = z[on:idx(68.5)]                                        # until the end of the last stand (deadman off at 69 lowers the robot)
r = {"fell": bool((zw < 0.45).any()), "z_min_walk": round(float(zw.min()), 3), "duration_s": round(float(t[-1] - t[0]), 1)}
# 10 m straight walk: heading at script 8 s, distance along it from the onset
i0 = idx(6.0); h0 = yaw[idx(8.0)]; u = np.array([np.cos(h0), np.sin(h0)]); nrm = np.array([-u[1], u[0]])
s = (xy - xy[i0]) @ u; lat = (xy - xy[i0]) @ nrm
k10 = i0 + int(np.argmax(s[i0:idx(30.5)] >= 10.0)) if (s[i0:idx(30.5)] >= 10.0).any() else None
if k10:
    r.update(walk10_time_s=round(float(t[k10] - t[i0]), 1), walk10_mean_mps=round(10.0 / float(t[k10] - t[i0]), 3),
             walk10_lateral_drift_m=round(float(lat[k10]), 2), walk10_heading_change_deg=round(float(np.degrees(yaw[k10] - h0)), 1))
else:
    r.update(walk10_reached=False, walk_dist_m=round(float(s[idx(30.5)]), 2))
ss = seg(10, 29); r["walk_steady_mps"] = round(float(np.mean(v[ss])), 3)
wk = v[ss][v[ss] > 0.15]                                    # next2 (2026-11-30): share of walking time in the 0.3-0.5 m/s band
r["walk_share_03_05"] = round(float(((wk >= 0.3) & (wk <= 0.5)).mean()), 3) if len(wk) else 0.0
r["walk_share_gt05"] = round(float((wk > 0.5).mean()), 3) if len(wk) else 0.0
st = seg(9, 30); low = v[st] < 0.05; r["walk_stall_s"] = round(float(low.sum() * dt), 2)
def turn(a, b, name):
    sl = seg(a, b); inner = seg(a + 1, b)
    r[name + "_yaw_deg"] = round(float(np.degrees(yaw[sl.stop] - yaw[sl.start])), 1)
    r[name + "_rate_rps"] = round(float((yaw[inner.stop] - yaw[inner.start]) / (b - a - 1)), 3)
    r[name + "_xy_drift_m"] = round(float(np.linalg.norm(xy[sl.stop] - xy[sl.start])), 2)
turn(33, 41.5, "turnL"); turn(44, 52.5, "turnR")
r["walkturn_yaw_deg"] = round(float(np.degrees(yaw[idx(65)] - yaw[idx(58.5)])), 1)
r["walkturn_mps"] = round(float(np.mean(v[seg(57, 66)])), 3)
def lifts(a, b):                                            # foot lift-offs while the command is zero (stepping in place)
    c = cf[seg(a, b)]; m = int(0.15 / dt); n = 0
    for j in range(2):                                      # count swings of 0.15 s or longer off the floor
        off = np.r_[0, (c[:, j] == 0).astype(int), 0]; e = np.flatnonzero(np.diff(off))
        n += int(sum((b2 - a2) >= m for a2, b2 in zip(e[::2], e[1::2])))
    return n
r["stand_liftoffs"] = {"30-33": lifts(31.5, 33), "52-55": lifts(53.5, 55), "66-69": lifts(67.5, 69.5)}
if len(sys.argv) > 2:                                       # torso tilt by forward kinematics (every 5th sample)
    import mujoco
    m = mujoco.MjModel.from_xml_path(sys.argv[2]); dd = mujoco.MjData(m); tb = m.body("torso_link").id
    til = np.full(len(q), np.nan)
    for i in range(0, len(q), 5):
        dd.qpos[:] = q[i]; mujoco.mj_kinematics(m, dd)
        til[i] = np.degrees(np.arccos(np.clip(dd.xmat[tb].reshape(3, 3)[2, 2], -1, 1)))
    for nm, (a, b) in (("walk", (10, 29)), ("turnL", (34, 41)), ("turnR", (45, 52))):
        x = til[seg(a, b)]; x = x[np.isfinite(x)]
        if len(x):
            r[nm + "_tilt_med_deg"] = round(float(np.median(x)), 1); r[nm + "_tilt_p95_deg"] = round(float(np.percentile(x, 95)), 1)
print(json.dumps(r))
