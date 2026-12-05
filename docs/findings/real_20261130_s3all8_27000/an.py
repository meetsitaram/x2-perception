"""Real-robot run analysis: leg odometry + sole heights (FK), planner scan beam detection, planned foot targets. Writes timeline npz."""
import os, sys
import numpy as np, pandas as pd, mujoco
REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
sys.path.insert(0, REPO + "/deploy/hiking")
import hiking_deploy.core as hcore
from hiking_deploy.core import WAIST, pelvis_from_torso
hcore.IMU_ON_PELVIS = True
MJCF = os.path.expanduser("~/Projects/sonic-final-cut/astra/worktrees/runtime/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")
run, out = sys.argv[1], sys.argv[2]
tick = pd.read_csv(run + "/tick.csv"); qp = pd.read_csv(run + "/joint_pos.csv"); imu = pd.read_csv(run + "/imu.csv").ffill()
pc = pd.read_csv(run + "/policy.csv", on_bad_lines="skip")
t = pc.t.values
plan = pc[["plan%d" % i for i in range(187)]].values.reshape(-1, 17, 11)
tg = pc[["tg%d" % i for i in range(27)]].values.reshape(-1, 9, 3); occ = pc[["occ%d" % i for i in range(9)]].values
floor = np.median(plan[:, 6:11, 3:8], axis=(1, 2)); H = plan - floor[:, None, None]
xs = -0.8 + 0.1 * np.arange(17)
mid = H[:, :, 2:9]                       # y -0.3..+0.3
strip = (((mid > 0.05) & (mid < 0.16)).sum(2) >= 3)
beam_x = np.array([xs[7 + np.argmax(s[7:])] if s[7:].any() else np.nan for s in strip])   # nearest strip row >= -0.1 m
hmax_ahead = mid[:, 9:17].max(axis=(1, 2))
# FK
m = mujoco.MjModel.from_xml_path(MJCF); d = mujoco.MjData(m)
jadr = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
names = [c for c in qp.columns if c != "t" and c in jadr]
feet = {sd: [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "") == "%s_ankle_roll_link" % sd] for sd in ("left", "right")}
def sole(sd):
    pts = np.array([d.geom_xpos[g] - [0, 0, m.geom_rbound[g] * 0.3] for g in feet[sd]]); return pts[np.argmin(pts[:, 2])]
def toe(sd):
    pts = np.array([d.geom_xpos[g] for g in feet[sd]]); return pts[:, 0].max()
qv = qp[names].values; qt = qp.t.values
ii = np.clip(np.searchsorted(imu.t.values, qt), 0, len(imu) - 1)
Q = imu[["qw", "qx", "qy", "qz"]].values[ii]
wi = [names.index(n) for n in WAIST]
stance, anchor = None, None; base = np.array([0, 0, 1.0])
P = np.zeros((len(qt), 3)); S = np.zeros((len(qt), 2, 3)); YAW = np.zeros(len(qt)); ST = np.zeros(len(qt), int)
for k in range(len(qt)):
    for j, n in enumerate(names): d.qpos[jadr[n]] = qv[k, j]
    w, x, y, z = Q[k]
    R_t = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    R_p, _ = pelvis_from_torso(R_t, np.zeros(3), qv[k, wi], np.zeros(3))
    q4 = np.zeros(4); mujoco.mju_mat2Quat(q4, R_p.ravel())
    d.qpos[0:3] = base; d.qpos[3:7] = q4; mujoco.mj_kinematics(m, d)
    so = {sd: sole(sd) for sd in feet}
    low = min(so, key=lambda s: so[s][2])
    if stance is None or (low != stance and so[low][2] < so[stance][2] - 0.01):
        stance = low; anchor = np.array([so[stance][0], so[stance][1], 0.0])
    base = base + (anchor - so[stance]); d.qpos[0:3] = base; mujoco.mj_kinematics(m, d)
    P[k] = base; S[k, 0] = sole("left"); S[k, 1] = sole("right"); YAW[k] = np.arctan2(R_p[1, 0], R_p[0, 0]); ST[k] = 0 if stance == "left" else 1
np.savez(out, t=t, plan=plan, H=H, floor=floor, beam_x=beam_x, hmax_ahead=hmax_ahead, tg=tg, occ=occ, goal=pc[["goal_x", "goal_y", "goal_dpsi"]].values,
         scan_age=pc.scan_age_ms.values, planner_ms=pc.planner_ms.values, tracker_ms=pc.tracker_ms.values,
         qt=qt, P=P, S=S, YAW=YAW, ST=ST, tt=tick.t.values, state=tick.state.values.astype(str), vx=tick.vx.values, step_ms=tick.step_ms.values, depth_age=tick.depth_age_ms.values)
print("ok", len(t), len(qt))
