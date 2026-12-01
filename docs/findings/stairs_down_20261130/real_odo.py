import os, sys
import numpy as np, pandas as pd, mujoco
REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
sys.path.insert(0, REPO + "/deploy/hiking")
import hiking_deploy.core as hcore
from hiking_deploy.core import WAIST, pelvis_from_torso
hcore.IMU_ON_PELVIS = True
MJCF = os.path.expanduser("~/Projects/sonic-final-cut/astra/worktrees/runtime/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")
run = os.path.expanduser("~/x2_robot_logs/run_20261130_2356_s3all8_27000_stairs/run_20261130_234515")
T0, T1 = float(sys.argv[1]), float(sys.argv[2])
qp = pd.read_csv(run + "/joint_pos.csv"); ef = pd.read_csv(run + "/joint_effort.csv"); imu = pd.read_csv(run + "/imu.csv").ffill()
qp = qp[(qp.t >= T0) & (qp.t <= T1)].reset_index(drop=True)
m = mujoco.MjModel.from_xml_path(MJCF); d = mujoco.MjData(m)
jadr = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
names = [c for c in qp.columns if c != "t" and c in jadr]
fb = {sd: m.body("%s_ankle_roll_link" % sd).id for sd in ("left", "right")}
TIP_B = np.array([0.159, 0.0, -0.051]); HEEL_B = np.array([-0.085, 0.0, -0.053])
qv = qp[names].values; qt = qp.t.values
ii = np.clip(np.searchsorted(imu.t.values, qt), 0, len(imu) - 1); Q = imu[["qw", "qx", "qy", "qz"]].values[ii]
je = np.clip(np.searchsorted(ef.t.values, qt), 0, len(ef) - 1)
kn = np.abs(ef[["left_knee_joint", "right_knee_joint"]].values[je]) + np.abs(ef[["left_ankle_pitch_joint", "right_ankle_pitch_joint"]].values[je])
wi = [names.index(n) for n in WAIST]
n = len(qt); TIP = np.zeros((n, 2, 3)); HEEL = np.zeros((n, 2, 3)); P = np.zeros((n, 3)); YAW = np.zeros(n); ST = np.zeros(n, int)
stance, base = 0, np.array([0, 0, 1.0]); anchor = None
def pts():
    out = []
    for sd in ("left", "right"):
        R = d.xmat[fb[sd]].reshape(3, 3); p = d.xpos[fb[sd]]
        out.append((p + R @ TIP_B, p + R @ HEEL_B))
    return out
for k in range(n):
    for j, nm in enumerate(names): d.qpos[jadr[nm]] = qv[k, j]
    w, x, y, z = Q[k]
    R_t = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    R_p, _ = pelvis_from_torso(R_t, np.zeros(3), qv[k, wi], np.zeros(3))
    q4 = np.zeros(4); mujoco.mju_mat2Quat(q4, R_p.ravel())
    d.qpos[0:3] = base; d.qpos[3:7] = q4; mujoco.mj_kinematics(m, d)
    fp = pts(); mid = [0.5 * (a + b) for a, b in fp]
    # stance by load (knee + ankle pitch effort) with hysteresis
    other = 1 - stance
    if kn[k, other] > 1.3 * kn[k, stance] + 5.0:
        stance = other; anchor = None
    if anchor is None:
        anchor = mid[stance].copy()
    base = base + (anchor - mid[stance]); d.qpos[0:3] = base; mujoco.mj_kinematics(m, d)
    fp = pts()
    for f in (0, 1): TIP[k, f], HEEL[k, f] = fp[f]
    P[k] = base; YAW[k] = np.arctan2(R_p[1, 0], R_p[0, 0]); ST[k] = stance
np.savez("real_odo_%d_%d.npz" % (T0, T1), qt=qt, TIP=TIP, HEEL=HEEL, P=P, YAW=YAW, ST=ST, kn=kn)
print("ok", n, "pelvis z range", P[:, 2].min(), P[:, 2].max(), "xy end", P[-1])
