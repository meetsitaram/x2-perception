"""Unit tests of the arm terms in acp/next_terms.py (8 ACP_ARM_STYLE, 9 ACP_ARM_POSE, 10 ACP_ARM_WALL) on hand-made poses, CPU only.
    python -m acp.arm_terms_test        (needs arm_style_reference.npz / arm_pico_ranges.json: ACP_ARM_DATA or the default dirs;
                                          the MuJoCo forearm / self-contact checks need the X2 MJCF: ACP_X2_MJCF, skipped if absent;
                                          the env-side contact check imports acp.env with warp stubbed: ACP_TOOLS_DIR -> tools/)"""
import json
import os
import sys
import types

import numpy as np
import torch

from acp import next_terms as T
from acp.arms import ARM_NAMES

OK = []


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("%-78s %s %s" % (name, "PASS" if cond else "FAIL", info))


lib = np.load(T.arm_data_path("arm_style_reference.npz"))
rng = json.load(open(T.arm_data_path("arm_pico_ranges.json")))
ap, speed, lead = lib["arms_phase"], lib["step_feat_speed_yawrate_dur"][:, 0], lib["lead_foot"]
check("library joint order = ARM_NAMES", [str(x) for x in lib["arm_joints"]] == ARM_NAMES)
tab = torch.tensor(T.arm_table(ap, speed, lead))
check("table shape (2, 6, 41, K, 14)", tuple(tab.shape) == (2, 6, 41, T.ARM_K, 14), str(tuple(tab.shape)))
W = torch.tensor([T.W_PITCH if "shoulder_pitch" in n else 1.0 for n in ARM_NAMES])
lo, hi, mg, pi, phi = T.arm_ranges(rng, ARM_NAMES, ap)
lo_t, hi_t, mg_t, phi_t = (torch.tensor(x) for x in (lo, hi, mg, phi))
J = {n: i for i, n in enumerate(ARM_NAMES)}

# ---- (8) style: a library pose scores 1; fore-aft swing barely changes it; spread / twisted drop it
s_i = int(np.argmin(np.abs(speed - 0.4) + 10 * (lead != 0)))
k = 20
q0 = torch.tensor(ap[s_i, k])[None]
sb = T.speed_bin(torch.tensor([float(speed[s_i])])).long()
args = dict(table=tab, lead=torch.tensor([0]), sbin=sb, kph=torch.tensor([k]), w=W)
r0 = float(T.arm_style(q0, **args))
check("style: a library pose at its own phase / speed -> 1", r0 > 0.999, "%.4f" % r0)
q = q0.clone(); q[0, J["left_shoulder_pitch_joint"]] += 0.3; q[0, J["right_shoulder_pitch_joint"]] -= 0.3
r = float(T.arm_style(q, **args))
check("style: +-0.3 rad fore-aft shoulder swing stays > 0.9", r > 0.9, "%.4f" % r)
q = q0.clone(); q[0, J["left_shoulder_roll_joint"]] += 0.5
r = float(T.arm_style(q, **args))
check("style: left arm spread 0.5 rad -> < 0.5", r < 0.5, "%.4f" % r)
q = q0.clone(); q[0, J["right_shoulder_yaw_joint"]] += 1.0; q[0, J["right_wrist_yaw_joint"]] += 0.8
r = float(T.arm_style(q, **args))
check("style: right arm twisted (yaw +1.0, wrist yaw +0.8) -> < 0.1", r < 0.1, "%.4f" % r)
ph = T.gait_phase(torch.tensor([0.0, 0.38, 0.76, 2.0]), torch.tensor([0.76] * 4)).long().tolist()
check("gait phase 0 / half / full / clipped -> 0, 20, 40, 40", ph == [0, 20, 40, 40], str(ph))
sbs = T.speed_bin(torch.tensor([0.0, 0.24, 0.26, 0.47, 0.9])).long().tolist()
check("speed bins 0 / .24 / .26 / .47 / .9 -> 0, 0, 1, 3, 5", sbs == [0, 0, 1, 3, 5], str(sbs))

# ---- (9) pose band
DEF = dict(shoulder_pitch=0.2, shoulder_roll=0.2, shoulder_yaw=0.0, elbow=-0.6, wrist_yaw=0.0, wrist_pitch=0.0, wrist_roll=0.0)
MIR = dict(shoulder_roll=-1, shoulder_yaw=-1, wrist_yaw=-1)


def pose(**kw):
    q = torch.zeros(1, 14)
    for side, o in (("left", 0), ("right", 7)):
        for j, v in DEF.items():
            q[0, o + list(DEF).index(j)] = v * (MIR.get(j, 1) if side == "right" else 1)
    for n, v in kw.items():
        q[0, J[n]] = v
    return q


def pen(q, fwd=(-0.0, -0.0), press=(False, False)):
    return float(T.arm_pose(q, lo_t, hi_t, mg_t, pi, phi_t, torch.tensor([fwd]), torch.tensor([press])))


med = torch.tensor(np.median(ap.reshape(-1, 14), 0))[None]
check("pose: Pico median pose -> 0", pen(med) == 0.0, "%.3f" % pen(med))
check("pose: default pose -> 0", pen(pose()) == 0.0, "%.3f" % pen(pose()))
p = pen(pose(left_shoulder_pitch_joint=-0.8, right_shoulder_pitch_joint=0.6))
check("pose: big fore-aft swing (pitch -0.8 / +0.6) -> 0", p == 0.0, "%.3f (pitch limit %.2f)" % (p, float(phi_t[0])))
p = pen(pose(left_shoulder_roll_joint=0.6))
check("pose: left arm spread (roll 0.6) -> 0.5 (one arm full)", abs(p - 0.5) < 1e-6, "%.3f" % p)
p = pen(pose(right_shoulder_roll_joint=-0.45))
check("pose: right arm spread (roll -0.45, 0.15 past band) -> 0.25", abs(p - 0.25) < 1e-5, "%.3f" % p)
p = pen(pose(left_shoulder_yaw_joint=1.0))
check("pose: left shoulder yaw twisted out (1.0) -> 0.5", abs(p - 0.5) < 1e-6, "%.3f" % p)
p = pen(pose(right_wrist_pitch_joint=-0.5))
check("pose: right wrist pitch twisted (-0.5) -> > 0.2", p > 0.2, "%.3f" % p)
p = pen(pose(left_shoulder_pitch_joint=1.2))
check("pose: left arm held far backward (pitch 1.2) -> 0.5", abs(p - 0.5) < 1e-6, "%.3f" % p)
p = pen(pose(), fwd=(-0.6, 0.2))
check("pose: left forearm pointing back (fwd x -0.6) -> 0.36", abs(p - 0.5 * (0.6 - T.BACK_X0) / (T.BACK_X1 - T.BACK_X0)) < 1e-5, "%.3f" % p)
p = pen(pose(), press=(True, True))
check("pose: both forearms pressed to the trunk -> 1", p == 1.0, "%.3f" % p)

# ---- (10) wall
wv = T.arm_wall(torch.tensor([[6.0, 0, 0, 0], [3.0, 0, 4.0, 0], [0, 7.0, 0, 0], [6.0, 0, 0, 9.0]])).tolist()
check("wall: L forearm 6 N / 3 + 4 N under 5 / R forearm / both -> .5 0 .5 1", wv == [0.5, 0.0, 0.5, 1.0], str(wv))

# ---- budget and reward-hacking table (per second, G weights)
os.environ.setdefault("ACP_TOOLS_DIR", os.path.join(os.path.dirname(__file__), "../../../../tools"))
w_s, w_p, w_w = (float(os.environ.get(k, d)) for k, d in (("ACP_ARM_STYLE_W", "1.0"), ("ACP_ARM_POSE_W", "0.5"), ("ACP_ARM_WALL_W", "0.5")))
check("budget: |style| + |pose| + |wall| <= 5 % of move2goal (40 / s)", w_s + w_p + w_w <= 0.05 * 40 + 1e-9, "%.2f / s" % (w_s + w_p + w_w))
# (a) standing / stepping in place at an obstacle foot under a walking command: g_v = 0 -> style 0; penalties as in (b)
# (b) walking / climbing it: g_v up to 1 -> style up to +1
for lab, gv in (("(a) in place", 0.0), ("(b) climbing", 1.0)):
    best = w_s * gv * r0
    print("   %-14s arm_style %+.2f /s, arm_pose 0..%+.2f /s, arm_wall 0..%+.2f /s, best total %+.2f /s (move2goal %+.1f /s)"
          % (lab, best, -w_p, -w_w, best, 40.0 * gv))
check("hacking: in place never earns more arm reward than climbing", 0.0 <= w_s * r0)

# ---- MuJoCo (CPU): forearm direction in the torso frame and arm-trunk self-contact at reference poses
mjcf = os.environ.get("ACP_X2_MJCF", os.path.expanduser("~/acp_local/code/gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml"))
if os.path.exists(mjcf):
    import mujoco
    m = mujoco.MjModel.from_xml_path(mjcf)
    d = mujoco.MjData(m)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    trunk = {bid("torso_link"), bid("pelvis")}
    arm_b = {bid(f"{s}_{b}_link") for s in ("left", "right") for b in ("elbow", "wrist_pitch", "wrist_roll", "wrist_yaw")}

    def kin(qa):
        d.qpos[:] = 0; d.qpos[2] = 1.0; d.qpos[3] = 1.0
        for i, n in enumerate(ARM_NAMES):
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = float(qa[0, i])
        mujoco.mj_forward(m, d)
        Rt = d.xmat[bid("torso_link")].reshape(3, 3)
        fx = []
        for s in ("left", "right"):
            v = Rt.T @ (d.xpos[bid(f"{s}_wrist_pitch_link")] - d.xpos[bid(f"{s}_elbow_link")])
            fx.append(v[0] / np.linalg.norm(v))
        press = False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            press |= (b1 in trunk and b2 in arm_b) or (b2 in trunk and b1 in arm_b)
        return fx, press

    for lab, qq, back_ok in (("Pico median", med, True), ("default", pose(), True),
                              ("fore-aft swing", pose(left_shoulder_pitch_joint=-0.8, right_shoulder_pitch_joint=0.6), True),
                              ("left arm back, elbow straight", pose(left_shoulder_pitch_joint=1.0, left_elbow_joint=0.0), False)):
        fx, press = kin(qq)
        bk = np.clip((-np.array(fx) - T.BACK_X0) / (T.BACK_X1 - T.BACK_X0), 0, 1)
        check("mujoco: %-30s forearm x %+.2f %+.2f, back pen %s" % (lab, fx[0], fx[1], "none" if back_ok else "yes"),
              (bk.max() == 0) == back_ok, "self-contact %s" % press)
    fx, press = kin(med)
    check("mujoco: no arm-trunk self-contact at the Pico median pose", not press)
    fx, press = kin(pose(left_shoulder_yaw_joint=-1.5, left_elbow_joint=-2.2, left_shoulder_roll_joint=-0.061))
    print("   (info) left forearm folded across the belly: self-contact %s" % press)
else:
    print("   (skip) MuJoCo checks: no MJCF at", mjcf)

# ---- env side: arm-trunk self-contact indexing in AcpEnv.contact_forces (warp stubbed; fake contact arrays)
try:
    for n in ("warp", "mujoco_warp"):
        sys.modules.setdefault(n, types.ModuleType(n))
    os.environ["ACP_ARM_POSE"] = "1"
    import importlib
    T2 = importlib.reload(T)
    import acp.env as E
    E.NT = T2
    N = 2
    f = types.SimpleNamespace(N=N, dev="cpu", part_on=False, arm_terms=True)
    # geoms: 0 floor (env), 1 torso (trunk), 2 left elbow (nine 6), 3 right wrist (nine 5), 4 left foot (nine 0)
    f.geom_is_env = torch.tensor([True, False, False, False, False])
    f.geom_nine = torch.tensor([-1, -1, 6, 5, 0])
    f.geom_trunk = torch.tensor([False, True, False, False, False])
    f.c_geom = torch.tensor([[1, 2], [3, 1], [0, 4], [0, 3]])          # w0: torso-L elbow 8 N; w1: R wrist-torso 3 N, foot-floor, R wrist-floor 6 N
    f.c_world = torch.tensor([0, 1, 1, 1]); f.nacon = torch.tensor([4]); f.c_index = torch.arange(4)
    f.c_addr = torch.tensor([[0, -1], [1, -1], [2, -1], [3, -1]])
    f.efc_force = torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 3.0, 100.0, 6.0]])
    fr = torch.zeros(4, 9, 3); fr[:, 0, 2] = 1.0
    fr[3, 0] = torch.tensor([1.0, 0.0, 0.0])                            # the wall contact is horizontal
    f.c_frame = fr
    Fz, Fxy = E.AcpEnv.contact_forces(f)
    check("env: arm-trunk self-contact per world (L 8 N | R 3 N)", f.F_arm_self.tolist() == [[8.0, 0.0], [0.0, 3.0]], str(f.F_arm_self.tolist()))
    wall = T2.arm_wall((Fz[:, 4:8] ** 2 + Fxy[:, 4:8] ** 2).sqrt()).tolist()
    check("env: R hand on a wall at 6 N -> arm_wall 0.5 in world 1 only (self-contact not counted)", wall == [0.0, 0.5], str(wall))
except Exception as e:                                                    # noqa: BLE001
    check("env: contact_forces import / run", False, repr(e)[:160])

print("%d / %d passed" % (sum(OK), len(OK)))
sys.exit(0 if all(OK) else 1)
