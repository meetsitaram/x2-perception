"""Strike-hold release (ACP_STRIKE_RELEASE, zones.py _apply_pert; user 2026-11-30 late: "let go early if the force commanded by the
robot is close to vertical, where in the real world it goes sliding along the face"). CPU only, a toy 6-joint-leg MJCF, no GPU.

    python -m acp.strike_release_test        (from models/acp/code)   or   pytest acp/strike_release_test.py

(1) robot_push = J^-T tau matches the force whose J^T gave tau (MuJoCo's own mj_jacBody); (2) a foot pushing horizontally into the
face stays held; (3) a foot sliding up the face is released within one substep (force 0 that substep, refractory set); (4) a
descending foot is held and never lifted (F_z <= 0); (5) a foot held at ~0 velocity whose leg pushes mostly upward is released;
(6) the same foot pushing mostly horizontally stays held; (7) with the switch off nothing is released.
"""
import math
import types

import mujoco
import numpy as np
import torch

from acp import zones as Z

LEG = """
<body name="{s}_hip_pitch_link" pos="0 {y} -0.05"><joint name="{s}_hip_pitch_joint" axis="0 1 0"/><geom size="0.03" mass="1"/>
 <body name="{s}_hip_roll_link"><joint name="{s}_hip_roll_joint" axis="1 0 0"/><geom size="0.03" mass="1"/>
  <body name="{s}_hip_yaw_link" pos="0 0 -0.05"><joint name="{s}_hip_yaw_joint" axis="0 0 1"/><geom size="0.03" mass="1"/>
   <body name="{s}_knee_link" pos="0 0 -0.3"><joint name="{s}_knee_joint" axis="0 1 0"/><geom size="0.03" mass="2"/>
    <body name="{s}_ankle_pitch_link" pos="0 0 -0.35"><joint name="{s}_ankle_pitch_joint" axis="0 1 0"/><geom size="0.02" mass="0.3"/>
     <body name="{s}_ankle_roll_link" pos="0 0 -0.02"><joint name="{s}_ankle_roll_joint" axis="1 0 0"/>
      <geom name="{s}_foot" type="box" size="0.11 0.04 0.015" pos="0.04 0 -0.03" mass="0.6"/></body></body></body></body></body></body>"""
XML = """<mujoco><worldbody><geom name="floor" type="plane" size="5 5 0.1"/>
<geom name="beam_solid_0" type="box" size="0.045 1 0.045" pos="0.5 0 0.045"/>
<body name="pelvis" pos="0 0 0.8"><freejoint name="floating_base_joint"/><geom size="0.1" mass="8"/>{l}{r}</body></worldbody></mujoco>"""


def toy():
    m = mujoco.MjModel.from_xml_string(XML.format(l=LEG.format(s="left", y=0.1), r=LEG.format(s="right", y=-0.1)))
    d = mujoco.MjData(m)
    for s in ("left", "right"):                                   # bent knee: a non-singular leg Jacobian
        d.qpos[m.joint(s + "_hip_pitch_joint").qposadr[0]] = -0.3
        d.qpos[m.joint(s + "_knee_joint").qposadr[0]] = 0.6
        d.qpos[m.joint(s + "_ankle_pitch_joint").qposadr[0]] = -0.3
    mujoco.mj_forward(m, d)
    return m, d


def tau_for(m, d, body, F):
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jp, jr, body)
    return jp.T @ np.asarray(F, float)                             # generalized force of a pure force F at the foot origin


def fake(m, d, v_left=(0, 0, 0), push_left=(0, 0, 0), dt=0.0005):
    """a Zones-like object for _apply_pert: world 0, left foot held (c 600, fmax 300, 0.3 s left), right foot free"""
    fb = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
    jl = [Z.leg_chain(m, b) for b in fb]
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32).unsqueeze(0)
    z = types.SimpleNamespace()
    z.fb = torch.tensor(fb)
    z.xpos_t = t(d.xpos.copy())
    z.pxp = z.xpos_t[:, z.fb].clone()
    z.pxp[0, 0] -= torch.tensor(v_left, dtype=torch.float32) * dt
    z.xfrc_t = torch.zeros(1, m.nbody, 6)
    z.leg_j = torch.tensor(jl); z.leg_d = torch.tensor([[int(m.jnt_dofadr[j]) for j in c] for c in jl])
    z.xanc_t, z.xaxis_t = t(d.xanchor.copy()), t(d.xaxis.copy())
    z.qfa_t = t(tau_for(m, d, fb[0], push_left)); z.qfb_t = torch.zeros_like(z.qfa_t)
    z.hold = torch.tensor([[0.3, 0.0]]); z.pfree = torch.zeros(1, 2)
    z.pc = torch.tensor([[600.0, 600.0]]); z.pf = torch.tensor([[300.0, 300.0]])
    return z, dt


def run(m, d, **kw):
    z, dt = fake(m, d, **kw)
    Z._apply_pert(z, dt)
    return z, z.xfrc_t[0, z.fb[0], :3]


def test_push_matches_mujoco():
    m, d = toy()
    b = m.body("left_ankle_roll_link").id
    jl = Z.leg_chain(m, b)
    F = np.array([60.0, -20.0, 150.0])
    tau = tau_for(m, d, b, F)[[int(m.jnt_dofadr[j]) for j in jl]]
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)
    Fp = Z.robot_push(t(d.xpos[b]), t(d.xanchor[jl]), t(d.xaxis[jl]), t(tau)).numpy()
    assert np.allclose(Fp, F, atol=1.0), (Fp, F)


def test_rules():
    m, d = toy()
    Z.PERT_RELEASE = True
    # (2) horizontal push into the face, foot moving into it: held, force opposes the motion, never up
    z, F = run(m, d, v_left=(0.3, 0, 0.02), push_left=(150, 0, 20))
    assert z.hold[0, 0] > 0 and F[0] < -100 and F[2] <= 0, (z.hold, F)
    # (3) sliding up the face: released at this substep, no force, refractory started
    z, F = run(m, d, v_left=(0.05, 0, 0.3), push_left=(40, 0, 20))
    assert z.hold[0, 0] == 0 and float(F.norm()) == 0 and abs(float(z.pfree[0, 0]) - Z.PERT_REFRACT) < 1e-6, (z.hold, F)
    # just under the angle (35 deg from vertical) and just too slow (0.08 m/s): held
    a = math.radians(35)
    z, _ = run(m, d, v_left=(0.3 * math.sin(a), 0, 0.3 * math.cos(a)))
    assert z.hold[0, 0] > 0
    z, _ = run(m, d, v_left=(0, 0, 0.08))
    assert z.hold[0, 0] > 0
    # (4) descending: held, never lifted
    z, F = run(m, d, v_left=(0.1, 0, -0.3), push_left=(0, 0, -100))
    assert z.hold[0, 0] > 0 and F[2] <= 0, F
    # (5) foot held at ~0 velocity, the leg pushes mostly upward: released
    z, F = run(m, d, v_left=(0.002, 0, 0.001), push_left=(30, 10, 150))
    assert z.hold[0, 0] == 0 and float(F.norm()) == 0, z.hold
    # (6) ~0 velocity, the leg pushes mostly horizontally (or weakly up): held
    z, _ = run(m, d, v_left=(0.002, 0, 0.001), push_left=(150, 0, 40))
    assert z.hold[0, 0] > 0
    z, _ = run(m, d, v_left=(0.0, 0, 0.0), push_left=(0, 0, 30))
    assert z.hold[0, 0] > 0
    # the free right foot never gets a force
    assert float(z.xfrc_t[0, z.fb[1]].norm()) == 0
    # (7) switch off: the upward slide is held (the old behaviour)
    Z.PERT_RELEASE = False
    z, F = run(m, d, v_left=(0.05, 0, 0.3))
    assert z.hold[0, 0] > 0 and F[2] < 0


if __name__ == "__main__":
    test_push_matches_mujoco(); test_rules()
    print("strike_release_test: OK")
