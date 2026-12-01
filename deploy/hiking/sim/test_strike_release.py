"""Strike-hold release in the deploy-sim bridge (bridge_run.py _StrikePert, SIM_STRIKE_RELEASE; same rule as training,
models/acp/code/acp/zones.py ACP_STRIKE_RELEASE, tested in models/acp/code/acp/strike_release_test.py). CPU, toy 6-joint legs.

    python3 deploy/hiking/sim/test_strike_release.py      or   pytest deploy/hiking/sim/test_strike_release.py
"""
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge_run as B  # noqa: E402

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


def setup(v=(0, 0, 0), push=(0, 0, 0), release=True):
    os.environ["SIM_STRIKE_PERT"] = "1"; os.environ["SIM_STRIKE_RELEASE"] = "1" if release else "0"
    m, d = toy()
    d.qvel[:3] = v                                                  # the whole robot translates: the foot moves at v
    mujoco.mj_forward(m, d)
    b = m.body("left_ankle_roll_link").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jp, jr, b)
    d.qfrc_actuator[:] = d.qfrc_bias + jp.T @ np.asarray(push, float)   # the leg pushes the foot with `push` (beyond gravity)
    p = B._StrikePert(m)
    d.time = 1.0
    p.hold[b] = (1.3, 600.0, 300.0)
    p.step(m, d)
    return p, b, d.xfrc_applied[b, :3].copy()


def test_bridge_release():
    p, b, F = setup(v=(0.3, 0, 0.02), push=(150, 0, 20))           # horizontal push into the face: held
    assert b in p.hold and F[0] < -100 and F[2] <= 0, F
    p, b, F = setup(v=(0.05, 0, 0.3))                              # sliding up the face: released this step
    assert b not in p.hold and not F.any() and abs(p.free_at[b] - 1.35) < 1e-9 and p.n_released == 1
    a = math.radians(35)
    p, b, _ = setup(v=(0.3 * math.sin(a), 0, 0.3 * math.cos(a)))   # 35 deg from vertical: held
    assert b in p.hold
    p, b, F = setup(v=(0.1, 0, -0.3), push=(0, 0, -100))           # descending: held, never lifted
    assert b in p.hold and F[2] <= 0
    p, b, F = setup(v=(0.002, 0, 0.001), push=(30, 10, 150))       # held still, the leg pushes up: released
    assert b not in p.hold and not F.any()
    p, b, _ = setup(v=(0.002, 0, 0.001), push=(150, 0, 40))        # held still, pushes horizontally: held
    assert b in p.hold
    p, b, F = setup(v=(0.05, 0, 0.3), release=False)               # switch off: held (old behaviour)
    assert b in p.hold and F[2] < 0


if __name__ == "__main__":
    test_bridge_release()
    print("test_strike_release (bridge): OK")
