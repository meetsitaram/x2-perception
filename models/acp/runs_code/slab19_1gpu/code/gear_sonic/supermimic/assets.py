"""Build the X2 MuJoCo model used for SuperMimic data collection.

Base: ``mjcf/x2_ultra.xml`` as-is (bodies, inertia, collision geoms, 12 foot spheres per foot,
waist limits from the real-robot capture, joint frictionloss 0.3). Changed at load time:

* timestep 5 ms, implicitfast (paper: 50 Hz control, 4 x 5 ms substeps);
* per-joint armature from the plant (``plant_config.load_plant``), as SONIC training does;
* the torque ``<motor>`` actuators are replaced by in-sim PD position servos at the plant
  kp/kd with force range = plant effort, one per joint in qpos order (actuator i drives
  joint i, so ``ctrl`` is in MuJoCo joint order).
"""

from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass

import mujoco
import numpy as np
import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
# plant_config imports no isaaclab, but the robots package __init__ does (same trick as eval_x2_mujoco.py)
_PLANT_DIR = REPO / "gear_sonic/envs/manager_env/robots"
if str(_PLANT_DIR) not in sys.path:
    sys.path.insert(0, str(_PLANT_DIR))
from plant_config import Plant, load_plant  # noqa: E402

from gear_sonic.supermimic.robot_cfg import CFG  # noqa: E402

MJCF_PATH = CFG["mjcf"] if CFG else REPO / "gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml"
NUM_HINGES = CFG["num_joints"] if CFG else 31

SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION


@dataclass
class X2Model:
    model: mujoco.MjModel
    plant: Plant
    joint_names: list[str]  # MuJoCo qpos order (31 hinges)
    kp: np.ndarray
    kd: np.ndarray
    effort: np.ndarray
    armature: np.ndarray
    action_scale: np.ndarray
    default_q: np.ndarray
    q_lo: np.ndarray
    q_hi: np.ndarray


# Foot shell collider (operator, 2026-10-22: the real feet hit each other; the MJCF foot shell is visual-only and only the
# 12 sole spheres collide, so simulated feet could pass through each other). Box = the ankle_roll visual mesh extent
# in the link frame (x -0.072..0.148, y +-0.065, z -0.073..0.032). It touches the floor never: it has no bitmask
# collisions and only explicit pairs with the OTHER foot's box and the other leg's knee / ankle-pitch links.
FOOT_SHELL_POS = (0.038, 0.0, -0.0205)
FOOT_SHELL_HALF = (0.110, 0.065, 0.0525)


def _add_foot_shells(spec: mujoco.MjSpec):
    bodies = {b.name: b for b in spec.bodies}
    for side in ("left", "right"):
        g = bodies[f"{side}_ankle_roll_link"].add_geom(name=f"{side}_foot_shell", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size = FOOT_SHELL_HALF
        g.pos = FOOT_SHELL_POS
        g.contype, g.conaffinity, g.group = 0, 0, 3
        g.mass = 0.0  # collision only; keep the URDF inertials
        g.density = 0.0
    leg_geoms = {}
    for geom in spec.geoms:
        b = geom.parent.name if hasattr(geom, "parent") else ""
        for side in ("left", "right"):
            if b in (f"{side}_knee_link", f"{side}_ankle_pitch_link") and (geom.contype or geom.conaffinity):
                if not geom.name:
                    geom.name = f"{b}_collision_{len(leg_geoms.setdefault(side, []))}"
                leg_geoms.setdefault(side, []).append(geom.name)
    spec.add_pair(geomname1="left_foot_shell", geomname2="right_foot_shell")
    for side, other in (("left", "right"), ("right", "left")):
        for name in leg_geoms.get(other, []):
            spec.add_pair(geomname1=f"{side}_foot_shell", geomname2=name)


# Terrain foot box: the foot shell's footprint, its underside TERRAIN_FOOT_LIFT above the sole spheres' lowest points
# (ankle frame z -0.073), so standing on any flat surface only the spheres touch; the box meets riser faces, edges and
# box sides.
TERRAIN_FOOT_LIFT = 0.015
_TF_BOTTOM, _TF_TOP = -0.073 + TERRAIN_FOOT_LIFT, FOOT_SHELL_POS[2] + FOOT_SHELL_HALF[2]
TERRAIN_FOOT_POS = (FOOT_SHELL_POS[0], FOOT_SHELL_POS[1], (_TF_BOTTOM + _TF_TOP) / 2)
TERRAIN_FOOT_HALF = (FOOT_SHELL_HALF[0], FOOT_SHELL_HALF[1], (_TF_TOP - _TF_BOTTOM) / 2)


def _add_terrain_feet(spec: mujoco.MjSpec):
    """Foot boxes that collide only with the terrain (props, heightfield; terrain.TERRAIN_BIT), not with the floor or
    the robot, and sit TERRAIN_FOOT_LIFT above the sole spheres: floor and tread contact stay the 12 sole spheres the
    policy was trained on, while a toe or heel can no longer pass into a stair riser or a box side."""
    from gear_sonic.supermimic.terrain import TERRAIN_BIT

    bodies = {b.name: b for b in spec.bodies}
    for side in ("left", "right"):
        g = bodies[f"{side}_ankle_roll_link"].add_geom(name=f"{side}_foot_terrain", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size, g.pos = TERRAIN_FOOT_HALF, TERRAIN_FOOT_POS
        g.contype, g.conaffinity, g.group = TERRAIN_BIT, 0, 3
        g.mass, g.density = 0.0, 0.0


# Foot ring (user 2026-11-30 late, "Add them"; config/sim_realism.yaml contact.foot_ring, constants = config/sim_realism.py FOOT_RING,
# checked equal by config/test_sim_realism.py): 10 spheres per foot on the foot outline, bottoms TERRAIN_FOOT_LIFT above the sole
# spheres, colliding with props / walls only (contype TERRAIN_BIT, conaffinity 0). Labelled toe / heel / side in the geom name so
# contact terms can charge toe spheres only. ACP_FOOT_RING=1 (or foot_ring=True): the ring REPLACES the terrain foot box.
FOOT_RING_R = 0.015
_RING_Z = -0.073 + TERRAIN_FOOT_LIFT + FOOT_RING_R
FOOT_RING = ([("toe", 0.148 - FOOT_RING_R, y, _RING_Z) for y in (-0.05, 0.0, 0.05)] +
             [("heel", -0.072 + FOOT_RING_R, y, _RING_Z) for y in (-0.05, 0.0, 0.05)] +
             [("side", x, sy * (0.065 - FOOT_RING_R), _RING_Z) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])


def ring_pad_on() -> bool:                       # fix31r: training-only padded ring (config/sim_realism.yaml foot_ring_pad)
    import os as _os
    return _os.environ.get("ACP_RING_PAD", "0") == "1"


def ring_geometry():
    """fix31r: (radius, [(label, x, y, z)]) of the ring this process builds: FOOT_RING_R / FOOT_RING, or with ACP_RING_PAD=1 the
    training pad of config/sim_realism.yaml foot_ring_pad: spheres of training_ring_r_m centred training_beyond_outline_m -
    training_ring_r_m outside the foot outline point of each ring sphere (toe x 0.148, heel x -0.072, sides y +-0.065), at
    training_ring_z_above_sole_m above the sole's lowest point (z -0.073)."""
    if not ring_pad_on():
        return FOOT_RING_R, FOOT_RING
    from acp.realism_gate import _sr
    cfg, _, p = _sr().load()
    c = cfg.get("foot_ring_pad")
    if not isinstance(c, dict) or c.get("training_ring_r_m") is None:
        raise RuntimeError(f"ACP_RING_PAD=1 but {p} has no foot_ring_pad section")
    r, b, zs = float(c["training_ring_r_m"]), float(c["training_beyond_outline_m"]), float(c["training_ring_z_above_sole_m"])
    o, z = b - r, -0.073 + zs
    ring = ([("toe", 0.148 + o, y, z) for y in (-0.05, 0.0, 0.05)] +
            [("heel", -0.072 - o, y, z) for y in (-0.05, 0.0, 0.05)] +
            [("side", x, sy * (0.065 + o), z) for x in (0.0063, 0.0697) for sy in (1.0, -1.0)])
    return r, ring


def _add_foot_ring(spec: mujoco.MjSpec):
    from gear_sonic.supermimic.terrain import TERRAIN_BIT

    bodies = {b.name: b for b in spec.bodies}
    for side in ("left", "right"):
        _rr, _ring = ring_geometry()                   # fix31r: true ring unless ACP_RING_PAD=1
        for i, (lab, x, y, z) in enumerate(_ring):
            g = bodies[f"{side}_ankle_roll_link"].add_geom(name=f"{side}_ring_{lab}_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE)
            g.size, g.pos = [_rr, 0.0, 0.0], [x, y, z]
            g.contype, g.conaffinity, g.group = TERRAIN_BIT, 0, 3
            g.mass, g.density = 0.0, 0.0


# Blunt toe cap (slab19, 2026-12-05; docs/findings/SLAB_19CM_INVESTIGATION_20261205.md section 2; eval/strike_phys.py X2_TOE_BOX): the real
# toe is a blunt cap that stops dead at a riser, the training toe was 2 cm spheres that roll up a face. ACP_TOE_CAP=1 adds one box per
# foot on the ankle_roll_link: front face flush with the padded ring's front (x 0.168 with ACP_RING_PAD=1, else the outline 0.148),
# 4 cm deep, +-6 cm wide (covers the toe spheres at y +-0.05), bottom 4 mm above the sole (flat stance unchanged), 5.6 cm tall.
# Same bits as the ring (props / tile walls only, never the physics raster), massless; named *_ring_toe_cap so the ring force
# bookkeeping (env.py ACP_RING_FACE_ALL, zones strike / graze) counts it as a toe contact. Default off: the model is unchanged.
TOE_CAP_HALF = (0.020, 0.060, 0.028)


def toe_cap_on() -> bool:
    import os as _os
    return _os.environ.get("ACP_TOE_CAP", "0") == "1"


def toe_cap_pos():
    front = 0.148 + (ring_geometry()[1][0][1] + ring_geometry()[0] - 0.148 if ring_pad_on() else 0.0)
    return (front - TOE_CAP_HALF[0], 0.0, -0.073 + 0.004 + TOE_CAP_HALF[2])


def _add_toe_cap(spec: mujoco.MjSpec):
    from gear_sonic.supermimic.terrain import TERRAIN_BIT

    bodies = {b.name: b for b in spec.bodies}
    for side in ("left", "right"):
        g = bodies[f"{side}_ankle_roll_link"].add_geom(name=f"{side}_ring_toe_cap", type=mujoco.mjtGeom.mjGEOM_BOX)
        g.size, g.pos = list(TOE_CAP_HALF), list(toe_cap_pos())
        g.contype, g.conaffinity, g.group = TERRAIN_BIT, 0, 3
        g.mass, g.density = 0.0, 0.0


def foot_ring_on() -> bool:
    import os as _os
    return _os.environ.get("ACP_FOOT_RING", "0") == "1"


def build_x2(plant_name: str | None = None, mjcf_path: pathlib.Path = MJCF_PATH, foot_shells: bool = False,
             prop_slots: list | None = None, raster: dict | None = None, foot_terrain: bool = False,
             walls: list | None = None, wall_slots: int = 0, prop_world_slots: int = 0,
             foot_ring: bool | None = None) -> X2Model:
    # foot_shells stays OFF until tested in mujoco_warp and in a local run (operator 2026-10-22: the first Nebius run
    # uses only what local_v2 verified).
    plant = Plant(yaml.safe_load(CFG["plant"].read_text(encoding="utf-8")), CFG["plant"]) if CFG else load_plant(plant_name)
    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    if CFG:  # visual meshes: no collision, and the inertials are explicit, so they only cost compile time and GPU memory
        for g in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(g)
        for a in list(spec.meshes):
            spec.delete(a)
    spec.option.timestep = SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    hinges = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    names = [j.name for j in hinges]
    assert len(names) == NUM_HINGES, names

    for act in list(spec.actuators):
        spec.delete(act)
    kp, kd, eff, arm = (np.array([f(n) for n in names]) for f in (plant.kp_for, plant.kd_for, plant.effort_for, plant.armature_for))
    for j, n, p, d, e, a in zip(hinges, names, kp, kd, eff, arm):
        j.armature = a
        act = spec.add_actuator(name=f"pd_{n}", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = p
        act.biasprm[:3] = [0.0, -p, -d]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-e, e]

    if foot_shells:
        _add_foot_shells(spec)
    if prop_slots:  # terrain: one mocap box per prop slot (terrain.Terrain), placed per world at reset
        from gear_sonic.supermimic.terrain import add_slots

        add_slots(spec, prop_slots)
    if raster is not None:  # the course height raster as a static heightfield, shared by every world
        from gear_sonic.supermimic.terrain import add_hfield

        add_hfield(spec, raster)
    if walls:  # tall course geometry (walls, door jambs, posts, rails) as static boxes, shared by every world
        from gear_sonic.supermimic.terrain import add_walls

        add_walls(spec, walls)
    if wall_slots:  # per-world wall boxes (ACP stage 3, 2026-11-27): static boxes whose place and size the env sets per world
        from gear_sonic.supermimic.terrain import TERRAIN_BIT   # at reset (geom_pos / quat / size are per-world arrays in MuJoCo Warp)

        for i in range(int(wall_slots)):
            g = spec.worldbody.add_geom(name=f"wslot_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.01],
                                        pos=[0.0, 0.0, -50.0 - i], rgba=[0.7, 0.62, 0.5, 1.0])
            g.conaffinity = 1 | TERRAIN_BIT
            from gear_sonic.supermimic.terrain import box_contact
            box_contact(g)
    if prop_world_slots:  # stage-1 props as per-world boxes (2026-11-30; terrain.Terrain world_slots): pose, size, full rotation per world
        from gear_sonic.supermimic.terrain import add_world_slots

        add_world_slots(spec, prop_world_slots)
    # the MJCF's floor plane (z = 0, under the height field's zero cells) gets the floor contact too (config/sim_realism.yaml contact,
    # 2026-11-30 late; ACP_HF_FIX=1: solref 0.01 + priority 1 like the height field; else MuJoCo's default, as before)
    from gear_sonic.supermimic.terrain import contact_params as _cp
    for g in [g for g in spec.worldbody.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]:
        g.solref, g.priority = list(_cp()[0][0]), _cp()[0][1]
    if foot_ring is None:
        foot_ring = foot_ring_on()
    if foot_terrain and foot_ring:      # the ring replaces the terrain foot box (config/sim_realism.yaml contact)
        _add_foot_ring(spec)
        if toe_cap_on():                # slab19: blunt toe cap in front of the ring (ACP_TOE_CAP, default off)
            _add_toe_cap(spec)
    elif foot_terrain:
        _add_terrain_feet(spec)
    # X2_EXCLUDE_PAIRS=hip (coordinator, shared-model decision 2026-11-12, audit state/ssr_port_audit.md): the pelvis /
    # hip-roll convex hulls overlap up to 10.9 mm while the real meshes keep about 5 mm over the whole hip-roll range,
    # so that contact does not exist on the robot. Same variable name as the eval's second model.
    import os as _os
    if "hip" in _os.environ.get("X2_EXCLUDE_PAIRS", "").split(","):
        for side in ("left", "right"):
            ex = spec.add_exclude(); ex.bodyname1 = "pelvis"; ex.bodyname2 = f"{side}_hip_roll_link"
    model = spec.compile()
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    assert [int(model.jnt_qposadr[i]) for i in jids] == list(range(7, 7 + NUM_HINGES)), "hinges must follow the free joint in qpos"
    rng = model.jnt_range[jids]
    return X2Model(
        model=model, plant=plant, joint_names=names, kp=kp, kd=kd, effort=eff, armature=arm,
        action_scale=np.array([plant.action_scale_for(n) for n in names]),
        default_q=np.array([plant.default_pos_for(n) for n in names]),
        q_lo=rng[:, 0].copy(), q_hi=rng[:, 1].copy(),
    )  # fmt: skip


if __name__ == "__main__":
    x2 = build_x2()
    m = x2.model
    print(f"plant={x2.plant.name} nq={m.nq} nv={m.nv} nu={m.nu} ngeom={m.ngeom} dt={m.opt.timestep}")
    for i in (0, 4, 13, 22, 29):
        print(f"  {x2.joint_names[i]:28s} kp={x2.kp[i]:8.2f} kd={x2.kd[i]:6.3f} eff={x2.effort[i]:6.1f} "
              f"arm={x2.armature[i]:.5f} scale={x2.action_scale[i]:.4f} q0={x2.default_q[i]:+.3f}")  # fmt: skip
