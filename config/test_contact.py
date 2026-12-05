"""Tests of config/sim_realism.yaml contact (user 2026-11-30 late): obstacle contact = floor contact (solref 0.01, priority 1) and the
foot ring (toe / heel / side spheres on the foot outline) in all three sims: ACP training (assets.build_x2), eval (eval/x2.build) and the
deploy sim (deploy/hiking/sim/make_scene.build).

    PA_ROBOT_DIR=<robot_description> python3 -m pytest -q config/test_contact.py
Needs the X2 MJCF (PA_ROBOT_DIR, default ~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description) and mujoco.
"""
import os
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
_RD = pathlib.Path(os.environ.get("PA_ROBOT_DIR") or (lambda o: str(o) if (o / "mjcf/x2_ultra.xml").exists() else str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))(REPO / "third_party/x2_robot_description"))   # config/x2p_paths.py order
os.environ.setdefault("PA_ROBOT_DIR", str(_RD))
for p in (HERE, REPO / "eval", REPO / "deploy" / "hiking" / "sim", REPO / "models" / "acp" / "code"):
    sys.path.insert(0, str(p))
import mujoco  # noqa: E402
import sim_realism as SR  # noqa: E402

SOLREF, PRIO = [0.01, 1.0], 1


def _names(m, d, other):
    out = set()
    for c in d.contact[:d.ncon]:
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if b == other:
                out.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a) or "sole/robot")
    return out


def _move_robot(m, d, geom, target):
    """translate the robot's free joint so that geom's centre lands on target"""
    mujoco.mj_forward(m, d)
    d.qpos[:3] += np.asarray(target) - d.geom_xpos[geom]
    mujoco.mj_forward(m, d)


def _gid(m, name):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert g >= 0, name
    return g


def _face_tests(m, box, label, floor_box=None):
    """toe into the box's -x face -> left toe ring contact; heel into its +x face -> heel ring contact; standing on floor_box -> sole only"""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c, h = d.geom_xpos[box].copy(), m.geom_size[box].copy()
    toe = _gid(m, "left_ring_toe_1")                  # the middle toe sphere (y = 0)
    r = SR.FOOT_RING_R
    _move_robot(m, d, toe, [c[0] - h[0] - r + 0.005, c[1], c[2]])
    hit = _names(m, d, box)
    assert any("ring_toe" in n for n in hit), (label, "toe", hit)
    assert not any("ring_heel" in n for n in hit), (label, hit)
    heel = _gid(m, "left_ring_heel_4")
    d = mujoco.MjData(m)
    _move_robot(m, d, heel, [c[0] + h[0] + r - 0.005, c[1], c[2]])
    hit = _names(m, d, box)
    assert any("ring_heel" in n for n in hit), (label, "heel", hit)
    if floor_box is not None:                         # standing: lowest sole sphere 1 mm into the floor box top
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        top = d.geom_xpos[floor_box][2] + m.geom_size[floor_box][2]
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        sol = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and
               not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("left_ring")]
        low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in sol)
        d.qpos[2] += top - 0.001 - low
        d.qpos[:2] += d.geom_xpos[floor_box][:2] - d.xpos[b][:2]     # left foot over the floor box
        mujoco.mj_forward(m, d)
        hit = _names(m, d, floor_box)
        assert hit and not any("ring" in n or "foot_terrain" in n for n in hit), (label, "standing", hit)


def test_constants_match_training():
    from gear_sonic.supermimic import assets as A
    assert A.FOOT_RING_R == SR.FOOT_RING_R
    assert [(l, round(x, 6), round(y, 6), round(z, 6)) for l, x, y, z in A.FOOT_RING] == \
        [(l, round(x, 6), round(y, 6), round(z, 6)) for l, x, y, z in SR.FOOT_RING]
    assert np.allclose(A.TERRAIN_FOOT_POS, SR.TERRAIN_FOOT_POS) and np.allclose(A.TERRAIN_FOOT_HALF, SR.TERRAIN_FOOT_HALF)
    solref, prio, solimp, box = SR.contact_settings()
    assert solref == SOLREF and prio == PRIO and solimp is None and box is False and SR.foot_ring_on()


def test_training_model():
    os.environ["ACP_HF_FIX"] = "1"; os.environ["ACP_FOOT_RING"] = "1"; os.environ.pop("ACP_BOX_SOLREF", None)
    from gear_sonic.supermimic.assets import build_x2
    from gear_sonic.supermimic.terrain import contact_params
    assert contact_params() == (([0.01, 1.0], 1), ([0.01, 1.0], 1))
    walls = [dict(center=[1.0, 0.0, 0.10], half=[0.10, 0.5, 0.10], quat=[1, 0, 0, 0]),
             dict(center=[-2.0, 0.0, -0.05], half=[0.5, 0.5, 0.05], quat=[1, 0, 0, 0])]
    m = build_x2("mc_20261024", mjcf_path=_RD / "mjcf" / "x2_ultra.xml", foot_terrain=True, walls=walls, wall_slots=2, prop_world_slots=2).model
    SR.check_contact_model(m, label="training")
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_terrain") < 0   # the ring replaces the box
    _face_tests(m, _gid(m, "wall_0"), "training", floor_box=_gid(m, "wall_1"))
    os.environ["ACP_FOOT_RING"] = "0"                 # an old-style model (box, no ring) is refused by the config
    m2 = build_x2("mc_20261024", mjcf_path=_RD / "mjcf" / "x2_ultra.xml", foot_terrain=True, walls=walls).model
    try:
        SR.check_contact_model(m2, label="training without ring")
        raise AssertionError("expected a refusal")
    except SR.RealismError as e:
        assert "ring" in str(e)
    os.environ["ACP_FOOT_RING"] = "1"; os.environ["ACP_BOX_SOLREF"] = "0.02"   # soft boxes: refused
    try:
        m3 = build_x2("mc_20261024", mjcf_path=_RD / "mjcf" / "x2_ultra.xml", foot_terrain=True, walls=walls).model
        SR.check_contact_model(m3, label="soft boxes")
        raise AssertionError("expected a refusal")
    except SR.RealismError as e:
        assert "solref" in str(e)
    finally:
        os.environ.pop("ACP_BOX_SOLREF", None)


def test_eval_model():
    import x2 as X

    def dress(spec):
        for nm, c, h in (("tbox", [1.0, 0.0, 0.10], [0.10, 0.5, 0.10]), ("tfloor", [-2.0, 0.0, -0.05], [0.5, 0.5, 0.05])):
            g = spec.worldbody.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=h, pos=c)
            g.contype, g.conaffinity = 1, 1
        SR.apply_contact_spec(spec)                   # dress runs after build's own pass
    x = X.build(None, dress=dress)
    m = x.model
    SR.check_contact_model(m, label="eval")
    assert list(m.geom_solref[_gid(m, "terrain")]) == SOLREF and m.geom_priority[_gid(m, "terrain")] == PRIO
    _face_tests(m, _gid(m, "tbox"), "eval", floor_box=_gid(m, "tfloor"))


def test_deploy_sim_scene():
    import make_scene as MS
    with tempfile.TemporaryDirectory() as td:
        MS.build("beam", pathlib.Path(td))
        m = mujoco.MjModel.from_xml_path(str(pathlib.Path(td) / "scene.xml"))
        SR.check_scene_file(str(pathlib.Path(td) / "scene.xml"))
        beams = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("beam_solid_", "wall_"))]
        assert beams, "beam scene without a solid 4x4"
        _face_tests(m, beams[0], "deploy sim")


if __name__ == "__main__":
    for t in (test_constants_match_training, test_training_model, test_eval_model, test_deploy_sim_scene):
        t(); print("ok", t.__name__)
