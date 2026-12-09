"""The X2 Ultra in MuJoCo (CPU) on an apparatus, for the common eval. Same model files for every track.

Robot files: PA_ROBOT_DIR, else this repo's third_party/x2_robot_description (setup/fetch_x2_description.sh), else the desktop
copy (ssr-x2/assets/robot), else /mnt/filesystem-g4/data/robots/x2_ultra, else ~/Projects/gwbc-x2's robot_description.
Physics: SIM_DT, implicitfast, PD inside the simulator (affine position actuators, torque-limited). The gains come from
the adapter (each track trains against its own plant); the default is config/x2_plant.json, the X2 deploy plant.
Collision: the robot's own collision geoms (12 sole spheres per foot, convex meshes elsewhere) against the walk raster
(a height field) and the wall boxes.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
from dataclasses import dataclass, field

import mujoco
import numpy as np
import phys_floor
import strike_phys

HERE = pathlib.Path(__file__).resolve().parent
SIM_DT = 0.0025
GROUP_TERRAIN, GROUP_WALL = 4, 5          # geom groups (robot: visual 1 / 2, collision 3)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_HALF = (0.1125, 0.05)                # m: sole rectangle, centred SOLE_X ahead of the ankle, SOLE_Z below it
SOLE_X, SOLE_Z = 0.038, 0.073
SOLE_R = 0.02                             # m: radius the 12 sole spheres per foot are given (see build)
STAND_Z = 0.68                            # m: pelvis height of the MJCF's standing pose (straight legs)


def robot_dir() -> pathlib.Path:
    own = pathlib.Path(__file__).resolve().parents[1] / "third_party/x2_robot_description"   # setup/fetch_x2_description.sh
    gwbc = pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"   # fallback used until 2026-12-05
    for p in (os.environ.get("PA_ROBOT_DIR"), own, "C:/Users/PC/projects/ssr-x2/assets/robot", "/mnt/filesystem-g4/data/robots/x2_ultra", gwbc):
        if p and (pathlib.Path(p) / "mjcf" / "x2_ultra.xml").exists():
            return pathlib.Path(p)
    raise FileNotFoundError("X2 model not found; set PA_ROBOT_DIR to the folder holding mjcf/x2_ultra.xml")


def _match(table, joint, default=None):
    for k, v in table.items():
        if k in joint:
            return float(v)
    if default is None:
        raise KeyError(joint)
    return default


def default_plant(joint_names):
    """kp, kd, effort, armature, default_q arrays (model joint order) of the deploy plant."""
    p = json.load(open(HERE / "config" / "x2_plant.json"))
    w = 2 * math.pi * p["natural_freq_hz"]
    arm = np.array([_match(p["armature"], j) for j in joint_names])
    return dict(kp=arm * w * w, kd=2 * p["damping_ratio"] * arm * w, effort=np.array([_match(p["effort"], j) for j in joint_names]),
                armature=arm, default_q=np.array([_match(p["default_joint_pos"], j, 0.0) for j in joint_names]))


@dataclass
class X2:
    model: mujoco.MjModel
    joint_names: list
    plant: dict
    qadr: np.ndarray
    dadr: np.ndarray
    terrain_geom: int
    wall_geoms: set
    wall_cls: dict = field(default_factory=dict)         # box geom id -> obstacle class, for boxes that are floor obstacles
    #                                                      (a slanted 4x4 cannot be in a height field): scored like the floor
    body_group: dict = field(default_factory=dict)       # body id -> "foot" | "shin" | "knee" | "thigh" | "trunk" | "arm" | "head"
    foot_ids: tuple = ()
    loose_bodies: frozenset = frozenset()                # bodies of loose objects (free joints): environment, not robot


def joint_names_of(mjcf: pathlib.Path):
    spec = mujoco.MjSpec.from_file(str(mjcf))
    return [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]


def _group_of(body_name: str):
    n = body_name
    if "ankle_roll" in n:
        return "foot"
    if "ankle_pitch" in n:
        return "shin"                      # the ankle pitch link sits at the bottom of the shin
    if "knee" in n:
        return "knee"                      # knee_link is the shank: knee joint down to the ankle
    if "hip" in n:
        return "thigh"
    if "head" in n:
        return "head"
    if any(k in n for k in ("shoulder", "elbow", "wrist")):
        return "arm"
    return "trunk"                         # pelvis, waist links, torso


def model_note():
    """'' for the standard eval model; a note when the second model (a robot self-contact pair excluded) is in use."""
    ex = os.environ.get("X2_EXCLUDE_PAIRS", "")
    s = "" if not ex else " | MODEL: self-contact excluded (%s), not the standard eval model" % ("pelvis-hip_roll both sides" if ex == "hip" else ex)
    if _nocontact_walls():
        s += " | COURSE TEST VARIANT: wall boxes %s without contact" % ",".join(sorted(_nocontact_walls()))
    if os.environ.get("TEST_BOX_4X4") == "1":
        s += " | TEST: 4x4s as boxes (height-field cells flattened)"
    if os.environ.get("TEST_TERRAIN_SOLREF"):
        s += " | TEST: terrain solref %s s" % os.environ["TEST_TERRAIN_SOLREF"]
    if os.environ.get("TEST_GROUND_PLANE") == "1":
        s += " | TEST: endless ground plane under the course (depth past the course edge sees floor)"
    s += phys_floor.note()
    s += strike_phys.note()
    if os.environ.get("DIAG_SCAN_DROP_CLAMP"):
        s += " | DIAGNOSTIC: drops deeper than %s m hidden from the height scans on the landing (not a result)" % os.environ["DIAG_SCAN_DROP_CLAMP"]
    return s


def _nocontact_walls():
    """APP_NOCONTACT_WALLS="202,..." (eval monitor, 2026-11-12): wall boxes kept in the scene but out of contact. Test variant
    only: on our apparatus box 202 is the landing deck plate, whose top (1.118 m) duplicates the walk raster there, so the
    sole spheres touch the deck twice."""
    v = os.environ.get("APP_NOCONTACT_WALLS", "")
    return {t.strip() for t in v.split(",") if t.strip()}


def _sim_realism():
    import sys as _sys
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config")
    if d not in _sys.path:
        _sys.path.insert(0, d)
    import sim_realism
    return sim_realism



def add_look(spec, app, wall_alpha=1.0):
    """NIST r3 (eval course ours_v4, user 2026-12-06 "the render tools too"): the drone build's photo textures as materials, from
    the course's look file (r3_look.json: name -> texture, size in metres, rgba). -> {box mat name: spec material} ("<mat>_w": the
    wall variant at wall_alpha, so walls never hide the robot; "_deck": the deck height field). Appearance only: no physics change.
    EVAL_LOOK=0 keeps the plain colours."""
    lk = getattr(app, "look", None) if app is not None else None
    if not lk or os.environ.get("EVAL_LOOK", "1") == "0":
        return {}
    out = {}
    for name, e in lk.get("materials", {}).items():
        for suf, alpha in (("", 1.0), ("_w", wall_alpha)):
            rgba = list(e.get("rgba", [1, 1, 1, 1]))[:3] + [float(alpha) * float(list(e.get("rgba", [1, 1, 1, 1]))[3])]
            kw = dict(name="look_" + name + suf, rgba=rgba, specular=float(e.get("specular", 0.1)), shininess=float(e.get("shininess", 0.2)),
                      reflectance=float(e.get("reflectance", 0.0)))
            if e.get("tex"):
                tn = "looktex_" + name
                if suf == "":
                    spec.add_texture(name=tn, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(pathlib.Path(lk["dir"]) / e["tex"]))
                sx, sy = e.get("size_m", [1.0, 1.0])
                spec.add_material(textures=["", tn], texuniform=True, texrepeat=[1.0 / sx, 1.0 / sy], **kw)
            else:
                spec.add_material(**kw)
            out[name + suf] = "look_" + name + suf
    if lk.get("deck_material") in lk.get("materials", {}):
        out["_deck"] = "look_" + lk["deck_material"]
    return out

def build(app=None, plant_override: dict | None = None, friction: float = 1.0, render_size=(1280, 720),
          wall_alpha: float = 1.0, cameras: list | None = None, dress=None) -> X2:
    """app: apparatus.Apparatus or None (flat plane). plant_override: any of kp, kd, effort, armature, default_q (31,).
    dress: renders only (eval/dress.py, 2026-11-14): a callable(spec) adding visual-only geoms (contype 0, group 0) before
    compile; the physics geoms are unchanged. Its return value is kept as x.dress."""
    rd = robot_dir()
    spec = mujoco.MjSpec.from_file(str(rd / "mjcf" / "x2_ultra.xml"))
    for cand in (rd / "urdf" / "x2_ultra" / "meshes", rd / "urdf" / "meshes"):
        if cand.exists():
            spec.meshdir = str(cand)
            break
    spec.option.timestep = SIM_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    hinges = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    names = [j.name for j in hinges]
    assert len(names) == 31, len(names)
    plant = default_plant(names)
    for k, v in (plant_override or {}).items():
        plant[k] = np.asarray(v, float)
        assert plant[k].shape == (31,), k
    for a in list(spec.actuators):
        spec.delete(a)
    for j, n, p, d, e, arm in zip(hinges, names, plant["kp"], plant["kd"], plant["effort"], plant["armature"]):
        j.armature = arm
        act = spec.add_actuator(name="pd_" + n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = p
        act.biasprm[:3] = [0.0, -p, -d]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-e, e]
    # Sole spheres are 5 mm in the MJCF. Against a height field a sphere that small gets tilted contact normals on flat
    # ground (27 % of standing contacts off vertical, down to 0.70). At SOLE_R = 2 cm with the same lowest point it is
    # 15 %, never below 0.92. ssr-x2 makes the same change for the same reason.
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.parent.name.endswith("ankle_roll_link"):
            if os.environ.get("X2_TOE_SPHERE_FIX") == "1" and g.pos[2] > -0.05:
                continue     # TEST (eval monitor 2026-12-04): the raised toe sphere keeps its MJCF size (resized, its top is 3 cm over the visual toe)
            g.pos = [g.pos[0], g.pos[1], g.pos[2] + SOLE_R - g.size[0]]
            g.size = [SOLE_R, 0, 0]
    # Second eval model (prepared 2026-11-12, NOT the standard one until the coordinator says so): X2_EXCLUDE_PAIRS="hip"
    # excludes the pelvis - hip_roll_link convex-hull contact on both sides (2.6 mm apart at the default pose, it carries
    # about 400-700 N in stance with SSR r6b; suspected hull artefact). Any other "body1:body2,body1:body2" list also works.
    _ex = os.environ.get("X2_EXCLUDE_PAIRS", "")
    if _ex:
        pairs = [("pelvis", "left_hip_roll_link"), ("pelvis", "right_hip_roll_link")] if _ex == "hip" else [tuple(p.split(":")) for p in _ex.split(",")]
        for b1, b2 in pairs:
            e = spec.add_exclude()
            e.bodyname1, e.bodyname2 = b1, b2
    for g in spec.geoms:                                   # the MJCF's own floor plane goes; the apparatus is the floor
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
            break
    mat = spec.add_material(name="deck", rgba=[0.74, 0.70, 0.62, 1])
    if app is None:
        g = spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], material="deck")
    else:
        # solid physics (user 2026-11-30, "solid objects everywhere"): every obstacle a box with its full rotation, the height field
        # only smooth ground (eval/solid_course.py); app.grid stays what the scans and the scoring read
        import solid_course
        if phys_floor.mode() == "solid_prims":
            solid_course.ensure(app)
            z = app.phys_grid
        else:
            z = app.grid
        box4 = os.environ.get("TEST_BOX_4X4") == "1" and bool(getattr(app, "route", {}).get("beam_lines") or getattr(app, "route", {}).get("beams"))
        if box4:   # TEST (2026-11-12): the 4x4s as boxes, their cells flattened in the physics height field only (scans keep app.grid)
            z = z.copy()
            xs, ys = app.x0 + app.res * np.arange(app.nx), app.y0 + app.res * np.arange(app.ny)
            XX, YY = np.meshgrid(xs, ys, indexing="ij")
            for b in app.route.get("beam_lines") or app.route.get("beams"):
                a_, b_ = np.array(b["a"], float), np.array(b["b"], float)
                ab = b_ - a_; tt = np.clip(((XX - a_[0]) * ab[0] + (YY - a_[1]) * ab[1]) / (ab @ ab), 0, 1)
                dist = np.hypot(XX - (a_[0] + tt * ab[0]), YY - (a_[1] + tt * ab[1]))
                z[dist < 0.07] = np.median(z[(dist > 0.10) & (dist < 0.2)])
        # the perfect-map height scan from the same objects as this physics (eval/seen_map.py, 2026-12-01; user: "make sure such
        # discrepancies don't creep up into training or evals"): height field z + every box in contact; always, not selectable
        import seen_map
        seen_map.attach(app, z)
        if seen_map.tall_walls_on():                          # 2026-12-07: walls one cell wide (X24); the registered map only
            import nist_canonical
            nist_canonical.check_seen_grid(app, True)
        zmin, top = float(z.min()), max(float(z.max() - z.min()), 1e-3)
        hf = spec.add_hfield(name="terrain", nrow=app.ny, ncol=app.nx, size=[(app.nx - 1) * app.res / 2, (app.ny - 1) * app.res / 2, top, 0.2])
        hf.userdata = ((z - zmin) / top).T.astype(np.float32).ravel().tolist()
        g = spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", material="deck",
                                    pos=[app.x0 + (app.nx - 1) * app.res / 2, app.y0 + (app.ny - 1) * app.res / 2, zmin])
    g.group, g.contype, g.conaffinity = GROUP_TERRAIN, 1, 1
    if app is not None and os.environ.get("TEST_TERRAIN_SOLREF"):
        g.solref = [float(os.environ["TEST_TERRAIN_SOLREF"]), 1.0]    # TEST: stiffer floor contact (default 0.02 s time constant)
    if app is not None and os.environ.get("TEST_BOX_4X4") == "1" and box4:
        for k, b in enumerate(app.route.get("beam_lines") or app.route.get("beams")):
            a_, b_ = np.array(b["a"], float), np.array(b["b"], float); c = (a_ + b_) / 2; L = float(np.linalg.norm(b_ - a_)); ang = math.atan2(*(b_ - a_)[::-1])
            gz = float(app.height(c[0] + 0.15 * math.sin(ang), c[1] - 0.15 * math.cos(ang)))
            bx = spec.worldbody.add_geom(name="test_4x4_%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, 0.0445, 0.0445],
                                         pos=[c[0], c[1], gz + 0.0445], quat=[math.cos(ang / 2), 0, 0, math.sin(ang / 2)], material="deck")
            bx.group, bx.contype, bx.conaffinity = GROUP_TERRAIN, 1, 1
            bx.friction = [friction, 0.005, 0.0001]
    if app is not None and os.environ.get("TEST_GROUND_PLANE") == "1":
        # TEST option (eval monitor 2026-11-12): an endless floor 0.5 mm under the course's lowest cell, so depth rays that leave the
        # 8 m height field still hit ground instead of reading "nothing" (a drop) at the course edge. Not used for results.
        gp = spec.worldbody.add_geom(name="test_ground_plane", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], material="deck",
                                     pos=[0, 0, float(app.grid.min()) - 0.0005])
        gp.group, gp.contype, gp.conaffinity = GROUP_TERRAIN, 1, 1
    g.friction = [friction, 0.005, 0.0001]
    plates = set()
    if app is not None and phys_floor.enabled():           # OPTION: solid physics floor; the height field is drawn and scanned only
        g.contype, g.conaffinity = 0, 0
        _plan, plates = phys_floor.add_to_spec(spec, app, friction)
        strike_phys.add_to_spec(spec, _plan, phys_floor.GROUP_PHYS)       # DIAGNOSIS switches, default off
    elif strike_phys.TOE:
        strike_phys.add_to_spec(spec, None, phys_floor.GROUP_PHYS)
    spec.add_material(name="wall", rgba=[0.80, 0.66, 0.45, wall_alpha])
    spec.add_material(name="loose", rgba=[0.62, 0.60, 0.56, 1.0])
    look = add_look(spec, app, wall_alpha)                   # NIST r3 (ours_v4): photo textures per box; appearance only
    if look:
        g.material = look.get("_deck", "deck")
    for i, b in enumerate(app.boxes if app is not None else []):
        if b.get("mass"):
            # a loose object (terrain-park loose_debris; user, 2026-11-26: "lose parts that can roll or move around - add real
            # weights"): its own body on a free joint, the given mass, uniform density; a cylinder lies along the box's own x
            lb = spec.worldbody.add_body(name="loose_%d" % i, pos=list(b["center"]), quat=list(b["quat"]))
            lb.add_freejoint()
            if b.get("shape") == "cylinder":
                w = lb.add_geom(name="wall_%d" % i, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[float(b["half"][1]), float(b["half"][0]), 0],
                                quat=[0.7071068, 0, 0.7071068, 0], material="loose")
            else:
                w = lb.add_geom(name="wall_%d" % i, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(b["half"]), material="loose")
            w.mass = float(b["mass"])
            w.group, w.contype, w.conaffinity = GROUP_WALL, 1, 1
            w.friction = [float(b.get("friction", friction)), 0.005, 0.0001]
            continue
        if b.get("shape") == "cylinder":      # a fixed cylinder along the box's own x (captured handrails / bars; 2026-12-05, was a square bar)
            qc = np.zeros(4); mujoco.mju_mulQuat(qc, np.asarray(b["quat"], float), np.array([0.7071068, 0, 0.7071068, 0]))
            w = spec.worldbody.add_geom(name="wall_%d" % i, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[float(b["half"][1]), float(b["half"][0]), 0],
                                        pos=list(b["center"]), quat=qc.tolist(), material="wall")
        else:
            w = spec.worldbody.add_geom(name="wall_%d" % i, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(b["half"]), pos=list(b["center"]),
                                        quat=list(b["quat"]), material=look.get(b.get("mat", "") + "_w", "wall"))
        w.group, w.contype, w.conaffinity = GROUP_WALL, 1, 1
        if str(i) in _nocontact_walls() or i in plates:     # test variant / solid floor: a box drawn but not in contact (see model_note)
            w.contype, w.conaffinity = 0, 0
        w.friction = [friction, 0.005, 0.0001]
    for i, b in enumerate(getattr(app, "solid_boxes", None) or [] if app is not None and phys_floor.mode() == "solid_prims" else []):
        # the solids of eval/solid_course.py: terrain (scored like the floor, as the raster they replace), full rotation
        w = spec.worldbody.add_geom(name="solid_%d" % i, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(b["half"]), pos=list(b["center"]),
                                    quat=list(b["quat"]), material=look.get(b.get("mat", ""), "deck"))
        w.group, w.contype, w.conaffinity = GROUP_TERRAIN, 1, 1
        w.friction = [friction, 0.005, 0.0001]
    for k, v in enumerate((getattr(app, "vis", None) or []) if look else []):      # tapes: visual only
        w = spec.worldbody.add_geom(name="look_vis_%d" % k, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(v["half"]), pos=list(v["center"]),
                                    quat=list(v["quat"]), material=look.get(v["mat"], "deck"))
        w.group, w.contype, w.conaffinity = 0, 0, 0
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.70, 0.78, 0.88], rgb2=[0.25, 0.28, 0.33], width=256, height=256)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = render_size
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.quality.shadowsize = 4096
    spec.worldbody.add_light(name="sun", pos=[0, 0, 10], dir=[0.3, 0.2, -1], diffuse=[0.5, 0.5, 0.5], castshadow=True,
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for c in cameras or []:                                 # fixed cameras on robot bodies (dict: name, body, pos, xyaxes, fovy)
        cam = spec.body(c["body"]).add_camera(name=c["name"], pos=c["pos"], fovy=c["fovy"])
        xa, ya = np.array(c["xyaxes"][:3], float), np.array(c["xyaxes"][3:], float)   # camera x (right) and y (up) in the body frame
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack((xa, ya, np.cross(xa, ya)), 1).ravel())    # MuJoCo cameras look along -z
        cam.quat = q
    # contact (config/sim_realism.yaml contact, user 2026-11-30 late): the floor and every obstacle get the training floor's contact
    # (solref 0.01, priority 1: "apply same as the floor"), the feet the training foot collider (foot ring) for obstacle faces
    _SR = _sim_realism()
    _SR.add_foot_colliders(spec)
    _SR.apply_contact_spec(spec)
    dress_info = dress(spec) if dress is not None else None
    m = spec.compile()
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    x = X2(m, names, plant, np.array([m.jnt_qposadr[i] for i in jid]), np.array([m.jnt_dofadr[i] for i in jid]),
           mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain"),
           {g for g in range(m.ngeom) if m.geom_group[g] == GROUP_WALL})
    for i, b in enumerate(app.boxes if app is not None else []):
        if b.get("cls"):
            x.wall_cls[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall_%d" % i)] = b["cls"]
    for b in range(1, m.nbody):
        x.body_group[b] = _group_of(m.body(b).name)
    x.foot_ids = tuple(m.body(n).id for n in FOOT_BODIES)
    x.loose_bodies = frozenset(b for b in range(1, m.nbody) if m.body(b).name.startswith("loose_"))
    x.dress = dress_info.finish(m) if dress_info is not None and hasattr(dress_info, "finish") else dress_info
    return x


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
