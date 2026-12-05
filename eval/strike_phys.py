"""Strike realism on obstacle sides: DIAGNOSIS switches, all default off (2026-11-29; user: "find some physics tricks on the
obstacle sides of rising swing - make it cause the feet to stumble more to make it close to reality"; "if the feet bump into it,
create abnormal physics forces that can cause real world like stumbles"). Nothing here changes a standard result unless a
switch is set; the note() text goes into every result's model note when one is.

    STRIKE_FACE="mu[,solref_time[,condim]]"   thin plates (1 mm proud, top 6 mm below the beam top, priority 1 so their own
                                              parameters decide) on the two long side faces of every 4x4: face friction mu,
                                              optional contact time constant (default 0.02 s) and condim. Tops and floor unchanged.
    X2_TOE_BOX=1                              a box toe cap on each foot (the real toe is a blunt cap; the MJCF's toe is 2 cm
                                              spheres that roll up an edge), 4 mm above the sole plane so flat standing is unchanged.
    STRIKE_PERT="c,fmax,tmin,tmax[,vmin]"     strike perturbation: when a SWING foot moving into a rising face of a 4x4 or a
                                              stair riser touches it below the top (not descending, not loaded), the foot is held
                                              by a viscous force -c * v (N s / m, capped at fmax N; it never pushes the foot up or
                                              on) for a time drawn uniformly from tmin..tmax s per strike. One per swing.
    STRIKE_RELEASE=1                          the hold ends at once when the foot moves mostly upward (v_z > 0.1 m/s within
                                              30 deg of vertical) or the leg's own push on it (J^-T of actuator minus bias torques)
                                              is mostly upward (F_z > 40 N within 30 deg): the foot slides up the face (user,
                                              2026-11-30 late). Same rule: zones.py ACP_STRIKE_RELEASE, bridge_run.py SIM_STRIKE_RELEASE.
    STRIKE_PERT_CLS="4x4,stair"               the obstacle classes it applies to (default both).
    STRIKE_LOG=path                           one JSON line per perturbation fired.
"""
import json
import math
import os

import mujoco
import numpy as np

FACE = os.environ.get("STRIKE_FACE", "")
TOE = os.environ.get("X2_TOE_BOX", "") == "1"
PERT = os.environ.get("STRIKE_PERT", "")
PERT_CLS = tuple(os.environ.get("STRIKE_PERT_CLS", "4x4,stair").split(","))     # obstacle classes whose rising faces perturb
# STRIKE_PERT=config (2026-12-01; user: "we made sure every sim relies on the same config file to avoid these kind of discrepancies"):
# every value from config/sim_realism.yaml strike_perturbation.training_* (the numbers training's acp/zones.py is checked against):
# fire probability, per-strike c and cap drawn from their ranges, hold time, refractory, release rule; faces of the training's
# perturbed families (4x4s and logs -> class 4x4, blocks -> block; risers only if training_riser is on). STRIKE_PERT_CLS is ignored.
CFG = None
if PERT == "config":
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
    import sim_realism as _SR
    _c, _sha, _p = _SR.load()
    CFG = dict(_c["strike_perturbation"]); CFG["_sha"] = _sha[:12]
    if not CFG.get("training_enabled"):
        raise RuntimeError("STRIKE_PERT=config but strike_perturbation.training_enabled is false in " + _p)
    PERT_CLS = ("4x4", "block") + (("stair",) if CFG.get("training_riser") else ())
TOP_MARGIN = 0.012        # m: a strike is a contact at least this far below the face's top (a graze of the top edge is not one)
REFRACT = 0.35            # s after a hold ends before the same foot can be perturbed again
RELEASE = os.environ.get("STRIKE_RELEASE", "") == "1"
REL_DEG, REL_VZ, REL_F = 30.0, 0.1, 40.0
if CFG is not None:
    REFRACT = float(CFG["training_refractory_s"]); RELEASE = bool(CFG["training_release"])
    REL_DEG, REL_VZ, REL_F = float(CFG["training_release_deg"]), float(CFG["training_release_vz_mps"]), float(CFG["training_release_push_n"])


def _mostly_up(v, vmin):
    return v[2] > vmin and v[2] >= float(np.linalg.norm(v)) * math.cos(math.radians(REL_DEG))


def _leg_dofs(m, body):
    out = []
    while body > 0:
        for j in range(int(m.body_jntadr[body]), int(m.body_jntadr[body] + m.body_jntnum[body])):
            if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE:
                out.append(int(m.jnt_dofadr[j]))
        body = int(m.body_parentid[body])
    return out


def leg_push(m, d, body):
    """the force the leg's actuators put through the foot (world): J^-T (qfrc_actuator - qfrc_bias) over the leg joints"""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jp, jr, body)
    dofs = _leg_dofs(m, body)
    Jt = np.concatenate((jp[:, dofs], jr[:, dofs]), 0).T
    return np.linalg.solve(Jt.T @ Jt + 1e-5 * np.eye(6), Jt.T @ (d.qfrc_actuator[dofs] - d.qfrc_bias[dofs]))[:3]


def note():
    s = ""
    if FACE:
        s += " | DIAGNOSIS: 4x4 side-face plates STRIKE_FACE=%s" % FACE
    if TOE:
        s += " | DIAGNOSIS: box toe caps X2_TOE_BOX=1"
    if CFG is not None:
        s += " | strike perturbation from config/sim_realism.yaml (sha %s): p %s, c %s, cap %s, hold %s s, release %s, on %s" % (
            CFG["_sha"], CFG["training_p"], CFG["training_c_ns_per_m"], CFG["training_fmax_n"], CFG["training_hold_s"], RELEASE, "/".join(PERT_CLS))
    elif PERT:
        s += " | DIAGNOSIS: strike perturbation STRIKE_PERT=%s on %s" % (PERT, "/".join(PERT_CLS))
    return s


def add_to_spec(spec, plan, group):
    """Called from x2.build after the solid floor: face plates on the beams of `plan` (phys_floor.plan), toe caps on the feet."""
    if FACE and plan is not None:
        v = [float(t) for t in FACE.split(",")]
        mu, tc, cd = v[0], (v[1] if len(v) > 1 else 0.02), int(v[2] if len(v) > 2 else 3)
        for k, (c, h, q) in enumerate(plan["beams"]):
            ang = 2 * math.atan2(q[3], q[0])
            n = np.array([-math.sin(ang), math.cos(ang)])
            hz = h[2] - 0.003                                    # from the floor to 6 mm below the top
            for s in (-1, 1):
                p = [c[0] + s * n[0] * (h[1] + 0.0005), c[1] + s * n[1] * (h[1] + 0.0005), c[2] - h[2] + hz]
                g = spec.worldbody.add_geom(name="face_%d_%d" % (k, (s + 1) // 2), type=mujoco.mjtGeom.mjGEOM_BOX, size=[h[0], 0.001, hz], pos=p, quat=list(q))
                g.group, g.contype, g.conaffinity, g.priority = group, 1, 1, 1
                g.friction = [mu, 0.005, 0.0001]
                g.solref = [tc, 1.0]
                g.condim = cd
    if TOE:
        for side in ("left", "right"):
            b = spec.body(side + "_ankle_roll_link")
            g = b.add_geom(name=side + "_toe_cap", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.020, 0.050, 0.042], pos=[0.139, 0.0, -0.027])
            g.group, g.contype, g.conaffinity = 3, 1, 1
            g.mass = 0.0
            g.rgba = [0.9, 0.3, 0.1, 1]


def keep_friction(m, saved=None):
    """harness.reset overwrites every geom's friction with the protocol's; the face plates keep theirs."""
    ids = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("face_")]
    if saved is None:
        return {g: float(m.geom_friction[g, 0]) for g in ids}
    for g, v in saved.items():
        m.geom_friction[g, 0] = v


class Pert:
    def __init__(self, seed):
        v = [float(t) for t in PERT.split(",")] if PERT and CFG is None else []
        self.on = bool(v) or CFG is not None
        self.p, self.crange, self.frange = 1.0, None, None
        if CFG is not None:                                                  # training's values (config), drawn per strike
            self.crange, self.frange = tuple(CFG["training_c_ns_per_m"]), tuple(CFG["training_fmax_n"])
            self.c, self.fmax = self.crange[0], self.frange[0]
            self.tmin, self.tmax = (float(t) for t in CFG["training_hold_s"])
            self.p, self.vmin = float(CFG["training_p"]), 0.15
        elif self.on:
            self.c, self.fmax, self.tmin, self.tmax = v[:4]
            self.vmin = v[4] if len(v) > 4 else 0.15
        self.rng = np.random.default_rng(seed + 7919)
        self.seed, self.hold, self.free_at, self.fired = seed, {}, {}, []
        self._v6 = np.zeros(6)

    def maybe(self, tr, body, pos, fw, v6, cls, top):
        """A foot-side contact was seen this step. fw: contact force on the robot (world), v6: the foot body's velocity."""
        if not self.on or cls not in PERT_CLS or body in self.hold:
            return
        t = float(tr.d.time)
        if t < self.free_at.get(body, 0.0) or tr.load[body] >= 40.0:        # one per swing; a loaded (stance) foot never
            return
        fh = math.hypot(fw[0], fw[1])
        if fh < 1e-6 or pos[2] > top - TOP_MARGIN:                           # the top edge / a landing on top never
            return
        into = -(v6[3] * fw[0] + v6[4] * fw[1]) / fh                         # the foot's speed into the face
        if into < self.vmin or v6[5] < -0.10:                                # moving into it, rising or level (a descending foot never)
            return
        if self.p < 1.0 and self.rng.uniform() >= self.p:                   # training fires on training_p of qualifying strikes
            self.free_at[body] = t + REFRACT
            return
        if self.crange is not None:
            self.c, self.fmax = float(self.rng.uniform(*self.crange)), float(self.rng.uniform(*self.frange))
        T = float(self.rng.uniform(self.tmin, self.tmax))
        self.hold[body] = t + T
        self.fired.append(dict(seed=self.seed, t=round(t, 3), foot=tr.m.body(body).name[:5], into=round(into, 2), vz=round(float(v6[5]), 2),
                               z=round(float(pos[2]), 3), top=round(float(top), 3), T=round(T, 3), cls=cls))
        if os.environ.get("STRIKE_LOG"):
            with open(os.environ["STRIKE_LOG"], "a") as f:
                f.write(json.dumps(self.fired[-1]) + "\n")

    def apply(self, m, d):
        if not self.hold:
            return
        for body in list(self.hold):
            if d.time >= self.hold[body]:
                d.xfrc_applied[body, :3] = 0.0
                self.free_at[body] = self.hold.pop(body) + REFRACT
                continue
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, self._v6, 0)
            if RELEASE and (_mostly_up(self._v6[3:6], REL_VZ) or _mostly_up(leg_push(m, d, body), REL_F)):
                d.xfrc_applied[body, :3] = 0.0                               # sliding / pushed up the face: let go
                self.hold.pop(body)
                self.free_at[body] = float(d.time) + REFRACT
                continue
            F = -self.c * self._v6[3:6]
            F[2] = min(F[2], 0.0)                                            # resists rising; never lifts the foot
            n = float(np.linalg.norm(F))
            if n > self.fmax:
                F *= self.fmax / n
            d.xfrc_applied[body, :3] = F
