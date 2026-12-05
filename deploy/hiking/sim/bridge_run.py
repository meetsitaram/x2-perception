"""Run the gwbc-x2 MuJoCo bridge unchanged (used at run time, not copied), with two additions:

1. Torso IMU in the body frame: the bridge's torso gyro comes from mj_objectVelocity(mjOBJ_BODY, local), the body's inertial
   frame (rotated on the X2); the real IMU and the Hiking adapter use the body frame (mjOBJ_XBODY). Local-frame calls are
   redirected to XBODY; world-frame calls are untouched.
2. Robot reset (sim only; the bridge has none, its scene_reset moves scene objects): a UDP datagram "reset" on <public-ip>:5691
   stands the robot up in its --init-pose where it fell (user: "reset only where it falls, or at least some flat terrain near
   that place"): same heading, on the nearest flat patch within 2.5 m (0.5 m square, floor within 1 cm, nothing taller),
   at rest, physics frozen until the next deploy command, as at start. The deploy node sends it after it has stopped
   commanding (pad: View / Back held 1 s). BRIDGE_SPAWN="x,y,yaw_deg" (env): the same reset once at start, at that place.

    python3 bridge_run.py /path/to/gwbc-x2/gear_sonic_deploy/scripts/x2_mujoco_ros_bridge.py [bridge args...]
"""
import importlib.util
import math
import os
import socket
import sys
import threading

import mujoco
import numpy as np

RESET_PORT = 5691
_object_velocity = mujoco.mj_objectVelocity


def _xbody_local(m, d, objtype, objid, res, flg_local):
    if flg_local and objtype == mujoco.mjtObj.mjOBJ_BODY:
        objtype = mujoco.mjtObj.mjOBJ_XBODY
    return _object_velocity(m, d, objtype, objid, res, flg_local)


mujoco.mj_objectVelocity = _xbody_local
_reset_requested = threading.Event()
_release_requested = threading.Event()             # "release": drop the gantry band (the deploy node sends it once its policy runs)
_spawn = [tuple(float(v) for v in os.environ["BRIDGE_SPAWN"].split(","))] if os.environ.get("BRIDGE_SPAWN") else []
if _spawn:
    _reset_requested.set()


def _listen():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("<public-ip>", RESET_PORT))
    while True:
        msg = s.recv(128).strip()
        if msg == b"reset":
            _reset_requested.set()
        elif msg == b"release":
            _release_requested.set()
        elif msg == b"spawn clear":                     # forget a chosen place: resets happen where the robot is again
            _spawn.clear()
        elif msg.startswith(b"spawn "):                 # "spawn x,y,yaw_deg" (spawn_page.py): where the NEXT reset puts the robot
            try:
                _spawn[:] = [tuple(float(v) for v in msg[6:].decode().split(","))]
                print("[bridge_run] next reset goes to (%.2f, %.2f), yaw %.0f deg" % _spawn[0], flush=True)
            except Exception as e:
                print("[bridge_run] bad spawn message %r: %s" % (msg, e), flush=True)


def _floor(m, d, x, y, groups):
    """Floor height under (x, y); None off the map (no hit, or only the catch floor: the scene's plane under the terrain)."""
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 5.0]), np.array([0.0, 0.0, -1.0]), groups, 1, -1, gid)
    if dist < 0 or (m.ngeom > 1 and m.geom_type[gid[0]] == mujoco.mjtGeom.mjGEOM_PLANE and m.nhfield > 0):
        return None
    return 5.0 - dist


def _flat_spot(m, d, x0, y0, radius=2.5, step=0.1, half=0.25, tol=0.01, clear=None):
    """Nearest (x, y, floor z) within radius whose 0.5 m square of floor (terrain group 4 and walls group 5) is flat and on the
    map; then within 15 m in coarser steps (fallen off the map: back onto its edge); else None (the caller uses the spawn)."""
    return (_search(m, d, x0, y0, radius, step, half, tol, clear=clear)
            or _search(m, d, x0, y0, 15.0, 0.25, half, tol, r0=radius, clear=clear))


def _search(m, d, x0, y0, radius, step, half, tol, r0=0.0, clear=None):
    terrain, both = np.zeros(6, np.uint8), np.zeros(6, np.uint8)
    terrain[4] = 1                      # the floor: terrain only (a wall or rail top is not a floor)
    both[4] = both[5] = 1               # anything standing on it (walls, props: group 5)
    offs = [(dx, dy) for dx in (-half, 0.0, half) for dy in (-half, 0.0, half)]
    for r in np.arange(r0, radius + 1e-9, step):
        n = max(1, int(round(2 * math.pi * r / step)))
        for k in range(n):
            a = 2 * math.pi * k / n
            x, y = x0 + r * math.cos(a), y0 + r * math.sin(a)
            z = [_floor(m, d, x + dx, y + dy, terrain) for dx, dy in offs]
            if None in z or max(z) - min(z) >= tol:
                continue
            top = [_floor(m, d, x + dx, y + dy, both) for dx, dy in offs]
            if all(t is not None and t - zz < 0.02 for t, zz in zip(top, z)):
                zc = float(np.median(z))
                if clear is None or clear(x, y, zc):
                    return x, y, zc
    return None


def _clearance_test(m, d, q0, quat, margin=0.15):
    """-> clear(x, y, floor_z): the robot in the stand pose there, and shifted by margin each way, touches nothing but the floor
    with its feet (no wall / prop contact, no shin or hand in the ground). Checked with MuJoCo's own collision on the real
    robot geometry (thin walls slipped between the old 0.25 m probe points; user 2026-11-15: "launched inside a wall")."""
    root = m.body("pelvis").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis") >= 0 else 1
    robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[root]}
    feet = {g for g in robot if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link")}

    def ok_at(x, y, z):
        d.qpos[:] = q0
        d.qpos[0], d.qpos[1], d.qpos[2] = x, y, q0[2] + z + 0.01
        d.qpos[3:7] = quat
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in robot) == (g2 in robot):
                continue
            mine, other = (g1, g2) if g1 in robot else (g2, g1)
            if m.geom_group[other] != 4 or mine not in feet:     # a wall / prop, or a non-foot part in the ground
                return False
        return True

    def clear(x, y, z):
        return all(ok_at(x + dx, y + dy, z) for dx, dy in ((0, 0), (margin, 0), (-margin, 0), (0, margin), (0, -margin)))
    return clear


def _band_advance(band, pose, yaw):
    """The bridge's ElasticBand.Advance, holding heading `yaw` instead of 0 (a robot spawned facing elsewhere was twisted back)."""
    from scipy.spatial.transform import Rotation as R
    pos, quat, lin_vel, ang_vel = pose[0:3], pose[3:7], pose[7:10], pose[10:13]
    f = band.kp_pos * (band.point - pos + np.array([0.0, 0.0, band.length])) + band.kd_pos * (0.0 - lin_vel)
    rot = R.from_euler("z", -yaw) * R.from_quat([quat[1], quat[2], quat[3], quat[0]])
    rv = R.from_euler("z", yaw).apply(rot.as_rotvec())          # the error, back in the world frame
    return np.concatenate([f, -band.kp_ang * rv - band.kd_ang * ang_vel])


def _leg_dofs(m, body):
    """dof addresses of the hinge joints from a foot body up to the floating base"""
    out = []
    while body > 0:
        for j in range(int(m.body_jntadr[body]), int(m.body_jntadr[body] + m.body_jntnum[body])):
            if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE:
                out.append(int(m.jnt_dofadr[j]))
        body = int(m.body_parentid[body])
    return out


def _mostly_up(v, deg, vmin):
    n = float(np.linalg.norm(v))
    return v[2] > vmin and v[2] >= n * math.cos(math.radians(deg))


class _StrikePert:
    """The training's strike perturbation (ACP_STRIKE_PERT, models/acp/code/acp/env.py; eval/strike_phys.py) in the sim
    (user, 2026-11-29: "introduce the stumble bump to the sim? the same one we added to training"). When a SWING foot (load under
    40 N) moving into a solid 4x4's side (beam_solid_* geoms, make_scene.py) at 0.15 m/s or more, not descending, touches it at
    least 12 mm below its top, then with probability P the foot is held by a viscous force -c v (c 400-800 N s/m, capped at
    150-300 N, never lifting the foot) for 0.05-0.30 s (HOLD_S / FMAX_N / C_NSM; 2026-11-30 late, was 200-400 N, 0.05-0.45 s). One roll per strike, 0.35 s after a hold before that foot can be held
    again. SIM_STRIKE_PERT=0 turns it off; SIM_STRIKE_P sets P (training: 0.4).
    Release (SIM_STRIKE_RELEASE=1, default; user 2026-11-30 late: "let go early if the force commanded by the robot is close to
    vertical, where in the real world it goes sliding along the face"): every physics step of a hold, the hold ends at once when the
    foot moves mostly upward (v_z > 0.1 m/s within 30 deg of vertical) OR the leg's own push on the foot (actuator minus bias joint
    torques through the leg Jacobian, F = J^-T tau) is mostly upward (F_z > 40 N within 30 deg of vertical; catches a foot the hold
    has slowed to nearly 0). Same rule as training: models/acp/code/acp/zones.py (ACP_STRIKE_RELEASE)."""

    REL_DEG, REL_VZ, REL_F = 30.0, 0.1, 40.0
    C_NSM, FMAX_N, HOLD_S = (400.0, 800.0), (150.0, 300.0), (0.05, 0.30)   # = zones.py PERT_C / PERT_F / PERT_T (config/sim_realism.yaml)

    def __init__(self, m):
        self.on = os.environ.get("SIM_STRIKE_PERT", "1") == "1"
        self.p = float(os.environ.get("SIM_STRIKE_P", "0.4"))
        sd = os.environ.get("SIM_STRIKE_SEED")                    # fixed seed: the same draws at every scoring (2026-11-30)
        self.rng = np.random.default_rng(int(sd) if sd else None)
        self.feet = {m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")}
        self.foot_geom = {g: int(m.geom_bodyid[g]) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.feet}
        self.beam = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("beam_solid_")}
        self.hold, self.free_at, self.n_strikes, self.n_held = {}, {}, 0, 0
        self.f6, self.v6 = np.zeros(6), np.zeros(6)
        self.seen, self.seen_new, self.m = {}, False, m
        self.release = os.environ.get("SIM_STRIKE_RELEASE", "1") == "1"
        self.n_released = 0
        self.leg_dofs = {b: _leg_dofs(m, b) for b in self.feet}
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        print("[bridge_run] strike perturbation %s on %d solid 4x4s (p %.2f)" % ("ON" if self.on else "off", len(self.beam), self.p), flush=True)

    def _why(self, body, t, why):
        if self.seen_new:                                                   # once per touch: why it is not a strike
            self.seen_new = False
            print("[bridge_run] 4x4 touch (%s) t %.2f, not a strike: %s" % (self.m.body(body).name[:5], t, why), flush=True)

    def push(self, m, d, body):
        """the force the leg's actuators put through the foot (world): J^-T (qfrc_actuator - qfrc_bias) over the leg joints"""
        mujoco.mj_jacBody(m, d, self.jacp, self.jacr, body)
        dofs = self.leg_dofs[body]
        Jt = np.concatenate((self.jacp[:, dofs], self.jacr[:, dofs]), 0).T          # (J, 6) = J^T
        tau = d.qfrc_actuator[dofs] - d.qfrc_bias[dofs]
        return np.linalg.solve(Jt.T @ Jt + 1e-5 * np.eye(6), Jt.T @ tau)[:3]

    def _up(self, m, d, body, v):
        if _mostly_up(v, self.REL_DEG, self.REL_VZ):
            return "foot rising %.2f m/s (v %s)" % (v[2], np.round(v, 2))
        F = self.push(m, d, body)
        if _mostly_up(F, self.REL_DEG, self.REL_F):
            return "robot pushes the foot up %.0f N (F %s)" % (F[2], np.round(F, 0))
        return ""

    def step(self, m, d):
        if not self.on or not self.beam:
            return
        t = float(d.time)
        load = dict.fromkeys(self.feet, 0.0)
        hits = []
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            fg = g1 if g1 in self.foot_geom else (g2 if g2 in self.foot_geom else -1)
            if fg < 0:
                continue
            mujoco.mj_contactForce(m, d, k, self.f6)
            other = g2 if fg == g1 else g1
            if other not in self.beam:                                      # weight on the foot: the floor / treads, not the face it hits
                load[self.foot_geom[fg]] += abs(self.f6[0])
            if other in self.beam:
                n = np.array(c.frame[:3]) * (1.0 if fg == g2 else -1.0)      # normal from the beam towards the foot
                hits.append((self.foot_geom[fg], other, n, np.array(c.pos)))
        for body, g, n, pos in hits:
            if body in self.hold or t < self.free_at.get(body, 0.0):
                continue
            if t - self.seen.get(body, -1.0) > 0.3:                          # a new touch: say what it was (diagnosis, 2026-11-29)
                self.seen_new = True
            self.seen[body] = t
            if load[body] >= 40.0:
                self._why(body, t, "foot loaded %.0f N" % load[body])
                continue
            R = d.geom_xmat[g].reshape(3, 3)
            top = float(d.geom_xpos[g][2] + np.abs(R[2]) @ m.geom_size[g])
            nh = math.hypot(n[0], n[1])
            if nh < 0.3 or pos[2] > top - 0.012:                           # the top edge / a landing on top never
                self._why(body, t, "on / at the top (contact %.3f, top %.3f)" % (pos[2], top))
                continue
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, self.v6, 0)
            into = -(self.v6[3] * n[0] + self.v6[4] * n[1]) / nh
            if into < 0.15 or self.v6[5] < -0.10:
                self._why(body, t, "into %.2f m/s, vz %.2f" % (into, self.v6[5]))
                continue
            self.n_strikes += 1
            if self.rng.random() >= self.p:
                self.free_at[body] = t + 0.35
                print("[bridge_run] strike %d (%s, into %.2f m/s): no hold" % (self.n_strikes, m.body(body).name[:5], into), flush=True)
                continue
            T = float(self.rng.uniform(*self.HOLD_S))
            self.hold[body] = (t + T, float(self.rng.uniform(*self.C_NSM)), float(self.rng.uniform(*self.FMAX_N)))
            self.n_held += 1
            print("[bridge_run] strike %d (%s, into %.2f m/s): HELD %.2f s (%d of %d held)" % (
                self.n_strikes, m.body(body).name[:5], into, T, self.n_held, self.n_strikes), flush=True)
        for body in list(self.hold):
            until, cc, fmax = self.hold[body]
            if t >= until or until - t > 0.5:                              # (a reset rewinds the sim clock: drop the hold)
                d.xfrc_applied[body, :3] = 0.0
                del self.hold[body]
                self.free_at[body] = until + 0.35
                continue
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, self.v6, 0)
            if self.release:
                why = self._up(m, d, body, self.v6[3:6])
                if why:                                                    # sliding / pushed up the face: let go now
                    d.xfrc_applied[body, :3] = 0.0
                    del self.hold[body]
                    self.free_at[body] = t + 0.35
                    self.n_released += 1
                    print("[bridge_run] hold released t %.2f (%s): %s" % (t, m.body(body).name[:5], why), flush=True)
                    continue
            F = -cc * self.v6[3:6]
            F[2] = min(F[2], 0.0)
            nF = float(np.linalg.norm(F))
            if nF > fmax:
                F *= fmax / nF
            d.xfrc_applied[body, :3] = F


class _Recorder:
    """SIM_RECORD=<dir> (default off; user, 2026-11-30 swing review): every physics step t, qpos, qvel and per-foot contact flags
    (floor / 4x4 face / 4x4 top) into preallocated 10 s buffers; a full buffer goes to <dir>/sim_record_NNNN.npz from a writer
    thread (per-step I/O and a growing file stalled the sim: the deploy saw 100+ ms old data). close() writes the last part."""

    def __init__(self, m):
        self.dir = os.environ.get("SIM_RECORD", "")
        self.on = bool(self.dir)
        if not self.on:
            return
        import atexit, queue
        os.makedirs(self.dir, exist_ok=True)
        feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.fg = {g: feet.index(int(m.geom_bodyid[g])) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in feet}
        self.beam = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("beam_solid_")}
        self.top = {}
        self.N = int(10.0 / m.opt.timestep) + 1
        self.nq, self.nv = m.nq, m.nv
        self.n, self.k = 0, 0
        self.buf = self._new()
        self.q = queue.Queue()
        threading.Thread(target=self._writer, daemon=True).start()
        atexit.register(self.close)
        print("[bridge_run] recording every step (dt %.4f) to %s/sim_record_NNNN.npz (10 s chunks, writer thread)" % (m.opt.timestep, self.dir), flush=True)

    def _new(self):
        return dict(t=np.zeros(self.N), qpos=np.zeros((self.N, self.nq), np.float32), qvel=np.zeros((self.N, self.nv), np.float32),
                    c=np.zeros((self.N, 6), bool),          # c: floor L R, face L R, top L R
                    fb=np.zeros((self.N, 2), np.float32),   # 2026-12-04 beam-bump study: normal force foot-on-4x4 (N), L R
                    ob=np.full(self.N, -1, np.int16), fo=np.zeros(self.N, np.float32))   # other robot body on a 4x4 (id, N)

    def _writer(self):
        while True:
            n, b, k = self.q.get()
            np.savez(os.path.join(self.dir, "sim_record_%04d.npz" % n), t=b["t"][:k], qpos=b["qpos"][:k], qvel=b["qvel"][:k],
                     c_floor=b["c"][:k, 0:2], c_face=b["c"][:k, 2:4], c_top=b["c"][:k, 4:6],
                     f_beam=b["fb"][:k], other_body=b["ob"][:k], other_force=b["fo"][:k])

    def close(self):
        if self.on and self.k:
            self.q.put((self.n, self.buf, self.k)); self.k = 0
            import time as _t; _t.sleep(1.0)

    def step(self, m, d):
        if not self.on:
            return
        b, k = self.buf, self.k
        b["t"][k] = d.time; b["qpos"][k] = d.qpos; b["qvel"][k] = d.qvel
        row = b["c"][k]; row[:] = False
        b["fb"][k] = 0.0; b["ob"][k] = -1; b["fo"][k] = 0.0
        f6 = np.zeros(6)
        for j in range(d.ncon):
            c = d.contact[j]
            g1, g2 = int(c.geom1), int(c.geom2)
            f = g1 if g1 in self.fg else (g2 if g2 in self.fg else -1)
            if f < 0:
                if g1 in self.beam or g2 in self.beam:            # a shin / knee / hand on a 4x4
                    mujoco.mj_contactForce(m, d, j, f6)
                    if abs(f6[0]) >= b["fo"][k]:
                        b["ob"][k] = int(m.geom_bodyid[g2 if g1 in self.beam else g1]); b["fo"][k] = abs(f6[0])
                continue
            if (g2 if f == g1 else g1) in self.beam:
                mujoco.mj_contactForce(m, d, j, f6); b["fb"][k, self.fg[f]] += abs(f6[0])
            o, i = (g2 if f == g1 else g1), self.fg[f]
            if o in self.beam:
                if o not in self.top:
                    R = d.geom_xmat[o].reshape(3, 3); self.top[o] = float(d.geom_xpos[o][2] + np.abs(R[2]) @ m.geom_size[o])
                row[4 + i if c.pos[2] > self.top[o] - 0.012 else 2 + i] = True
            else:
                row[i] = True
        self.k += 1
        if self.k == self.N:
            self.q.put((self.n, self.buf, self.k)); self.n += 1
            self.buf, self.k = self._new(), 0


class _Lag:
    """SIM ONLY, default off (2026-12-04 beam-bump study). SIM_ACT_LAG_MS: every joint command acts this much later (the real
    X2's command-to-motion lag, FINDINGS X6). SIM_LATE_STEP_P: this share of commands acts one 20 ms control tick later still."""

    def __init__(self):
        self.lag = float(os.environ.get("SIM_ACT_LAG_MS", "0")) / 1e3
        self.p = float(os.environ.get("SIM_LATE_STEP_P", "0"))
        self.on = self.lag > 0 or self.p > 0
        self.rng = np.random.default_rng(int(os.environ.get("SIM_LATE_STEP_SEED", "0")))
        import collections
        self.q = collections.deque(); self.last = None; self.cur = None; self.n = 0; self.late = 0
        if self.on:
            print("[bridge_run] SIM ONLY: joint commands delayed %.0f ms, %.0f %% of them one tick (20 ms) more" % (self.lag * 1e3, self.p * 100), flush=True)

    def swap_in(self, br):
        t = br.mj_data.time
        with br.cmd_lock:
            tp, tv = br._target_pos, br._target_vel
            if self.last is None or not np.array_equal(tp, self.last):
                self.last = tp.copy(); self.n += 1
                k = int(t / 0.02)                                 # one draw per 20 ms control tick (the relay repeats at 500 Hz)
                if k != getattr(self, "tick", None):
                    self.tick = k; self.tick_late = self.rng.random() < self.p; self.late += self.tick_late
                late = self.tick_late
                self.q.append((t + self.lag + (0.02 if late else 0.0), tp.copy(), tv.copy()))
                if self.cur is None:
                    self.cur = (tp.copy(), tv.copy())
            while self.q and self.q[0][0] <= t:
                _, a, b_ = self.q.popleft(); self.cur = (a, b_)
            self.true = (tp.copy(), tv.copy())
            br._target_pos[:] = self.cur[0]; br._target_vel[:] = self.cur[1]

    def swap_out(self, br):
        with br.cmd_lock:
            same = br._target_pos == self.cur[0]                  # joints no new command wrote meanwhile
            br._target_pos[same] = self.true[0][same]; br._target_vel[same] = self.true[1][same]


def _patch(cls):
    band = cls._apply_elastic_band
    pd = cls._apply_pd

    def pd_lagged(self):
        if not hasattr(self, "_lagm"):
            self._lagm = _Lag()
        if not self._lagm.on:
            return pd(self)
        self._lagm.swap_in(self)
        try:
            return pd(self)
        finally:
            self._lagm.swap_out(self)

    cls._apply_pd = pd_lagged

    def band_and_strikes(self):
        band(self)                         # writes the band link's xfrc_applied (not a foot); then the strike holds on the feet
        if not hasattr(self, "_strike"):
            self._strike = _StrikePert(self.mj_model)
        self._strike.step(self.mj_model, self.mj_data)
        if not hasattr(self, "_rec"):
            self._rec = _Recorder(self.mj_model)
        self._rec.step(self.mj_model, self.mj_data)

    cls._apply_elastic_band = band_and_strikes
    drain = cls._drain_pending_scene_reset

    def drain_and_reset(self):
        # runs on the sim thread once per cycle, frozen or stepping: the one safe place to write mj_data
        if _release_requested.is_set():
            _release_requested.clear()
            band = getattr(self, "elastic_band", None)
            if band is not None and band.enable:
                band.enable = False
                print("[bridge_run] gantry band released (the policy is running)", flush=True)
        if _reset_requested.is_set():
            _reset_requested.clear()
            x0, y0 = float(self.mj_data.qpos[0]), float(self.mj_data.qpos[1])
            w, qx, qy, qz = self.mj_data.qpos[3:7]
            yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            if _spawn:
                x0, y0, yaw = _spawn[0][0], _spawn[0][1], math.radians(_spawn[0][2])
                _spawn.clear()
            mujoco.mj_resetData(self.mj_model, self.mj_data)
            pose = str(getattr(self.args, "init_pose", "default")).replace("-", "_")
            band = getattr(self, "elastic_band", None)
            if band is not None and pose.startswith("gantry"):    # hung up again, as at the start (the node starts limp after a reset)
                band.enable = True
            if pose == "default":
                self._reset_to_default_pose()
            else:
                self._reset_to_named_pose(pose)
            q0 = self.mj_data.qpos.copy()                  # the stand pose at the origin, pelvis height above z = 0
            quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            clear = _clearance_test(self.mj_model, self.mj_data, q0, quat)
            spot = _flat_spot(self.mj_model, self.mj_data, x0, y0, clear=clear) or (0.0, 0.0, 0.0)
            self.mj_data.qpos[:] = q0
            self.mj_data.qpos[0], self.mj_data.qpos[1] = spot[0], spot[1]
            self.mj_data.qpos[2] += spot[2]
            self.mj_data.qpos[3:7] = quat
            if band is not None:                              # the gantry hangs over the new place and holds the new heading
                band.point = np.array([spot[0], spot[1], 1.0 + spot[2]])
                band.Advance = lambda pose, _b=band, _yaw=yaw: _band_advance(_b, pose, _yaw)
            self.mj_data.ctrl[:] = 0.0
            mujoco.mj_forward(self.mj_model, self.mj_data)
            self._first_command_received = False        # frozen until the deploy commands again
            print("[bridge_run] reset to %r at (%.2f, %.2f, floor %.2f), yaw %.0f deg, %.2f m from where it fell; frozen until "
                  "the next command" % (pose, spot[0], spot[1], spot[2], math.degrees(yaw), math.hypot(spot[0] - x0, spot[1] - y0)),
                  flush=True)
        return drain(self)

    cls._drain_pending_scene_reset = drain_and_reset


if __name__ == "__main__":
    # sim realism (config/sim_realism.yaml; 2026-11-30): the strike perturbation this bridge applies must be the config's
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"))
    import sim_realism as _SR
    try:
        _SR.require("deploy_sim", {"deploy_sim_enabled": os.environ.get("SIM_STRIKE_PERT", "1") == "1",
                                   "deploy_sim_p": float(os.environ.get("SIM_STRIKE_P", "0.4")),
                                   "deploy_sim_release": os.environ.get("SIM_STRIKE_RELEASE", "1") == "1",
                                   "deploy_sim_c_ns_per_m": list(_StrikePert.C_NSM), "deploy_sim_fmax_n": list(_StrikePert.FMAX_N),
                                   "deploy_sim_hold_s": list(_StrikePert.HOLD_S)})
    except _SR.RealismError as _e:
        print("\033[1;31m%s\033[0m" % _e, flush=True); sys.exit(3)
    path = sys.argv[1]
    sys.argv = [path] + sys.argv[2:]
    spec = importlib.util.spec_from_file_location("x2_mujoco_ros_bridge", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _patch(mod.X2MujocoRosBridge)
    threading.Thread(target=_listen, daemon=True).start()
    sys.exit(mod.main())
