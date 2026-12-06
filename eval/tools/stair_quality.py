"""Stair quality metrics (user, 2026-12-05: success 130/130 on the garage stairs "is no where good enough metric.. we need better
metric"; rule text docs/EVAL.md "2026-12-05 Stair quality metrics"). One tool for eval trajectories and gamepad-sim trails.

    python eval/tools/stair_quality.py EVAL_OUT_DIR [--courses cap_garage_up,...]     every eval/out/<run>/<model>/ladder/tp/<tag>/traj/<seed>.npz
    python eval/tools/stair_quality.py --traj FILE.npz --course TAG --plan PLAN.json  one eval trajectory
    python eval/tools/stair_quality.py --trail deploy/hiking/logs/trails/<id>.npz [--t0 S --t1 S]   a gamepad-sim trail (park_all)
    --json OUT: rows as json.   --shift X,Y: an eval-frame trajectory placed in park_all (e.g. 7.99,56 for the garage tile).

Inputs: eval traj npz (t, qpos of the robot, the eval's x2_ultra model) with results.json beside traj/ for success; trail npz (t, root
(x y z qw qx qy qz), jnames, q). Geometry: the eval course rebuilt (ladder.tile from the plan.json of that eval run, X.build) or the
park_all scene; the terrain is ray-cast (all non-robot geoms, mj_multiRay) on a 1 cm raster over the walk.

Definitions (all per walk):
  sole        the training foot collider: the 12 sole spheres of *_ankle_roll_link span x -0.070..0.144, y -0.065..0.065 m in the
              ankle frame, sole bottom 0.073 m under the ankle (x2_ultra.xml); a 12 x 7 point grid over that box.
  placement   a foot still (speed < 0.08 m/s) for >= 0.08 s with its sole within 3 cm of the terrain under it (coordinator's steps.py
              plus the ground test). Its tread = the highest terrain under the sole grid; tread heights are clustered (3 cm) into
              levels. A FLIGHT tread is one whose depth along the walking direction is < 0.5 m (landings, floor and top are deeper).
  passes      the walk is cut into up / down passes by the pelvis's height trend (1.5 s smoothing, |vz| > 0.08 m/s, held while the
              pelvis is over a deep level); placements per flight
              tread = flight-tread placements / distinct (tread, pass) pairs (ideal 1.0).
  re-step     a foot placed again on the flight tread it last stood on.   step-back   a foot placed on a lower level than its last
              placement in an up pass (higher in a down pass); "at the top edge" when its last placement was the top level.
  double-down two consecutive placements of the same foot, the second lower, in a down pass.
  edge stance a placement with < 75 % of the sole grid within 2 cm of its tread height (support); min support reported; < 50 % fails
              clean success.
  nose hit    kinematic: in swing (foot speed > 0.15 m/s) a sole grid point or the toe 2.5 cm or more inside the terrain (under its top);
              counted once per swing. (Trails have no contact forces; same rule for both.)
  lean        torso pitch (+ forward) from FK while the pelvis climbs (vz > 0.05) and descends (vz < -0.05): p5, min, share < -10 deg.
  tilt        pelvis tilt from vertical: events > 15 deg (episodes, 0.5 s apart), p95, max.
  lateral     pelvis velocity across its heading (0.2 s smoothing) while the pelvis is over a flight tread: p95.
  landing     active time (pelvis moving > 0.03 m/s or turning > 0.05 rad/s) with the pelvis over a landing (a deep level other than
              the lowest and the highest) and the placements meanwhile. Teleports (sim resets, > 5 m/s) are masked 0.5 s each way.
  clean       (user rule 2026-12-05) success (eval: results.json; trail: no fall) and no step-back, no stance < 50 % supported, no
              torso lean < -15 deg, no tilt > 20 deg.
  Survey set (docs/findings/WALKING_QUALITY_METRICS_SURVEY_20261205.md section 3; thresholds in docs/EVAL.md):
  msr / sfr   mean support ratio over stair touchdowns / share with support > 0.75 (2.5 cm grid, eps 2 cm).
  edge_rate   share of stair touchdowns with a sole sample within 5 cm of an edge cell (the upper cell of a > 3 cm drop between 1 cm cells: a nosing,
              not the foot of a riser). One
              class (step edge): the nosing / beam side / wedge split needs course labels (not in the raster).
  retreat     touchdown > 5 cm behind the same foot's previous one along the heading, not onto a higher tread (going up).
  ang         pelvis |roll| or |pitch| > 0.20 rad: share of time, max (deg).   speed   path length / duration.   fail   forward /
              backward (pelvis pitch at the end) x ascent / descent (last pass).
  clean_strict (survey metric 1) success and every stair touchdown supported >= 0.75 and off the edge band, no nose hit, no step-back,
              retreat or re-step, |roll|, |pitch| <= 0.20 rad.
  Not computed (data not logged in trajectories / trails): foothold error vs planner targets (needs the planner targets per step),
  face-contact impulse and stumbles (|F_xy| > 2-3 F_z; need contact forces - eval events.csv only); the kinematic nose-hit stands in.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import sys

import mujoco
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
import x2 as X  # noqa: E402

SOLE_X, SOLE_Y, SOLE_Z = (-0.070, 0.144), (-0.065, 0.065), -0.073
GX, GY = np.meshgrid(np.linspace(*SOLE_X, 10), np.linspace(*SOLE_Y, 6))     # ~2.5 cm grid (survey metric 2: 2.4 x 2.6 cm)
SOLE = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, SOLE_Z)], 1)
TOE = np.array([[0.149, 0.0, -0.066], [0.133, 0.0, -0.02]])
RES = 0.01
EDGE_STEP, EDGE_BAND, ANG_LIM = 0.03, float(os.environ.get("SQ_EDGE_BAND", "0.05")), 0.20   # m step that makes an edge cell, m band around it, rad roll/pitch limit
NOSE_PEN = 0.025                      # m inside the terrain (1 cm raster: edge aliasing stays under it)

_RM = mujoco.MjModel.from_xml_path(str(X.robot_dir() / "mjcf" / "x2_ultra.xml"))
_RD = mujoco.MjData(_RM)
_FEET = [_RM.body(n).id for n in X.FOOT_BODIES]
_PELVIS, _TORSO = _RM.body("pelvis").id, _RM.body("torso_link").id
_QADR = {_RM.joint(j).name: int(_RM.jnt_qposadr[j]) for j in range(_RM.njnt) if _RM.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}


# ---- geometry ----------------------------------------------------------------------------------------------------------------
class Terrain:
    """Height raster (1 cm) of every non-robot geom of a model, over a box."""

    def __init__(self, m, lo, hi):
        d = mujoco.MjData(m)
        rob = None
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body(m.jnt_bodyid[j]).name == "pelvis":
                rob = int(m.jnt_qposadr[j])
        if rob is not None:
            d.qpos[rob:rob + 3] = (1e4, 1e4, -1e3)            # the robot out of the way of the rays
        mujoco.mj_forward(m, d)
        self.x0, self.y0 = lo
        nx, ny = int(math.ceil((hi[0] - lo[0]) / RES)) + 1, int(math.ceil((hi[1] - lo[1]) / RES)) + 1
        xs, ys = self.x0 + RES * np.arange(nx), self.y0 + RES * np.arange(ny)
        P = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
        Z0 = 20.0
        pnt = np.concatenate([P, np.full((len(P), 1), Z0)], 1)
        H = np.empty(len(P))
        geomid = np.zeros(1, np.int32)
        for k in range(0, len(P), 20000):                   # one start point per ray: mj_ray (mj_multiRay shares one origin)
            for i in range(k, min(k + 20000, len(P))):
                dist = mujoco.mj_ray(m, d, pnt[i], np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
                H[i] = Z0 - dist if dist >= 0 else -1.0
        self.H = H.reshape(nx, ny)

    def h(self, x, y):
        i = np.clip(np.round((np.asarray(x) - self.x0) / RES).astype(int), 0, self.H.shape[0] - 1)
        j = np.clip(np.round((np.asarray(y) - self.y0) / RES).astype(int), 0, self.H.shape[1] - 1)
        return self.H[i, j]


def eval_course_model(plan, tag):
    os.environ.setdefault("PA_TERRAIN_DIR", str(pathlib.Path.home() / "Projects/terrain-park/terrains/extended_v5_train"))
    os.environ.setdefault("PA_ROBOT_DIR", str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
    import ladder as L
    for c in json.load(open(plan))["courses"]:
        ov = c[3] if len(c) > 3 else None
        if ov and ov.get("tag") == tag:
            app = L.tile(tag, c[0], c[1], c[2], override=ov)
            return X.build(app).model
    raise KeyError(tag)


_MODELS = {}


def model_for(key, plan=None, tag=None):
    if key not in _MODELS:
        if key == "park_all":
            _MODELS[key] = mujoco.MjModel.from_xml_path(str(REPO / "deploy/hiking/sim/scenes/park_all/scene.xml"))
        else:
            _MODELS[key] = eval_course_model(plan, tag)
    return _MODELS[key]


# ---- kinematics --------------------------------------------------------------------------------------------------------------
def fk(qpos):
    n = len(qpos)
    F = np.zeros((n, 2, 3)); RF = np.zeros((n, 2, 3, 3)); Rp = np.zeros((n, 3, 3)); Rt = np.zeros((n, 3, 3))
    for i, q in enumerate(qpos):
        _RD.qpos[:] = q
        mujoco.mj_kinematics(_RM, _RD)
        F[i] = _RD.xpos[_FEET]; RF[i] = _RD.xmat[_FEET].reshape(2, 3, 3)
        Rp[i] = _RD.xmat[_PELVIS].reshape(3, 3); Rt[i] = _RD.xmat[_TORSO].reshape(3, 3)
    return F, RF, Rp, Rt


def trail_qpos(z):
    q = np.zeros((len(z["t"]), _RM.nq))
    q[:, :7] = z["root"]
    for c, n in enumerate(z["jnames"]):
        if str(n) in _QADR:
            q[:, _QADR[str(n)]] = z["q"][:, c]
    return q


def episodes(mask, t, gap=0.5):
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    cuts = np.where(np.diff(t[idx]) > gap)[0] + 1
    return np.split(idx, cuts)


# ---- the metrics --------------------------------------------------------------------------------------------------------------
def analyse(t, qpos, model, success, shift=(0.0, 0.0)):
    t = np.asarray(t, float); qpos = np.array(qpos, float)
    qpos[:, 0] += shift[0]; qpos[:, 1] += shift[1]
    F, RF, Rp, Rt = fk(qpos)
    lo = np.minimum(F[:, :, :2].reshape(-1, 2).min(0), qpos[:, :2].min(0)) - 0.8
    hi = np.maximum(F[:, :, :2].reshape(-1, 2).max(0), qpos[:, :2].max(0)) + 0.8
    T = Terrain(model, lo, hi)
    sole = np.einsum("nkij,pj->nkpi", RF, SOLE) + F[:, :, None, :]           # (n, 2, P, 3)
    toe = np.einsum("nkij,pj->nkpi", RF, TOE) + F[:, :, None, :]
    under = T.h(sole[..., 0], sole[..., 1])                                    # terrain under each sole point
    top = under.max(2)
    soleb = sole[..., 2].min(2)
    v = np.linalg.norm(np.gradient(F, t, axis=0), axis=2)                      # (n, 2)
    yaw = np.arctan2(Rp[:, 1, 0], Rp[:, 0, 0])
    pz = qpos[:, 2]
    k_sm = max(1, int(round(0.2 / max(np.median(np.diff(t)), 1e-3))))
    vz = np.gradient(np.convolve(pz, np.ones(k_sm * 5) / (k_sm * 5), "same"), t)
    # placements
    P = []
    for k in (0, 1):
        still = (v[:, k] < 0.08) & (soleb[:, k] - top[:, k] < 0.03)
        for s in episodes(still, t, gap=0.03):
            if t[s[-1]] - t[s[0]] >= 0.08:
                i = s[len(s) // 2]
                P.append(dict(t=float(t[s[0]]), i=int(i), k=k, z=float(top[i, k]), sup=float(np.mean(under[i, k] > top[i, k] - 0.02)),
                              x=float(F[i, k, 0]), y=float(F[i, k, 1])))
    P.sort(key=lambda p: p["t"])
    # levels: cluster tread heights
    zs = sorted(p["z"] for p in P)
    lv = []
    for z in zs:
        if not lv or z - lv[-1][-1] > 0.03:
            lv.append([z])
        else:
            lv[-1].append(z)
    centres = [float(np.mean(c)) for c in lv]
    lvl = lambda z: int(np.argmin([abs(z - c) for c in centres])) if centres else 0
    # tread depth along the walking direction (pelvis heading) at each placement
    def depth(p):
        c, s = math.cos(yaw[p["i"]]), math.sin(yaw[p["i"]])
        r = np.arange(-0.6, 0.6001, 0.02)
        hz = T.h(p["x"] + c * r, p["y"] + s * r)
        ok = np.abs(hz - p["z"]) < 0.03
        mid = len(r) // 2
        a = mid
        while a > 0 and ok[a - 1]: a -= 1
        b = mid
        while b < len(r) - 1 and ok[b + 1]: b += 1
        return 0.02 * (b - a)
    for p in P:
        p["L"] = lvl(p["z"]); p["depth"] = depth(p)
    flight_lv = set()
    for L_ in range(len(centres)):
        ds = [p["depth"] for p in P if p["L"] == L_]
        if ds and np.median(ds) < 0.5:
            flight_lv.add(L_)
    nL = len(centres)
    if os.environ.get("SQ_DEBUG"):
        for L_ in range(nL):
            ds = [p["depth"] for p in P if p["L"] == L_]
            print("level %d z %.3f n %d depth med %.2f" % (L_, centres[L_], len(ds), np.median(ds)))
    top_lv = nL - 1
    landing_lv = {L_ for L_ in range(1, nL - 1) if L_ not in flight_lv}
    # passes (up / down): the pelvis height trend (1.5 s smoothing, |vz| > 0.08 m/s), updated only while the pelvis is not over a deep
    # level (floor, landing, top), so the bob on arriving at a landing does not flip the direction
    ground_p = T.h(qpos[:, 0], qpos[:, 1])
    deep = np.zeros(len(t), bool)
    for L_ in set(range(nL)) - flight_lv:
        deep |= np.abs(ground_p - centres[L_]) < 0.02
    k15 = max(1, int(round(1.5 / max(np.median(np.diff(t)), 1e-3))))
    vz15 = np.gradient(np.convolve(pz, np.ones(k15) / k15, "same"), t)
    dirn = np.zeros(len(t), int); cur = 0
    for i in range(len(t)):
        if not deep[i]:
            if vz15[i] > 0.08: cur = 1
            elif vz15[i] < -0.08: cur = -1
        dirn[i] = cur
    pass_id = np.cumsum(np.r_[0, (np.diff(dirn) != 0) & (dirn[1:] != 0)])
    for p in P:
        p["pass"], p["dir"] = int(pass_id[p["i"]]), int(dirn[p["i"]])
    # counts
    last = {0: None, 1: None}
    restep = back = back_top = dbl_down = 0
    ev = dict(restep=[], back=[], back_top=[], dbl=[], edge=[])
    for j, p in enumerate(P):
        k, L_ = p["k"], p["L"]
        if last[k] is not None:
            if L_ == last[k] and L_ in flight_lv:
                restep += 1; ev["restep"].append(round(p["t"], 1))
            if (p["dir"] > 0 and L_ < last[k]) or (p["dir"] < 0 and L_ > last[k]):
                back += 1; ev["back"].append(round(p["t"], 1))
                if last[k] == top_lv:
                    back_top += 1; ev["back_top"].append(round(p["t"], 1))
        last[k] = L_
        if j and P[j - 1]["k"] == k and p["dir"] < 0 and L_ < P[j - 1]["L"]:
            dbl_down += 1; ev["dbl"].append(round(p["t"], 1))
    # retreat (survey metric 7): a touchdown more than 5 cm behind the previous touchdown of the same foot along the walking direction
    retreat = 0
    lastp = {}
    for p in P:
        k = p["k"]
        if k in lastp and p["dir"] != 0:
            q0 = lastp[k]; c, s_ = math.cos(yaw[p["i"]]), math.sin(yaw[p["i"]])
            if (p["x"] - q0["x"]) * c + (p["y"] - q0["y"]) * s_ < -0.05 and (p["dir"] > 0 and p["L"] <= q0["L"] or p["dir"] < 0 and p["L"] >= q0["L"]):
                retreat += 1
        lastp[k] = p
    # edge stance (survey metric 3): any sole sample within EDGE_BAND of an edge cell (a height step > EDGE_STEP to a neighbour cell)
    Hm = T.H
    edge = np.zeros_like(Hm, bool)
    for ax in (0, 1):                                  # the upper cell of a drop (a nosing / beam or wedge top edge), not the riser foot
        dh = np.diff(Hm, axis=ax)
        if ax == 0:
            edge[:-1] |= dh < -EDGE_STEP; edge[1:] |= dh > EDGE_STEP
        else:
            edge[:, :-1] |= dh < -EDGE_STEP; edge[:, 1:] |= dh > EDGE_STEP
    from scipy.ndimage import binary_dilation
    r = int(round(EDGE_BAND / RES)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    near_edge = binary_dilation(edge, structure=(xx ** 2 + yy ** 2) <= r * r)
    for p in P:
        i, k = p["i"], p["k"]
        ii = np.clip(np.round((sole[i, k, :, 0] - T.x0) / RES).astype(int), 0, Hm.shape[0] - 1)
        jj = np.clip(np.round((sole[i, k, :, 1] - T.y0) / RES).astype(int), 0, Hm.shape[1] - 1)
        p["edge"] = bool(near_edge[ii, jj].any())
    fp = [p for p in P if p["L"] in flight_lv]
    visits = {(p["L"], p["pass"]) for p in fp}
    per_tread = len(fp) / len(visits) if visits else float("nan")
    stair_p = [p for p in P if p["L"] in flight_lv or p["L"] in landing_lv or (p["L"] == top_lv and nL > 1)]
    sup = np.array([p["sup"] for p in stair_p]) if stair_p else np.array([1.0])
    edge75 = int((sup < 0.75).sum()); edge50 = int((sup < 0.5).sum())
    ev["edge"] = [(round(p["t"], 1), round(100 * p["sup"])) for p in stair_p if p["sup"] < 0.75][:10]
    # nose / riser hits (kinematic penetration in swing)
    pen = np.maximum((under - sole[..., 2]).max(2), (T.h(toe[..., 0], toe[..., 1]) - toe[..., 2]).max(2))   # (n, 2)
    hits = 0
    for k in (0, 1):
        hits += len(episodes((v[:, k] > 0.15) & (pen[:, k] > NOSE_PEN), t, gap=0.15))
    # lean (torso pitch, + forward), tilt
    pitch = np.degrees(np.arcsin(np.clip(-Rt[:, 2, 0], -1, 1)))
    tilt = np.degrees(np.arccos(np.clip(Rp[:, 2, 2], -1, 1)))
    # discontinuities (a sim reset / teleport: > 5 m/s for one sample) are masked 0.5 s each way from the velocity-based terms
    jump = np.zeros(len(t), bool)
    for i in np.where(np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=1) / np.maximum(np.diff(t), 1e-3) > 5.0)[0]:
        jump |= np.abs(t - t[i]) < 0.5
    up, dn = (vz > 0.05) & ~jump, (vz < -0.05) & ~jump
    if os.environ.get("SQ_DEBUG") and dn.any():
        i = np.where(dn)[0][np.argmin(pitch[dn])]
        print("lean down min at t %.1f pitch %.1f vz %.2f z %.2f" % (t[i] - t[0], pitch[i], vz[i], pz[i]))
    def lean(m):
        a = pitch[m]
        return dict(p5=round(float(np.percentile(a, 5)), 1), min=round(float(a.min()), 1), below10=round(float(np.mean(a < -10)), 3)) if len(a) else None
    tilt_ev = episodes(tilt > 15, t)
    # lateral drift over flight treads
    ground_p = T.h(qpos[:, 0], qpos[:, 1])
    flight_z = [centres[L_] for L_ in flight_lv]
    on_flight = np.zeros(len(t), bool)
    for z in flight_z:
        on_flight |= np.abs(ground_p - z) < 0.03
    # pelvis over a flight tread and not over a deep level
    for L_ in set(range(nL)) - flight_lv:
        on_flight &= ~(np.abs(ground_p - centres[L_]) < 0.015)
    vxy = np.gradient(qpos[:, :2], t, axis=0)
    kk = np.ones(k_sm) / k_sm
    vxy = np.stack([np.convolve(vxy[:, 0], kk, "same"), np.convolve(vxy[:, 1], kk, "same")], 1)
    vlat = -np.sin(yaw) * vxy[:, 0] + np.cos(yaw) * vxy[:, 1]
    lat95 = float(np.percentile(np.abs(vlat[on_flight]), 95)) if on_flight.sum() > 10 else float("nan")
    # landing turn
    on_land = np.zeros(len(t), bool)
    for L_ in landing_lv:
        on_land |= np.abs(ground_p - centres[L_]) < 0.02
    # active time only (pelvis moving > 0.03 m/s or turning > 0.05 rad/s, 0.5 s smoothing): a user who waits on the landing is not turning
    k5 = np.ones(5 * k_sm) / (5 * k_sm)
    spd = np.convolve(np.linalg.norm(vxy, axis=1), k5, "same")
    wz = np.convolve(np.abs(np.gradient(np.unwrap(yaw), t)), k5, "same")
    active = ((spd > 0.03) | (wz > 0.05)) & ~jump
    land_t = float((on_land & active).sum() * np.median(np.diff(t)))
    land_n = sum(1 for p in P if p["L"] in landing_lv and active[p["i"]])
    lu, ld = lean(up), lean(dn)
    roll = np.arctan2(Rp[:, 2, 1], Rp[:, 2, 2]); ppitch = np.arcsin(np.clip(-Rp[:, 2, 0], -1, 1))
    ang_share = float(np.mean((np.abs(roll) > ANG_LIM) | (np.abs(ppitch) > ANG_LIM)))
    ang_max = float(np.degrees(max(np.abs(roll).max(), np.abs(ppitch).max())))
    sup_all = np.array([p["sup"] for p in stair_p]) if stair_p else np.array([1.0])
    msr, sfr = float(sup_all.mean()), float(np.mean(sup_all > 0.75))
    edge_rate = float(np.mean([p["edge"] for p in stair_p])) if stair_p else 0.0
    path = float(np.sum(np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1)))
    # failure taxonomy (survey metric 13): fall forward / backward by the pelvis pitch at the end, ascent / descent by the last pass
    fail = None
    if not success:
        fail = "%s %s" % ("forward" if ppitch[-1] > 0 else "backward", {1: "ascent", -1: "descent"}.get(int(dirn[-1]), "flat"))
    clean_strict = bool(success) and all(p["sup"] >= 0.75 and not p["edge"] for p in stair_p) and hits == 0 and back == 0 \
        and retreat == 0 and restep == 0 and ang_max <= math.degrees(ANG_LIM)
    clean = bool(success) and back == 0 and edge50 == 0 and (lu is None or lu["min"] >= -15) and (ld is None or ld["min"] >= -15) \
        and float(tilt.max()) <= 20
    return dict(success=bool(success), clean=clean, levels=nL, flight_treads=len(flight_lv), placements=len(P),
                per_tread=round(per_tread, 2), restep=restep, stepback=back, stepback_top=back_top, double_down=dbl_down,
                edge75=edge75, edge50=edge50, min_support=round(float(sup.min()), 2), nose_hits=hits,
                lean_up=lu, lean_down=ld, tilt15_events=len(tilt_ev), tilt_p95=round(float(np.percentile(tilt, 95)), 1),
                tilt_max=round(float(tilt.max()), 1), lat_p95=round(lat95, 2), landing_s=round(land_t, 1), landing_placements=land_n,
                events=ev, duration=round(float(t[-1] - t[0]), 1), clean_strict=clean_strict, msr=round(msr, 3), sfr=round(sfr, 3),
                edge_rate=round(edge_rate, 3), retreat=retreat, ang_share=round(ang_share, 4), ang_max=round(ang_max, 1),
                speed=round(path / max(float(t[-1] - t[0]), 1e-3), 3), fail=fail)


def row(label, r):
    lu, ld = r["lean_up"] or {}, r["lean_down"] or {}
    return ("%-34s %s %s per-tread %4.2f re %2d back %2d (top %d) dbl %2d edge<75 %2d <50 %d min %3.0f%% nose %2d | lean up p5 %5s min %5s "
            "dn p5 %5s min %5s | tilt>15 %2d p95 %4.1f max %4.1f | lat95 %4.2f | landing %5.1f s %2d pl") % (
        label[:34], "OK " if r["success"] else "FAIL", "clean" if r["clean"] else "-    ", r["per_tread"], r["restep"], r["stepback"],
        r["stepback_top"], r["double_down"], r["edge75"], r["edge50"], 100 * r["min_support"], r["nose_hits"], lu.get("p5", "-"),
        lu.get("min", "-"), ld.get("p5", "-"), ld.get("min", "-"), r["tilt15_events"], r["tilt_p95"], r["tilt_max"], r["lat_p95"],
        r["landing_s"], r["landing_placements"])


def eval_success(trajf):
    seed = int(pathlib.Path(trajf).stem)
    rj = pathlib.Path(trajf).parent.parent / "results.json"
    if rj.exists():
        for r in json.load(open(rj)):
            if int(r.get("seed", -1)) == seed:
                return r.get("reason") == "success" or r.get("success") is True
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evaldir", nargs="?")
    ap.add_argument("--courses", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--traj", default="")
    ap.add_argument("--course", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--trail", default="")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--shift", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = []
    if a.trail:
        z = np.load(a.trail, allow_pickle=True)
        t = z["t"] - z["t"][0]
        sel = np.ones(len(t), bool)
        if a.t0 is not None: sel &= t >= a.t0
        if a.t1 is not None: sel &= t <= a.t1
        info = json.load(open(a.trail[:-4] + ".json")) if os.path.exists(a.trail[:-4] + ".json") else {}
        r = analyse(t[sel], trail_qpos(z)[sel], model_for("park_all"), not info.get("fell", False))
        rows.append(("trail " + pathlib.Path(a.trail).stem, r))
    elif a.traj:
        z = np.load(a.traj)
        sh = tuple(float(v) for v in a.shift.split(",")) if a.shift else (0.0, 0.0)
        m = model_for("park_all") if a.shift else model_for(a.course, a.plan, a.course)
        rows.append((pathlib.Path(a.traj).stem, analyse(z["t"], z["qpos"][:, :_RM.nq], m, eval_success(a.traj), sh)))
    else:
        D = pathlib.Path(a.evaldir)
        plan = D / "plan.json"
        want = set(a.courses.split(",")) if a.courses else None
        mods = set(a.models.split(",")) if a.models else None
        for f in sorted(glob.glob(str(D / "*/ladder/tp/*/traj/*.npz"))):
            p = pathlib.Path(f)
            tag, mod = p.parent.parent.name, p.parents[4].name
            if (want and tag not in want) or (mods and mod not in mods):
                continue
            z = np.load(f)
            r = analyse(z["t"], z["qpos"][:, :_RM.nq], model_for(tag, plan, tag), eval_success(f))
            rows.append(("%s %s %s" % (mod, tag, p.stem), r))
            print(row(*rows[-1]), flush=True)
    if a.trail or a.traj:
        for lab, r in rows:
            print(row(lab, r))
    if a.json:
        json.dump([dict(label=l, **r) for l, r in rows], open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
