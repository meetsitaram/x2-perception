"""Strict per-step clean check and training-metric tables for 4x4 and stair routes (eval monitor, 2026-12-02).

Why: the harness's "clean" (success with zero side hits) and its edge landings (ground under the sole departing > 3 cm from a plane
in the 2 cm walk raster) passed a rear foot standing on top of a 4x4 with a giant straddle step (single_beams L6 v2 r4, smpf 35,500)
and a foot half off a nosed-stair tread (user, 2026-12-02: "That is a step in the beam; stair walk is clean, but foot still halfway
out; and that step is the giant step we want to avoid"). This post-processor re-reads the recorded trajectory (traj/<seed>.npz)
with the course's exact solid geometry and grades every foot touchdown. It never changes the harness's numbers.

    python3 eval/strict_clean.py RUN_DIR [RUN_DIR ...] [--seeds 5100,...] [--families single_beams,...] [--table-out DIR] [--workers N]

RUN_DIR: an eval folder with plan.json and ladder/tp/<route>/ (e.g. eval/out/smpf_035500_routes) or one route folder.
Writes <route>/strict.json, <eval folder>/strict_summary.json and, with --table-out, the route / crossing / landing tables.

Definitions (same numbers as the training's step marks, acp/pq3.py, next_terms.py, zones.py on the ACP node):
  touchdown   start of a stance: load above 10 N for >= 3 recorded frames (0.06 s) reaching 40 N (harness STANCE_ON / OFF);
              single-frame taps are swing contacts. Graded 0.1 s later (zones SETTLE_D), or at the stance's end if sooner. A touchdown less than 3 cm from the foot's previous one is a re-load, not a step.
  support     a sole sample point (15 x 5 over the 0.225 x 0.10 m sole) is supported when the solid surface under it (exact boxes
              of the course, else the walk raster eroded by one cell) is within 2 cm below it.
  on_top      >= 10 % of the sole points supported on the top of a 4x4 / log / block box  -> "on_top";
              "edge" in addition when < 75 % of the sole is on that top or the toe or heel tip is within 3 cm of (or past) its edge.
              Any landing whose sole overlaps a 4x4 / log / block footprint by > 1 cm counts as on_top + edge too (a foot tilted on
              the edge has few sole points within 2 cm of any surface; smpf 35,000 single_beams L9 v1 r0 at 6.18 s had 9 %).
  stairs      landing level vs the lift-off level: down < -5 cm, up > +5 cm. Down: support < 75 % or heel tip within 3 cm of the
              nosing ahead (or past it) -> tread_overhang. Up: support < 80 % -> tread_overhang. Level landings in a stair zone:
              support < 75 % -> tread_overhang.
  long_step   (was "giant" before 2026-12-02 evening; same rule, renamed so history stays comparable) at a 4x4 crossing landing,
              ankles apart along the walking direction (the foot's lift-off -> landing direction) > 0.55 m.
  overlift    (user, 2026-12-02: "giant" should mean raising the feet far more than the obstacle needs, e.g. 10 cm above it) the swing
              foot's clearance exceeds 0.10 m, clearance from the true sole (15 x 5 points over the 0.225 x
              0.10 m sole plane, no collider padding), per recorded frame (50 Hz) from lift-off to touchdown, maximised over the swing:
                crossing  the swing passes over a 4x4 / log / block box (some sole point inside its footprint) that the foot neither
                          lifts off from nor lands on: max over the frames with a sole point over that footprint of the sole's gap
                          to the ground under it = min over the sole points of (point height - the top solid surface under that
                          point: exact boxes, else the eroded walk raster). Over a lone 4x4 that is the height above its top; over
                          stacked 4x4s it is the height above the top one. Several boxes: the largest value.
                level     the landing surface differs from the lift-off surface by > 5 cm (stairs up / down, a block top, a beam top):
                          max over the whole swing of (lowest sole point - the higher of the two surfaces). Surfaces = median height
                          of the supported sole points at lift-off and at the graded touchdown.
              A swing that is both takes the larger value. Swings with neither (flat walking) are not graded. Beam cross-section
              (for the bins <= 6, 6-10, 10-15, > 15 cm) = the box's vertical extent.
  strictly clean    = success and zero side hits, on_top, tread_overhang and long_step (unchanged, for history).
  strictly clean v2 = success and zero side hits, on_top, tread_overhang and overlift (long_step not counted).
  overlift v2 (user, 2026-12-03, "Yes" to fixing the reference): a crossing's clearance is measured above, per sole point, the highest
              of (a) the solid top under it (the obstacle passed over, as v1), (b) the lift-off surface z_lift and (c) the landing surface
              z_land - a foot that lifts off a beam top or stack and steps down over a 4x4 is not overlifting by the drop height
              (C 33,000 single_beams L7_v2 r4 s5150 left foot: v1 21.0 cm). Same as the training penalty acp/overlift.py. Level swings
              unchanged. v1 kept as clear_m_v1 / overlift_v1 / strictly_clean_v2_ol_v1 / share_v1, p50_m_v1 ... columns.
Also per crossing (not graded): stride_m (the crossing foot's own lift-off -> landing travel) and swing_rise_m (ankle rise above the
higher of its lift-off and landing heights). Training-metric columns (per 4x4 crossing): toe_face (sole to the near face at lift-off, m; band fault < 0.05), face contact in
stance before the lift-off, strike / graze / trip in the swing (harness side-hit events of class 4x4 for that foot), toe and heel
clearance over the top (m; bad < 0.03), landing past (sole to the far face at landing, m) or on top / edge, step (m; long_step > 0.55).
Per stair landing: support, heel gap to the riser behind (desc_land, free to 3 cm), heel to the nosing ahead (desc_support: < 0.10 m
charged), nosing / riser contact in the swing (harness stair events for that foot).
Scores (0 = perfect, more negative = worse), per step:
  crossing = -(3 strike + 2 face_contact + 3 on_top + 2 long_step) - clip((0.05 - toe_face)/0.05, 0, 1) - clip((0.03 - min clear)/0.03, 0, 1)
             - clip((step - 0.45)/0.10, 0, 1) - clip((0.03 - land_past)/0.03, 0, 1)
  stair    = -(3 overhang + 3 riser_contact) - clip((0.95 - support)/0.20, 0, 1) - [down] clip((0.10 - nose)/0.10, 0, 1)
             - [down] clip((heel_gap - 0.03)/0.09, 0, 1)
  route    = worst step score; ties broken by mean step score, then side hits; failed routes are ranked last.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STANCE_ON, STANCE_OFF = 40.0, 10.0
SETTLE = 0.1
MIN_RUN = 3                    # frames (0.06 s at the 50 Hz record)
MIN_MOVE = 0.03
SUP_TOL = 0.02
TOP_LABELS = ("beam", "log", "block")
STAIR_LABELS = ("stair_step", "stair_body", "tread")
ON_TOP_MIN, TOP_SUP, EDGE_M = 0.10, 0.75, 0.03
SUP_DOWN, SUP_UP, SUP_LEVEL, NOSE_M, DROP = 0.75, 0.80, 0.75, 0.03, 0.05
GIANT_M, BAND_M, CLEAR_BAD, OVERLAP_M = 0.55, 0.05, 0.03, 0.01
OVERLIFT_M = 0.10
SEC_BINS = ((0.06, "<=6cm"), (0.10, "6-10cm"), (0.15, "10-15cm"), (9.0, ">15cm"))
STAIR_FAMS = ("stairs", "real_stairs", "nosed_stairs")
BEAM_FAMS = ("single_beams", "beam_fields", "beam_pile")
NAME_RE = re.compile(r"tp_(.+?)_(\1_L\d+_v\d+)_r(\d+)$")

_M = None


def _model():
    global _M
    if _M is None:
        import mujoco
        import x2 as X
        x = X.build(None)
        d = mujoco.MjData(x.model)
        sx, sy = np.meshgrid(np.linspace(-1, 1, 15) * X.SOLE_HALF[0] + X.SOLE_X, np.linspace(-1, 1, 5) * X.SOLE_HALF[1], indexing="ij")
        sole = np.stack([sx.ravel(), sy.ravel(), np.full(sx.size, -X.SOLE_Z)], 1)
        _M = dict(mj=mujoco, x=x, d=d, sole=sole, toe=np.isclose(sole[:, 0], sole[:, 0].max()), heel=np.isclose(sole[:, 0], sole[:, 0].min()),
                  toe_tip=np.array([X.SOLE_X + X.SOLE_HALF[0], 0, -X.SOLE_Z]), heel_tip=np.array([X.SOLE_X - X.SOLE_HALF[0], 0, -X.SOLE_Z]),
                  foot_len=2 * X.SOLE_HALF[0])
    return _M


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Geo:
    """The course's solid surfaces: exact boxes (labelled) over the walk raster eroded by one cell."""

    def __init__(self, course, ttype=""):
        from scipy.ndimage import minimum_filter
        self.c = course
        self.g = minimum_filter(course.grid, size=3, mode="nearest")
        P = [b for b in list(course.boxes) + list(getattr(course, "src_prims", []) or [])]
        self.lab = [str(b.get("label", "")) for b in P]
        self.C = np.array([b["center"] for b in P], float).reshape(-1, 3)
        self.H = np.array([b["half"] for b in P], float).reshape(-1, 3)
        self.R = np.array([_quat_R(b["quat"]) for b in P]).reshape(-1, 3, 3)
        ext = np.abs(self.R) @ self.H[..., None] if len(P) else np.zeros((0, 3, 1))
        self.lo, self.hi = self.C - ext[..., 0], self.C + ext[..., 0]
        stair_fam = ttype in STAIR_FAMS                      # terrain-park "stairs" builds its flights from boxes labelled "block"
        self.is_top = np.array([any(l.startswith(t) for t in TOP_LABELS) and not (stair_fam and l == "block") for l in self.lab], bool)
        self.is_stair = np.array([l in STAIR_LABELS or (stair_fam and l == "block") for l in self.lab], bool)
        zs = [z for z in course.route.get("zones", []) if z.get("cls") == "stair"]
        self.stair_rects = [z["rect"] for z in zs]

    def raster(self, x, y):
        i, j = self.c.cell(x, y)
        return self.g[i, j]

    def surface(self, xy, zcap):
        """Top solid surface at or below zcap under each point: (z, prim index or -1 for the raster)."""
        xy = np.atleast_2d(xy)
        zcap = np.broadcast_to(np.asarray(zcap, float), (len(xy),)).copy()
        z = self.raster(xy[:, 0], xy[:, 1]).astype(float)
        idx = np.full(len(xy), -1)
        z = np.where(z <= zcap + 1e-9, z, -np.inf)
        if len(self.lab):
            near = np.where((self.lo[:, 0] <= xy[:, 0].max()) & (self.hi[:, 0] >= xy[:, 0].min()) &
                            (self.lo[:, 1] <= xy[:, 1].max()) & (self.hi[:, 1] >= xy[:, 1].min()) & (self.lo[:, 2] <= zcap.max()))[0]
            for k in near:
                R, c, h = self.R[k], self.C[k], self.H[k]
                o = np.c_[xy, zcap] - c
                ol = o @ R                                   # local coordinates (R columns = box axes)
                dl = -R[2]                                   # world (0, 0, -1) in local coordinates
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1, t2 = (-h - ol) / dl, (h - ol) / dl
                small = np.abs(dl) < 1e-9
                miss = (small & (np.abs(ol) > h)).any(1)
                t1 = np.where(small, -np.inf, t1)
                t2 = np.where(small, np.inf, t2)
                tn = np.minimum(t1, t2).max(1)
                tf = np.maximum(t1, t2).min(1)
                hit = (tn <= tf) & (tf >= 0) & ~miss
                zh = zcap - np.maximum(tn, 0.0)
                better = hit & (zh > z)
                z = np.where(better, zh, z)
                idx = np.where(better, k, idx)
        return z, idx

    def rect_dist(self, k, xy):
        """2-D signed distance from points to box k's footprint (negative inside)."""
        R, c, h = self.R[k], self.C[k], self.H[k]
        ax = []
        for a in range(3):                                   # the two box axes closest to horizontal
            v = R[:, a]
            ax.append((abs(v[2]), a))
        ax = [a for _, a in sorted(ax)[:2]]
        out = np.zeros((len(xy), 2))
        for n, a in enumerate(ax):
            v = R[:2, a]
            L = np.linalg.norm(v)
            ext = h[a] * L
            out[:, n] = np.abs((xy - c[:2]) @ (v / max(L, 1e-9))) - ext
        outside = np.linalg.norm(np.maximum(out, 0), axis=1)
        inside = np.minimum(out.max(1), 0)
        return outside + inside

    def long_axis(self, k):
        R, h = self.R[k], self.H[k]
        a = int(np.argmax(h * np.linalg.norm(R[:2], axis=0)))
        v = R[:2, a] * h[a]
        return self.C[k, :2] + v, self.C[k, :2] - v

    def vext(self, k):
        return float(2 * np.abs(self.R[k][2]) @ self.H[k])

    def top_z(self, k):
        return float(self.C[k, 2] + np.abs(self.R[k][2]) @ self.H[k])

    def in_stair_zone(self, xy):
        return any(r[0] <= xy[0] <= r[2] and r[1] <= xy[1] <= r[3] for r in self.stair_rects)


def _seg_cross(p, q, a, b):
    p, q, a, b = (np.asarray(v, float) for v in (p, q, a, b))
    r, s = q - p, b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return False
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / den
    u = ((a[0] - p[0]) * r[1] - (a[1] - p[1]) * r[0]) / den
    return 0 <= t <= 1 and 0 <= u <= 1


def _feet(qpos):
    """Ankle position and rotation of both feet for one qpos."""
    M = _model()
    mj, x, d = M["mj"], M["x"], M["d"]
    n = min(len(qpos), x.model.nq)
    d.qpos[:n] = qpos[:n]
    mj.mj_kinematics(x.model, d)
    return [(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in x.foot_ids]


def _interp(q0, q1, u):
    q = (1 - u) * q0 + u * q1
    qq = q[3:7] / max(np.linalg.norm(q[3:7]), 1e-9)
    q[3:7] = qq
    return q


def _clip01(v):
    return float(min(max(v, 0.0), 1.0))


def _ray_profile(geo, p0, fwd, zcap, s):
    pts = p0[None, :2] + s[:, None] * fwd[None]
    z, _ = geo.surface(pts, zcap)
    return z


def analyse(route_dir, ttype, course, seed):
    M = _model()
    geo = Geo(course, ttype)
    z = np.load(route_dir / "traj" / ("%d.npz" % seed))
    t, qpos, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
    res = next((r for r in json.load(open(route_dir / "results.json")) if int(r["seed"]) == seed), None)
    events = (res or {}).get("events", [])
    feet = [_feet(q) for q in qpos]
    sole, toe_tip, heel_tip, flen = M["sole"], M["toe_tip"], M["heel_tip"], M["foot_len"]

    def sole_w(f, i, pts=sole):
        p, R = feet[i][f]
        return p + pts @ R.T

    def fwd_of(f, i):
        R = feet[i][f][1]
        v = R[:2, 0]
        return v / max(np.linalg.norm(v), 1e-9)

    # stance episodes per foot: runs of load > STANCE_OFF that reach STANCE_ON and last >= MIN_RUN frames (at 50 Hz a single loaded
    # frame between unloaded ones is a toe tap or an edge brush in the swing, not a landing; those are left to the harness's events)
    steps = []
    for f in (0, 1):
        runs, i = [], 0
        while i < len(t):
            if load[i, f] > STANCE_OFF:
                j = i
                while j + 1 < len(t) and load[j + 1, f] > STANCE_OFF:
                    j += 1
                if j - i + 1 >= MIN_RUN and load[i:j + 1, f].max() > STANCE_ON:
                    runs.append((i, j))
                i = j + 1
            else:
                i += 1
        prev = None
        for (i, j) in runs:
            if t[i] < 0.5 or prev is None:
                prev = (i, j)
                continue
            lift_i = prev[1]
            g = i
            while g + 1 <= j and t[g + 1] - t[i] <= SETTLE + 1e-6:
                g += 1
            if np.linalg.norm(feet[g][f][0][:2] - feet[lift_i][f][0][:2]) < MIN_MOVE:
                prev = (prev[0], j)                          # a re-load in place: one stance with the previous one
                continue
            steps.append(dict(foot=f, lift=lift_i, td=i, g=g, prev=prev[0]))
            prev = (i, j)
    steps.sort(key=lambda s: s["td"])
    side = ("left", "right")
    marks, crossings, landings, overlifts = [], [], [], []
    tops = [k for k in range(len(geo.lab)) if geo.is_top[k]]
    for s in steps:
        f, L, T, G = s["foot"], s["lift"], s["td"], s["g"]
        P = sole_w(f, G)
        zcap = P[:, 2] + 0.03
        zs, idx = geo.surface(P[:, :2], zcap)
        gap = P[:, 2] - zs
        sup = gap <= SUP_TOL
        a_l, a_g = feet[L][f][0], feet[G][f][0]
        dirv = (qpos[G, :2] - qpos[L, :2])                   # walking direction: the pelvis's travel over the swing
        if np.linalg.norm(dirv) < 0.05:
            dirv = (a_g - a_l)[:2]
        dirv = dirv / max(np.linalg.norm(dirv), 1e-9)
        other = feet[T][1 - f][0]                             # the other foot where it stands at the touchdown
        step_len = float((a_g - other)[:2] @ dirv)
        stride = float(np.linalg.norm((a_g - a_l)[:2]))
        lift_h = float(max(feet[i][f][0][2] for i in range(L, T + 1)) - max(a_l[2], a_g[2]))
        row = dict(t=round(float(t[T]), 3), foot=side[f], xy=[round(float(v), 3) for v in a_g[:2]], marks=[])
        # on a 4x4 / log / block top
        on_top_k = None
        if tops:
            cnt = {k: int(np.sum(sup & (idx == k))) for k in set(idx[sup].tolist()) if k >= 0 and geo.is_top[k]}
            if cnt:
                k = max(cnt, key=cnt.get)
                if cnt[k] / len(P) >= ON_TOP_MIN:
                    on_top_k = k
        overlap_k = None
        if on_top_k is None and tops:                         # a sole overlapping a top's footprint rests on its edge (tilted)
            ov = {k: float(-geo.rect_dist(k, P[:, :2]).min()) for k in tops}
            k = max(ov, key=ov.get)
            if ov[k] > OVERLAP_M:
                on_top_k, overlap_k = k, ov[k]
        if on_top_k is not None:
            f_top = float(np.mean(sup & (idx == on_top_k)))
            tips = sole_w(f, G, np.stack([toe_tip, heel_tip]))
            tipd = geo.rect_dist(on_top_k, tips[:, :2])
            edge = bool(f_top < TOP_SUP or (-tipd).min() < EDGE_M)
            if overlap_k is not None:
                row["overlap_m"] = round(overlap_k, 3)
            row.update(on_top=geo.lab[on_top_k], top_support=round(f_top, 3), tip_inside_m=[round(float(-v), 3) for v in tipd], edge=edge)
            row["marks"] += ["on_top"] + (["edge"] if edge else [])
        # stairs
        stair_here = ttype in STAIR_FAMS and (geo.in_stair_zone(a_g[:2]) or any(geo.is_stair[k] for k in idx[sup] if k >= 0))
        if stair_here:
            zt = float(np.median(zs[sup])) if sup.any() else float(zs.max())
            on_t = sup & (np.abs(zs - zt) <= SUP_TOL)
            support = float(on_t.mean())
            PL = sole_w(f, L)
            zl, _ = geo.surface(PL[:, :2], PL[:, 2] + 0.03)
            supl = (PL[:, 2] - zl) <= SUP_TOL
            z_lift = float(np.median(zl[supl])) if supl.any() else float(zl.max())
            dz = zt - z_lift
            kind = "down" if dz < -DROP else ("up" if dz > DROP else "level")
            fw = fwd_of(f, G)
            ht = sole_w(f, G, heel_tip[None])[0]
            sgrid = np.arange(0.0, 0.40, 0.005)
            prof_f = _ray_profile(geo, ht, fw, zt + 0.03, sgrid)
            prof_b = _ray_profile(geo, ht, -fw, zt + 0.3, sgrid)
            drop = np.where(prof_f < zt - NOSE_M)[0]
            nose = float(sgrid[drop[0]]) if len(drop) else 9.0
            rise = np.where(prof_b > zt + NOSE_M)[0]
            heel_gap = float(sgrid[rise[0]]) if len(rise) else 9.0
            ev = [e for e in events if e.get("cls") == "stair" and e.get("side") == side[f] and t[L] - 0.02 <= e["t"] <= t[T] + 0.05]
            over = (support < SUP_DOWN or nose < NOSE_M) if kind == "down" else (support < SUP_UP if kind == "up" else support < SUP_LEVEL)
            score = -(3 * over + 3 * bool(ev)) - _clip01((0.95 - support) / 0.20)
            if kind == "down":
                score -= _clip01((0.10 - nose) / 0.10) + _clip01((heel_gap - 0.03) / 0.09)
            row.update(stair=kind, support=round(support, 3), nose_m=round(nose, 3), heel_gap_m=round(heel_gap, 3),
                       riser_contact=len(ev), dz=round(dz, 3))
            if over:
                row["marks"].append("tread_overhang")
            landings.append(dict(t=row["t"], foot=side[f], kind=kind, support=round(support, 3), nose_m=round(nose, 3),
                                 heel_gap_m=round(heel_gap, 3), riser_contact=len(ev), overhang=bool(over), score=round(score, 3)))
        # 4x4 crossings
        p0, p1 = sole_w(f, L).mean(0)[:2], P.mean(0)[:2]
        for k in tops:
            if not geo.lab[k].startswith("beam"):
                continue
            a, b = geo.long_axis(k)
            if not _seg_cross(p0, p1, a, b):
                continue
            ev_sw = [e for e in events if e.get("cls") == "4x4" and e.get("side") == side[f] and t[L] - 0.02 <= e["t"] <= t[T] + 0.05]
            ev_st = [e for e in events if e.get("cls") == "4x4" and e.get("side") == side[f] and t[L] - 0.5 <= e["t"] < t[L] - 0.02 and not e.get("swing")]
            toe_face = float(geo.rect_dist(k, sole_w(f, L)[:, :2]).min())
            top = geo.top_z(k)
            ct, ch = np.inf, np.inf
            for i in range(L, T + 1):
                for u in (0.0, 0.25, 0.5, 0.75):
                    if i == T and u > 0:
                        break
                    qa = _interp(qpos[i], qpos[min(i + 1, len(t) - 1)], u)
                    pa, Ra = _feet(qa)[f]
                    W = pa + sole @ Ra.T
                    ins = geo.rect_dist(k, W[:, :2]) < 0
                    dz_ = W[:, 2] - top
                    if (ins & M["toe"]).any():
                        ct = min(ct, float(dz_[ins & M["toe"]].min()))
                    if (ins & M["heel"]).any():
                        ch = min(ch, float(dz_[ins & M["heel"]].min()))
            _feet(qpos[G])
            land_past = float(geo.rect_dist(k, P[:, :2]).min())
            giant = step_len > GIANT_M
            ontop = on_top_k == k
            if not ontop and land_past < -OVERLAP_M:          # the sole overlaps the top's footprint: resting on its edge
                ontop = True
                row.update(on_top="beam (sole over the edge)", edge=True, overlap_m=round(-land_past, 3))
                row["marks"] += [m_ for m_ in ("on_top", "edge") if m_ not in row["marks"]]
            clear = min(ct, ch)
            score = -(3 * bool(ev_sw) + 2 * bool(ev_st) + 3 * ontop + 2 * giant) - _clip01((BAND_M - toe_face) / BAND_M) \
                - (_clip01((CLEAR_BAD - clear) / CLEAR_BAD) if np.isfinite(clear) else 0.0) - _clip01((step_len - 0.45) / 0.10) \
                - (0.0 if ontop else _clip01((0.03 - land_past) / 0.03))
            cr = dict(t_lift=round(float(t[L]), 3), t_land=row["t"], foot=side[f], beam=k, toe_face_m=round(toe_face, 3),
                      face_contact_stance=len(ev_st), strike_swing=len(ev_sw), clear_toe_m=round(ct, 3) if np.isfinite(ct) else None,
                      clear_heel_m=round(ch, 3) if np.isfinite(ch) else None, landing="on_top" if ontop else "past",
                      edge=bool(row.get("edge")) if ontop else False, land_past_m=round(land_past, 3), step_m=round(step_len, 3),
                      long_step=bool(giant), stride_m=round(stride, 3), swing_rise_m=round(lift_h, 3), score=round(score, 3))
            crossings.append(cr)
            if giant and "long_step" not in row["marks"]:
                row["marks"].append("long_step")
            row["crossing"] = True
            row["step_m"] = round(step_len, 3)
        # overlift (see the docstring): the true sole's lowest point over the swing
        ol = _overlift(geo, feet, sole, f, L, T, G, P, zs, sup, idx, on_top_k, ttype)
        if ol is not None:
            overlifts.append(dict(t_lift=round(float(t[L]), 3), t_land=row["t"], foot=side[f], **ol))
            row["overlift_m"], row["overlift_m_v1"], row["overlift_kind"] = ol["clear_m"], ol["clear_m_v1"], ol["kind"]
            if ol["overlift"]:
                row["marks"].append("overlift")
        if row["marks"] or row.get("crossing") or "stair" in row or ol is not None:
            marks.append(row)
    cnt = {k: sum(k in m["marks"] for m in marks) for k in ("on_top", "edge", "tread_overhang", "long_step", "overlift")}
    side_hits = int((res or {}).get("side_hit_count", 0))
    success = bool((res or {}).get("success"))
    sc = [c["score"] for c in crossings] + [l["score"] for l in landings]
    out = dict(seed=seed, family=ttype, success=success, harness_clean=bool((res or {}).get("clean")), side_hits=side_hits,
               stumble_penalty=(res or {}).get("stumble_penalty"), steps=len(steps), counts=cnt,
               strictly_clean=bool(success and side_hits == 0 and cnt["on_top"] == 0 and cnt["tread_overhang"] == 0 and cnt["long_step"] == 0),
               strictly_clean_v2=bool(success and side_hits == 0 and cnt["on_top"] == 0 and cnt["tread_overhang"] == 0 and cnt["overlift"] == 0),
               strictly_clean_v2_ol_v1=bool(success and side_hits == 0 and cnt["on_top"] == 0 and cnt["tread_overhang"] == 0
                                            and not any(o["overlift_v1"] for o in overlifts)),     # overlift v1 reference, for history
               overlifts=overlifts,
               reasons=[dict(t=m["t"], foot=m["foot"], marks=m["marks"]) for m in marks if m["marks"]],
               crossings=crossings, landings=landings, worst_score=round(min(sc), 3) if sc else 0.0,
               mean_score=round(float(np.mean(sc)), 3) if sc else 0.0, steps_detail=marks)
    return out


def _surf_level(geo, W):
    z, idx = geo.surface(W[:, :2], W[:, 2] + 0.03)
    sup = (W[:, 2] - z) <= SUP_TOL
    return (float(np.median(z[sup])) if sup.any() else float(z.max())), set(int(k) for k in idx[sup] if k >= 0)


def _overlift(geo, feet, sole, f, L, T, G, P, zs, sup, idx, on_top_k, ttype):
    """Overlift grading of one swing (docstring); None when the swing is not graded (flat walking)."""
    WL = feet[L][f][0] + sole @ feet[L][f][1].T
    z_lift, lift_k = _surf_level(geo, WL)
    z_land = float(np.median(zs[sup])) if sup.any() else float(zs.max())
    land_k = set(int(k) for k in idx[sup] if k >= 0)
    if on_top_k is not None:
        land_k.add(int(on_top_k))
    frames = range(L, T + 1)
    Ws = [feet[i][f][0] + sole @ feet[i][f][1].T for i in frames]
    low = np.array([W[:, 2].min() for W in Ws])
    best, best_v2 = None, None
    z_ref_sw = max(z_lift, z_land)          # v2 (2026-12-03): the swing's own lift-off / landing surface is a floor for the reference
    lo2 = np.array([W[:, :2].min(0) for W in Ws]).min(0)
    hi2 = np.array([W[:, :2].max(0) for W in Ws]).max(0)
    for k in np.where(geo.is_top)[0]:
        k = int(k)
        if k in lift_k or k in land_k:
            continue
        if (geo.lo[k, :2] > hi2).any() or (geo.hi[k, :2] < lo2).any():
            continue
        over = np.array([(geo.rect_dist(k, W[:, :2]) < 0).any() for W in Ws])
        if not over.any():
            continue
        gaps, gaps2 = [], []
        for i_ in np.where(over)[0]:                          # gap of the sole to the solid surface under each sole point (a 4x4
            W = Ws[i_]                                        # stacked on another reads its own top, not the lower box's)
            zsu, _ = geo.surface(W[:, :2], W[:, 2] + 0.05)
            gaps.append(float((W[:, 2] - zsu).min()))                           # v1: above the obstacle passed over only
            gaps2.append(float((W[:, 2] - np.maximum(zsu, z_ref_sw)).min()))    # v2: above max(obstacle, lift-off, landing)
        c, c1 = float(max(gaps)), float(max(gaps2))           # kind / box picked by the v1 value (same swing sets as v1)
        best_v2 = c1 if best_v2 is None else max(best_v2, c1)
        if best is None or c > best["clear_m"]:
            best = dict(kind="cross_" + geo.lab[k].split("_")[0], clear_m=round(c, 3), section_m=round(geo.vext(k), 3), box=k)
    dz = z_land - z_lift
    if abs(dz) > DROP:
        c = float((low - max(z_lift, z_land)).max())
        kind = ("stair_up" if dz > 0 else "stair_down") if ttype in STAIR_FAMS else ("level_up" if dz > 0 else "level_down")
        best_v2 = c if best_v2 is None else max(best_v2, c)   # level swings: v1 and v2 are the same rule
        if best is None or c > best["clear_m"]:
            best = dict(kind=kind, clear_m=round(c, 3), section_m=None, box=None)
        best["dz_m"] = round(dz, 3)
    if best is None:
        return None
    best["clear_m_v1"] = best["clear_m"]                   # v1: obstacle top only (kind chosen as in v1, so swing sets match)
    best["overlift_v1"] = bool(best["clear_m_v1"] > OVERLIFT_M)
    best["clear_m"] = round(best_v2, 3)                    # v2 (primary): max over the crossings and the level rule
    best["overlift"] = bool(best["clear_m"] > OVERLIFT_M)   # on the rounded value, as v1
    best["z_lift_m"], best["z_land_m"] = round(z_lift, 3), round(z_land, 3)
    return best


def _course(ttype, tile_id, route):
    import ladder as L
    return L.tile("tp_%s_%s_r%d" % (ttype, tile_id, route), ttype, tile_id, route)


def work(job):
    rd, seeds = job
    rd = pathlib.Path(rd)
    m = NAME_RE.match(rd.name)
    if not m:
        return str(rd), None, "name"
    ttype, tile_id, route = m.group(1), m.group(2), int(m.group(3))
    try:
        course = _course(ttype, tile_id, route)
        outs = []
        for f in sorted((rd / "traj").glob("*.npz")):
            sd = int(f.stem)
            if seeds and sd not in seeds:
                continue
            outs.append(analyse(rd, ttype, course, sd))
        if not outs:
            return str(rd), None, "no traj"
        json.dump(dict(route=rd.name, family=ttype, tile=tile_id, route_index=route, trials=outs,
                       definitions="eval/strict_clean.py docstring"), open(rd / "strict.json", "w"), indent=1)
        return str(rd), outs, "ok"
    except Exception as e:
        import traceback
        return str(rd), None, "fail: %s %s" % (e, traceback.format_exc()[-300:])


def ckpt_of(path):
    m = re.search(r"_(\d{4,6})_routes", str(path)) or re.search(r"smpf_(\d+)", str(path))
    return int(m.group(1)) if m else -1


def _sec_bin(v):
    return next(lab for lim, lab in SEC_BINS if v <= lim + 1e-9)


def overlift_summary(ols, long_steps):
    """Per family: graded swings, overlifts, share, median / p90 clearance; by kind and by beam cross-section bin."""
    def st(sel):
        c = np.array([o["clear_m"] for o in sel], float)
        n, k = len(c), int(sum(o["overlift"] for o in sel))
        return dict(graded=n, overlift=k, share=round(k / n, 3) if n else None,
                    median_m=round(float(np.median(c)), 3) if n else None, p90_m=round(float(np.percentile(c, 90)), 3) if n else None)
    out = {}
    for fam in sorted({o["family"] for o in ols} | set(long_steps)):
        sel = [o for o in ols if o["family"] == fam]
        d = st(sel)
        d["long_step"] = long_steps.get(fam, 0)
        d["by_kind"] = {kd: st([o for o in sel if o["kind"] == kd]) for kd in sorted({o["kind"] for o in sel})}
        d["by_beam_section"] = {lab: st([o for o in sel if o["kind"].startswith("cross_beam") and _sec_bin(o["section_m"]) == lab])
                                for _, lab in SEC_BINS}
        d["by_beam_section"] = {k: v for k, v in d["by_beam_section"].items() if v["graded"]}
        out[fam] = d
    return out


def overlift_dist(ols):
    """2026-12-03 (user: "fix the metrics to avoid such misleading interpretations"; a metric must not move the wrong way when behaviour
    improves and its name says what it averages over). Per set - graded = every graded swing (crossings + level / stair swings),
    cross = crossing swings only (kind cross_*): n, overlift count / share (> 10 cm), peak clearance p50 / p90 / p99, share above
    10 / 15 / 20 cm, excess per swing (mean over ALL swings of the set of max(clear - 10 cm, 0)) and excess_over_only (the old mean
    over the over-limit swings only; it can rise while overlift improves - never read it alone)."""
    out = {}
    for lab, sel in (("graded", ols), ("cross", [o for o in ols if o["kind"].startswith("cross_")])):
        c = np.array([o["clear_m"] for o in sel], float)
        if not len(c):
            out[lab] = dict(n=0); continue
        c1 = np.array([o.get("clear_m_v1", o["clear_m"]) for o in sel], float)     # v1 reference (obstacle top only), for history
        ex = np.clip(c - OVERLIFT_M, 0, None)
        k = int((c > OVERLIFT_M).sum())
        out[lab] = dict(n=len(c), overlift=k, share=round(k / len(c), 4),
                        p50_m=round(float(np.percentile(c, 50)), 3), p90_m=round(float(np.percentile(c, 90)), 3), p99_m=round(float(np.percentile(c, 99)), 3),
                        share_over_10cm=round(float((c > 0.10).mean()), 4), share_over_15cm=round(float((c > 0.15).mean()), 4),
                        share_over_20cm=round(float((c > 0.20).mean()), 4), excess_per_swing_m=round(float(ex.mean()), 4),
                        excess_over_only_m=round(float(ex[c > OVERLIFT_M].mean()), 4) if k else 0.0,
                        share_v1=round(float((c1 > OVERLIFT_M).mean()), 4), p50_m_v1=round(float(np.percentile(c1, 50)), 3),
                        p90_m_v1=round(float(np.percentile(c1, 90)), 3), p99_m_v1=round(float(np.percentile(c1, 99)), 3))
    return out


def overlift_line(d):
    """One table cell (2026-12-03 labels): crossings distribution first, then the graded (crossing + level) share."""
    c, g = d.get("cross", {}), d.get("graded", {})
    if not c.get("n"):
        return "overlift: no crossings graded"
    return ("overlift v2 (ref = max(obstacle top, lift-off, landing), 2026-12-03): crossings share v1 -> v2 %.3f -> %.3f | " % (
                c.get("share_v1", float("nan")), c["share"]) +
            "crossings n %d: overlift share v2 (crossings) %.3f | v2 peak p50/p90/p99 %.1f/%.1f/%.1f cm | v2 >10/15/20 cm %.3f/%.3f/%.3f | "
            "excess/swing (all crossings, 0 under 10 cm) %.2f cm | excess | over-limit only %.2f cm || overlift share (graded: crossings + level) %d/%d = %.3f" % (
                c["n"], c["share"], 100 * c["p50_m"], 100 * c["p90_m"], 100 * c["p99_m"], c["share_over_10cm"], c["share_over_15cm"],
                c["share_over_20cm"], 100 * c["excess_per_swing_m"], 100 * c["excess_over_only_m"], g.get("overlift", 0), g.get("n", 0), g.get("share") or 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--families", default=",".join(BEAM_FAMS + STAIR_FAMS))
    ap.add_argument("--table-out", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    seeds = {int(s) for s in a.seeds.split(",") if s}
    fams = set(a.families.split(",")) if a.families else None
    groups = {}
    for r in a.run_dirs:
        r = pathlib.Path(r)
        if (r / "traj").is_dir():
            groups.setdefault(r.parent.parent.parent if r.parent.name == "tp" else r.parent, []).append(r)
        else:
            for d in sorted(glob.glob(str(r / "ladder" / "tp" / "tp_*"))):
                groups.setdefault(r, []).append(pathlib.Path(d))
    all_rows, all_cross, all_land, all_ol = [], [], [], []
    for ev_dir, rds in groups.items():
        jobs = []
        for rd in rds:
            m = NAME_RE.match(rd.name)
            if not m or (fams and m.group(1) not in fams) or not (rd / "traj").is_dir() or not any((rd / "traj").glob("*.npz")):
                continue
            jobs.append((str(rd), seeds))
        if a.workers > 1:
            with Pool(a.workers) as pool:
                results = pool.map(work, jobs, chunksize=1)
        else:
            results = [work(j) for j in jobs]
        fam_sum, fails, ev_ol = {}, [], []
        for rd, outs, st in results:
            if outs is None:
                fails.append([pathlib.Path(rd).name, st])
                continue
            for o in outs:
                fs = fam_sum.setdefault(o["family"], dict(routes=0, success=0, harness_clean=0, strictly_clean=0, crossings=0,
                                                          stair_landings=0, on_top=0, edge=0, tread_overhang=0, long_step=0, overlift=0, overlift_graded=0, steps=0))
                fs["routes"] += 1
                fs["success"] += o["success"]
                fs["harness_clean"] += o["harness_clean"]
                fs["strictly_clean"] += o["strictly_clean"]
                fs["strictly_clean_v2"] = fs.get("strictly_clean_v2", 0) + o["strictly_clean_v2"]
                fs["strictly_clean_v2_ol_v1"] = fs.get("strictly_clean_v2_ol_v1", 0) + o["strictly_clean_v2_ol_v1"]
                fs["overlift_graded"] += len(o["overlifts"])
                fs["crossings"] += len(o["crossings"])
                fs["stair_landings"] += len(o["landings"])
                fs["steps"] += o["steps"]
                for k in ("on_top", "edge", "tread_overhang", "long_step", "overlift"):
                    fs[k] += o["counts"][k]
                name = pathlib.Path(rd).name
                row = route_row(ckpt_of(ev_dir), name, o)
                all_rows.append(row)
                for c in o["crossings"]:
                    all_cross.append(dict(checkpoint=row["checkpoint"], family=o["family"], route=name, seed=o["seed"], **c))
                for l_ in o["landings"]:
                    all_land.append(dict(checkpoint=row["checkpoint"], family=o["family"], route=name, seed=o["seed"], **l_))
                for ol in o["overlifts"]:
                    ev_ol.append(dict(run=pathlib.Path(ev_dir).name, checkpoint=row["checkpoint"], family=o["family"], route=name, seed=o["seed"], **ol))
        tot = {k: sum(v.get(k, 0) for v in fam_sum.values()) for k in ("routes", "success", "harness_clean", "strictly_clean", "strictly_clean_v2", "strictly_clean_v2_ol_v1", "on_top", "edge", "tread_overhang", "long_step", "overlift", "overlift_graded")}
        ols = overlift_summary(ev_ol, {f_: v["long_step"] for f_, v in fam_sum.items()})
        all_ol += ev_ol
        summ = dict(eval_dir=str(ev_dir), checkpoint=ckpt_of(ev_dir), routes_with_traj=len(jobs), checked=tot["routes"], by_family=fam_sum,
                    total=tot, overlift=ols, overlift_dist=overlift_dist(ev_ol), failed=fails, definitions="eval/strict_clean.py docstring")
        if tot["routes"] == 0 and fails and (pathlib.Path(ev_dir) / "strict_summary.json").exists():   # 2026-12-03: when every route
            print("%s: every route failed (%s); strict_summary.json kept" % (ev_dir, str(fails[0][1])[:120]), file=sys.stderr)   # failed
            continue                                                  # (e.g. a missing env variable), a good summary is never overwritten
        json.dump([dict(family=o["family"], route=o["route"], seed=o["seed"], kind=o["kind"], clear_m=o["clear_m"], clear_m_v1=o.get("clear_m_v1"),
                    z_lift_m=o.get("z_lift_m"), z_land_m=o.get("z_land_m")) for o in ev_ol],
                  open(pathlib.Path(ev_dir) / "overlift_swings.json", "w"))      # per graded swing, for later recomputation (2026-12-03)
        json.dump(summ, open(pathlib.Path(ev_dir) / "strict_summary.json", "w"), indent=1)
        if not a.quiet:
            print("%s: checked %d / %d routes with trajectories; strictly clean %d (harness clean %d, success %d); on_top %d (edge %d), tread_overhang %d, long_step %d, overlift %d / %d graded; failed %d" % (
                ev_dir, tot["routes"], len(jobs), tot["strictly_clean"], tot["harness_clean"], tot["success"], tot["on_top"], tot["edge"], tot["tread_overhang"], tot["long_step"], tot["overlift"], tot["overlift_graded"], len(fails)))
            for fam, d in ols.items():
                print("  %-13s graded %4d overlift %4d (%s) median %s p90 %s long_step %d | %s | beams %s" % (
                    fam, d["graded"], d["overlift"], d["share"], d["median_m"], d["p90_m"], d["long_step"],
                    " ".join("%s %d/%d" % (k, v["overlift"], v["graded"]) for k, v in d["by_kind"].items()),
                    " ".join("%s %d/%d" % (k, v["overlift"], v["graded"]) for k, v in d["by_beam_section"].items())))
        else:
            print("strict %d/%d (on_top %d, overhang %d, long_step %d; v2 strict %d, with overlift v1 %d) | %s" % (
                tot["strictly_clean"], tot["routes"], tot["on_top"], tot["tread_overhang"], tot["long_step"],
                tot["strictly_clean_v2"], tot["strictly_clean_v2_ol_v1"], overlift_line(summ["overlift_dist"])))
    if a.table_out:
        write_tables(pathlib.Path(a.table_out), all_rows, all_cross, all_land)
        _write(pathlib.Path(a.table_out) / "overlift_swings", sorted(all_ol, key=lambda o: -o["clear_m"]))


def _agg(vals, worst):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "", ""
    return round(float(np.mean(v)), 3), round(float(worst(v)), 3)


def route_row(ck, name, o):
    c, l_ = o["crossings"], o["landings"]
    r = dict(checkpoint=ck, family=o["family"], route=name[3:], seed=o["seed"], success=int(o["success"]), harness_clean=int(o["harness_clean"]),
             strictly_clean=int(o["strictly_clean"]), side_hits=o["side_hits"], stumble_penalty=o["stumble_penalty"],
             worst_score=o["worst_score"], mean_score=o["mean_score"], n_cross=len(c), n_stair=len(l_),
             on_top=o["counts"]["on_top"], edge=o["counts"]["edge"], tread_overhang=o["counts"]["tread_overhang"], long_step=o["counts"]["long_step"],
             strictly_clean_v2=int(o["strictly_clean_v2"]), overlift=o["counts"]["overlift"], n_overlift_graded=len(o["overlifts"]),
             overlift_max_m=max([x["clear_m"] for x in o["overlifts"]], default=""),
             overlift_v1=sum(x["overlift_v1"] for x in o["overlifts"]), overlift_max_m_v1=max([x["clear_m_v1"] for x in o["overlifts"]], default=""))
    for key, worst in (("toe_face_m", min), ("clear_toe_m", min), ("clear_heel_m", min), ("land_past_m", min), ("step_m", max), ("stride_m", max)):
        r[key + "_mean"], r[key + "_worst"] = _agg([x[key] for x in c], worst)
    r["strike_swing"] = sum(x["strike_swing"] for x in c)
    r["face_contact_stance"] = sum(x["face_contact_stance"] for x in c)
    for key, worst in (("support", min), ("nose_m", min), ("heel_gap_m", max)):
        sel = [x[key] for x in l_ if key == "support" or x["kind"] == "down"]
        sel = [v for v in sel if v < 8.9]
        r["stair_" + key + "_mean"], r["stair_" + key + "_worst"] = _agg(sel, worst)
    r["riser_contact"] = sum(x["riser_contact"] for x in l_)
    r["first_fault"] = "; ".join("%.2f s %s %s" % (m["t"], m["foot"], "+".join(m["marks"])) for m in o["reasons"][:3])
    return r


def _sortkey(r):
    return (-r["success"], -r["strictly_clean"], -r["worst_score"], -r["mean_score"], r["side_hits"])


def _write(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(path.with_suffix(".md"), "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |\n")


def write_tables(out, rows, cross, land):
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "routes", rows)
    _write(out / "routes_sorted", sorted(rows, key=_sortkey))
    _write(out / "crossings_sorted", sorted(cross, key=lambda c: (-c["score"], c["checkpoint"])))
    _write(out / "stair_landings_sorted", sorted(land, key=lambda c: (-c["score"], c["checkpoint"])))
    (out / "README.md").write_text("Strict-clean tables (eval/strict_clean.py). Score formulas and definitions: the script's docstring.\n"
                                   "routes_sorted: success first, then strictly clean, then worst step score (0 best), then mean step score, then side hits.\n")


if __name__ == "__main__":
    main()
