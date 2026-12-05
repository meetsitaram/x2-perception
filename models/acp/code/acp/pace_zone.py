"""Pace zone and open pace (2026-12-04; docs/findings/PACE_ZONE_20261204.md). Both default off; with both off nothing here is called.

Why: pace_near_obstacle (approach_terms) charges pelvis speed over 0.40 m/s whenever a rising face lies within 1 m along the WAYPOINT
direction. On the dense training mix that holds on about 90 % of goal steps, and nothing pays a normal pace anywhere (move2goal pays
the same from 0.1 m/s), so after a restart without the anchor the policy slows and shortens its steps everywhere within 200 iterations
(docs/findings/M_GAIT_STRIDE_DROP_20261204.md). User, 2026-12-04: "Just make it slow near approaching obstacles and don't let it carry
away to the rest of motion? Encourage it to walk normally past the obstacles?"

ACP_PACE_ZONE=1  pace_near_obstacle (same V0 0.40 / V1 0.60, same weight) is charged only in the APPROACH ZONE:
    - the face is ahead along the pelvis VELOCITY (not the waypoint direction; below V_DIR 0.10 m/s the waypoint direction is used,
      where the penalty is 0 anyway), within R_ZONE = 0.5 m of the pelvis (the last one or two steps: the toe leads the pelvis by
      about 0.15 m, steps are 0.2-0.3 m);
    - the velocity meets the face within about 45 deg of its normal: two side rays W_LAT = 0.12 m left and right of the pelvis ray,
      parallel to it, must find the same face within W_LAT (+ one ray sample) of the centre distance on at least one side
      (tan 45 deg = 1). Walking alongside a face, or converging on it at a shallow angle, is free;
    - never after the crossing: the rise is measured from the ground under the pelvis, so once the pelvis is over or past the face
      no face is seen (as before).
ACP_PACE_OPEN=1  a reward (weight W_OPEN per second, default 6 = 15 % of move2goal's 40) for a normal pace toward the waypoint OUTSIDE
    the approach zone: 0 at or below VO0 0.20 m/s of speed toward the waypoint, full from VO1 0.45 up to the soft top VO2 0.60, falling
    to 0 at VO3 0.80; x clip((dist - goal_r) / NEAR_OPEN, 0, 1) (fades inside 0.3 m of the arrival disc); 0 in the approach zone, after
    the route is finished and on pad-driven envs (commanded slow / side / back / stop phases).
    Unlike the old speed band (ACP_SPEED_BAND: move2goal's own 40 / s scaled by a band 0.3 m/s .. v_max EVERYWHERE, also in front of
    a face) this is a separate small term, off in the approach, with its full pay at a walking pace rather than from 0.3 m/s.
Logs (train.py, once per iteration, prefix pace_zone/): zone_share (goal steps in the approach zone), old_near_share (the old rule:
    a face within 1 m along the waypoint direction), speed_in_zone / speed_outside (pelvis, m/s), stride_after_zone_{lt1s,1_3s,3_6s,
    gt6s} (foot travel lift-off to touchdown, by time since the pelvis left the zone) and their counts, open_pay (mean raw 0..1 over
    goal steps outside the zone).
Pure functions take numpy arrays or torch tensors."""
from __future__ import annotations

import os

ZONE = os.environ.get("ACP_PACE_ZONE", "0") == "1"
OPEN = os.environ.get("ACP_PACE_OPEN", "0") == "1"
ON = ZONE or OPEN
R_ZONE = float(os.environ.get("ACP_PACE_ZONE_R", "") or 0.5)
W_LAT, TOL, V_DIR = 0.12, 0.04, 0.10
VO0, VO1, VO2, VO3 = 0.20, 0.45, 0.60, 0.80
NEAR_OPEN = 0.3
W_OPEN = float(os.environ.get("ACP_PACE_OPEN_W", "") or 6.0)
RAY_N, RAY_DS = 17, 0.04                       # rays 0 .. 0.64 m (R_ZONE + W_LAT + one sample)
BINS_S = (1.0, 3.0, 6.0)                       # stride by time since leaving the zone: < 1 s, 1-3 s, 3-6 s, > 6 s
NC = 16
BIG = 1.0e3


def _is_torch(x):
    return type(x).__module__.startswith("torch")


def _clip(x, lo, hi):
    if _is_torch(x):
        return x.clamp(lo, hi)
    import numpy as np
    return np.clip(x, lo, hi)


def _f(x):
    return x.float() if _is_torch(x) else (x.astype(float) if hasattr(x, "astype") else float(x))


def _abs(x):
    return x.abs() if _is_torch(x) else abs(x)


def approach_zone(d_c, d_l, d_r, r=None, w=W_LAT, tol=TOL):
    """True where the pelvis ray (along the velocity) meets a rising face within r and a side ray (w to the left / right, parallel)
    meets it within w + tol of the centre distance (incidence within about 45 deg). Distances in m, INF = no face on that ray."""
    r = R_ZONE if r is None else r
    c, l, rr = _clip(d_c, -BIG, BIG), _clip(d_l, -BIG, BIG), _clip(d_r, -BIG, BIG)
    hit = (d_c >= 0.0) & (d_c <= r)
    return hit & ((_abs(l - c) <= w + tol) | (_abs(rr - c) <= w + tol))


def pace_in_zone(speed, in_zone, v0, v1):
    """pace_near_obstacle's ramp (0 at v0, 1 at v1), charged only in the approach zone."""
    return _clip((speed - v0) / (v1 - v0), 0.0, 1.0) * _f(in_zone)


def open_pace(v_to, in_zone, dist, goal_r, blocked=None):
    """Raw open-pace reward in [0, 1]: speed toward the waypoint v_to in the band, outside the zone, away from the arrival disc."""
    up = _clip((v_to - VO0) / (VO1 - VO0), 0.0, 1.0)
    down = _clip((VO3 - v_to) / (VO3 - VO2), 0.0, 1.0)
    out = up * down * _clip((dist - goal_r) / NEAR_OPEN, 0.0, 1.0) * (1.0 - _f(in_zone))
    return out if blocked is None else out * (1.0 - _f(blocked))


def log_row(c):
    """c: the NC counters of one iteration (list of floats) -> metric row."""
    o = {}
    if c[0] <= 0:
        return o
    o["pace_zone/goal_steps"] = int(c[0])
    o["pace_zone/zone_share"] = round(c[1] / c[0], 4)
    o["pace_zone/old_near_share"] = round(c[2] / c[0], 4)
    if c[1] > 0:
        o["pace_zone/speed_in_zone"] = round(c[3] / c[1], 4)
    if c[0] - c[1] > 0:
        o["pace_zone/speed_outside"] = round(c[4] / (c[0] - c[1]), 4)
        o["pace_zone/open_pay"] = round(c[13] / (c[0] - c[1]), 4)
    o["pace_zone/pace_raw_per_goal_step"] = round(c[14] / c[0], 5)
    for i, k in enumerate(("lt1s", "1_3s", "3_6s", "gt6s")):
        o["pace_zone/strides_after_zone_" + k] = int(c[9 + i])
        if c[9 + i] > 0:
            o["pace_zone/stride_after_zone_" + k] = round(c[5 + i] / c[9 + i], 4)
    return o


class Tracker:
    """Per-env state for the zone logs and the terms; owned by zones.Zones (self.pz)."""

    def __init__(self, N, dev):
        import torch
        self.s = torch.arange(RAY_N, device=dev).float() * RAY_DS
        self.t_out = torch.zeros(N, dtype=torch.long, device=dev)       # steps since the pelvis was last in the zone
        self.seen = torch.zeros(N, dtype=torch.bool, device=dev)        # a zone was entered in this episode
        self.lxy = torch.zeros(N, 2, 2, device=dev)                     # each foot's lift-off point
        self.lok = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.c = torch.zeros(NC, device=dev)
        self.in_zone = torch.zeros(N, dtype=torch.bool, device=dev)

    def step(self, Z, gi, p, v, speed, u, d_old, clip, dist, goal_r, lift, touch, fxy, fresh, blocked, AT):
        """Z: the Zones object (rays). Returns (pace raw or None when ZONE is off, open raw or None when OPEN is off), per goal env."""
        import torch
        sp = speed[gi]
        vh = v[gi, :2] / sp.clamp(min=1e-6).unsqueeze(-1)
        d = torch.where((sp > V_DIR).unsqueeze(-1), vh, u)
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        lat = torch.stack((-d[:, 1], d[:, 0]), -1)
        px = torch.stack((p[gi, 0], p[gi, 0] + W_LAT * lat[:, 0], p[gi, 0] - W_LAT * lat[:, 0]), -1)
        py = torch.stack((p[gi, 1], p[gi, 1] + W_LAT * lat[:, 1], p[gi, 1] - W_LAT * lat[:, 1]), -1)
        dz, _, _ = Z._face(Z._ray(px, py, d, self.s, clip), self.s)
        inz = approach_zone(dz[:, 0], dz[:, 1], dz[:, 2])
        self.in_zone[gi] = inz
        pc = pace_in_zone(sp, inz, AT.V0, AT.V1) if ZONE else None
        v_to = (v[gi, :2] * u).sum(-1)
        po_raw = open_pace(v_to, inz, dist, goal_r, blocked)
        # ---- logs
        fr = fresh
        self.seen[gi] = (self.seen[gi] & ~fr) | inz
        self.t_out[gi] = torch.where(inz | fr, torch.zeros_like(self.t_out[gi]), self.t_out[gi] + 1)
        self.lok[gi] = self.lok[gi] & ~fr.unsqueeze(-1)
        st = (fxy - self.lxy[gi]).norm(dim=-1)                                              # (n, 2)
        ok = touch & self.lok[gi] & (st < 1.0) & (self.seen[gi] & ~inz).unsqueeze(-1)
        ts = (self.t_out[gi].float() * 0.02).unsqueeze(-1).expand(-1, 2)
        e = (0.0,) + BINS_S + (1e9,)
        for i in range(4):
            m = ok & (ts >= e[i]) & (ts < e[i + 1])
            self.c[5 + i] += (st * m).sum(); self.c[9 + i] += m.float().sum()
        self.lxy[gi] = torch.where(lift.unsqueeze(-1), fxy, self.lxy[gi])
        self.lok[gi] = self.lok[gi] | lift
        nin = inz.float()
        old = ((d_old >= 0) & (d_old <= AT.R_PACE)).float()
        self.c[0] += float(len(gi)); self.c[1] += nin.sum(); self.c[2] += old.sum()
        self.c[3] += (sp * nin).sum(); self.c[4] += (sp * (1 - nin)).sum(); self.c[13] += po_raw.sum()
        self.c[14] += (pc if pc is not None else AT.pace_near_obstacle(sp, d_old)).sum()
        return pc, (po_raw if OPEN else None)
