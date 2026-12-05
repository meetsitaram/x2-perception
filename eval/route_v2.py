"""Course-independent route rules for the apparatus eval (user, 2026-12-01; docs/EVAL.md "Route rules v2"): per-trial waypoint
variation, a gamepad-driven option, and station rules (stop within reach of the target facing the walking direction, in-place turn
towards the open side, optional back-up with the heading held in tight spots). Everything is opt-in and off by default:
  APP_VARY=1           harness draws this trial's waypoints with vary() (route file needs a "vary" block)
  APP_PAD=1            harness drives trials with seed % APP_PAD_EVERY (default 5) == 0 with PadDriver
  station_waypoints()  a route builder's tool: the stop / back-up / turn waypoints of one station (kinds "station", "backup", "turn")
  APP_ROUTE=<file>     eval/apparatus.py loads that route file of the apparatus instead of route.json
Works on any eval/apparatus.py Apparatus (walk raster, wall boxes, the solids of eval/solid_course.py, optional route "beams").

  tall_mask(app)      cells (2 cm, the walk raster's grid) of structure the robot cannot walk over: every wall-file box (walls, jambs,
                      posts, panels, rails, braces) between 0.10 and 1.30 m above the ground under it (a tilted box - the leaning
                      braces - sampled every 2 cm and counted down to the ground, user 2026-12-01: "stay away at 6 - too close to the
                      side leaning beam at post"), plus raster steps over STEP_TALL in TALL_R (the 0.6 m blocks, the landing's edge;
                      not a 4x4 (0.089 m), a ramp or a 0.186 m stair riser)
  clearance(app)      metres from every cell to the nearest tall cell (exact Euclidean distance transform)
  vary(app, wps, seed) the per-trial draw: pass-through waypoints shifted up to +-VARY_XY perpendicular to the path, headings +-VARY_DEG,
                      stations and turn waypoints fixed; a draw is redrawn while any shifted waypoint has under MIN_CLEAR clearance,
                      sits on an obstacle (raster step) or breaks a 4x4 crossing (62-90 deg, >= 0.27 m from the ends)
  PadDriver           the gamepad-style target: models/acp/code/acp/pad_routes.py walk rule (see the class)
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy import ndimage

STEP_TALL, TALL_R = 0.25, 0.12        # m: a raster rise over 0.25 m within 0.12 m is tall (stair riser 0.186, 4x4 0.089 are not)
BODY_LO, BODY_HI = 0.10, 1.30         # m above the ground: wall-file boxes in this band are tall (check_routes uses 0.30-1.30)
VARY_XY, VARY_DEG = 0.15, 15.0        # m, deg: per-trial variation (user 2026-12-01)
MIN_CLEAR = 0.30                      # m: every varied waypoint keeps this clearance to tall structure
BEAM_ANG, BEAM_END = 62.0, 0.27       # deg, m: a leg crossing a 4x4 does so at 62-90 deg and 0.27 m or more from its ends (EVAL.md)
SALT = 7919                           # the variation's RNG is seeded by (seed, SALT): independent of the harness's own draws


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _box_points(b, step=0.01, cap=400000):
    R = _quat_mat(b["quat"])
    h = np.asarray(b["half"], float)
    n = [max(2, int(2 * hh / step) + 1) for hh in h]
    gx, gy, gz = np.meshgrid(*[np.linspace(-hh, hh, nn) for hh, nn in zip(h, n)], indexing="ij")
    P = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1) @ R.T + np.asarray(b["center"], float)
    if len(P) > cap:
        P = P[np.random.default_rng(0).choice(len(P), cap, replace=False)]
    return P


def tall_mask(app):
    g = np.asarray(app.grid, float)
    m = np.zeros(g.shape, bool)
    r = int(round(TALL_R / app.res))
    lo_g = ndimage.minimum_filter(g, size=2 * r + 1)
    try:                                                         # the solids eval/x2.py builds (eval/solid_course.py): a solid whose
        import solid_course                                      # top stands more than STEP_TALL over the lowest ground beside it
        solid_course.ensure(app)                                 # (TALL_R) is tall: the low diagonal board solid_39 at button 3
        for b in getattr(app, "solid_boxes", None) or []:        # (top 0.37 m, user 2026-12-01), not a stair riser (0.186 m)
            P = _box_points(b, 0.02)
            i, j = app.cell(P[:, 0], P[:, 1])
            if P[:, 2].max() - lo_g[i, j].min() > STEP_TALL and P[:, 2].max() - np.median(g[i, j]) > STEP_TALL - 0.05:
                m[i, j] = True
    except ImportError:
        pass
    for b in app.boxes:
        R = _quat_mat(b["quat"])
        h = np.asarray(b["half"], float)
        tilted = abs(np.abs(R[2]).max() - 1.0) > 1e-6
        n = [max(2, int(2 * hh / 0.01) + 1) for hh in h]
        gx, gy, gz = np.meshgrid(*[np.linspace(-hh, hh, nn) for hh, nn in zip(h, n)], indexing="ij")
        P = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1) @ R.T + np.asarray(b["center"], float)
        if len(P) > 400000:
            P = P[np.random.default_rng(0).choice(len(P), 400000, replace=False)]
        i, j = app.cell(P[:, 0], P[:, 1])
        z = P[:, 2] - g[i, j]
        lo = -1.0 if tilted else BODY_LO
        k = (z > lo) & (z < BODY_HI)
        m[i[k], j[k]] = True
    hi = ndimage.maximum_filter(g, size=2 * r + 1)
    lo = ndimage.minimum_filter(g, size=2 * r + 1)
    m |= (g - lo > STEP_TALL) & (g >= hi - 1e-6 - STEP_TALL)       # the upper side of a tall step
    return m


def clearance(app, mask=None):
    mask = tall_mask(app) if mask is None else mask
    return ndimage.distance_transform_edt(~mask) * app.res, mask


def clear_at(app, C, x, y):
    i, j = app.cell(x, y)
    return C[i, j]


def leg_clear(app, C, a, b, step=0.02):
    n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
    t = np.linspace(0, 1, n)
    return float(clear_at(app, C, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])).min())


def on_obstacle(app, x, y, r=0.10, tol=0.03):
    """True when the ground within r of (x, y) has a face: two neighbouring 2 cm cells differ by more than tol (a waypoint on or at a
    4x4, a ramp's side edge, a riser). A ramp's slope (12 deg: 4 mm per cell) is not a face."""
    i, j = app.cell(x, y)
    k = max(1, int(round(r / app.res)))
    p = app.grid[max(i - k, 0):i + k + 1, max(j - k, 0):j + k + 1]
    return bool(max(np.abs(np.diff(p, axis=0)).max(initial=0), np.abs(np.diff(p, axis=1)).max(initial=0)) > tol)


BEAM_HALF, DISC = 0.045, 0.20       # m: a 4x4's half width; an arrival disc (0.20 m) stays off the beam (check_routes.py check_beams)


def beam_gap(app, x, y):
    """Distance (m) from (x, y) to the nearest 4x4's side face (centre-line distance minus its half width)."""
    best = np.inf
    for bm in app.route.get("beams", []):
        a, b = np.asarray(bm["a"], float), np.asarray(bm["b"], float)
        t = np.clip((np.array([x, y]) - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * (b - a) - [x, y])) - BEAM_HALF)
    return best


def point_ok(app, C, x, y, min_clear=MIN_CLEAR):
    """A pass-through waypoint may sit here: clearance to tall structure, not on an obstacle, its disc off the 4x4s."""
    return clear_at(app, C, x, y) >= min_clear and not on_obstacle(app, x, y) and beam_gap(app, x, y) >= DISC


def _seg_cross(p, q, a, b):
    p, q, a, b = (np.asarray(v, float) for v in (p, q, a, b))
    r, s = q - p, b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    t = ((a - p)[0] * s[1] - (a - p)[1] * s[0]) / den
    u = ((a - p)[0] * r[1] - (a - p)[1] * r[0]) / den
    return (t, u) if 0 <= t <= 1 and 0 <= u <= 1 else None


def beam_legs(app, pts):
    """[(leg index, beam name, angle deg, distance to the nearer end m)] for every leg of pts (spawn first) that crosses a 4x4."""
    out = []
    for k in range(len(pts) - 1):
        for bm in app.route.get("beams", []):
            c = _seg_cross(pts[k], pts[k + 1], bm["a"], bm["b"])
            if c is None:
                continue
            d, e = np.subtract(pts[k + 1], pts[k]), np.subtract(bm["b"], bm["a"])
            ang = math.degrees(math.acos(min(1.0, abs(d @ e) / (np.linalg.norm(d) * np.linalg.norm(e) + 1e-12))))
            L = np.linalg.norm(e)
            out.append((k, bm["name"], ang, min(c[1], 1 - c[1]) * L))
    return out


def beams_ok(app, pts, ref, legs=None):
    """The legs cross the same beams the same number of times as the reference, each at >= BEAM_ANG and >= BEAM_END from the ends
    (only the legs in `legs` are held to the angle and end rule when given)."""
    got = beam_legs(app, pts)
    if sorted(b for _, b, _, _ in got) != sorted(b for _, b, _, _ in ref):
        return False
    return all(a >= BEAM_ANG - 1e-6 and e >= BEAM_END - 1e-6 for k, _, a, e in got if legs is None or k in legs)


def vary(app, wps, seed, C=None, tries=200):
    """The varied waypoints of one trial (a new list; stations, turn waypoints and fixed points unchanged). Deterministic in seed.
    Each shifted point is redrawn until it keeps MIN_CLEAR, is off obstacles and its disc is off the 4x4s; the whole draw is redrawn
    while a 4x4 crossing breaks or a leg gets tighter than min(the base leg's clearance, MIN_CLEAR). A point whose base position has under MIN_CLEAR is marked fixed by the builder (not varied)."""
    C = clearance(app)[0] if C is None else C
    pts0 = [list(app.spawn[:2])] + [[w["x"], w["y"]] for w in wps]
    ref = beam_legs(app, pts0)
    base_leg = [leg_clear(app, C, pts0[i], pts0[i + 1]) for i in range(len(pts0) - 1)]   # a varied leg is never tighter than
    rng = np.random.default_rng([int(seed), SALT])                                       # min(its base leg, MIN_CLEAR)
    for _ in range(tries):
        out = [dict(w) for w in wps]
        for k, w in enumerate(out):
            if w.get("hold_s", 0) > 0 or w.get("fixed"):
                continue
            p = np.array(pts0[k]); q = np.array(pts0[k + 2]) if k + 2 < len(pts0) else np.array(pts0[k + 1])
            t = q - p
            if np.linalg.norm(t) < 1e-6:
                t = np.array(pts0[k + 1]) - p
            nrm = np.array([-t[1], t[0]]) / max(np.linalg.norm(t), 1e-9)
            for _ in range(tries):
                s = float(rng.uniform(-VARY_XY, VARY_XY))
                x, y = float(wps[k]["x"] + s * nrm[0]), float(wps[k]["y"] + s * nrm[1])
                if point_ok(app, C, x, y):
                    break
            else:
                x, y = float(wps[k]["x"]), float(wps[k]["y"])
            w["x"], w["y"] = x, y
            if w.get("heading_deg") is not None:
                w["heading_deg"] = float(w["heading_deg"] + rng.uniform(-VARY_DEG, VARY_DEG))
        pts = [list(app.spawn[:2])] + [[w["x"], w["y"]] for w in out]
        legs_ok = all(leg_clear(app, C, pts[i], pts[i + 1]) >= min(base_leg[i], MIN_CLEAR) - 1e-9 for i in range(len(pts) - 1))
        if legs_ok and beams_ok(app, pts, ref):
            return out
    return [dict(w) for w in wps]


# ---- gamepad-style target (APP_PAD) ---------------------------------------------------------------------------------------
# Mirrors models/acp/code/acp/pad_routes.py (read 2026-12-01): the target is the route polyline point at arc s_proj + L, L ~ U(0.8, 1.2)
# per trial (L_LO, L_HI), s_proj = the monotone projection windowed WIN = 1.5 m ahead, refreshed every REFRESH = 5 control steps
# (0.1 s); clamped at every sharp vertex (> SHARP_DEG 30 deg) or station until RELEASE 0.2 m before it; shortened on bends until the
# chord stays within CUT 4 cm of the route (not below MIN_LEAD 0.3 m); observation goal (cos b, sin b, b), b = bearing clamped to
# +-BMAX 1.0 rad (deploy node PadGoal). The functions are imported from that file, so the numbers cannot drift.
# Eval rule (pad_routes "end" rule applied per station): once the target reaches the harness's current station, the station is the
# target and the normal station goal applies (stop, stand 1 s, turn in place); in-place turns get PadGoal's turning goal (0, 0, b).
class PadDriver:
    def __init__(self, spawn_xy, wps, seed):
        import sys
        import torch
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, "..", "models", "acp", "code"))
        from acp import pad_routes as PR
        self.PR, self.torch = PR, torch
        W = len(wps)
        wp = torch.zeros(1, W, 5, dtype=torch.float64)
        for k, w in enumerate(wps):
            wp[0, k] = torch.tensor([w["x"], w["y"], 0.0, 0.0, 1.0 if w.get("hold_s", 0) > 0 else 0.0], dtype=torch.float64)
        sp = torch.tensor([[spawn_xy[0], spawn_xy[1], 0.0]], dtype=torch.float64)
        self.pts, self.cum, self.npt, self.ssh = PR.polyline(sp, wp, torch.tensor([W]))
        self.tot = self.cum[0, -1]
        self.L = float(np.random.default_rng([int(seed), SALT + 1]).uniform(PR.L_LO, PR.L_HI))
        self.s = torch.zeros(1, dtype=torch.float64)
        self.n = 0
        self.carrot, self.carrot_s = None, 0.0

    def wp_arc(self, k):
        return float(self.cum[0, k + 1])                        # waypoint k is polyline point k + 1 (spawn is point 0)

    def update(self, p_xy):
        """Once per control step. Returns (carrot xy, carrot arc length)."""
        PR, torch = self.PR, self.torch
        p = torch.tensor([[p_xy[0], p_xy[1]]], dtype=torch.float64)
        self.s = PR.project(p, self.pts, self.cum, self.npt, self.s)
        if self.n % PR.REFRESH == 0 or self.carrot is None:
            sc = PR.carrot_s(self.s, torch.tensor([self.L], dtype=torch.float64), self.ssh, self.tot.unsqueeze(0))
            sc = PR.chord_s(p, self.pts, self.cum, self.npt, self.s, sc)
            self.carrot = PR.point_at(self.pts, self.cum, self.npt, sc)[0, :2].numpy().copy()
            self.carrot_s = float(sc[0])
        self.n += 1
        return self.carrot, self.carrot_s

    @staticmethod
    def goal(carrot, p_xy, yaw):
        from math import atan2, cos, sin
        b = (atan2(carrot[1] - p_xy[1], carrot[0] - p_xy[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        b = max(-1.0, min(1.0, b))                              # BMAX
        return np.array([cos(b), sin(b), b])


# ---- station rules (user, 2026-12-01) ---------------------------------------------------------------------------------------
# "walk towards the station, then we can turn the torso a bit to the left, stretch hand and press button without going so close to it";
# "x2 arms can easily reach 30cm away button"; in-place turns "towards the direction of clean area, rather turning into tall structures".
REACH = 0.30                          # m: horizontal, near-side shoulder -> target
SHOULDER = (0.003, 0.191, 0.407)      # m: left shoulder (shoulder_roll body) from the pelvis, MJCF x2_ultra.xml (right: y mirrored)
ARM = 0.589                           # m: shoulder -> farthest hand vertex, arm straight (MJCF meshes); context for REACH
STATION_CLEAR = 0.35                  # m: a stop keeps this clearance to tall structure (boards, slots, posts)
BEARING = (30.0, 120.0)               # deg: the target lies this far to the shoulder's side of the heading
TURN_STEP, TURN_HOLD, TURN_TOL = 60.0, 0.3, 20.0   # deg per turn waypoint, s faced, deg tolerance
RAY = 1.0                             # m: free distance along a heading is capped here
LONG_GAIN = 0.05                      # m: the longer way round only when its sweep keeps this much more free distance
TIGHT = 0.35                          # m: a turn whose best sweep has less free distance than this is tight -> back up first
BACKUP = 0.30                         # m: back-up distance, heading held


def shoulder_reach(p, h, target, side="left"):
    """(horizontal distance shoulder -> target, the target's bearing from the heading in deg (+ = left))."""
    sy = SHOULDER[1] if side == "left" else -SHOULDER[1]
    c, s_ = math.cos(h), math.sin(h)
    sx, syw = p[0] + c * SHOULDER[0] - s_ * sy, p[1] + s_ * SHOULDER[0] + c * sy
    brg = (math.degrees(math.atan2(target[1] - p[1], target[0] - p[0]) - h) + 180) % 360 - 180
    return math.hypot(target[0] - sx, target[1] - syw), brg


def place_station(app, C, target, prev_hint=None, box=0.9, step=0.01, heads=np.arange(-180.0, 180.0, 2.0), approach=(0.5, 1.2)):
    """The stop of a station whose target (button) is at `target` (x, y[, z]): the point with the most clearance (>= STATION_CLEAR, off
    obstacles) from which the near-side shoulder is within REACH of the target, the target BEARING to that side, facing the walking
    direction; with an approach waypoint 0.5-1.2 m back on that heading (MIN_CLEAR, off obstacles) so the robot arrives facing it.
    prev_hint: the waypoint before (a heading pointing away from it is penalised). Returns dict(stop, heading_deg, side, approach,
    reach_m, bearing_deg, clearance_m) or None."""
    best, bp = -np.inf, None
    tx, ty = float(target[0]), float(target[1])
    for x in np.arange(tx - box, tx + box + 1e-9, step):
        for y in np.arange(ty - box, ty + box + 1e-9, step):
            if math.hypot(x - tx, y - ty) > REACH + 0.25:
                continue
            p = (float(x), float(y))
            c = float(clear_at(app, C, *p))
            if c < STATION_CLEAR or on_obstacle(app, *p) or not app.inside(*p, 0.3):
                continue
            for hd in heads:
                h = math.radians(hd)
                for side in ("left", "right"):
                    d, brg = shoulder_reach(p, h, (tx, ty), side)
                    if d > REACH or not BEARING[0] <= (brg if side == "left" else -brg) <= BEARING[1]:
                        continue
                    a = None
                    for L in np.arange(approach[0], approach[1] + 1e-9, 0.05):
                        q = (p[0] - L * math.cos(h), p[1] - L * math.sin(h))
                        if app.inside(*q, 0.3) and point_ok(app, C, *q) and leg_clear(app, C, q, p) >= MIN_CLEAR:
                            a = q
                            break
                    if a is None:
                        continue
                    v = c + 0.1 * min(float(clear_at(app, C, *a)), 0.6)
                    if prev_hint is not None:
                        v -= 0.05 * (1 - math.cos(math.atan2(p[1] - prev_hint[1], p[0] - prev_hint[0]) - h))
                    if v > best:
                        best, bp = v, dict(stop=[round(p[0], 3), round(p[1], 3)], heading_deg=float(hd), side=side,
                                           approach=[round(a[0], 3), round(a[1], 3)], reach_m=round(d, 3), bearing_deg=round(brg, 1),
                                           clearance_m=round(c, 3))
    return bp


def free_dist(M, app, x, y, th, ray=RAY):
    for r in np.arange(0.05, ray + 1e-9, 0.02):
        i, j = app.cell(x + r * math.cos(th), y + r * math.sin(th))
        if M[i, j]:
            return float(r)
    return ray


def turn_plan(app, M, p, h_from, h_to):
    """Which way to turn in place at p from heading h_from to h_to (deg): the shorter way unless the longer one keeps LONG_GAIN m more
    least free distance over its sweep (past its first 10 deg); a 180 deg turn goes by the mean. Returns dict(total_deg (+ = left /
    counter-clockwise), side, least_m, sweeps)."""
    ccw = (h_to - h_from) % 360.0
    sw = {}
    for name, d in (("left", ccw), ("right", ccw - 360.0)):
        ths = [math.radians(h_from + math.copysign(a, d)) for a in np.arange(10.0, abs(d) + 1e-9, 5.0)] or [math.radians(h_to)]
        fd = [free_dist(M, app, p[0], p[1], th) for th in ths]
        sw[name] = dict(total_deg=round(d, 1), least_m=round(min(fd), 2), mean_m=round(float(np.mean(fd)), 2))
    short, long_ = sorted(sw, key=lambda n: abs(sw[n]["total_deg"]))
    if abs(abs(sw[short]["total_deg"]) - abs(sw[long_]["total_deg"])) < 1.0:
        side = max(sw, key=lambda n: (sw[n]["least_m"], sw[n]["mean_m"]))
    else:
        side = long_ if sw[long_]["least_m"] >= sw[short]["least_m"] + LONG_GAIN else short
    return dict(total_deg=sw[side]["total_deg"], side=side, least_m=sw[side]["least_m"], sweeps=sw)


def turn_waypoints(p, h_from, total, name, section, n_step=TURN_STEP):
    """In-place turn waypoints (kind "turn") at p from h_from through `total` deg in steps of at most n_step: each heading error stays
    under 180 deg, so the harness / adapter's shortest wrap turns the chosen way (with TURN_TOL, even from 100 deg off h_from)."""
    n = max(1, int(math.ceil(abs(total) / n_step - 1e-9)))
    side = "left" if total > 0 else "right"
    return [dict(name="%s, turn %s %d/%d" % (name, side, i, n), x=p[0], y=p[1], heading_deg=round((h_from + total * i / n + 180) % 360 - 180, 1),
                 hold_s=TURN_HOLD, heading_tol_deg=TURN_TOL, section=section, kind="turn", fixed=True) for i in range(1, n + 1)]


def station_waypoints(app, C, M, name, section, stop, heading_deg, next_xy, allow_backup=True):
    """The waypoints of one station after the approach: the stop (1 s hold, facing heading_deg), an optional back-up (BACKUP m straight
    back, heading held: waypoint kind "backup" with face_deg) when the in-place turn at the stop is tight (< TIGHT m free over the best
    sweep) and the back-up point is roomier, then the turn waypoints to the heading of the leg to next_xy (none if next_xy is None)."""
    out = [dict(name=name, x=stop[0], y=stop[1], heading_deg=float(heading_deg), hold_s=1.0, section=section, kind="station", fixed=True)]
    if next_xy is None:
        return out, None
    p = stop
    hn = math.degrees(math.atan2(next_xy[1] - p[1], next_xy[0] - p[0]))
    plan = turn_plan(app, M, p, heading_deg, hn)
    if allow_backup and plan["least_m"] < TIGHT:
        h = math.radians(heading_deg)
        q = (round(p[0] - BACKUP * math.cos(h), 3), round(p[1] - BACKUP * math.sin(h), 3))
        if point_ok(app, C, *q) and leg_clear(app, C, p, q) >= min(float(clear_at(app, C, *p)), MIN_CLEAR) - 1e-9:   # never tighter than the stop
            hq = math.degrees(math.atan2(next_xy[1] - q[1], next_xy[0] - q[0]))
            plan_q = turn_plan(app, M, q, heading_deg, hq)
            if plan_q["least_m"] > plan["least_m"]:
                out.append(dict(name=name + ", back up", x=q[0], y=q[1], heading_deg=float(heading_deg), face_deg=float(heading_deg),
                                hold_s=0.0, section=section, kind="backup", fixed=True))
                p, plan, hn = q, plan_q, hq
                plan["backup"] = True
    out += turn_waypoints(p, heading_deg, plan["total_deg"], name, section)
    return out, plan
