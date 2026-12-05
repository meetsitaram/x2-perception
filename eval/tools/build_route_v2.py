"""Build route_v2.json of our apparatus beside route.json (user, 2026-12-01; rules: docs/EVAL.md "Route v2 of our apparatus").

  * Pass-through waypoints: the user's drawn path (seed points below) moved within +-SEARCH m to the point of most clearance to tall
    structure (eval/route_v2.py tall_mask: walls, posts, panels, braces counted down to the ground, 0.6 m blocks), the legs either side
    included, with the 4x4 crossings of the old route kept (same beams, same count, 62-90 deg, >= 0.27 m from the ends), no waypoint on an
    obstacle and no arrival disc on a 4x4. Fixed points (door approach, stairs) and the five buttons are not moved.
  * At every button but the last: in-place turn waypoints at the button, after the 1 s hold, to the next leg's heading, turning
    through the side with more free distance (the clean side), in steps of at most TURN_STEP deg so the harness / adapter (shortest
    wrap of the heading error) turns the chosen way.

    python eval/tools/build_route_v2.py [--out PATH]      (CPU, ~1 min)
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from apparatus import Apparatus  # noqa: E402
import route_v2 as RV  # noqa: E402

SEARCH, STEP = 0.25, 0.02     # m: search window around each seed point, grid step
TURN_STEP = 60.0              # deg: largest heading change per turn waypoint (with the 20 deg tolerance the next error stays under 180 deg, so its sign is the chosen side even when the robot stood up to 100 deg off the button heading)
TURN_HOLD, TURN_TOL = 0.3, 20.0   # s, deg: a turn waypoint counts once faced within 20 deg for 0.3 s
RAY = 1.0                     # m: free distance along a heading is capped here
LONG_GAIN = 0.05              # m: the longer way round only when its sweep keeps this much more free distance
OPT_ANG = 62.0                # deg: 4x4 crossings at 62-90 deg (EVAL.md); squarer is preferred in the score (ANG_W per deg)
ANG_W = 0.003                 # m of clearance worth one degree of crossing angle
MIN_SEP = 0.25                # m: the first waypoint after a button is at least this far from it (arrival disc 0.20 + 5 cm), so the turn has a heading

# (name, x, y, kind, section): kind "opt" = moved to max clearance, "fixed" = kept, "station" = button (heading, hold 1 s)
SEED = [
    ("to the door", 2.1336, 1.1938, "fixed", "door"),
    ("through the door", 2.75, 1.195, "opt", "door"),
    ("west of the front 4x4", 2.86, 0.82, "opt", "door"),
    ("over the front 4x4", 3.29, 0.56, "opt", "4x4s"),
    ("button 1", 3.302, 0.3302, ("station", -90), "4x4s"),
    ("square to the front 4x4", 3.29, 0.56, "opt", "4x4s"),
    ("back over the front 4x4", 2.86, 0.82, "opt", "4x4s"),
    ("door side", 2.86, 1.55, "opt", "4x4s"),
    ("over the back 4x4", 3.28, 1.80, "opt", "4x4s"),
    ("button 2", 3.2766, 2.0066, ("station", 90), "4x4s"),
    ("ramps, back side", 3.85, 2.03, "opt", "ramps"),
    ("over the back hill", 4.80, 2.00, "opt", "ramps"),
    ("approach to button 3", 5.10, 1.90, "fixed", "ramps"),        # placed by place_b3
    ("button 3", 5.7404, 2.1082, ("station", "approach"), "ramps"),   # stop point placed by place_b3 (user 2026-12-01)
    ("ramps, diagonal", 4.9784, 1.1684, "opt", "ramps"),
    ("button 4", 4.1148, 0.3556, ("station", -90), "ramps"),
    ("ramps, front side", 5.4356, 0.6096, "opt", "ramps"),
    ("around the wall", 7.0612, 1.3716, "opt", "wall"),
    ("past the wall", 7.9248, 1.3716, "opt", "wall"),
    ("foot of the stairs", 8.2804, 0.5334, "fixed", "stairs"),
    ("up the stairs", 9.652, 0.5334, "fixed", "stairs"),
    ("landing, turn left", 10.2616, 0.8636, "fixed", "landing"),
    ("button 5", 10.414, 2.1082, ("station", 90), "landing"),
]


# Button 3 (user, 2026-12-01: "walk towards the station, then we can turn the torso a bit to the left, stretch hand and press button
# without going so close to it"): the stop faces the approach direction, keeps B3_CLEAR from the low diagonal board solid_39 and from the
# slot under the button wall (y 2.44-2.53), and keeps the button within comfortable reach of the LEFT shoulder.
B3_BUTTON = (5.795, 2.45, 1.0)  # m: front face of the button on the back rail (wall boxes 216-218 / 321-322: x 5.73-5.85, y 2.45-2.57, z 0.95-1.04)
B3_BOARD = ((5.92, 2.18), (6.11, 2.04))   # solid_39's top edge (top 0.37 m)
B3_SLOT_Y = 2.44
B3_CLEAR = 0.35
SHOULDER_L = (0.003, 0.191, 0.407)   # m: left shoulder (shoulder_roll body) from the pelvis, MJCF x2_ultra.xml at the zero pose
ARM = 0.589                    # m: left shoulder to the farthest hand vertex, arm straight down (MJCF meshes)
REACH = 0.30                   # m: horizontal, left shoulder -> button (user 2026-12-01: "x2 arms can easily reach 30cm away button")
APPROACH = 0.50                # m: a pass-through waypoint at least this far (up to 1.2 m) before the stop, on its heading, so the robot arrives facing it
PELVIS_Z = 0.68                # m: standing pelvis height (MJCF)


def _seg_d(p, a, b):
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(a + t * (b - a) - p))


def b3_reach(p, h):
    """(horizontal distance left shoulder -> button face, the button's bearing from the heading in deg, allowed horizontal reach)"""
    c, s_ = math.cos(h), math.sin(h)
    sx, sy = p[0] + c * SHOULDER_L[0] - s_ * SHOULDER_L[1], p[1] + s_ * SHOULDER_L[0] + c * SHOULDER_L[1]
    allow = REACH
    brg = math.degrees(math.atan2(B3_BUTTON[1] - p[1], B3_BUTTON[0] - p[0]) - h)
    return math.hypot(B3_BUTTON[0] - sx, B3_BUTTON[1] - sy), (brg + 180) % 360 - 180, allow


def place_b3(app, C):
    """(stop point, heading deg, approach point): the stop with the most clearance (board, slot, tall structure) from which the left
    shoulder is within REACH of the button, the button 30-120 deg to the left, facing the approach; the approach point APPROACH m back
    on that heading has MIN_CLEAR and is off obstacles."""
    best, bp = -np.inf, None
    for x in np.arange(5.20, 5.85, 0.01):
        for y in np.arange(1.60, B3_SLOT_Y - B3_CLEAR + 1e-9, 0.01):
            p = (float(x), float(y))
            dist_board = _seg_d(p, *B3_BOARD)
            c = float(RV.clear_at(app, C, *p))
            if dist_board < B3_CLEAR or c < RV.MIN_CLEAR or RV.on_obstacle(app, *p):      # slot: y range above
                continue
            for hd in np.arange(-20.0, 40.1, 2.0):
                h = math.radians(hd)
                d, brg, allow = b3_reach(p, h)
                if d > allow or not 30.0 <= brg <= 120.0:
                    continue
                a = None
                for L in np.arange(APPROACH, 1.21, 0.05):           # the nearest approach point that is clear and off the ramps' faces
                    q = (p[0] - L * math.cos(h), p[1] - L * math.sin(h))
                    if RV.point_ok(app, C, *q):
                        a = q
                        break
                if a is None:
                    continue
                ca = float(RV.clear_at(app, C, *a))
                v = min(c, dist_board, B3_SLOT_Y - p[1]) + 0.1 * min(ca, 0.6) - 0.002 * abs(hd - 15.0)
                if v > best:
                    best, bp = v, (p, hd, a)
    if bp is None:
        raise SystemExit("button 3: no stop point meets the reach and clearance rules")
    p, hd, a = bp
    return [round(p[0], 3), round(p[1], 3)], float(hd), [round(a[0], 3), round(a[1], 3)]


def free_dist(app, M, x, y, th):
    for r in np.arange(0.05, RAY + 1e-9, 0.02):
        i, j = app.cell(x + r * math.cos(th), y + r * math.sin(th))
        if M[i, j]:
            return float(r)
    return RAY


def score(app, C, pts, k):
    p = pts[k]
    legs = [RV.leg_clear(app, C, pts[k - 1], p)] + ([RV.leg_clear(app, C, p, pts[k + 1])] if k + 1 < len(pts) else [])
    return min([RV.clear_at(app, C, *p)] + legs) + 0.3 * float(RV.clear_at(app, C, *p))


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    app = Apparatus("ours")                                   # the old route (route.json): metadata, beams, door
    C, M = RV.clearance(app)
    pts = [list(app.spawn[:2])] + [[s[1], s[2]] for s in SEED]
    ref = RV.beam_legs(app, pts)
    print("seed crossings:", [(k, b, round(a), round(e, 2)) for k, b, a, e in ref])
    old = [list(app.spawn[:2])] + [[w["x"], w["y"]] for w in app.waypoints]
    print("old crossings: ", [(k, b, round(a), round(e, 2)) for k, b, a, e in RV.beam_legs(app, old)])
    seed = [list(p) for p in pts]
    # groups optimised jointly (indices into pts: spawn = 0, SEED[i] = i + 1); the two waypoints either side of a 4x4 move together so
    # the crossing stays square; the way back over the front 4x4 reuses the way in (TIE)
    groups = [[3, 4], [8, 9], [2], [11], [12], [15], [17], [18], [19]]
    TIE = {6: 4, 7: 3}
    def apply(P):
        for d_, s_ in TIE.items():
            P[d_] = list(P[s_])
        return P
    pts = apply(pts)
    K3 = 1 + [s_[0] for s_ in SEED].index("button 3")
    pts[K3], H3, pts[K3 - 1] = place_b3(app, C)               # button 3: stop point, heading and approach point (user 2026-12-01)
    ref = RV.beam_legs(app, pts)
    for _ in range(2):
        for G in groups:
            cands = []
            touched = sorted(set(G) | {d_ for d_, s_ in TIE.items() if s_ in G})
            for k in G:
                cs = []
                mine = [k] + [d_ for d_, s_ in TIE.items() if s_ == k]
                fixed_nb = [pts[i] for m_ in mine for i in (m_ - 1,) if i >= 1 and isinstance(SEED[i - 1][3], tuple) and i not in touched]
                for dx in np.arange(-SEARCH, SEARCH + 1e-9, STEP):
                    for dy in np.arange(-SEARCH, SEARCH + 1e-9, STEP):
                        q = [seed[k][0] + dx, seed[k][1] + dy]
                        if RV.point_ok(app, C, *q, min_clear=0.0) and all(math.dist(q, f) >= MIN_SEP for f in fixed_nb):
                            cs.append((float(RV.clear_at(app, C, *q)) - 0.1 * math.hypot(dx, dy), q))
                cs.sort(key=lambda c: -c[0])
                cands.append([c[1] for c in cs[:200]])
            best, bq = -np.inf, [pts[k] for k in G]
            for combo in itertools.product(*cands):
                P = [list(p) for p in pts]
                for k, q in zip(G, combo):
                    P[k] = q
                P = apply(P)
                near = {i for t in touched for i in (t - 1, t) if 0 <= i < len(P) - 1}        # legs touching a moved point
                if any(math.dist(P[i], P[i + 1]) < MIN_SEP for i in near if i >= 1 and isinstance(SEED[i - 1][3], tuple)):
                    continue
                if not RV.beams_ok(app, P, ref, legs=near):
                    continue
                bl = [b_ for b_ in RV.beam_legs(app, P) if b_[0] in near]
                if bl and min(a_ for _, _, a_, _ in bl) < OPT_ANG:
                    continue
                legs = [RV.leg_clear(app, C, P[i - 1], P[i]) for i in touched] + [RV.leg_clear(app, C, P[i], P[i + 1]) for i in touched if i + 1 < len(P)]
                pc = [float(RV.clear_at(app, C, *P[i])) for i in G]
                v = min(pc + legs) + 0.3 * min(pc) - 0.1 * sum(math.dist(P[i], seed[i]) for i in G) + ANG_W * (min(a_ for _, _, a_, _ in bl) if bl else 90)
                if v > best:
                    best, bq = v, list(combo)
            for k, q in zip(G, bq):
                pts[k] = [round(q[0], 3), round(q[1], 3)]
            pts = apply(pts)
    wps = []
    for k, s in enumerate(SEED, start=1):
        x, y = pts[k]
        nxt = pts[k + 1] if k + 1 < len(pts) else None
        if isinstance(s[3], tuple):
            extra = {}
            if s[3][1] == "approach":                         # button 3: face the approach direction, button to the left
                h = H3
                d, brg, allow = b3_reach((x, y), math.radians(h))
                extra = dict(button_xyz=list(B3_BUTTON), reach=dict(shoulder_to_button_m=round(d, 3), allowed_m=round(allow, 3),
                             arm_m=ARM, button_bearing_deg=round(brg, 1), board_m=round(_seg_d((x, y), *B3_BOARD), 3),
                             slot_m=round(B3_SLOT_Y - y, 3), clearance_m=round(float(RV.clear_at(app, C, x, y)), 3)))
                print("button 3 stop (%.3f, %.3f) heading %.1f: left shoulder %.2f m from the button (allowed %.2f of a %.2f m arm), button %.0f deg "
                      "to the left, board %.2f m, slot %.2f m, clearance %.2f m" % (x, y, h, d, allow, ARM, brg, extra["reach"]["board_m"],
                      extra["reach"]["slot_m"], extra["reach"]["clearance_m"]))
            else:
                h = float(s[3][1])
            wps.append(dict(name=s[0], x=x, y=y, heading_deg=h, hold_s=1.0, section=s[4], kind="station", fixed=True, **extra))
            if nxt is None:
                continue
            hn = math.degrees(math.atan2(nxt[1] - y, nxt[0] - x))
            ccw = (hn - h) % 360.0
            cw = ccw - 360.0
            sweep = {}
            for name, d in (("left (counter-clockwise)", ccw), ("right (clockwise)", cw)):
                # the sweep past its first 10 deg (both sides start facing the button): least and mean free distance
                ths = [math.radians(h + math.copysign(a, d)) for a in np.arange(10.0, abs(d) + 1e-9, 5.0)]
                fd = [free_dist(app, M, x, y, th) for th in ths]
                sweep[name] = (min(fd), d, float(np.mean(fd)))
            # the shorter turn unless the longer one keeps at least LONG_GAIN m more least free distance (then it is the clean side);
            # a 180 deg turn (both equal) goes by the mean free distance
            short, long_ = sorted(sweep, key=lambda n: abs(sweep[n][1]))
            if abs(abs(sweep[short][1]) - abs(sweep[long_][1])) < 1.0:
                side = max(sweep, key=lambda n: (round(sweep[n][0], 2), round(sweep[n][2], 2)))
            else:
                side = long_ if sweep[long_][0] >= sweep[short][0] + LONG_GAIN else short
            d = sweep[side][1]
            n = max(1, int(math.ceil(abs(d) / TURN_STEP - 1e-9)))
            for i in range(1, n + 1):
                hh = (h + d * i / n + 180.0) % 360.0 - 180.0
                wps.append(dict(name="%s, turn %s %d/%d" % (s[0], side.split()[0], i, n), x=x, y=y, heading_deg=round(hh, 1), hold_s=TURN_HOLD,
                                heading_tol_deg=TURN_TOL, section=s[4], kind="turn", fixed=True,
                                turn=dict(side=side, total_deg=round(d, 1), free_m={k_: [round(v[0], 2), round(v[2], 2)] for k_, v in sweep.items()})))
            print("%s: turn %s %.0f deg (least / mean free distance over each sweep: %s)" % (s[0], side, d, {k_: (round(v[0], 2), round(v[2], 2), round(v[1])) for k_, v in sweep.items()}))
        else:
            h = math.degrees(math.atan2(nxt[1] - y, nxt[0] - x)) if nxt else 0.0
            wps.append(dict(name=s[0], x=x, y=y, heading_deg=round(h, 1), hold_s=0.0, section=s[4], kind="pass", moved=s[3] == "opt",
                            fixed=bool(RV.clear_at(app, C, x, y) < RV.MIN_CLEAR)))     # fixed: not varied (under MIN_CLEAR at its base)
    route = {k: v for k, v in app.route.items() if k != "waypoints"}
    route["name"] = "ours_mobility_v2"
    route["source"] = ("route_v2 (user, 2026-12-01: middle of the passages with most clearance to walls and tall posts, in-place turns at the "
                       "buttons towards the clean side; waypoint 6 away from the leaning brace at the post). Built by eval/tools/build_route_v2.py "
                       "from route.json; rules in docs/EVAL.md 'Route v2 of our apparatus'.")
    route["vary"] = dict(xy_m=RV.VARY_XY, heading_deg=RV.VARY_DEG, min_clear_m=RV.MIN_CLEAR, salt=RV.SALT,
                         rule="APP_VARY=1: pass-through waypoints (kind pass, not fixed) shifted perpendicular to the path, seeded by the trial seed")
    route["waypoints"] = wps
    p2 = [list(app.spawn[:2])] + [[w["x"], w["y"]] for w in wps]
    print("v2 crossings:  ", [(k, b, round(a), round(e, 2)) for k, b, a, e in RV.beam_legs(app, p2)])
    print("%-34s %7s %7s  %s" % ("waypoint", "x", "y", "clearance / leg-in clearance / beam gap"))
    for k, w in enumerate(wps):
        print("%2d %-31s %7.3f %7.3f  %.2f / %.2f / %.2f %s" % (k, w["name"][:31], w["x"], w["y"], RV.clear_at(app, C, w["x"], w["y"]),
              RV.leg_clear(app, C, p2[k], p2[k + 1]), RV.beam_gap(app, w["x"], w["y"]), w["kind"]))
    L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p2[:-1], p2[1:]))
    print("length %.1f m (old %.1f m), %d waypoints" % (L, sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(old[:-1], old[1:])), len(wps)))
    out = out or str(app.dir / "route_v2.json")
    json.dump(route, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
