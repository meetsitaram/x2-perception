"""Apparatus goal tiles for ACP fine-tuning (2026-12-03; user: "build a new tile for the apparatus - one ours and one the original NIST
one - add several routes along the apparatus, not just the one single path"). Two families:

  ext_app_ours   the user's apparatus (eval/data/apparatus/ours -> terrain-park apparatus/ours/eval)
  ext_app_nist   the organisers' (NIST) CAD as the eval builds it (eval/data/apparatus/ours_v2). NOT REDISTRIBUTABLE: this script
                 reads it from the git-ignored eval/data and writes only to git-ignored eval/out/app_tiles (then the shared FS);
                 nothing derived from the CAD (rasters, boxes, route coordinates, pictures) may be committed or go to terrain-park.

Geometry: exactly the eval's solid build (eval/solid_course.ensure: walkable physics height field + solid boxes from the CAD solids
and the wall file; no fitted spike boxes), pooled to the training raster's 4 cm grid, with the import_extended_v5 last-resort cell
boxes for any 4 cm face left outside a solid. Scan raster = max(physics raster, box tops) (what a ray down sees).

Routes (several kinds, every one checked; see docs/findings/APPARATUS_TILES_20261203.md):
  tour      station tours in any order (skip, revisit, reverse), straight legs on a random roadmap (left / right lanes)
  curved    the same with the roadmap path smoothed into arcs / S-bends, resampled every 0.3-0.5 m
  turns     turn drills: one or two stations, 3-6 in-place turns of 90 / 135 / 180 deg left and right
  stairs    up the flight, landing turns, back down; mixed with door / gate / 4x4s / ramps
  opening   entry / exit through the door and the open gate in the four combinations, straight, angled or curved
  pad       synthetic gamepad stick sequences (deploy/acp/acp_deploy/node.py PadGoal: walk along a bearing that the turn stick
            changes, stop-and-turn in place) integrated as a unicycle; waypoints every 0.4 m along the driven path
Held out (never training): the eval's fixed routes (ours route.json, ours route_v2.json, ours_v2 route.json) and their APP_VARY / pad
draws. A training route is refused if it contains three official stations in the official order, or if more than 85 % of it (over 5 m) lies
within 0.20 m of an official route (doorway, flight and 4x4 gaps are shared corridors).

    python eval/tools/build_app_tiles.py OUT_DIR SRC_DIR     (SRC_DIR: v5zb goal tiles + rasters + data cfg; CPU, minutes)
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EVAL = HERE.parent
sys.path.insert(0, str(EVAL))
from apparatus import Apparatus  # noqa: E402
import route_v2 as RV  # noqa: E402
import solid_course as SC  # noqa: E402
import check_routes as CR  # noqa: E402
sys.path.insert(0, str(EVAL.parent / "models" / "acp" / "code" / "tools"))
import audit_solid as AS  # noqa: E402
WALL_SLOTS = 512          # the run's wall slots per tile
SP = SC.SP

FAMS = [("ext_app_ours", "ours", "route_v2.json", ["route.json", "route_v2.json"]),
        ("ext_app_nist", "ours_v2", "route.json", ["route.json"])]
PASS_CLEAR, LEG_CLEAR, TURN_CLEAR, STATION_CLEAR = 0.30, 0.25, 0.35, 0.15
UTURN_CLEAR = (0.30, 0.45)   # m: U-turn spots at the rail: centre 0.30-0.45 m from tall structure (turning footprint radius about 0.25-0.28 m)     # m to tall structure (route_v2 tall mask): waypoints, legs, turn spots
FLAT_STEP = 0.20                                          # m: largest raster step on a non-stair leg (4x4 crossings excluded); the eval's own
#                                                           route steps 0.16-0.19 m ramp-cell edges (check_routes MAX_STEP 0.25)
PAD_MIN_M = 4.0                                          # m: least walking in a gamepad route (rail U-turn routes exempt)
BEAM_OFF = 0.15                                           # m: a leg that does not cross a 4x4 stays this far from its side
TURN_SUB = 67.5                                           # deg: largest heading change per turn waypoint (90 -> 2, 135 -> 2, 180 -> 3)
V_MAX = 0.8
DECK = (0.0, 0.0, 10.97)     # deck x0, y0, x1 (m); y1 per apparatus. The deck is entered and left only through the open start gate
WHY = ""
RNG = np.random.default_rng(20261203)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class Course:
    def __init__(self, name, route_file, heldout_files):
        os.environ["APP_ROUTE"] = route_file
        self.app = app = Apparatus(name)
        self.C, self.M = RV.clearance(app)
        self.official = []
        for f in heldout_files:
            r = json.load(open(app.dir / f))
            self.official.append(dict(file=f, path=np.array([r["spawn"][:2]] + [[w["x"], w["y"]] for w in r["waypoints"]], float),
                                      stations=[(w["x"], w["y"]) for w in r["waypoints"] if (w.get("kind") == "station" or (w.get("hold_s", 0) >= 1.0 and w.get("kind") is None))]))
        self.beams = [(np.array(b["a"], float), np.array(b["b"], float)) for b in app.route.get("beams", [])]
        z = app.route.get("zones") or []
        self.stair = next(q["rect"] for q in z if q["cls"] == "stair")
        self.wedge = next(q["rect"] for q in z if q["cls"] == "wedge")
        self.door = app.route["door"]
        gy, gx = np.gradient(app.grid, app.res)
        self.slope = np.hypot(gx, gy)
        self.deck_y1 = 2.44 if name == "ours_v2" else 2.35     # deck y extent (eval/data/apparatus/*/README.md)
        self._treads()
        self._openings()

    # ---------- geometry probes
    def clear(self, x, y):
        return RV.clear_at(self.app, self.C, np.asarray(x), np.asarray(y))

    def h(self, x, y):
        return self.app.height(np.asarray(x), np.asarray(y))

    def beam_dist(self, P):
        d = np.full(len(P), np.inf)
        for a, b in self.beams:
            t = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            d = np.minimum(d, np.linalg.norm(a + t[:, None] * (b - a) - P, axis=1) - RV.BEAM_HALF)
        return d

    def in_stair(self, x, y, m=0.0):
        r = self.stair
        return (r[0] - m <= x <= r[2] + m) and (r[1] - m <= y <= r[3] + m)

    def surface(self, x, y):
        z = float(self.h(x, y))
        if z >= 0.7:
            return "landing"
        if self.in_stair(x, y):
            return "stairs"
        i, j = self.app.cell(x, y)
        r = self.wedge
        if r[0] <= x <= r[2] and r[1] <= y <= r[3] and (z > 0.02 or self.slope[i, j] > 0.08):
            return "ramp"
        if x < 0.0:
            return "outside"
        if x < self.door["plane_x"]:
            return "start_area"
        return "flat"

    def _treads(self):
        """tread centres of the flight along its centre line (runs of constant height inside the stair zone)"""
        r = self.stair
        yc = 0.5 * (r[1] + r[3])
        xs = np.arange(r[0] - 0.3, r[2] + 0.5, 0.01)
        hs = np.array([float(self.app.height_patch(x, yc, 0.04)) for x in xs])
        runs, s = [], 0
        for k in range(1, len(xs) + 1):
            if k == len(xs) or abs(hs[k] - hs[s]) > 0.03:
                runs.append((xs[s], xs[k - 1], float(np.median(hs[s:k])))); s = k
        self.treads = [(0.5 * (a + b), z, b - a) for a, b, z in runs if 0.05 < z < 0.9 and b - a >= 0.15]
        lo = [rr for rr in runs if rr[2] < 0.05]
        hi = [rr for rr in runs if rr[2] >= 0.9]
        self.stair_y = yc
        self.stair_foot_x = (lo[-1][1] - 0.35) if lo else r[0] - 0.3   # 0.35 m before the first riser
        self.stair_top_x = (hi[0][0] + 0.40) if hi else r[2] + 0.4     # 0.40 m onto the landing
        x_land = hi[0][0] if hi else r[2]
        best = None
        for xx in np.arange(x_land + 0.30, x_land + 0.85, 0.02):          # rest place: clear of the top edge and the rails
            for yy in np.arange(r[1] + 0.25, r[3] - 0.24, 0.02):
                c = float(self.clear(xx, yy)) - 0.3 * abs(yy - yc)
                if best is None or c > best[0]:
                    best = (c, xx, yy)
        self.stair_top_x, self.top_y = float(best[1]), float(best[2])
        self.tread_depth = [round(t[2], 3) for t in self.treads]

    def _openings(self):
        """door: the clear band in the door plane; gate: the clear band in the start-end plane x = 0"""
        def band(x, y0, y1):
            ys = np.arange(y0, y1, 0.01)
            c = np.array([float(self.clear(x, y)) for y in ys])
            ok = c >= PASS_CLEAR
            if not ok.any():
                return None
            # widest run
            best, s = None, None
            for k in range(len(ys) + 1):
                if k < len(ys) and ok[k]:
                    s = k if s is None else s
                elif s is not None:
                    if best is None or k - s > best[1] - best[0]:
                        best = (s, k)
                    s = None
            return (float(ys[best[0]]), float(ys[best[1] - 1]), float(c[best[0]:best[1]].max()))
        px = self.door["plane_x"]
        self.door_band = band(px, -0.2, 2.6)
        self.gate_band = band(0.0, -0.2, 2.6)
        self.door_x, self.gate_x = px, 0.0

    # ---------- legs and points
    def deck(self, x, y):
        return (0.0 <= x) & (x <= DECK[2]) & (DECK[1] <= y) & (y <= self.deck_y1)

    def point_ok(self, x, y, turn=False, clear_min=None):
        if not self.app.inside(x, y, 0.3):
            return False
        if x > -0.05 and not self.deck(x, y):          # off the deck only at the gate end (outside the start gate)
            return False
        if self.in_stair(x, y):
            return False                              # stair waypoints only at tread centres (tread_point)
        c = float(self.clear(x, y))
        return c >= (clear_min if clear_min is not None else TURN_CLEAR if turn else PASS_CLEAR) and not RV.on_obstacle(self.app, x, y) and RV.beam_gap(self.app, x, y) >= RV.DISC

    def leg_ok(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return True
        n = max(2, int(L / 0.02) + 1)
        t = np.linspace(0, 1, n)[:, None]
        P = a + t * (b - a)
        global WHY
        lc = max(STATION_CLEAR, min(LEG_CLEAR, float(self.clear(*a)), float(self.clear(*b))))   # a leg may end at a button by a rail
        r_ = self.stair
        if ((P[:, 0] >= r_[0]) & (P[:, 0] <= r_[2]) & (P[:, 1] >= r_[1]) & (P[:, 1] <= r_[3])).any():
            lc = min(lc, STATION_CLEAR)
        cross = [c for c in RV.beam_legs(self.app, [a, b])]
        if cross:                                     # a 4x4 crossing leg: the waypoints carry the wall clearance; the line needs
            lc = min(lc, BEAM_PT_CLEAR)               # the body half-width only (check_routes' body corridor is the decider)
        if float(self.clear(P[:, 0], P[:, 1]).min()) < lc - 1e-9:
            WHY = "clear %.2f" % float(self.clear(P[:, 0], P[:, 1]).min()); return False
        ins = self.deck(P[:, 0], P[:, 1])
        if (ins[1:] != ins[:-1]).any():                # crosses the deck edge: only in the start gate's clear band, at x = 0
            k = np.nonzero(ins[1:] != ins[:-1])[0]
            g = self.gate_band
            if g is None or np.abs(P[k, 0]).max() > 0.06 or P[k, 1].min() < g[0] or P[k, 1].max() > g[1]:
                WHY = "deck edge"; return False
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        r = self.stair
        on_st = (P[:, 0] >= r[0] - 0.05) & (P[:, 0] <= r[2] + 0.05) & (P[:, 1] >= r[1] - 0.05) & (P[:, 1] <= r[3] + 0.05)
        bd = self.beam_dist(P)
        if cross:
            if any(ang < RV.BEAM_ANG or e < RV.BEAM_END for _, _, ang, e in cross):
                WHY = "beam angle/end"; return False
        elif bd.min() < BEAM_OFF:
            WHY = "beam side %.2f" % bd.min(); return False
        near_beam = bd < 0.14
        worst = 0.0
        for off in (0.0, -CR.FOOT_OFF, CR.FOOT_OFF):
            hh = self.h(P[:, 0] + nrm[0] * off, P[:, 1] + nrm[1] * off)
            d = np.abs(np.diff(hh))
            m = ~(near_beam[1:] | near_beam[:-1])
            if on_st.any():
                st = on_st[1:] | on_st[:-1]
                if d[st].max(initial=0) > CR.MAX_STEP:
                    WHY = "stair step"; return False
                m &= ~st
            worst = max(worst, float(d[m].max(initial=0)))
        if worst > FLAT_STEP:
            k_ = None
            WHY = "step %.3f" % worst; return False
        if on_st.any():                               # a flight is climbed square: within 12 deg of its axis, inside its width
            if abs(u[1]) > math.sin(math.radians(12)):
                WHY = "stair angle"; return False
            if P[on_st, 1].min() < r[1] + 0.12 or P[on_st, 1].max() > r[3] - 0.12:
                WHY = "stair edge"; return False
        return True

    def path_ok(self, pts):
        return all(self.leg_ok(p, q) for p, q in zip(pts[:-1], pts[1:]))


# ---------------- roadmap
BEAM_PT_CLEAR = 0.20      # m: 4x4 crossing waypoints (before / after a beam) to tall structure; passes only, no turn there
BEAM_PTS = set()          # (x, y) rounded: the crossing waypoints, admitted at BEAM_PT_CLEAR by final_check


def beam_pt_ok(cs, z):
    return (cs.deck(*z) and float(cs.clear(*z)) >= BEAM_PT_CLEAR and not RV.on_obstacle(cs.app, *z) and RV.beam_gap(cs.app, *z) >= RV.DISC
            and not cs.in_stair(z[0], z[1], 0.1))


class Roadmap:
    def __init__(self, cs: Course, n=520, rmax=1.7):
        self.cs = cs
        app = cs.app
        P = []
        for o in cs.official:
            for p in o["path"]:
                if cs.point_ok(*p):
                    P.append(tuple(p))
        x_lo, x_hi = app.x0 + 0.4, app.x0 + (app.nx - 1) * app.res - 0.4
        y_lo, y_hi = app.y0 + 0.4, app.y0 + (app.ny - 1) * app.res - 0.4
        tries = 0
        while len(P) < n and tries < 60000:
            tries += 1
            x, y = RNG.uniform(x_lo, x_hi), RNG.uniform(y_lo, y_hi)
            if x < -1.6 or x > 11.2 or ((y < -0.05 or y > 2.5) and x > 0.0):   # exterior only at the gate end (x < 0)
                continue
            if cs.point_ok(x, y) and all((x - a) ** 2 + (y - b) ** 2 > 0.30 ** 2 for a, b in P[-400:]):
                P.append((x, y))
        # stairs: foot and top on the flight's line and +-0.12 m beside it
        self.stair_pairs = []
        for dy in (0.0, -0.12, 0.12):
            f, t = (cs.stair_foot_x, cs.stair_y + dy), (cs.stair_top_x, cs.top_y + dy)
            if cs.point_ok(*f) and cs.point_ok(*t) and cs.leg_ok(f, t):
                P += [f, t]; self.stair_pairs.append((len(P) - 2, len(P) - 1))
        # 4x4 crossings (2026-12-03 b): a waypoint before and after each beam. The waypoints need wall clearance BEAM_PT_CLEAR (the
        # robot's half-width; the official route stops 0.2-0.3 m from the same walls), not the whole leg (check_routes' 0.25 m body
        # corridor decides the leg). Crossing points along the beam's free middle, square and at +-15 / +-25 deg off square, the
        # two waypoints 0.25-0.60 m either side, both directions.
        self.beam_pairs, self.beam_info = [], []        # beam_info: (beam index, |degrees off square|) per pair
        for bi, (a, b) in enumerate(cs.beams):
            L = float(np.linalg.norm(b - a)); u = (b - a) / L
            got = []
            for t in np.linspace(0.0, 1.0, 21):
                if min(t, 1 - t) * L < RV.BEAM_END + 0.03:
                    continue
                c = a + t * (b - a)
                for off_ang in (0.0, 10.0, -10.0, 18.0, -18.0, 27.0, -27.0):
                    th = math.atan2(u[1], u[0]) + math.radians(90.0 + off_ang)
                    d = np.array([math.cos(th), math.sin(th)])
                    for d1 in (0.28, 0.35, 0.45, 0.60, 0.80):
                        for d2 in (0.28, 0.35, 0.45, 0.60, 0.80):
                            p, q = tuple(c - d1 * d), tuple(c + d2 * d)
                            if not (beam_pt_ok(cs, p) and beam_pt_ok(cs, q) and cs.leg_ok(p, q)):
                                continue
                            if all(np.hypot(p[0] - e[0], p[1] - e[1]) + np.hypot(q[0] - f[0], q[1] - f[1]) > 0.16 for e, f, _ in got):
                                got.append((p, q, abs(off_ang)))
            RNG.shuffle(got)
            pick = []
            for oa in (0.0, 10.0, 18.0, 27.0):         # up to 5 pairs per angle class, so square and angled crossings both exist
                pick += [g for g in got if g[2] == oa][:5]
            for p, q, oa in pick:
                P += [p, q]; self.beam_pairs.append((len(P) - 2, len(P) - 1)); self.beam_info.append((bi, oa))
                BEAM_PTS.add((round(p[0], 4), round(p[1], 4))); BEAM_PTS.add((round(q[0], 4), round(q[1], 4)))
        self.P = np.array(P)
        N = len(P)
        self.adj = [[] for _ in range(N)]
        for i in range(N):
            d = np.linalg.norm(self.P - self.P[i], axis=1)
            for j in np.nonzero((d < rmax) & (np.arange(N) > i))[0]:
                if cs.leg_ok(self.P[i], self.P[j]):
                    self.adj[i].append((j, float(d[j]))); self.adj[j].append((i, float(d[j])))
        for i, j in self.stair_pairs:
            L = float(np.linalg.norm(self.P[i] - self.P[j]))
            self.adj[i].append((j, L)); self.adj[j].append((i, L))
        self.is_stair_edge = {(i, j) for i, j in self.stair_pairs} | {(j, i) for i, j in self.stair_pairs}

    def nearest(self, p):
        d = np.linalg.norm(self.P - np.asarray(p), axis=1)
        for k in np.argsort(d)[:12]:
            if self.cs.leg_ok(p, self.P[k]):
                return int(k)
        return None

    def path(self, a, b, jitter=0.35, avoid_stairs=False):
        """roadmap path between points a and b (random weight jitter: different lanes on different calls)"""
        ia, ib = self.nearest(a), self.nearest(b)
        if ia is None or ib is None:
            return None
        w = {}
        dist, prev, pq = {ia: 0.0}, {}, [(0.0, ia)]
        while pq:
            d, i = heapq.heappop(pq)
            if i == ib:
                break
            if d > dist.get(i, np.inf):
                continue
            for j, L in self.adj[i]:
                if avoid_stairs and (i, j) in self.is_stair_edge:
                    continue
                k = (min(i, j), max(i, j))
                if k not in w:
                    w[k] = 1.0 + RNG.uniform(0, jitter)
                nd = d + L * w[k]
                if nd < dist.get(j, np.inf):
                    dist[j], prev[j] = nd, i
                    heapq.heappush(pq, (nd, j))
        if ib not in dist:
            return None
        seq = [ib]
        while seq[-1] != ia:
            seq.append(prev[seq[-1]])
        return [tuple(a)] + [tuple(self.P[k]) for k in seq[::-1]] + [tuple(b)]


def shortcut(cs, pts):
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not cs.leg_ok(pts[i], pts[j]):
            j -= 1
        out.append(pts[j]); i = j
    return out


def smooth(cs, pts, spacing=0.4):
    """Chaikin-smoothed polyline resampled every `spacing` m; stair legs kept straight. None if any point or leg fails."""
    P = np.array(pts, float)
    for _ in range(3):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            if cs.in_stair(*(0.5 * (a + b))) or np.linalg.norm(b - a) > 2.5:
                Q += [b]; continue
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1]); P = np.array(Q)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0, seg[-1], spacing)
    out = [tuple(P[0])]
    for v in s[1:]:
        k = min(np.searchsorted(seg, v) - 1, len(P) - 2)
        t = (v - seg[k]) / max(seg[k + 1] - seg[k], 1e-9)
        q = P[k] + t * (P[k + 1] - P[k])
        if cs.in_stair(*q):
            continue
        out.append(tuple(q))
    if np.linalg.norm(np.subtract(out[-1], P[-1])) > 0.15:
        out.append(tuple(P[-1]))
    else:
        out[-1] = tuple(P[-1])
    return out


# ---------------- route assembly
class Route:
    def __init__(self, cs, kind, start, yaw):
        self.cs, self.kind = cs, kind
        self.spawn = (float(start[0]), float(start[1]), float(yaw))
        self.wps = []            # dicts: x, y, heading_deg, station, kind (pass/station/turn), surface
        self.turns = []          # (total deg, surface)
        self.tags = set()
        self.ok = True

    def here(self):
        return (self.wps[-1]["x"], self.wps[-1]["y"]) if self.wps else self.spawn[:2]

    def heading(self):
        return self.wps[-1]["heading_deg"] if self.wps else self.spawn[2]

    def add_pass(self, p, kind="pass"):
        a = self.here()
        if np.hypot(p[0] - a[0], p[1] - a[1]) < 0.05:
            return
        hd = math.degrees(math.atan2(p[1] - a[1], p[0] - a[0]))
        self.wps.append(dict(x=float(p[0]), y=float(p[1]), heading_deg=hd, station=0, kind=kind, surface=self.cs.surface(*p)))

    def travel(self, pts):
        """pts from the current point (first element = here); stair legs get their tread-centre waypoint"""
        for p, q in zip(pts[:-1], pts[1:]):
            if self.cs.in_stair(*(0.5 * (np.asarray(p) + np.asarray(q)))) or (abs(q[0] - p[0]) > 0.8 and
                                                                             (self.cs.stair_foot_x - 0.05 <= min(p[0], q[0])) and max(p[0], q[0]) >= self.cs.stair_top_x - 0.05):
                up = q[0] > p[0]
                self.tags.add("stairs_up" if up else "stairs_down")
            self.add_pass(q)

    def station(self, heading_deg, turns=(), turn_clear=None):
        """make the last waypoint a station facing heading_deg, then in-place turns (list of signed degrees)"""
        if not self.wps:                               # a station at the spawn
            x, y = self.spawn[:2]
            self.wps.append(dict(x=float(x), y=float(y), heading_deg=self.spawn[2], station=0, kind="pass", surface=self.cs.surface(x, y)))
        w = self.wps[-1]
        w.update(station=1, kind="station", heading_deg=float(heading_deg))
        w["turn_clear"] = TURN_CLEAR if turn_clear is None else turn_clear
        if float(self.cs.clear(w["x"], w["y"])) < w["turn_clear"] - 1e-9 or w["surface"] == "stairs":
            turns = ()                                 # no room to turn (a button by the rail) or on a flight: hold the heading only
        hd = float(heading_deg)
        for tdeg in turns:
            self.turns.append((tdeg, w["surface"] + ("|uturn" if abs(tdeg) >= 150 and turn_clear is not None else "")))
            n = int(math.ceil(abs(tdeg) / TURN_SUB - 1e-9))
            for k in range(n):
                hd = wrap(hd + tdeg / n)
                self.wps.append(dict(x=w["x"], y=w["y"], heading_deg=hd, station=1, kind="turn", surface=w["surface"]))

    def pts(self):
        return [self.spawn[:2]] + [(w["x"], w["y"]) for w in self.wps]

    def length(self):
        P = np.array(self.pts())
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


HEAD_CHOICES = {"along": 0.0, "against": 180.0, "left": 90.0, "right": -90.0, "diag+": 45.0, "diag-": -45.0, "back_diag+": 135.0, "back_diag-": -135.0}
TURN_CHOICES = [90.0, -90.0, 135.0, -135.0, 180.0, -180.0]


def stations_of(cs, rm, n=26):
    """station spots: the official stops (held-out route points used as spots only) plus random turn-safe spots in every section"""
    S = []
    for o in cs.official:
        for x, y in o["stations"]:
            if float(cs.clear(x, y)) >= STATION_CLEAR and not RV.on_obstacle(cs.app, x, y) and RV.beam_gap(cs.app, x, y) >= RV.DISC and all(np.hypot(x - a, y - b) > 0.25 for a, b, _ in S):
                S.append((x, y, cs.surface(x, y)))
    want = {"outside": 3, "start_area": 4, "flat": 7, "ramp": 5, "landing": 3}
    have = {k: sum(1 for s in S if s[2] == k) for k in want}
    for k in RNG.permutation(len(rm.P)):
        x, y = rm.P[k]
        sf = cs.surface(x, y)
        if sf in want and have[sf] < want[sf] and cs.point_ok(x, y, turn=True) and all(np.hypot(x - a, y - b) > 0.6 for a, b, _ in S):
            S.append((float(x), float(y), sf)); have[sf] += 1
    return S


def pick_turns(rng, k):
    return [float(rng.choice(TURN_CHOICES)) for _ in range(k)]


def go(r, rm, target, curved=False, avoid_stairs=False):
    p = rm.path(r.here(), target, avoid_stairs=avoid_stairs)
    if p is None:
        r.ok = False; return
    p = shortcut(r.cs, p)
    if curved:
        q = smooth(r.cs, p, spacing=float(RNG.uniform(0.3, 0.5)))
        if q is not None and r.cs.path_ok(q) and all(r.cs.point_ok(*x) for x in q[1:-1]):
            p = q; r.tags.add("curved")
    r.travel(p)


def random_heading(rng):
    k = str(rng.choice(list(HEAD_CHOICES)))
    return k, HEAD_CHOICES[k]


def tour(cs, rm, S, curved, turns_heavy=False):
    k = int(RNG.integers(2, 6)) if not turns_heavy else int(RNG.integers(1, 3))
    seq = [S[int(i)] for i in RNG.integers(0, len(S), k)]
    s0 = S[int(RNG.integers(0, len(S)))] if RNG.random() < 0.5 else tuple(rm.P[int(RNG.integers(0, len(rm.P)))]) + ("",)
    r = Route(cs, "turns" if turns_heavy else ("curved" if curved else "tour"), s0[:2], float(RNG.uniform(-180, 180)))
    for st in seq:
        go(r, rm, st[:2], curved)
        if not r.ok:
            return None
        _, hd = random_heading(RNG)
        nt = int(RNG.integers(3, 7)) if turns_heavy else (int(RNG.integers(0, 3)) if RNG.random() < 0.7 else 0)
        r.station(hd, pick_turns(RNG, nt))
    return r


def beam_route(cs, rm, S):
    """over the 4x4s: 1-3 crossings (both directions, square or 15-25 deg off), mostly entering from the start area or outside (so
    through the door, or the gate and the door), a station with turns at a turn-safe spot after a crossing (not on the crossing
    waypoint, which may be close to a wall), then on to a station anywhere"""
    if not rm.beam_pairs:
        return None
    pre = [x for x in S if x[2] in ("outside", "start_area")]
    s = pre[int(RNG.integers(0, len(pre)))] if (pre and RNG.random() < 0.6) else S[int(RNG.integers(0, len(S)))]
    r = Route(cs, "beams", s[:2], float(RNG.uniform(-180, 180)))
    beams_ = sorted({b for b, _ in rm.beam_info})
    for _ in range(int(RNG.integers(1, 4))):
        bi = beams_[int(RNG.integers(0, len(beams_)))]          # a beam, then an angle class, then a pair: spread over both
        cls = sorted({o for b, o in rm.beam_info if b == bi})
        oa = cls[int(RNG.integers(0, len(cls)))]
        ks = [k for k, (b, o) in enumerate(rm.beam_info) if b == bi and o == oa]
        i, j = rm.beam_pairs[ks[int(RNG.integers(0, len(ks)))]]
        if RNG.random() < 0.5:
            i, j = j, i
        go(r, rm, tuple(rm.P[i]), curved=RNG.random() < 0.3)
        if not r.ok or not cs.leg_ok(r.here(), tuple(rm.P[j])):
            return None
        r.add_pass(tuple(rm.P[j]))
        if RNG.random() < 0.5:                         # stop and turn at the nearest turn-safe station spot
            near = sorted(S, key=lambda z: np.hypot(z[0] - rm.P[j][0], z[1] - rm.P[j][1]))[:3]
            g = near[int(RNG.integers(0, len(near)))]
            go(r, rm, g[:2])
            if not r.ok:
                return None
            r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 3))))
    g = S[int(RNG.integers(0, len(S)))]
    go(r, rm, g[:2])
    r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
    return r if r.ok else None


def stairs_route(cs, rm, S, style):
    """style: 'updown' (foot -> landing -> foot), 'mixed' (opening / 4x4s / ramps around a climb), 'down_first' (start on the landing)"""
    land = [s for s in S if s[2] == "landing"] + [(cs.stair_top_x, cs.top_y, "landing")]
    foot = (cs.stair_foot_x, cs.stair_y)
    others = [s for s in S if s[2] in ("flat", "ramp", "start_area")]
    if not land:
        return None
    L = land[int(RNG.integers(0, len(land)))]
    curved = RNG.random() < 0.35
    if style == "down_first":
        r = Route(cs, "stairs", L[:2], 180.0)
        r.add_pass(L[:2]); r.station(float(RNG.choice([180.0, -90.0, 90.0])), pick_turns(RNG, int(RNG.integers(0, 3))))
        o = others[int(RNG.integers(0, len(others)))]
        go(r, rm, o[:2], curved)
        r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
        if RNG.random() < 0.6:
            go(r, rm, L[:2], curved)
            r.station(random_heading(RNG)[1], pick_turns(RNG, 1))
    else:
        s0 = others[int(RNG.integers(0, len(others)))] if style == "mixed" else (foot[0] - RNG.uniform(0.6, 1.8), cs.stair_y + RNG.uniform(-0.15, 0.25), "")
        if not cs.point_ok(*s0[:2]):
            s0 = foot + ("",)
        r = Route(cs, "stairs", s0[:2], 0.0)
        if style == "mixed":
            o = others[int(RNG.integers(0, len(others)))]
            go(r, rm, o[:2], curved); r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
        if RNG.random() < 0.5:                         # angled approach: a point off the flight's line first
            q = (foot[0] - RNG.uniform(0.5, 1.0), cs.stair_y + RNG.uniform(0.2, 0.6))
            if cs.point_ok(*q):
                go(r, rm, q)
        go(r, rm, L[:2], False)
        r.station(float(RNG.choice([90.0, 180.0, -90.0, 0.0, 135.0])), pick_turns(RNG, int(RNG.integers(1, 4))))
        o = others[int(RNG.integers(0, len(others)))]
        go(r, rm, o[:2], curved)
        r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
    return r if r.ok else None


def opening_route(cs, rm, S, combo, approach):
    """combo (entry, exit) in door/gate. Regions: outside (x < 0), start area (0 < x < door), course (x > door). Entry = the first
    opening crossed inward, exit = the last crossed outward."""
    db, gb = cs.door_band, cs.gate_band
    if (db is None and "door" in combo) or (gb is None and "gate" in combo):
        return None

    def through(which, inward):
        b, x = (db, cs.door_x) if which == "door" else (gb, cs.gate_x)
        m = 0.5 * (b[0] + b[1])
        for _ in range(300):                          # a point either side of the opening whose leg crosses its plane in the clear band
            pre = (x - RNG.uniform(0.35, 1.0), m + RNG.uniform(-0.7, 0.7))
            post = (x + RNG.uniform(0.35, 0.8), m + RNG.uniform(-0.5, 0.5))
            yc = pre[1] + (post[1] - pre[1]) * (x - pre[0]) / (post[0] - pre[0])
            if b[0] + 0.05 <= yc <= b[1] - 0.05 and cs.point_ok(*pre) and cs.point_ok(*post) and cs.leg_ok(pre, post):
                break
        else:
            return None
        if not inward:
            pre, post = post, pre
        ang = {"straight": 0.0, "angled": RNG.choice([-1, 1]) * RNG.uniform(20, 35), "curved": RNG.choice([-1, 1]) * RNG.uniform(25, 40)}[approach]
        d = 1.0 if inward else -1.0
        far = (pre[0] - d * 0.9 * math.cos(math.radians(ang)), pre[1] - 0.9 * math.sin(math.radians(ang)))
        return far, pre, post
    course = [s for s in S if s[2] in ("flat", "ramp", "landing")]
    sa = [s for s in S if s[2] == "start_area"]
    out = [s for s in S if s[2] == "outside"]
    ent, ex = combo
    if ent == "gate":
        s0 = out[int(RNG.integers(0, len(out)))] if out else None
    else:
        s0 = sa[int(RNG.integers(0, len(sa)))] if sa else None
    if s0 is None:
        return None
    r = Route(cs, "opening", s0[:2], float(RNG.uniform(-60, 60)))
    r.tags.add("in_%s_out_%s" % combo)
    legs = []
    if ent == "gate":
        legs.append(("gate", True))
        if RNG.random() < 0.7 or ex == "door":
            legs.append(("door", True))
    else:
        legs.append(("door", True))
    inside_course = any(w == "door" for w, _ in legs)
    if inside_course:
        legs.append(("course", None))
        legs.append(("door", False))
    if ex == "gate":
        legs.append(("gate", False))
    for which, inward in legs:
        if which == "course":
            for st in [course[int(i)] for i in RNG.integers(0, len(course), int(RNG.integers(1, 3)))]:
                go(r, rm, st[:2], approach == "curved")
                if not r.ok:
                    return None
                r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
            continue
        tr = through(which, inward)
        if tr is None:
            return None
        far, pre, post = tr
        if not (cs.point_ok(*pre) and cs.point_ok(*post)):
            return None
        if cs.point_ok(*far) and cs.leg_ok(far, pre):
            go(r, rm, far, approach == "curved")
            if approach == "curved":
                mid = (0.5 * (far[0] + pre[0]), 0.5 * (far[1] + pre[1]) + 0.12 * np.sign(far[1] - pre[1] + 1e-9))
                if cs.point_ok(*mid) and cs.leg_ok(r.here(), mid) and cs.leg_ok(mid, pre):
                    r.add_pass(mid); r.tags.add("curved")
            if cs.leg_ok(r.here(), pre):
                r.add_pass(pre)
            else:
                go(r, rm, pre)
        else:
            go(r, rm, pre)
        if not r.ok or not cs.leg_ok(r.here(), post):
            return None
        r.add_pass(post, "opening")
        if which == "gate" and not inward or (which == "door" and not inward and ex == "door"):
            r.station(random_heading(RNG)[1], pick_turns(RNG, int(RNG.integers(0, 2))))
    if r.wps and not r.wps[-1]["station"]:
        r.station(r.heading(), [])
    return r if r.ok else None


class Weave:
    """a human driver's steering wobble (user, 2026-12-03: "not like full turns"): a smooth heading offset that drifts to a new
    target of 5-10 deg either side every 1-3 s (never past 15 deg; 5-8 deg on a flight), first-order smoothed (tau 0.8 s), no jumps.
    step() -> the heading change of this 0.1 s step (rad). Seeded per route (weave_seed in the tile info)."""
    def __init__(self, seed):
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.v, self.t, self.timer = 0.0, 0.0, 0.0

    def step(self, on_stairs=False, dt=0.1):
        self.timer -= dt
        if self.timer <= 0:
            lo, hi = (5.0, 8.0) if on_stairs else (5.0, 10.0)
            self.t = math.radians(self.rng.choice([-1, 1]) * self.rng.uniform(lo, hi))
            self.timer = self.rng.uniform(1.0, 3.0)
        cap = math.radians(8.0 if on_stairs else 15.0)
        t = max(-cap, min(cap, self.t))
        old = self.v
        self.v += (t - self.v) * dt / 0.8
        return self.v - old


def pad_drive_to(cs, r, wv, goal, v=0.4, max_s=40.0):
    """drive with the stick toward goal (bearing held by a gentle P steer, |wz| <= 0.6 rad/s) plus the weave; a waypoint every
    0.4 m with the heading the stick holds. False if blocked."""
    x, y = r.here(); th = math.radians(r.heading())
    e0 = math.degrees(math.atan2(goal[1] - y, goal[0] - x)) - math.degrees(th)
    e0 = (e0 + 180.0) % 360.0 - 180.0
    if abs(e0) > 45.0 and float(cs.clear(x, y)) >= UTURN_CLEAR[0] and not cs.in_stair(x, y):
        if not r.wps:                                  # stop and turn on the turn stick alone
            r.wps.append(dict(x=float(x), y=float(y), heading_deg=math.degrees(th), station=0, kind="pass", surface=cs.surface(x, y)))
        r.station(math.degrees(th), [e0], turn_clear=UTURN_CLEAR[0])
        th += math.radians(e0)
    last, acc, tsum = (x, y), 0.0, 0.0
    while tsum < max_s:
        tsum += 0.1
        e = math.atan2(goal[1] - y, goal[0] - x) - th
        e = math.atan2(math.sin(e), math.cos(e))
        th += max(-0.8, min(0.8, 1.5 * e)) * 0.1 + wv.step(cs.in_stair(x, y, 0.3))
        x += v * 0.1 * math.cos(th); y += v * 0.1 * math.sin(th); acc += v * 0.1
        near = math.hypot(goal[0] - x, goal[1] - y) < 0.12
        if acc >= 0.4 or near:
            if not (cs.point_ok(x, y, clear_min=LEG_CLEAR) and cs.leg_ok(last, (x, y))):
                return False
            r.wps.append(dict(x=float(x), y=float(y), heading_deg=math.degrees(th), station=0, kind="pass", surface=cs.surface(x, y)))
            last, acc = (x, y), 0.0
        if near:
            return True
    return False


def pad_stairs_route(cs, rm, S):
    """gamepad drive up the flight and back down: weave on the approach, the climb as ONE leg to the rest place on the landing
    (no tread waypoints; the arrival heading carries a 5-8 deg stick offset), deliberate turns on the landing, down, drive away.
    The stick's weave ON the treads cannot be written as waypoints: see the findings note."""
    foot, top = (cs.stair_foot_x, cs.stair_y), (cs.stair_top_x, cs.top_y)
    src = [q for q in S if q[2] in ("flat", "ramp", "start_area")]
    s = src[int(RNG.integers(0, len(src)))][:2]
    r = Route(cs, "pad", s, float(RNG.uniform(-180, 180)))
    r.tags.update({"pad", "pad_stairs"})
    wv = Weave(int(RNG.integers(1 << 30))); r.weave_seed = wv.seed
    if not pad_drive_path(cs, rm, r, wv, foot):
        return None
    if not cs.leg_ok(r.here(), top):
        return None
    r.travel([r.here(), top]); r.wps[-1]["heading_deg"] = float(RNG.choice([-1, 1]) * RNG.uniform(5, 8))
    r.station(r.wps[-1]["heading_deg"], [float(RNG.choice([180.0, -180.0]))] if RNG.random() < 0.7 else [90.0, 90.0])
    hd = r.wps[-1]["heading_deg"]
    if not cs.leg_ok(top, foot):
        return None
    r.travel([top, foot]); r.wps[-1]["heading_deg"] = 180.0 + float(RNG.choice([-1, 1]) * RNG.uniform(5, 8))
    away = [q for q in S if q[2] in ("flat", "ramp")]
    g = away[int(RNG.integers(0, len(away)))]
    if not pad_drive_path(cs, rm, r, wv, g[:2]):
        return None
    r.station(r.wps[-1]["heading_deg"], [])
    return r if r.ok and len(r.wps) <= 36 else None


def pad_drive_path(cs, rm, r, wv, goal):
    """the driver steers along a roadmap path (corners as intermediate aims; the weave on top)"""
    p = rm.path(r.here(), goal, avoid_stairs=True)
    if p is None:
        return False
    p = shortcut(cs, p)
    return all(pad_drive_to(cs, r, wv, q) for q in p[1:])


def uturn_spots(cs, n=400):
    """spots 0.30-0.45 m from a rail / wall (tall structure) on flat ground, the start area, outside, landings and rest places; the
    direction to the rail from the clearance gradient"""
    app = cs.app
    gx, gy = np.gradient(cs.C, app.res)
    out = []
    for k_ in range(n * 60):
        x = RNG.uniform(0.0, 11.0) if k_ % 3 else RNG.uniform(cs.stair_top_x - 0.4, 11.0); y = RNG.uniform(0.0, 2.45)
        c = float(cs.clear(x, y))
        if not (UTURN_CLEAR[0] <= c <= UTURN_CLEAR[1]) or cs.in_stair(x, y, 0.15) or RV.on_obstacle(app, x, y) or RV.beam_gap(app, x, y) < RV.DISC:
            continue
        sf = cs.surface(x, y)
        if sf in ("ramp", "outside") or not app.inside(x, y, 0.3):
            continue
        i, j = app.cell(x, y)
        g = np.array([gx[i, j], gy[i, j]])
        if np.linalg.norm(g) < 0.5:
            continue
        out.append((x, y, sf, math.degrees(math.atan2(-g[1], -g[0]))))     # heading that faces the rail
        if len(out) >= n:
            break
    land = [u for u in out if u[2] == "landing"]
    return out + land * 3                                    # landings / rest places drawn more often


def uturn_route(cs, rm, S, U, pad=False):
    """arrive facing the rail (square or 30-60 deg off), stop 0.30-0.45 m from it, U-turn 150-180 deg left or right in place, leave"""
    for _ in range(30):
        x, y, sf, face = U[int(RNG.integers(0, len(U)))]
        off = 0.0 if RNG.random() < 0.5 else float(RNG.choice([-1, 1]) * RNG.uniform(30, 60))
        d = RNG.uniform(0.9, 1.4)
        a = (x - d * math.cos(math.radians(face + off)), y - d * math.sin(math.radians(face + off)))
        if cs.point_ok(*a) and cs.leg_ok(a, (x, y)):
            break
    else:
        return None
    s = S[int(RNG.integers(0, len(S)))]
    r = Route(cs, "pad" if pad else "uturn", s[:2], float(RNG.uniform(-180, 180)))
    r.tags.add("uturn" if off == 0.0 else "uturn_angled")
    if pad:
        r.tags.add("pad"); wv = Weave(int(RNG.integers(1 << 30))); r.weave_seed = wv.seed
        if not pad_drive_path(cs, rm, r, wv, a) or not pad_drive_to(cs, r, wv, (x, y)):
            return None
    else:
        go(r, rm, a)
        if not r.ok:
            return None
        r.add_pass((x, y))
    turn = float(RNG.choice([-1, 1]) * RNG.uniform(150, 180))
    r.station(face + off, [turn], turn_clear=UTURN_CLEAR[0])
    if not any(abs(t) >= 150 for t, _ in r.turns):
        return None
    back = (x + 0.8 * math.cos(math.radians(face + off + turn)), y + 0.8 * math.sin(math.radians(face + off + turn)))
    if cs.point_ok(*back) and cs.leg_ok((x, y), back):
        r.add_pass(back)
    else:
        go(r, rm, a)
    g = S[int(RNG.integers(0, len(S)))]
    go(r, rm, g[:2], curved=pad)
    if not r.ok:
        return None
    r.station(random_heading(RNG)[1], [])
    return r


def pad_route(cs, rm, S):
    """synthetic stick sequence -> unicycle path (PadGoal: walk along the bearing the turn stick changes; turn stick alone = turn in
    place). Waypoints every 0.4 m along the driven path, in-place turns as station + turn waypoints."""
    s = S[int(RNG.integers(0, len(S)))]
    x, y, th = s[0], s[1], math.radians(float(RNG.uniform(-180, 180)))
    r = Route(cs, "pad", (x, y), math.degrees(th))
    r.tags.add("pad")
    wv = Weave(int(RNG.integers(1 << 30))); r.weave_seed = wv.seed
    acc, nseg, travelled = 0.0, 0, 0.0
    while (nseg < 9 or travelled < PAD_MIN_M) and nseg < 18 and travelled < 9.0:
        nseg += 1
        mode = RNG.choice(["steady", "changing", "stop_turn", "short", "correct"], p=[0.3, 0.2, 0.2, 0.15, 0.15])
        if mode == "stop_turn":
            if cs.point_ok(x, y, turn=True):
                tdeg = float(RNG.choice(TURN_CHOICES))
                r.station(math.degrees(th), [tdeg]); th += math.radians(tdeg)
            continue
        v = float(RNG.uniform(0.3, 0.5))
        T = {"steady": RNG.uniform(2, 5), "changing": RNG.uniform(3, 6), "short": RNG.uniform(0.8, 1.5), "correct": RNG.uniform(1, 2)}[mode]
        w0 = {"steady": RNG.uniform(-0.5, 0.5), "changing": RNG.uniform(-0.6, 0.6), "short": 0.0, "correct": RNG.uniform(-0.3, 0.3)}[mode]
        w1 = -w0 if mode in ("changing", "correct") else w0
        for _try in range(1):
            P, xx, yy, tt, ok = [], x, y, th, True
            for k in range(int(T / 0.1)):
                wz = w0 + (w1 - w0) * k / max(1, int(T / 0.1) - 1)
                dw = wv.step(cs.in_stair(xx, yy, 0.3))
                tt += wz * 0.1 + dw; xx += v * 0.1 * math.cos(tt); yy += v * 0.1 * math.sin(tt)
                P.append((xx, yy, tt))
            last = (x, y)
            out = []
            for q in P:
                acc += v * 0.1
                if acc >= 0.4 or q is P[-1]:
                    if not (cs.point_ok(q[0], q[1]) and cs.leg_ok(last, q[:2])):
                        ok = False; break
                    out.append(q); last = q[:2]; acc = 0.0
            if ok and out:
                for q in out:
                    r.wps.append(dict(x=float(q[0]), y=float(q[1]), heading_deg=math.degrees(q[2]), station=0, kind="pass", surface=cs.surface(q[0], q[1])))
                    travelled += 0.4
                x, y, th = out[-1]
            else:
                th += math.radians(float(RNG.choice([90.0, -90.0, 180.0])))     # blocked: the driver turns away
                if cs.point_ok(x, y, turn=True) and r.wps:
                    r.station(math.degrees(th) - 90.0, [90.0])
    if len(r.wps) < 4:
        return None
    if not r.wps[-1]["station"]:
        r.station(r.wps[-1]["heading_deg"], [])
    return r


# ---------------- held-out separation and final check
def heldout_reason(cs, r):
    P = np.array(r.pts())
    st = [(w["x"], w["y"]) for w in r.wps if w["kind"] == "station"]
    for o in cs.official:
        idx = []
        for x, y in st:
            d = [np.hypot(x - a, y - b) for a, b in o["stations"]]
            idx.append(int(np.argmin(d)) if d and min(d) < 0.3 else None)
        for k in range(len(idx) - 2):
            if None not in idx[k:k + 3] and idx[k + 1] == idx[k] + 1 and idx[k + 2] == idx[k] + 2:
                return "3 official stations in official order (%s)" % o["file"]
        S = []
        for a, b in zip(P[:-1], P[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 0.05)); S += list(a + (b - a) * np.linspace(0, 1, n)[:, None])
        S = np.array(S)
        Q = o["path"]
        dmin = np.full(len(S), np.inf)
        for a, b in zip(Q[:-1], Q[1:]):
            t = np.clip((S - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            dmin = np.minimum(dmin, np.linalg.norm(a + t[:, None] * (b - a) - S, axis=1))
        if r.length() > 5.0 and (dmin < 0.20).mean() > 0.85:
            return "%.0f %% within 0.20 m of %s" % (100 * (dmin < 0.20).mean(), o["file"])
    return None


def final_check(cs, r):
    """eval/check_routes.check on this route (steps, body corridor, floor obstacles, doorways) + every point and leg rule here"""
    app = cs.app
    save = (app.waypoints, app.spawn)
    app.waypoints = [dict(name="%s %d" % (w["kind"], i), x=w["x"], y=w["y"], heading_deg=w["heading_deg"]) for i, w in enumerate(r.wps)]
    app.spawn = [r.spawn[0], r.spawn[1], r.spawn[2]]
    try:
        _, blocked = CR.check(app)
    finally:
        app.waypoints, app.spawn = save
    probs = ["%s: %s" % (b[1], b[2]) for b in blocked]
    if not cs.path_ok(r.pts()):
        probs.append("leg rule")
    for w in r.wps:
        if w["kind"] == "tread":
            continue
        ok = cs.point_ok(w["x"], w["y"], clear_min=LEG_CLEAR if r.kind == "pad" else None) or (w["kind"] == "station" and float(cs.clear(w["x"], w["y"])) >= STATION_CLEAR
                                               and not RV.on_obstacle(cs.app, w["x"], w["y"]) and not cs.in_stair(w["x"], w["y"]))
        if not ok and (round(w["x"], 4), round(w["y"], 4)) in BEAM_PTS and w["kind"] == "pass":
            ok = beam_pt_ok(cs, (w["x"], w["y"]))
        if not ok:
            probs.append("point (%.2f, %.2f)" % (w["x"], w["y"]))
    tc = {}
    for w in r.wps:
        if w["kind"] == "station":
            tc[(w["x"], w["y"])] = w.get("turn_clear", TURN_CLEAR)
    turns_at = {(w["x"], w["y"]) for w in r.wps if w["kind"] == "turn"}
    for x, y in turns_at:
        if float(cs.clear(x, y)) < tc.get((x, y), TURN_CLEAR) - 1e-9:
            probs.append("turn spot (%.2f, %.2f) clearance %.2f" % (x, y, float(cs.clear(x, y))))
    return probs


def build_routes(cs, target):
    rm = Roadmap(cs)
    S = stations_of(cs, rm)
    U = uturn_spots(cs)
    plan = ([("tour", None)] * target["tour"] + [("curved", None)] * target["curved"] + [("turns", None)] * target["turns"]
            + [("stairs", s) for s in ["updown", "mixed", "down_first"] for _ in range(target["stairs"] // 3)]
            + [("opening", (c, a)) for c in [("door", "door"), ("gate", "gate"), ("gate", "door"), ("door", "gate")]
               for a in ["straight", "angled", "curved"] for _ in range(target["opening_each"])]
            + [("pad", None)] * target["pad"] + [("pad_stairs", None)] * target["pad_stairs"]
            + [("beams", None)] * target["beams"] + [("uturn", None)] * target["uturn"] + [("pad_uturn", None)] * target["pad_uturn"])
    routes, refused = [], []
    for kind, arg in plan:
        for attempt in range(40):
            if kind == "beams":
                r = beam_route(cs, rm, S)
            elif kind in ("uturn", "pad_uturn"):
                r = uturn_route(cs, rm, S, U, pad=(kind == "pad_uturn"))
            elif kind in ("tour", "curved", "turns"):
                r = tour(cs, rm, S, kind == "curved", kind == "turns")
            elif kind == "stairs":
                r = stairs_route(cs, rm, S, arg)
            elif kind == "opening":
                r = opening_route(cs, rm, S, arg[0], arg[1])
            else:
                r = (pad_route(cs, rm, S) if kind == "pad" else pad_stairs_route(cs, rm, S) if kind == "pad_stairs"
                     else uturn_route(cs, rm, S, U, pad=(kind == "pad_uturn")))
            if r is None or not r.ok or len(r.wps) < 2 or len(r.wps) > 36 or r.length() > 16.0 or (kind in ("pad", "pad_stairs") and r.length() < PAD_MIN_M):
                refused.append(("none", kind)); continue
            why = heldout_reason(cs, r)
            if why:
                refused.append(("heldout", why.split(" (")[0] if "order" in why else "overlap")); continue
            p = final_check(cs, r)
            if p:
                refused.append(("check", p[0].split(" at ")[0][:60])); continue
            if kind == "opening":
                r.tags.add("approach_" + arg[1])
            routes.append(r)
            break
    return routes, S, rm, refused


# ---------------- tile geometry on the training raster
def tile_geometry(cs, gx0, gy0, ox, oy):
    """(scan 4 cm, physics 4 cm, i0, j0, prims world, z shift): app placed with its (x, y) -> (x + ox, y + oy) on the global 4 cm grid"""
    app = SC.ensure(cs.app)
    zs = -float(min(app.phys_grid.min(), 0.0))                  # the floor round the deck -> 0 (training clips the raster at 0)
    hp = app.phys_grid.astype(np.float64) + zs
    nx2, ny2 = hp.shape
    if nx2 % 2:
        hp = np.pad(hp, ((0, 1), (0, 0)), mode="edge")
    if ny2 % 2:
        hp = np.pad(hp, ((0, 0), (0, 1)), mode="edge")
    h4 = hp.reshape(hp.shape[0] // 2, 2, hp.shape[1] // 2, 2).max(axis=(1, 3))
    # 4 cm cell (a, b) covers 2 cm cells (2a, 2a+1): its centre at app.x0 + 0.02 * (2a + 0.5) + ox must be a global cell centre
    i0 = int(round((app.x0 + 0.01 + ox - gx0) / 0.04)); j0 = int(round((app.y0 + 0.01 + oy - gy0) / 0.04))
    x4 = gx0 + 0.04 * (i0 + np.arange(h4.shape[0])); y4 = gy0 + 0.04 * (j0 + np.arange(h4.shape[1]))
    assert abs(x4[0] - (app.x0 + 0.01 + ox)) < 1e-6 and abs(y4[0] - (app.y0 + 0.01 + oy)) < 1e-6, "placement off the 4 cm grid"
    boxes = [b for b in app.boxes if not b.get("mass")] + list(app.solid_boxes)
    prims = [([b["center"][0] + ox, b["center"][1] + oy, b["center"][2] + zs], list(map(float, b["half"])), list(map(float, b["quat"]))) for b in boxes]
    X4, Y4 = np.meshgrid(x4, y4, indexing="ij")
    st = {"mass boxes left out (movable)": sum(1 for b in app.boxes if b.get("mass")), "eval solid boxes": len(app.solid_boxes),
          "wall boxes": sum(1 for b in app.boxes if not b.get("mass"))}
    cov4 = SP.footprint(X4, Y4, prims, grow=0.02)
    fx4, fy4 = SP.step_faces(h4, 0.04)
    fx4 &= ~(cov4[1:] & cov4[:-1]); fy4 &= ~(cov4[:, 1:] & cov4[:, :-1])
    cells = {(i + (h4[i + 1, j] > h4[i, j]), j) for i, j in zip(*np.nonzero(fx4))} | {(i, j + (h4[i, j + 1] > h4[i, j])) for i, j in zip(*np.nonzero(fy4))}
    for i_, j_ in cells:                     # import_extended_v5 last resort: a 6 cm box over the upper 4 cm cell of a face left outside
        zt = float(h4[i_, j_]); zb = float(min(h4[max(i_ - 1, 0):i_ + 2, max(j_ - 1, 0):j_ + 2].min(), zt - 0.04)) - 0.05
        prims.append(([float(x4[i_]), float(y4[j_]), (zt + zb) / 2], [0.03, 0.03, (zt - zb) / 2], [1.0, 0.0, 0.0, 0.0]))
    st["last-resort cell boxes (4 cm faces outside every solid)"] = len(cells)
    # 2026-12-04 (wedge slabs in the planner's map): the scan was max(h4, SP.footprint(tops=True)), and footprint's top is a box's HIGHEST
    # CORNER over its whole xy projection ("conservative for tilted boxes"): every tilted CAD solid (the wedge ramps) became a flat slab
    # at its upper edge, up to 12 cm above the ramp, in the map only. Now the exact top of each box over the cell centre
    # (solid_course.top_surface, full rotation), so the map = what the physics presents (raster + box tops); upright boxes are unchanged.
    top = SC.top_surface(x4, y4, [(np.asarray(c, float), np.asarray(h, float), SC.quat_R(q)) for c, h, q in prims])
    scan = np.maximum(h4, top)
    return scan.astype(np.float32), h4.astype(np.float32), i0, j0, prims, zs, st


def stand_z(cs, x, y, zs):
    return float(cs.app.height_patch(x, y, 0.06, np.max)) + zs


def level_of(r):
    sc = (2.0 * len(RV.beam_legs(r.cs.app, r.pts())) + 3.0 * (("stairs_up" in r.tags) + ("stairs_down" in r.tags))
          + 0.5 * sum(abs(t) / 90.0 for t, _ in r.turns) + 0.25 * r.length() + 1.0 * sum(w["surface"] == "ramp" for w in r.wps) / 3.0)
    return sc


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


class _AppOnly:
    def __init__(self, name):
        self.app = Apparatus(name)


def maps_only(out):
    """rewrite the scan raster of an existing build from tile_geometry (same placement, same solids; goal file and routes untouched).
    Refuses if the placement, the solids or the physics raster would differ from the build. Old scan kept as *.prev_20261204."""
    rep = json.load(open(out / "build_report.json")); G = json.load(open(out / "goal_tiles_v5zb_app.json"))
    sp_, pp_ = out / "hmap_ext_v5zb_app_40mm.npz", out / "hmap_ext_v5zb_app_phys_40mm.npz"
    Zs, Zp = np.load(sp_), np.load(pp_)
    gx0, gy0, res = float(Zs["x0"]), float(Zs["y0"]), float(Zs["res"])
    S2, P2 = Zs["grid"].copy(), Zp["grid"]
    for fam, v in rep["families"].items():
        ox, oy = v["offset"]
        scan, phys, i0, j0, prims, zs, _ = tile_geometry(_AppOnly(v["apparatus"]), gx0, gy0, ox, oy)
        assert [i0, j0, *scan.shape] == list(v["raster_cells"]), "placement differs from the build"
        tid = "app_%s" % ("ours" if v["apparatus"] == "ours" else "nist")
        W = np.array(G["tile_walls"][tid], float); Wn = np.array([[*c, *h, *q] for c, h, q in prims], float)
        assert W.shape == Wn.shape and np.allclose(W, Wn, atol=1e-6), "solids differ from the goal file's tile_walls"
        sl = np.s_[i0:i0 + scan.shape[0], j0:j0 + scan.shape[1]]
        assert np.array_equal(P2[sl], phys), "physics raster differs from the build"
        d = scan - S2[sl]
        print(fam, "scan cells changed:", int((np.abs(d) > 1e-4).sum()), "lowered > 3 cm:", int((d < -0.03).sum()), "raised > 3 cm:", int((d > 0.03).sum()),
              "min %.3f max %.3f" % (d.min(), d.max()), flush=True)
        S2[sl] = scan
    prev = out / (sp_.name + ".prev_20261204")
    if not prev.exists():
        os.replace(sp_, prev)
    np.savez_compressed(sp_, grid=S2, x0=gx0, y0=gy0, res=res)
    rep["outputs"]["hmap_ext_v5zb_app_40mm.npz"] = sha(sp_); rep["outputs"]["goal_tiles_v5zb_app.json"] = sha(out / "goal_tiles_v5zb_app.json")
    rep["maps_only_20261204"] = "scan = max(physics raster, exact box tops): eval/tools/build_app_tiles.py --maps-only"
    json.dump(rep, open(out / "build_report.json", "w"), default=float, indent=1)
    print("DONE maps-only", sha(sp_))


# ---- option C (2026-12-04, user: "Yes, rebuild tiles"; coordinator: keep today's box count, wall slots 768) -------------------------
# The ramp lips of the training tiles: a riser box reaches RISER_W (16 cm) into its upper surface with a flat top; on a sloped upper
# side that top stands up to 9.6 cm over the ramp (eval course ours_v2: 456 of 12,164 sloped cells > 2 cm). The eval's fix (ours_v3,
# slope_tops) cuts risers into 3 cm pieces: 2,752 / 3,264 boxes, over the run's 768 slots. Here instead: a riser whose flat top stands
# over a sloped upper side keeps its outer face (the step face stays a box) and reaches only C_STEPS[0] (4 cm) into the upper side, top
# lowered by its least excess there (never over a source cell); the physics raster under the part cut off goes back to the source (the
# height field carries the slope). A riser whose shortening would leave a height-field-only face gets the next reach (6, 8, 12 cm, then
# its old box). Same box count. Training tiles only: the eval course is not changed.
C_STEPS = tuple(float(v) for v in os.environ.get("OPTC_STEPS", "0.06,0.08,0.10,0.12,0.16").split(",")) + (None,)
# the raster stays lowered (the riser's own one-cell height-field ramp) up to C_BACK short of the box's inner face, so after the 4 cm
# max-pool the face lies inside the box with a cell to spare (a 4 cm reach left 4 cm faces outside: +44 / +57 last-resort boxes)
C_BACK = float(os.environ.get("OPTC_BACK", "0.04"))
C_MIN_LEN = float(os.environ.get("OPTC_MIN_LEN", "0.12"))
C_END = float(os.environ.get("OPTC_END", "0.0"))
C_MIN_SLOPE = math.tan(math.radians(float(os.environ.get("OPTC_MIN_DEG", "5"))))   # upper side sloped: median over the riser's upper cells


def _option_c_pass(app, reach_of, st):
    src = np.asarray(app.grid, float); g = np.asarray(app.phys_grid, float).copy()
    nx, ny = src.shape
    xs = app.x0 + app.res * np.arange(nx); ys = app.y0 + app.res * np.arange(ny)
    gx_, gy_ = np.gradient(src, app.res); slope = np.hypot(gx_, gy_)
    out = []
    for k, b in enumerate(app.solid_boxes):
        reach = reach_of.get(k, C_STEPS[0])
        if b.get("label") != "riser" or reach is None:
            out.append(b); continue
        c = np.asarray(b["center"], float); hh = np.asarray(b["half"], float); R = SC.quat_R(b["quat"])
        if abs(R[2, 1]) > 1e-6 or R[2, 2] < 0.5 or hh[1] <= reach / 2 + 1e-3 or 2 * hh[0] < C_MIN_LEN:
            out.append(b); continue                                 # short corner pieces keep their depth (they hide the next edge's face)
        e = np.abs(R[:2, :]) @ hh + 0.08
        si = np.nonzero(np.abs(xs - c[0]) <= e[0])[0]; sj = np.nonzero(np.abs(ys - c[1]) <= e[1])[0]
        if not len(si) or not len(sj):
            out.append(b); continue
        X, Y = xs[si], ys[sj]; Sg = src[np.ix_(si, sj)]
        n2 = R[:2, 1] / np.linalg.norm(R[:2, 1]); u2 = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
        yl = (X[:, None] - c[0]) * n2[0] + (Y[None] - c[1]) * n2[1]; sl = (X[:, None] - c[0]) * u2[0] + (Y[None] - c[1]) * u2[1]
        hu = hh[0] * np.linalg.norm(R[:2, 0])
        band = lambda lo, hi: Sg[(yl > lo) & (yl < hi) & (np.abs(sl) < hu)]
        a_, b_ = band(hh[1], hh[1] + 0.06), band(-hh[1] - 0.06, -hh[1])
        if not a_.size or not b_.size or abs(a_.mean() - b_.mean()) < 0.02:
            out.append(b); continue
        sgn = 1.0 if a_.mean() < b_.mean() else -1.0               # the lower side is at sgn * +y (solid_course._slope_tops)
        tt = hh[1] - sgn * yl                                       # distance into the upper side from the outer face
        top = SC.top_surface(X, Y, [(c, hh, R)])
        ok = np.isfinite(top) & (tt >= 0.03)
        if not ok.any():
            out.append(b); continue
        ex = np.where(ok, top - Sg, np.nan)
        if np.nanmax(ex) <= SC.SLOPE_KEEP or float(np.median(slope[np.ix_(si, sj)][ok])) < C_MIN_SLOPE:
            out.append(b); continue                                 # flat upper side (< 5 deg): as it is
        inner = np.isfinite(top) & (tt >= 0.01) & (tt <= reach)
        low = max(float(np.nanmin(np.where(inner, top - Sg, np.nan))), 0.0) if inner.any() else max(float(np.nanmin(ex)), 0.0)
        dz = low * R[2, 2] / 2
        if hh[2] - dz < 2e-3:
            out.append(b); continue
        shift = sgn * (hh[1] - reach / 2)                           # outer face kept at yl = sgn * hh1
        cn = c + np.r_[n2 * shift, 0.0] - R[:, 2] * dz
        out.append(dict(b, center=cn.tolist(), half=[float(hh[0]), reach / 2, float(hh[2] - dz)]))
        cut = (np.abs(sl) <= hu + C_END) & (tt > reach - C_BACK) & (tt <= 2 * hh[1] + 0.01)   # + the riser ends: raster_risers lowers 3 cm past them
        sub = g[np.ix_(si, sj)]; sub[cut] = np.maximum(sub[cut], Sg[cut]); g[np.ix_(si, sj)] = sub
        st["risers shortened on a sloped upper side"] = st.get("risers shortened on a sloped upper side", 0) + 1
    return g, out


def _bump(base, old, reach_of, P):
    """next reach for the shortened riser nearest each point of P (course frame) whose footprint (+4 cm) holds it -> number bumped"""
    hit = set()
    for p in P:
        best = None
        for k, (c, h, R) in enumerate(old):
            if base[k].get("label") != "riser" or reach_of.get(k, C_STEPS[0]) is None:
                continue
            L = np.r_[p - c[:2], 0.0] @ R
            out_ = np.maximum(np.abs(L[:2]) - h[:2], 0.0)
            if np.all(out_ <= 0.04):
                d = float(np.hypot(*out_))
                if best is None or d < best[0]:
                    best = (d, k)
        if best is not None:
            hit.add(best[1])
    for k in hit:
        reach_of[k] = C_STEPS[C_STEPS.index(reach_of.get(k, C_STEPS[0])) + 1]
    return len(hit)


def option_c(app, reach_of=None):
    """-> stats; app.phys_grid / app.solid_boxes replaced (after SC.ensure). Refuses if a height-field-only face is left.
    reach_of {box index: reach} carries over between calls (option_c_build bumps risers next to new 4 cm faces)."""
    base = list(app.solid_boxes)
    walls = SC.box_list([b for b in app.boxes if not b.get("mass")])
    old = SC.box_list(base)
    reach_of = {} if reach_of is None else reach_of
    for it in range(len(C_STEPS) + 1):
        st = {}
        g, nb = _option_c_pass(app, reach_of, st)
        fx, fy = SC.uncovered_faces(g, app.x0, app.y0, app.res, walls + SC.box_list(nb))
        P = [(app.x0 + app.res * (i + .5), app.y0 + app.res * j) for i, j in zip(*np.nonzero(fx))] + \
            [(app.x0 + app.res * i, app.y0 + app.res * (j + .5)) for i, j in zip(*np.nonzero(fy))]
        if not P:
            app.phys_grid, app.solid_boxes = g, nb
            st["reach of the shortened risers (m: count)"] = {str(r): sum(1 for k in range(len(base)) if reach_of.get(k, C_STEPS[0]) == r)
                                                             for r in C_STEPS}
            st["option C passes"] = it + 1
            return st
        if not _bump(base, old, reach_of, np.array(P)):
            break
    raise SystemExit("option C: %d height-field-only faces left" % len(P))


def option_c_build(src_build, out):
    """the apparatus tiles of SRC_BUILD with option C geometry; goal routes, offsets, z shifts, families unchanged (asserted)."""
    import shutil
    out.mkdir(parents=True, exist_ok=True)
    rep = json.load(open(src_build / "build_report.json")); G = json.load(open(src_build / "goal_tiles_v5zb_app.json"))
    Zs, Zp = np.load(src_build / "hmap_ext_v5zb_app_40mm.npz"), np.load(src_build / "hmap_ext_v5zb_app_phys_40mm.npz")
    gx0, gy0, res = float(Zs["x0"]), float(Zs["y0"]), float(Zs["res"])
    S2, P2 = Zs["grid"].copy(), Zp["grid"].copy()
    for fam, v in rep["families"].items():
        ox, oy = v["offset"]
        base_cs = _AppOnly(v["apparatus"]); SC.ensure(base_cs.app)
        lr0 = {tuple(np.round(c[:2], 3)) for c, h, q in tile_geometry(base_cs, gx0, gy0, ox, oy)[4] if h[:2] == [0.03, 0.03]}
        reach_of = {}
        for rnd in range(len(C_STEPS) + 1):                       # a new 4 cm face (last-resort box) -> the risers next to it reach further
            cs = _AppOnly(v["apparatus"]); SC.ensure(cs.app)
            n0 = len(cs.app.solid_boxes); base = list(cs.app.solid_boxes)
            cst = option_c(cs.app, reach_of)
            assert len(cs.app.solid_boxes) == n0
            scan, phys, i0, j0, prims, zs, gst = tile_geometry(cs, gx0, gy0, ox, oy)
            new = [c[:2] for c, h, q in prims if h[:2] == [0.03, 0.03] and tuple(np.round(c[:2], 3)) not in lr0]
            if not new or not _bump(base, SC.box_list(base), reach_of, np.array(new, float) - [ox, oy]):
                break
        cst["new 4 cm last-resort boxes"] = len(new)
        assert [i0, j0, *scan.shape] == list(v["raster_cells"]), "placement differs from the build"
        assert abs(zs - float(v["z_shift"])) < 1e-6, "z shift differs from the build"
        tid = "app_%s" % ("ours" if v["apparatus"] == "ours" else "nist")
        n_old = len(G["tile_walls"][tid])
        G["tile_walls"][tid] = [[float(c[0]), float(c[1]), float(c[2]), float(h[0]), float(h[1]), float(h[2]), *map(float, q)] for c, h, q in prims]
        S2[i0:i0 + scan.shape[0], j0:j0 + scan.shape[1]] = scan; P2[i0:i0 + phys.shape[0], j0:j0 + phys.shape[1]] = phys
        v["geometry"] = gst; v["solid_prims"] = len(prims); v["option_c"] = cst
        print(fam, "boxes", n_old, "->", len(prims), cst, flush=True)
    G["note"] = G["note"] + " | 2026-12-04 option C (eval/tools/build_app_tiles.py --option-c): apparatus risers on sloped upper sides shortened (ramp lips removed), routes unchanged"
    json.dump(G, open(out / "goal_tiles_v5zb_app.json", "w"))
    np.savez_compressed(out / "hmap_ext_v5zb_app_40mm.npz", grid=S2, x0=gx0, y0=gy0, res=res)
    np.savez_compressed(out / "hmap_ext_v5zb_app_phys_40mm.npz", grid=P2, x0=gx0, y0=gy0, res=res)
    rep["option_c_from"] = {p: sha(src_build / p) for p in ["goal_tiles_v5zb_app.json", "hmap_ext_v5zb_app_40mm.npz", "hmap_ext_v5zb_app_phys_40mm.npz"]}
    rep["outputs"] = {p: sha(out / p) for p in ["goal_tiles_v5zb_app.json", "hmap_ext_v5zb_app_40mm.npz", "hmap_ext_v5zb_app_phys_40mm.npz"]}
    json.dump(rep, open(out / "build_report.json", "w"), default=float, indent=1)
    if (src_build / "goal_tiles_app_only.json").exists():
        A = json.load(open(src_build / "goal_tiles_app_only.json"))
        A["tile_walls"] = {k: G["tile_walls"][k] for k in A["tile_walls"]}
        json.dump(A, open(out / "goal_tiles_app_only.json", "w"))
    print("DONE option C", rep["outputs"])


def main():
    if "--maps-only" in sys.argv:
        return maps_only(pathlib.Path(sys.argv[1]))
    if "--option-c" in sys.argv:
        a = [x for x in sys.argv[1:] if x != "--option-c"]
        return option_c_build(pathlib.Path(a[0]), pathlib.Path(a[1]))
    out, src = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    G = json.load(open(src / "goal_tiles_v5zb.json"))
    Zs, Zp = np.load(src / "hmap_ext_v5zb_40mm.npz"), np.load(src / "hmap_ext_v5zb_phys_40mm.npz")
    gx0, gy0, res = float(Zs["x0"]), float(Zs["y0"]), float(Zs["res"])
    gs, gp = Zs["grid"], Zp["grid"]
    ny_old = gs.shape[1]
    y_top = gy0 + res * ny_old
    target = dict(tour=14, curved=10, turns=8, stairs=30, opening_each=1, pad=10, pad_stairs=8, uturn=10, pad_uturn=6, beams=24)
    report = dict(families={}, raster=dict(old_shape=list(gs.shape)))
    tiles_new, walls_new, place = [], {}, []
    rows_needed = 0
    for k, (fam, name, rf, held) in enumerate(FAMS):
        cs = Course(name, rf, held)
        routes, S, rm, refused = build_routes(cs, target)
        oy = y_top + 3.0 + 9.0 * k - cs.app.y0                # each apparatus 3 m above the last row, 9 m apart
        ox = 42.0
        # snap the placement so the 2 cm grid pairs onto the global 4 cm grid
        ox = gx0 + 0.04 * round((cs.app.x0 + 0.01 + ox - gx0) / 0.04) - cs.app.x0 - 0.01
        oy = gy0 + 0.04 * round((cs.app.y0 + 0.01 + oy - gy0) / 0.04) - cs.app.y0 - 0.01
        scan, phys, i0, j0, prims, zs, gst = tile_geometry(cs, gx0, gy0, ox, oy)
        place.append((i0, j0, scan, phys))
        rows_needed = max(rows_needed, j0 + scan.shape[1] + 20)
        tid = "app_%s" % ("ours" if name == "ours" else "nist")
        walls_new[tid] = [[float(c[0]), float(c[1]), float(c[2]), float(h[0]), float(h[1]), float(h[2]), *map(float, q)] for c, h, q in prims]
        # the run keeps the WALL_SLOTS boxes nearest a route (acp/data.py); refuse a route that would drop a solid within 0.6 m of it
        W_ = np.array(walls_new[tid], float).reshape(-1, 10)
        keep = []
        for r in routes:
            pts_ = np.array([[r.spawn[0] + ox, r.spawn[1] + oy]] + [[w["x"] + ox, w["y"] + oy] for w in r.wps], float)
            if len(W_) > WALL_SLOTS:
                order_, dist_ = AS.wall_order(W_, pts_)
                if int((dist_[order_[WALL_SLOTS:]] < AS.DROP_M).sum()) > 0:
                    refused.append(("slots", r.kind)); continue
            keep.append(r)
        routes = keep
        scores = [level_of(r) for r in routes]
        qs = np.quantile(scores, np.linspace(0, 1, 11)[1:-1]) if routes else []
        fam_rows = []
        for n_, (r, scv) in enumerate(zip(routes, scores)):
            lvl = int(np.searchsorted(qs, scv, side="right"))
            route = [[w["x"] + ox, w["y"] + oy, stand_z(cs, w["x"], w["y"], zs), math.radians(w["heading_deg"]), float(w["station"])] for w in r.wps]
            route[-1][4] = 1.0
            sp = [r.spawn[0] + ox, r.spawn[1] + oy, stand_z(cs, r.spawn[0], r.spawn[1], zs), math.radians(r.spawn[2])]
            t = dict(name="%s_L%d_v0_r%02d" % (fam, lvl, n_), family=fam, level=lvl, spawn=sp, route=route, boxes=[], v_max=V_MAX,   # boxes: [] as every ext_ tile (solids in tile_walls)
                     info=dict(source="apparatus_%s" % name, tile_id=tid, kind=r.kind, tags=sorted(r.tags), route_no=n_,
                               length_m=round(r.length(), 2), turns=[[t_, s_] for t_, s_ in r.turns],
                               weave_seed=getattr(r, "weave_seed", None)))
            tiles_new.append(t)
            fam_rows.append(dict(no=n_, kind=r.kind, level=lvl, tags=sorted(r.tags), length_m=round(r.length(), 2), n_wp=len(r.wps),
                                 turns=r.turns, spawn=r.spawn, wps=r.wps))
        rc = {}
        for x in refused:
            rc[x[0] + ": " + x[1]] = rc.get(x[0] + ": " + x[1], 0) + 1
        report["families"][fam] = dict(apparatus=name, offset=[ox, oy], z_shift=zs, raster_cells=[i0, j0, *scan.shape], roadmap_nodes=len(rm.P),
                                       stations=S, door_band=cs.door_band, gate_band=cs.gate_band, treads=cs.treads, tread_depth=cs.tread_depth,
                                       stair_foot_x=cs.stair_foot_x, stair_top_x=cs.stair_top_x, geometry=gst, solid_prims=len(prims),
                                       routes=fam_rows, refused=rc, refused_examples=refused[:12],
                                       heldout=[o["file"] for o in cs.official] + ["APP_VARY / APP_PAD draws of those files"])
        print(fam, "routes", len(routes), "refused", rc, "prims", len(prims), gst, flush=True)
    ny_new = max(ny_old, rows_needed)
    S2 = np.zeros((gs.shape[0], ny_new), gs.dtype); P2 = np.zeros((gp.shape[0], ny_new), gp.dtype)
    S2[:, :ny_old] = gs; P2[:, :ny_old] = gp
    for i0, j0, scan, phys in place:
        S2[i0:i0 + scan.shape[0], j0:j0 + scan.shape[1]] = scan; P2[i0:i0 + phys.shape[0], j0:j0 + phys.shape[1]] = phys
    np.savez_compressed(out / "hmap_ext_v5zb_app_40mm.npz", grid=S2, x0=gx0, y0=gy0, res=res)
    np.savez_compressed(out / "hmap_ext_v5zb_app_phys_40mm.npz", grid=P2, x0=gx0, y0=gy0, res=res)
    G2 = dict(G)
    G2["note"] = G["note"] + " | v5zb_app (2026-12-03, eval/tools/build_app_tiles.py): + ext_app_ours (the user's apparatus) and ext_app_nist (organisers' CAD, not redistributable) as rows above the v5zb raster, the eval's solid build, many routes per family (eval routes held out)"
    G2["families"] = list(G["families"]) + [f for f, *_ in FAMS]
    G2["tiles"] = list(G["tiles"]) + tiles_new
    G2["tile_walls"] = dict(G["tile_walls"]); G2["tile_walls"].update(walls_new)
    json.dump(G2, open(out / "goal_tiles_v5zb_app.json", "w"))
    json.dump(dict(families=[f for f, *_ in FAMS], tiles=tiles_new, tile_walls=walls_new), open(out / "goal_tiles_app_only.json", "w"))
    report["raster"]["new_shape"] = list(S2.shape)
    report["inputs"] = {p.name: sha(p) for p in [src / "goal_tiles_v5zb.json", src / "hmap_ext_v5zb_40mm.npz", src / "hmap_ext_v5zb_phys_40mm.npz"]}
    report["outputs"] = {p: sha(out / p) for p in ["goal_tiles_v5zb_app.json", "hmap_ext_v5zb_app_40mm.npz", "hmap_ext_v5zb_app_phys_40mm.npz"]}
    json.dump(report, open(out / "build_report.json", "w"), default=float, indent=1)
    print("DONE", S2.shape, len(tiles_new))


if __name__ == "__main__":
    main()
