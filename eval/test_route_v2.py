"""Tests of eval/route_v2.py (course-independent route rules, user 2026-12-01) on a synthetic course, plus the harness plumbing
(default off, APP_VARY, APP_PAD). CPU, a few seconds:  python eval/test_route_v2.py   (or pytest eval/test_route_v2.py)

Synthetic course: a 6 x 3 m walled room, deck z = 0; a tall post at (3.0, 1.5); a 4x4 (0.089 m) along x = 2.0 from y 0.6 to 2.4 that
the route must cross; a button target on the north wall at (5.0, 2.95, 1.0); a dead-end corridor for the back-up rule.
"""
from __future__ import annotations

import math
import os
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route_v2 as RV  # noqa: E402

RES = 0.02


def box(cx, cy, hx, hy, z0=0.0, z1=1.5):
    return dict(center=[cx, cy, (z0 + z1) / 2], half=[hx, hy, (z1 - z0) / 2], quat=[1, 0, 0, 0])


class FakeApp:
    """The parts of eval/apparatus.py Apparatus that route_v2 and the harness's route code read."""
    name = "synthetic"

    def __init__(self):
        self.x0, self.y0, self.res = -0.5, -0.5, RES
        self.nx, self.ny = int(7.0 / RES) + 1, int(4.0 / RES) + 1
        self.grid = np.zeros((self.nx, self.ny))
        i, j = self.cell(2.0, 0.6), self.cell(2.0, 2.4)
        self.grid[i[0] - 2:i[0] + 3, i[1]:j[1] + 1] = 0.089           # the 4x4 in the raster (not tall)
        self.boxes = [box(3.0, -0.05, 3.2, 0.05), box(3.0, 3.05, 3.2, 0.05), box(-0.05, 1.5, 0.05, 1.6), box(6.05, 1.5, 0.05, 1.6),
                      box(3.0, 1.5, 0.1, 0.1),                              # tall post in the middle
                      box(5.55, 0.80, 0.55, 0.05)]       # a dead-end corridor in the south-east corner: y 0 - 0.75, x 5.0 - 6.0
        self.phys_grid, self.solid_boxes = self.grid, []                   # solid_course.ensure() sees a built course and returns
        self.spawn = [0.5, 1.5, 0.0]
        self.route = dict(beams=[dict(name="4x4", a=[2.0, 0.6], b=[2.0, 2.4])], vary=dict(xy_m=0.15))
        self.waypoints = [
            dict(name="w0", x=1.4, y=1.5, heading_deg=0.0, hold_s=0.0, kind="pass"),
            dict(name="w1 over the 4x4", x=2.5, y=1.2, heading_deg=0.0, hold_s=0.0, kind="pass"),
            dict(name="w2", x=3.8, y=0.8, heading_deg=0.0, hold_s=0.0, kind="pass"),
            dict(name="button", x=4.6, y=2.4, heading_deg=60.0, hold_s=1.0, kind="station", fixed=True),
            dict(name="button, turn right 1/1", x=4.6, y=2.4, heading_deg=0.0, hold_s=0.3, heading_tol_deg=20.0, kind="turn", fixed=True),
            dict(name="w3", x=5.0, y=1.5, heading_deg=-90.0, hold_s=0.0, kind="pass"),
            dict(name="end", x=4.8, y=0.6, heading_deg=-90.0, hold_s=1.0, kind="station", fixed=True),
        ]

    def cell(self, x, y):
        i = np.clip(np.round((np.asarray(x) - self.x0) / self.res).astype(int), 0, self.nx - 1)
        j = np.clip(np.round((np.asarray(y) - self.y0) / self.res).astype(int), 0, self.ny - 1)
        return i, j

    def inside(self, x, y, margin=0.0):
        return (self.x0 + margin <= x <= self.x0 + (self.nx - 1) * self.res - margin
                and self.y0 + margin <= y <= self.y0 + (self.ny - 1) * self.res - margin)


APP = FakeApp()
C, M = RV.clearance(APP)


def test_tall_mask():
    assert M[APP.cell(3.0, 1.5)] and M[APP.cell(3.0, 3.05)], "post and wall are tall"
    assert not M[APP.cell(2.0, 1.5)], "a 4x4 (0.089 m) is not tall"
    assert abs(RV.clear_at(APP, C, 3.5, 1.5) - 0.4) < 0.03, "clearance is the distance to the post's face"


def test_vary():
    base = APP.waypoints
    ref = RV.beam_legs(APP, [APP.spawn[:2]] + [[w["x"], w["y"]] for w in base])
    seen = set()
    for seed in range(2000, 2050):
        a, b = RV.vary(APP, base, seed, C), RV.vary(APP, base, seed, C)
        assert a == b, "deterministic in the seed"
        seen.add(tuple(round(w["x"], 4) for w in a))
        pts = [APP.spawn[:2]] + [[w["x"], w["y"]] for w in a]
        assert RV.beams_ok(APP, pts, ref), "the 4x4 is still crossed, square enough and clear of its ends"
        for k, (w, w0) in enumerate(zip(a, base)):
            if w0.get("hold_s", 0) > 0 or w0.get("fixed"):
                assert (w["x"], w["y"], w["heading_deg"]) == (w0["x"], w0["y"], w0["heading_deg"]), "stations and turns fixed"
                continue
            assert math.hypot(w["x"] - w0["x"], w["y"] - w0["y"]) <= RV.VARY_XY + 1e-9
            assert abs(w["heading_deg"] - w0["heading_deg"]) <= RV.VARY_DEG + 1e-9
            assert RV.clear_at(APP, C, w["x"], w["y"]) >= RV.MIN_CLEAR and not RV.on_obstacle(APP, w["x"], w["y"]), "no target in an obstacle"
            P0 = [APP.spawn[:2]] + [[v["x"], v["y"]] for v in base]
            p, q = np.array(P0[k]), np.array(P0[k + 2])                      # the shift is perpendicular to the base path there
            t = (q - p) / np.linalg.norm(q - p)
            assert abs((np.array([w["x"] - w0["x"], w["y"] - w0["y"]]) @ t)) < 1e-6
    assert len(seen) == 50, "every seed draws a different route"


def test_pad_driver():
    pd = RV.PadDriver(APP.spawn[:2], APP.waypoints, seed=2003)
    assert pd.PR.L_LO <= pd.L <= pd.PR.L_HI and pd.PR.REFRESH == 5 and pd.PR.BMAX == 1.0
    c0, s0 = pd.update((0.5, 1.5))
    assert abs(s0 - pd.L) < 0.05 or s0 <= pd.wp_arc(0) + 1e-6, "target ~L ahead or clamped at a sharp vertex"
    c1, _ = pd.update((0.9, 1.5))
    assert np.allclose(c0, c1), "the target is refreshed every 5 control steps only"
    for _ in range(3):
        pd.update((0.9, 1.5))
    c5, _ = pd.update((0.9, 1.5))
    assert not np.allclose(c0, c5), "refreshed at the 5th step"
    pd2 = RV.PadDriver(APP.spawn[:2], APP.waypoints, seed=2003)          # approaching the button: the target stops at the station
    for _ in range(6):
        c, s = pd2.update((4.3, 2.0))
    k = 3
    assert s <= pd2.wp_arc(k) + 1e-6, "never past the station"
    g = RV.PadDriver.goal((0.0, 1.0), (0.0, 0.0), 0.0)
    assert abs(g[2] - 1.0) < 1e-9 and abs(np.hypot(g[0], g[1]) - 1.0) < 1e-9, "b clamped to +-1 rad, unit goal"


def test_place_station():
    tgt = (5.0, 2.95, 1.0)
    st = RV.place_station(APP, C, tgt, prev_hint=(3.8, 0.8))
    assert st is not None
    d, brg = RV.shoulder_reach(st["stop"], math.radians(st["heading_deg"]), tgt, st["side"])
    assert d <= RV.REACH + 1e-9 and st["reach_m"] <= RV.REACH
    assert RV.BEARING[0] <= (brg if st["side"] == "left" else -brg) <= RV.BEARING[1]
    assert RV.clear_at(APP, C, *st["stop"]) >= RV.STATION_CLEAR, "the stop keeps 0.35 m from walls, posts, slots"
    a, p = st["approach"], st["stop"]
    h = math.degrees(math.atan2(p[1] - a[1], p[0] - a[0]))
    assert abs((h - st["heading_deg"] + 180) % 360 - 180) < 1.0, "facing the walking direction (approach -> stop)"


def test_turn_side_and_steps():
    # at (3.5, 1.5) the post is 0.4 m west; turning from north (90) to south (-90) is 180 deg either way: go through the open east
    plan = RV.turn_plan(APP, M, (3.5, 1.5), 90.0, -90.0)
    assert plan["side"] == "right" and plan["total_deg"] < 0, plan
    wps = RV.turn_waypoints((3.5, 1.5), 90.0, plan["total_deg"], "t", "s")
    hs = [90.0] + [w["heading_deg"] for w in wps]
    for a, b in zip(hs[:-1], hs[1:]):
        d = (b - a + 180) % 360 - 180
        assert d < 0 and abs(d) <= RV.TURN_STEP + 1e-6, "each step turns the chosen way, at most 60 deg"
    assert abs((hs[-1] - -90.0 + 180) % 360 - 180) < 1e-6
    # a short turn the open way is kept: at (1.0, 1.5) from 0 to 90 (nothing near) -> left 90
    assert RV.turn_plan(APP, M, (1.0, 1.5), 0.0, 90.0)["total_deg"] == 90.0


def test_backup_in_tight_spot():
    # at the end of the dead-end corridor facing east, next leg back west: the 180 deg turn is tight -> back up 0.3 m, heading held
    stop = (5.72, 0.375)
    out, plan = RV.station_waypoints(APP, C, M, "pocket", "s", stop, 0.0, (4.0, 0.375))
    kinds = [w["kind"] for w in out]
    assert kinds[0] == "station" and kinds[1] == "backup" and set(kinds[2:]) == {"turn"}, kinds
    b = out[1]
    assert b["face_deg"] == 0.0 and abs(math.hypot(b["x"] - stop[0], b["y"] - stop[1]) - RV.BACKUP) < 0.01
    assert all((w["x"], w["y"]) == (b["x"], b["y"]) for w in out[2:]), "the turn happens at the back-up point"
    out2, _ = RV.station_waypoints(APP, C, M, "open", "s", (1.0, 1.5), 0.0, (1.0, 2.5))
    assert [w["kind"] for w in out2] == ["station", "turn", "turn"] or [w["kind"] for w in out2] == ["station", "turn"], "no back-up in the open"


def test_harness_plumbing():
    import harness
    from adapters.base import Command
    c = Command(np.zeros(2), 0.0, None, False, np.zeros(3), 0.0, 0.0, 0, 1, np.zeros((0, 2)))
    assert c.pad is None and c.face is False, "new Command fields default off"
    fake = types.SimpleNamespace(app=APP)
    env0 = {k: os.environ.pop(k, None) for k in ("APP_VARY", "APP_PAD", "APP_PAD_EVERY")}
    try:
        harness.Trial._route_trial(fake, 2001)
        assert fake.wps is APP.waypoints and fake.pad is None and not fake.vary_on, "default: the route file as it is"
        os.environ["APP_VARY"], os.environ["APP_PAD"] = "1", "1"
        harness.Trial._route_trial(fake, 2001)
        assert fake.vary_on and fake.wps == RV.vary(APP, APP.waypoints, 2001, C) and fake.pad is None, "seed 2001: varied, not pad"
        harness.Trial._route_trial(fake, 2005)
        assert fake.pad is not None, "seed % 5 == 0: gamepad-driven"
        assert np.allclose(fake.path[1:], [[w["x"], w["y"]] for w in fake.wps]), "the off-course line follows this trial's route"
    finally:
        for k, v in env0.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
