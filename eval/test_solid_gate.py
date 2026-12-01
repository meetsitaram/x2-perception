"""Unit test: the eval refuses any course with a height-field obstacle (user, 2026-11-30: solid objects everywhere - training,
eval, deploy simulation).

    python3 -m pytest eval/test_solid_gate.py -q        (needs the X2 model: PA_ROBOT_DIR or ~/Projects/gwbc-x2)

1. eval/solid_course.solidify: a raster-only staircase and a raster 4x4 become boxes (0 uncovered steps), the 4x4 not widened.
2. harness.solid_gate on the compiled model: the default physics (solid_prims) passes; the raw raster (PHYS_FLOOR=heightfield) and
   the old cell-box floor (PHYS_FLOOR=solid) are refused; SIM_REALISM_OVERRIDE="solid_obstacles=off" lets them through.
3. harness.py main exits 3 on a refused course.
4. fidelity: a tilted part stored level is reported.
"""
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "config"))
os.environ.setdefault("PA_ROBOT_DIR", str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
import solid_course as S  # noqa: E402
import sim_realism as SR  # noqa: E402
from ladder import Course, wp  # noqa: E402

HAVE_ROBOT = (pathlib.Path(os.environ["PA_ROBOT_DIR"]) / "mjcf" / "x2_ultra.xml").exists()


def _stairs_course():
    res, n = 0.02, 300
    g = np.zeros((n, n))
    xs = -3.0 + res * np.arange(n)
    for k in range(4):                                  # four 12 cm risers, 30 cm treads, from x = 0
        g[xs >= 0.3 * k, :] = 0.12 * (k + 1)
    g[(np.abs(xs + 1.5) <= 0.0445), :] = 0.089          # a 4x4 across the run-up, in the raster only
    c = Course("test:stairs", g, -3.0, -3.0, res, [], [-2.5, 0.0, 0.0], [wp(2.0, 0.0)], "test",
               dict(beam_lines=[dict(name="beam", a=[-1.5, -2.5], b=[-1.5, 2.5])]), pad=False)
    c.phys_grid = None
    return c


def test_solidify_stairs_and_beam():
    c = _stairs_course()
    S.CACHE = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "solid_cache_test"
    raw = S.audit(c.grid, c.x0, c.y0, c.res, [])
    assert raw > 0                                       # the raster has steps
    n, fb, fs, nb = S.course_report(c)
    assert n == 0 and nb > 0
    beams = [b for b in c.solid_boxes if b["label"] == "beam"]
    assert len(beams) == 1 and abs(beams[0]["half"][1] - 0.0445) < 1e-6
    assert fs < 0.002, (fb, fs)                          # built surface = source surface (no widened 4x4, no lost tread)


def test_fidelity_reports_lost_tilt():
    res, n = 0.02, 200
    xs = -2.0 + res * np.arange(n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    a = math.radians(10)
    src = np.where((np.abs(X) <= 0.5) & (np.abs(Y) <= 1.0), 0.2015 + np.tan(a) * X, 0.0)   # a 10 deg tilted slab 1 x 2 m
    q_tilt = [math.cos(-a / 2), 0, math.sin(-a / 2), 0]
    tilted = dict(center=[0, 0, 0.1], half=[0.5 / math.cos(a), 1.0, 0.1], quat=q_tilt)
    level = dict(tilted, quat=[1, 0, 0, 0])
    flat = np.zeros_like(src)
    _, ok = S.fidelity(src, flat, -2.0, -2.0, res, [], S.box_list([tilted]))
    _, bad = S.fidelity(src, flat, -2.0, -2.0, res, [], S.box_list([level]))
    assert bad > 10 * max(ok, 1e-4) and bad > 0.01


@pytest.mark.skipif(not HAVE_ROBOT, reason="needs the X2 MJCF (PA_ROBOT_DIR)")
@pytest.mark.parametrize("mode,refused", [("solid_prims", False), ("heightfield", True), ("solid", True)])
def test_harness_gate(mode, refused, monkeypatch):
    import x2 as X
    import harness
    monkeypatch.setenv("PHYS_FLOOR", mode)
    monkeypatch.delenv("SIM_REALISM_OVERRIDE", raising=False)
    S.CACHE = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "solid_cache_test"
    c = _stairs_course()
    m = X.build(c).model
    harness._SOLID_OK.clear()
    if refused:
        with pytest.raises(SR.RealismError, match="refused"):
            harness.solid_gate(m, c)
        monkeypatch.setenv("SIM_REALISM_OVERRIDE", "solid_obstacles=off")
        harness._SOLID_OK.clear()
        harness.solid_gate(m, c)                         # the printed override lets it through
    else:
        assert harness.solid_gate(m, c) == 0


@pytest.mark.skipif(not HAVE_ROBOT, reason="needs the X2 MJCF (PA_ROBOT_DIR)")
def test_harness_main_exits_3(tmp_path):
    env = dict(os.environ, PHYS_FLOOR="heightfield")
    env.pop("SIM_REALISM_OVERRIDE", None)
    r = subprocess.run([sys.executable, str(HERE / "harness.py"), "--adapter", "zero", "--apparatus", "ours", "--stand", "--seconds", "0.1",
                        "--out", str(tmp_path / "o")], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 3, (r.returncode, r.stdout[-600:], r.stderr[-600:])
    assert "solid_obstacles=off" in r.stdout + r.stderr
