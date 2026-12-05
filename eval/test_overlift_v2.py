"""Unit tests for the overlift v2 reference in eval/strict_clean.py (2026-12-03).

v2: a crossing swing's clearance is measured above max(obstacle top, lift-off surface, landing surface); v1 (obstacle top only)
is kept as clear_m_v1. Synthetic cases need no simulator; the real case (C 33,000 single_beams L7_v2 r4 seed 5150, left foot,
v1 21.0 cm) needs the saved trajectory and the env of eval/out/overlift_v2_recompute.sh; it is skipped when that is missing.
Run:  python eval/test_overlift_v2.py [path/to/strict_clean.py]
"""
import importlib.machinery
import importlib.util
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SC_PATH = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "strict_clean.py"
spec = importlib.util.spec_from_file_location("strict_clean_under_test", SC_PATH,
                                              loader=importlib.machinery.SourceFileLoader("strict_clean_under_test", str(SC_PATH)))
sc = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(HERE))
spec.loader.exec_module(sc)


class FakeGeo:
    """Axis-aligned boxes on a floor at z = 0; the API subset _overlift uses."""

    def __init__(self, boxes):            # boxes: list of (label, (x0, y0, z0), (x1, y1, z1))
        self.lab = [b[0] for b in boxes]
        self.lo = np.array([b[1] for b in boxes], float)
        self.hi = np.array([b[2] for b in boxes], float)
        self.is_top = np.ones(len(boxes), bool)

    def rect_dist(self, k, xy):
        d = np.maximum(self.lo[k, :2] - xy, xy - self.hi[k, :2])
        return d.max(1)

    def vext(self, k):
        return float(self.hi[k, 2] - self.lo[k, 2])

    def surface(self, xy, zcap):
        z = np.zeros(len(xy))
        idx = -np.ones(len(xy), int)
        for k in range(len(self.lab)):
            inside = (self.rect_dist(k, xy) <= 0) & (self.hi[k, 2] <= zcap) & (self.hi[k, 2] > z)
            z[inside], idx[inside] = self.hi[k, 2], k
        return z, idx


SOLE = np.array([[x, y, 0.0] for x in np.linspace(-0.1125, 0.1125, 15) for y in np.linspace(-0.05, 0.05, 5)])


def swing(geo, x0, z0, x1, z1, peak, n=60):
    """Sole-centre path from (x0, z0) to (x1, z1): straight in x, ramps of 15 % of the swing either side of a plateau at `peak`."""
    u = np.linspace(0, 1, n)
    xs = x0 + (x1 - x0) * u
    base = z0 + (z1 - z0) * u
    zz = np.minimum(peak, np.minimum(z0 + (peak - z0 + 0.02) * u / 0.15, z1 + (peak - z1 + 0.02) * (1 - u) / 0.15))   # plateau at peak
    feet = [[(np.array([x, 0.0, z]), np.eye(3)), (np.array([x, 0.3, 0.0]), np.eye(3))] for x, z in zip(xs, zz)]
    WT = feet[-1][0][0] + SOLE
    zs, idx = geo.surface(WT[:, :2], WT[:, 2] + 0.03)
    sup = (WT[:, 2] - zs) <= sc.SUP_TOL
    return sc._overlift(geo, feet, SOLE, 0, 0, n - 1, None, None, zs, sup, idx, None, "single_beams"), xs, zz


def test_floor_to_floor_unchanged():
    geo = FakeGeo([("beam_a", (0.50, -0.5, 0.0), (0.59, 0.5, 0.09))])          # lone 4x4 on the floor
    ol, _, _ = swing(geo, 0.20, 0.0, 0.85, 0.0, peak=0.22)
    assert ol is not None and ol["kind"] == "cross_beam", ol
    assert abs(ol["clear_m"] - ol["clear_m_v1"]) < 1e-9, ol
    return "floor-to-floor 4x4: v1 %.1f cm, v2 %.1f cm (unchanged)" % (100 * ol["clear_m_v1"], 100 * ol["clear_m"])


def test_step_down_from_stack_over_4x4():
    geo = FakeGeo([("beam_stack", (-0.3, -0.5, 0.0), (0.25, 0.5, 0.215)),     # lift-off top 21.5 cm
                   ("beam_a", (0.55, -0.5, 0.0), (0.64, 0.5, 0.09))])         # 4x4 passed over, landing on the floor
    ol, _, _ = swing(geo, 0.05, 0.215, 0.95, 0.0, peak=0.225)
    assert ol is not None, ol
    assert ol["clear_m_v1"] > 0.10, ol                                         # v1 calls this an overlift
    assert ol["clear_m"] < 0.05 and not ol["overlift"], ol                     # v2 does not
    return "step down from 21.5 cm stack over a 4x4: v1 %.1f cm -> v2 %.1f cm (%s)" % (100 * ol["clear_m_v1"], 100 * ol["clear_m"], ol["kind"])


def test_step_up_onto_beam():
    geo = FakeGeo([("beam_top", (0.55, -0.5, 0.0), (1.2, 0.5, 0.15))])         # step up onto a 15 cm top
    ol, xs, zz = swing(geo, 0.20, 0.0, 0.85, 0.15, peak=0.21)
    assert ol is not None and ol["kind"] == "level_up", ol
    low = np.array([z for z in zz])                                            # sole is flat: lowest point = centre z
    expect = float((low - 0.15).max())                                         # reference = the landing top
    assert abs(ol["clear_m"] - round(expect, 3)) < 1e-3 and abs(ol["z_land_m"] - 0.15) < 1e-6, (ol, expect)
    return "step up onto a 15 cm beam: reference = landing top %.1f cm, clearance %.1f cm (v1 %.1f)" % (
        100 * ol["z_land_m"], 100 * ol["clear_m"], 100 * ol["clear_m_v1"])


def test_real_c33000_l7v2_r4_s5150():
    rd = HERE / "out" / "gaitall_033000_routes" / "ladder" / "tp" / "tp_single_beams_single_beams_L7_v2_r4"
    if not (rd / "traj" / "5150.npz").exists() or "PA_TERRAIN_DIR" not in os.environ:
        return "SKIPPED real case (no trajectory or env)"
    m = sc.NAME_RE.match(rd.name)
    course = sc._course(m.group(1), m.group(2), int(m.group(3)))
    o = sc.analyse(rd, m.group(1), course, 5150)
    hit = [x for x in o["overlifts"] if abs(x["clear_m_v1"] - 0.21) < 0.006]
    assert hit, [(x["foot"], x["clear_m_v1"], x["clear_m"]) for x in o["overlifts"]]
    x = hit[0]
    assert x["clear_m"] < 0.15, x
    return "C 33,000 L7_v2 r4 s5150 %s foot: v1 %.1f cm -> v2 %.1f cm (lift-off %.1f, landing %.1f cm, %s)" % (
        x["foot"], 100 * x["clear_m_v1"], 100 * x["clear_m"], 100 * x["z_lift_m"], 100 * x["z_land_m"], x["kind"])


if __name__ == "__main__":
    for t in (test_floor_to_floor_unchanged, test_step_down_from_stack_over_4x4, test_step_up_onto_beam, test_real_c33000_l7v2_r4_s5150):
        print("PASS", t.__name__, "|", t())
