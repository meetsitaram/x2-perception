"""CPU unit test of patch_ontop.py (ACP_PQ3_TOP_OK). Run with PYTHONPATH=<patched code dir>: python ontop_test.py <patched code dir>.
Checks: stable top landing -> code 2; toe tip within 3 cm of the edge -> code 1; heel tip past the edge -> code 1; sole support < 75 % ->
code 1; flag off -> unchanged (on-top landing = code 3 under the stance clause list, as before the patch). Pass = ALL PASS."""
import math
import os
import sys

import torch

os.environ.pop("ACP_PQ3_TOP_OK", None)
from acp import pq3 as PQ3          # noqa: E402
from acp.zones import TOE_X, HEEL_X, HALF_Y, SOLE_Z   # noqa: E402

R = {}


def check(name, ok, detail=""):
    R[name] = bool(ok)
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""), flush=True)


def heights(P, yaw, hfun, pts):
    c, s = math.cos(yaw), math.sin(yaw)
    Rb = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    w = torch.tensor(P)[None, :] + pts @ Rb.T                       # zones: P + Rb @ pt
    return hfun(w[:, 0], w[:, 1])[None, :]


def block(x0, x1, y0=-9.0, y1=9.0, z=0.15):
    return lambda x, y: torch.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), torch.full_like(x, z), torch.zeros_like(x))


def code(land, on_top, ok_top, other_bad=False, hs=False, stf=False, fs=False, giant=False, close=False):
    """The zones.py pq3 grade expression after the patch (stance clause list, ACP_PQ3_W0_CLAUSES=stance)."""
    t = lambda v: torch.tensor([v])
    land, on_top, ok_top, bad_, hs, stf_, fs_, giant_, close_ = map(t, (land, on_top, ok_top, other_bad, hs, stf, fs, giant, close))
    top_bad_, top_w0_ = PQ3.top_clause(on_top, ok_top)
    g_bad = torch.where(stf_, hs | giant_, bad_ | hs | top_bad_ | giant_ | close_)
    w0_ = stf_ | fs_ | hs | giant_ | close_ | top_w0_
    return int(torch.where(land, torch.where(g_bad, torch.where(w0_, 1, 3), 2), 0))


def code_unpatched(land, on_top, other_bad=False, hs=False, stf=False, fs=False, giant=False, close=False):
    t = lambda v: torch.tensor([v])
    land, on_top, bad_, hs, stf_, fs_, giant_, close_ = map(t, (land, on_top, other_bad, hs, stf, fs, giant, close))
    g_bad = torch.where(stf_, hs | giant_, bad_ | hs | on_top | giant_ | close_)
    w0_ = stf_ | fs_ | hs | giant_ | close_
    return int(torch.where(land, torch.where(g_bad, torch.where(w0_, 1, 3), 2), 0))


def main(code_dir):
    check("module default: ACP_PQ3_TOP_OK unset -> TOP_OK False", PQ3.TOP_OK is False)
    pts, foot, edge = PQ3.top_points(TOE_X, HEEL_X, HALF_Y, SOLE_Z)
    check("sample points: 3 lines x 29, 23 per line inside the sole, 4 edge points per tip",
          pts.shape[0] == 87 and int(foot.sum()) == 69 and int(edge.sum()) == 8, dict(P=pts.shape[0], foot=int(foot.sum()), edge=int(edge.sum())))
    top = torch.tensor([0.15])
    cases = {}
    hb = block(0.30, 0.70)
    # foot origin x0: heel tip at x0 + HEEL_X, toe tip at x0 + TOE_X
    cases["stable"] = PQ3.top_stable(heights((0.45, 0.0, 0.22), 0.0, hb, pts), top, foot, edge)
    cases["stable_yaw30"] = PQ3.top_stable(heights((0.50, 0.0, 0.22), math.radians(30), block(0.30, 0.75, -0.3, 0.3), pts), top, foot, edge)
    cases["toe_2cm"] = PQ3.top_stable(heights((0.70 - 0.02 - TOE_X, 0.0, 0.22), 0.0, hb, pts), top, foot, edge)
    cases["toe_4cm"] = PQ3.top_stable(heights((0.70 - 0.04 - TOE_X, 0.0, 0.22), 0.0, hb, pts), top, foot, edge)
    cases["heel_1cm"] = PQ3.top_stable(heights((0.30 + 0.01 - HEEL_X, 0.0, 0.22), 0.0, hb, pts), top, foot, edge)
    cases["heel_past"] = PQ3.top_stable(heights((0.30 - 0.01 - HEEL_X, 0.0, 0.22), 0.0, hb, pts), top, foot, edge)
    cases["support_67"] = PQ3.top_stable(heights((0.45, 0.0, 0.22), 0.0, block(0.30, 0.70, -9.0, 0.01), pts), top, foot, edge)
    cases["narrow_4x4"] = PQ3.top_stable(heights((0.40, 0.0, 0.22), 0.0, block(0.40, 0.49), pts), top, foot, edge)
    c = {k: bool(v[0]) for k, v in cases.items()}
    check("geometry: stable (also yawed 30 deg) / toe tip 4 cm from the edge -> stable", c["stable"] and c["stable_yaw30"] and c["toe_4cm"], c)
    check("geometry: toe tip 2 cm / heel tip 1 cm from the edge, heel past the edge, support 67 %, 9 cm 4x4 -> not stable",
          not (c["toe_2cm"] or c["heel_1cm"] or c["heel_past"] or c["support_67"] or c["narrow_4x4"]), c)
    PQ3.TOP_OK = True
    check("flag on: stable top landing -> code 2", code(True, True, c["stable"]) == 2)
    check("flag on: edge within 3 cm -> code 1 (BAD, weight 0)", code(True, True, c["toe_2cm"]) == 1)
    check("flag on: heel past the edge -> code 1", code(True, True, c["heel_past"]) == 1)
    check("flag on: support < 75 % -> code 1", code(True, True, c["support_67"]) == 1)
    check("flag on: stable top + another BAD clause (brush / clearance) -> code 3; + strike -> code 1",
          code(True, True, True, other_bad=True) == 3 and code(True, True, True, hs=True) == 1)
    check("flag on: stairs untouched (on_top ignored, strike -> 1, clean -> 2)",
          code(True, True, False, stf=True) == 2 and code(True, True, False, stf=True, hs=True) == 1)
    PQ3.TOP_OK = False
    combos = [dict(land=l_, on_top=o_, other_bad=b_, hs=h_, stf=s_, fs=f_) for l_ in (False, True) for o_ in (False, True)
              for b_ in (False, True) for h_ in (False, True) for s_ in (False, True) for f_ in (False, True)]
    same = all(code(ok_top=k_, **cb) == code_unpatched(**cb) for cb in combos for k_ in (False, True))
    check("flag off: grade identical to the unpatched expression (all 128 clause combinations, ok_top either way)", same)
    check("flag off: on-top landing stays code 3 even when stable", code(True, True, True) == 3)
    src = open(os.path.join(code_dir, "acp", "zones.py")).read()
    check("zones.py patched: top_clause used, old g_bad expression gone, w0_ carries top_w0_",
          "top_bad_, top_w0_ = PQ3.top_clause(on_top, ok_top_)" in src and "bad_ | hs | on_top | giant_ | close_)" not in src
          and "close_ | top_w0_" in src)
    print("ALL PASS" if all(R.values()) else "SOME FAILED", flush=True)
    return all(R.values())


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
