"""T6 (student stairs plan 5b): how sensitive is a pair to the student's scan error? Per-point std of the tracker's 63 height-scan
inputs (actor.npz norm_var[495:558], the tracker normalises x -> (x - mean) / (sqrt(var) + 1e-5)) of a pair vs the reference pair
(gaitall 32,500, the pair the student lineage was built for). Points with ratio < 0.8 see the same error in metres as a larger
input error and get a tighter edge target (written to OUT.json: "tight" = list of tracker point indices, ix * 7 + iy).
Planner: the ONNX graph's own scan normaliser, if it has one (a (187,) initializer); slab19D's attn planner has none for the scan
(only h_mu / h_sd for the 495 proprio inputs), so the planner's scan error is pair-independent.

    python t6_norm.py PAIR_DIR [REF_PAIR_DIR] OUT.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


def scan_std(pair):
    z = np.load(pathlib.Path(pair) / "actor.npz")
    return np.sqrt(z["norm_var"][495:558]) + 1e-5, z["norm_mean"][495:558]


def planner_scan_stats(pair):
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        return "onnx not installed"
    m = onnx.load(str(pathlib.Path(pair) / "planner_attn.onnx"))
    found = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer if numpy_helper.to_array(i).shape == (187,)}
    return {k: [round(float(v.min()), 4), round(float(v.max()), 4)] for k, v in found.items()} or "no (187,) normaliser in the graph"


def main():
    a = sys.argv[1:]
    pair, ref, out = (a[0], a[1], a[2]) if len(a) == 3 else (a[0], str(pathlib.Path.home() / "acp_robot_candidates/gaitall_032500"), a[1])
    s, mu = scan_std(pair)
    s0, mu0 = scan_std(ref)
    r = s / s0
    tight = [int(i) for i in np.where(r < 0.8)[0]]
    grid = np.round(r.reshape(9, 7), 2)
    R = dict(pair=str(pair), ref=str(ref), ratio_min=round(float(r.min()), 3), ratio_p50=round(float(np.median(r)), 3),
             ratio_max=round(float(r.max()), 3), tight=tight, std_cm_pair=np.round(100 * s, 2).tolist(),
             std_cm_ref=np.round(100 * s0, 2).tolist(), ratio_grid_x_by_y=grid.tolist(),
             mean_shift_cm=round(float(100 * np.abs(mu - mu0).max()), 2), planner=planner_scan_stats(pair),
             planner_ref=planner_scan_stats(ref))
    pathlib.Path(out).write_text(json.dumps(R, indent=1))
    print("T6 %s vs %s: std ratio min %.2f p50 %.2f max %.2f; %d tracker points < 0.8 %s; planner scan normaliser: %s"
          % (pathlib.Path(pair).name, pathlib.Path(ref).name, r.min(), np.median(r), r.max(), len(tight), tight, R["planner"]))


if __name__ == "__main__":
    main()
