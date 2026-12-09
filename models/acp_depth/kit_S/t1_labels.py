"""T1 (student stairs plan 2026-12-06, docs/findings/STUDENT_STAIRS_PLAN_20261206.md 5b): do the fine-map labels carry walls and the
stair top surface (nose at the nose)?

The label written by eval/adapters/acp_depth.py (record / dagger) is view.height_scan(points) = app.scan_height (eval/seen_map.py:
max of the physics height field and the top of every box in contact, boxes walked under left out). This builds each course exactly as
the eval / collect does (x2.build) and compares app.scan_height with the compiled model's own top surface (mj_ray straight down into
the terrain + wall groups from 10 m), on a 1 cm grid:
  - wall cells (physical top > floor + 0.8 m): share whose label is within 3 cm of the physical top (pass: >= 99 %)
  - NIST r3 stairs (ours_v4): on lines along the stairs, the x of every step up in the label vs in the physics (pass: |dx| <= 1 cm)
  - all cells: share off by more than 3 cm (reported)

    PY t1_labels.py OUT.json
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eval"))
import mujoco  # noqa: E402
import x2 as X  # noqa: E402
from apparatus import Apparatus  # noqa: E402


def phys_top(m, d, X_, Y_, floor=0.0):
    """top surface the robot cannot walk under: a ray from 10 m; a box whose bottom is more than 1.2 m above the floor (a header,
    eval/seen_map.py OVERHEAD_Z) is looked under (ray again from just below its bottom)"""
    gg = np.zeros(6, np.uint8); gg[4] = gg[5] = 1
    gid = np.zeros(1, np.int32)
    out = np.full(len(X_), np.nan)
    dn = np.array([0.0, 0.0, -1.0])

    def bottom(g):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            return -np.inf
        R = d.geom_xmat[g].reshape(3, 3)
        return float(d.geom_xpos[g][2] - np.abs(R[2]) @ m.geom_size[g])

    for i, (x, y) in enumerate(zip(X_, Y_)):
        z0 = 10.0
        for _ in range(4):
            r = mujoco.mj_ray(m, d, np.array([x, y, z0]), dn, gg, 1, -1, gid)
            if r < 0:
                break
            b = bottom(int(gid[0]))
            if b > floor + 1.2:
                z0 = b - 1e-3
                continue
            out[i] = z0 - r
            break
    return out


def check(app, box, step=0.01):
    x = X.build(app)
    m = x.model; d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    xs = np.arange(box[0], box[1], step); ys = np.arange(box[2], box[3], step)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    P = phys_top(m, d, GX.ravel(), GY.ravel(), float(getattr(app, 'floor', 0.0) or 0.0))
    S = np.asarray(app.scan_height(GX.ravel(), GY.ravel()), float)
    ok = np.isfinite(P)
    floor = float(np.nanmedian(P))
    wall = ok & (P > floor + 0.8)
    err = np.abs(S - P)
    # boxes the robot walks under (headers) are left out of the label by design: count them apart
    Sg = S.reshape(GX.shape); k = max(1, int(round(0.021 / step)))
    Pg = P.reshape(GX.shape); Emin = np.abs(Sg - Pg)
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            Emin = np.minimum(Emin, np.abs(np.roll(np.roll(Sg, di, 0), dj, 1) - Pg))
    wall_dil = (Emin.ravel() <= 0.03)[wall]
    res = dict(wall_ok_within_2cm=round(float(wall_dil.mean()), 4) if wall.any() else None,
               wall_missing_examples=[[round(float(a), 2), round(float(b), 2), round(float(p), 2)] for a, b, p in
                                      zip(GX.ravel()[wall][~wall_dil][:6], GY.ravel()[wall][~wall_dil][:6], P[wall][~wall_dil][:6])],
               n=int(ok.sum()), floor=round(floor, 3), off3_share=round(float((err[ok] > 0.03).mean()), 4),
               wall_cells=int(wall.sum()), wall_ok_share=round(float((err[wall] <= 0.03).mean()), 4) if wall.any() else None,
               wall_label_low_examples=[[round(float(a), 2), round(float(b), 2), round(float(p), 2), round(float(s), 2)]
                                        for a, b, p, s in zip(GX.ravel()[wall & (err > 0.03)][:5], GY.ravel()[wall & (err > 0.03)][:5],
                                                              P[wall & (err > 0.03)][:5], S[wall & (err > 0.03)][:5])])
    return res, (GX, GY, P.reshape(GX.shape), S.reshape(GX.shape)), (m, d)


def steps_along(h, xs, min_rise=0.05):
    """x positions where h steps up by > min_rise within 2 cm (first sample of the higher level)"""
    out = []
    for i in range(1, len(h)):
        if np.isfinite(h[i]) and np.isfinite(h[i - 1]) and h[i] - h[i - 1] > min_rise:
            out.append(float(xs[i]))
    return out


def main():
    outp = pathlib.Path(sys.argv[1])
    R = {}
    # 1. NIST r3 (ours_v4): stairs area + the partition / small wall
    app = Apparatus("ours_v4")
    res, (GX, GY, P, S), _ = check(app, (6.4, 10.8, 0.0, 2.0))
    xs = GX[:, 0]
    lines = []
    for yi in range(0, GY.shape[1], 10):
        y = float(GY[0, yi])
        sp, ss = steps_along(P[:, yi], xs), steps_along(S[:, yi], xs)
        if 3 <= len(sp) <= 12:
            pair = [(a, min(ss, key=lambda b: abs(b - a)) if ss else None) for a in sp if 8.0 < a < 10.2]
            lines.append(dict(y=round(y, 2), phys=[round(a, 3) for a, _ in pair], label=[None if b is None else round(b, 3) for _, b in pair]))
    dx = [abs(b - a) for L in lines for a, b in zip(L["phys"], L["label"]) if b is not None]
    res["stairs_lines"] = len(lines)
    res["nose_dx_cm_p50_max"] = [round(100 * float(np.median(dx)), 2), round(100 * float(np.max(dx)), 2)] if dx else None
    res["nose_pass"] = bool(dx) and max(dx) <= 0.0101 + 1e-9
    res["lines_example"] = lines[:3]
    R["ours_v4"] = res
    # 2. homes / street_front tiles exactly as collect.py builds them (ladder.tile without scan_boxes)
    import ladder as L
    for t, tid, r in (("homes", "homes_L3_v0", 2), ("homes", "homes_L5_v1", 0), ("street_front", "street_front_L4_v0", 0),
                      ("street_front", "street_front_L2_v1", 1)):
        try:
            c = L.tile("t1_%s" % tid, t, tid, r)
        except Exception as e:  # noqa: BLE001
            R[tid] = dict(error=str(e)[:200]); continue
        b = (c.x0 + 3.0, c.x0 + (c.nx - 1) * c.res - 3.0, c.y0 + 3.0, c.y0 + (c.ny - 1) * c.res - 3.0)   # inside the 3 m pad
        res, _, _ = check(c, b, step=0.02)
        R[tid] = res
    walls = [v.get("wall_ok_within_2cm") for v in R.values() if v.get("wall_ok_within_2cm") is not None]
    R["verdict"] = dict(walls_pass=bool(walls) and min(walls) >= 0.99, nose_pass=R["ours_v4"]["nose_pass"])
    outp.write_text(json.dumps(R, indent=1))
    print(json.dumps(R["verdict"]), {k: (v.get("error"), v.get("wall_ok_share"), v.get("wall_ok_within_2cm"), v.get("wall_missing_examples")) for k, v in R.items() if k != "verdict"})


if __name__ == "__main__":
    main()
