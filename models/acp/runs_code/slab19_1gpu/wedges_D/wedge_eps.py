"""Wedge-field episodes on NIST r3 (course ours_v4) for one pair, det, NOMINAL protocol, perfect maps, planner + foothold_clean +
tracker (course.py "clean", as scorer_D does). 2026-12-06, wedge face arcs (user: "let's do arc plots on wedges").

Routes (all through the 16-wedge field x 3.66-6.10, y 0.00-2.44; driven by the harness route driver, kind "pass" waypoints):
  off_<k>   the official route's wedge section: spawn (3.30, 1.85) heading +x, waypoints 11..22 of route.json then (7.0, 0.64)
  offt_<k>  the same WITH the route's in-place turn stations (B2 / B1, as the eval), 6 spawns (slab19W 2026-12-07)
  (sn_ / ns_ / dg_ start outside the field walls: not valid routes; wedge_arcs.py skips them; use --only)
  we_<y>    west -> east rows, spawn x 3.35         sn_<x>  south -> north columns, spawn y -0.45
  ns_<x>    north -> south columns, spawn y 2.80    ew_<y>  east -> west rows, spawn x 6.50
  dg_<i>    diagonals
Output in sim_D.py's layout (OUT/jobs, OUT/traj, OUT/plan), family "nist" so analyze_D.replay rebuilds the same scene.

    PY wedge_eps.py --pair DIR --out DIR [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import resource
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scorer_D"))
import course as C  # noqa: E402
import sim_D as SD  # noqa: E402

SECS = 45.0
SECS_TURNS = 90.0                                              # offt_*: the turn stations take ~20-40 s more


def routes():
    R = {}
    for k in range(3):
        R["off_%d" % k] = ((3.30, 1.85), None, "official")
    for k, (x, y) in enumerate(((3.30, 1.85), (3.25, 1.75), (3.35, 1.95), (3.20, 1.85), (3.30, 1.70), (3.30, 2.00))):
        R["offt_%d" % k] = ((x, y), None, "official_turns")    # slab19W: the official wedge section WITH its in-place turns (B2 / B1)
    for y in (1.45, 1.60, 1.83, 2.00, 2.20):
        R["we_%.2f" % y] = ((3.35, y), [(6.40, y) if y < 1.8 else (6.0, y), (6.40, 1.2) if y >= 1.8 else (6.8, y)], None)
    for x in (3.85, 4.05, 4.40, 4.65, 4.95, 5.20, 5.45, 5.70, 5.95):
        R["sn_%.2f" % x] = ((x, -0.45), [(x, 2.80)] if x < 5.5 else [(x, 2.25)], None)
    for x in (3.95, 4.30, 4.60, 4.90, 5.25):
        R["ns_%.2f" % x] = ((x, 2.80), [(x, -0.45)], None)
    for y in (0.20, 0.45, 0.80, 1.05):
        R["ew_%.2f" % y] = ((6.50, y), [(3.80, y)], None)
    for y in (1.35, 1.65):
        R["ew_%.2f" % y] = ((6.50, y), [(3.40, y)], None)
    R["dg_0"] = ((3.75, -0.45), [(5.40, 2.80)], None)
    R["dg_1"] = ((4.40, -0.45), [(5.50, 2.80)], None)
    R["dg_2"] = ((6.45, -0.30), [(3.95, 2.80)], None)
    R["dg_3"] = ((6.45, 0.90), [(3.95, 2.80)], None)
    R["dg_4"] = ((3.95, 2.80), [(6.45, 0.00)], None)
    return R


def wp(x, y, name):
    return dict(name=name, x=float(x), y=float(y), heading_deg=None, hold_s=0.0, section="ramps", kind="pass", fixed=False)


def work(job):
    name, k = job
    resource.setrlimit(resource.RLIMIT_AS, (10 << 30, 10 << 30))
    out = pathlib.Path(os.environ["BST_OUT"])
    try:
        SD.common_env()
        import x2 as X
        import harness as Hn
        SD.wrap_adapter(False, k)
        app = SD.nist_app()
        (sx, sy), wps, kind = routes()[name]
        if kind == "official_turns":
            wps_d = [dict(w) for w in app.waypoints[11:23]] + [wp(7.0, 0.64, "out")]
        elif kind == "official":
            w0 = [dict(w) for w in app.waypoints[11:23]]
            for w in w0:
                w.update(hold_s=0.0, kind="pass", heading_deg=None, heading_tol_deg=None, fixed=False)
            wps_d = w0 + [wp(7.0, 0.64, "out")]
        else:
            wps_d = [wp(x, y, "w%d" % i) for i, (x, y) in enumerate(wps)]
        hx, hy = wps_d[0]["x"] - sx, wps_d[0]["y"] - sy
        app.spawn = [sx, sy, math.degrees(math.atan2(hy, hx))]
        app.waypoints = wps_d
        app.sections = [s for s in app.sections if any(w.get("section") == s for w in wps_d)]  # harness 2026-12: needs every section used
        adapter = Hn.load_adapter(os.environ["PROBE_ADAPTER"], None)
        names = X.joint_names_of(X.robot_dir() / "mjcf" / "x2_ultra.xml")
        x = X.build(app, adapter.plant(names))
        tr = Hn.Trial(x, app, adapter, x.model.body_mass.copy(), x.model.body_inertia.copy())
        t0 = time.time()
        r = tr.run(98000 + k, Hn.NOMINAL, SECS_TURNS if kind == "official_turns" else SECS, record=True, prestand=SD.T_ON)
    except Exception:
        import traceback
        (out / "errors").mkdir(parents=True, exist_ok=True)
        open(out / "errors" / (name + ".txt"), "w").write(traceback.format_exc())
        return name, "ERROR", 0.0
    a = Hn._slab19D_last
    for sub in ("traj", "jobs", "plan"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jn = "wedge__" + name
    tr.save_traj(out / "traj" / (jn + ".npz"))
    np.savez_compressed(out / "plan" / (jn + ".npz"), t=np.array(a._plan_t, np.float32), p=np.array(a._plan, np.float32))
    reason = r.get("reason")
    res = dict(job=jn, family="nist", geom="nist", route=name, k=k, seed=k, mode="det", reason=reason,
               fall=reason is not None and str(reason).startswith("fall"), success=bool(r.get("headline_success", reason == "success")),
               waypoints_reached=r.get("waypoints"), of=r.get("of"), edges=[], logs=[], spawn=app.spawn,
               waypoints=[[w["x"], w["y"]] for w in wps_d], t_on=SD.T_ON, sim_s=float(tr.d.time), wall_s=round(time.time() - t0, 1),
               pair=os.environ.get("ACP_HANDOVER_DIR"), clean_stats=getattr(a, "clean_stats", None))
    json.dump(res, open(out / "jobs" / (jn + ".json"), "w"), default=float)
    return name, reason, res["wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--cache", default=str(C.REPO / "eval/out/slab19/solid_cache"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["BST_OUT"] = str(out)
    os.environ["BROAD_MODE"] = "det"
    os.environ.pop("BST_MAPS", None)
    os.environ.pop("BST_PHYS", None)
    C.setup(pathlib.Path(a.pair).resolve(), a.cache)
    names = list(routes())
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    jobs = [(n, i) for i, n in enumerate(names) if not (out / "jobs" / ("wedge__" + n + ".json")).exists()]
    print("%d jobs" % len(jobs), flush=True)
    SD.prebuild("nist")
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n, why, w in pool.imap_unordered(work, jobs):
            print("%-14s %-40s %6.0f s" % (n, str(why)[:40], w), flush=True)


if __name__ == "__main__":
    main()
