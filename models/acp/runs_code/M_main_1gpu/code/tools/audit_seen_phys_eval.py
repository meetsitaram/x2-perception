"""Seen vs physical ground height on the common eval's courses (2026-12-01; user: "make sure such discrepancies don't creep up into
training or evals and result in sim to real gap"). Same test as tools/audit_seen_phys.py, on what the eval builds:

seen     = what the eval's height scan gives the policy (eval/adapters/base.py height_scan): course.scan_height if the course has one
           (ladder step-2 tiles: walk raster + floor-standing box tops, eval/ladder.py add_scan_raster), else course.height (the walk
           raster, eval/apparatus.py).
physical = what eval/x2.py builds in solid mode: the height field course.phys_grid + every solid box course.solid_boxes
           (eval/solid_course.py ensure), boxes the robot can walk under (more than 1.8 m over the ground) left out.
Points every 0.1 m along spawn -> waypoints and 0.3 / 0.6 m to both sides; off = seen more than 3 cm outside the physical heights within
one cell; points 1.2 m or more above the route's ground (inside a wall) not counted.

  python tools/audit_seen_phys_eval.py [ours] [ladder:<test> ...] [--all-ladder] [--out OUT.json]
"""
import argparse, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
sys.path.insert(0, CODE); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "eval"))
import audit_seen_phys as A
from gear_sonic.supermimic.terrain import Terrain
from acp.route_seen import overhead


def audit_course(name):
    import ladder, solid_course
    app = ladder.load_course(name)
    solid_course.ensure(app)
    res = app.res
    path = np.asarray(app.path() if hasattr(app, "path") else [app.spawn[:2]] + [w[:2] for w in app.waypoints], float)[:, :2]
    P, _ = A.side_points(np.c_[path, np.zeros(len(path))])
    seen_f = getattr(app, "scan_height", None) or app.height
    seen = np.asarray(seen_f(P[:, 0], P[:, 1]), float)
    PH = (app.x0, app.y0, res, np.asarray(app.phys_grid, np.float32))
    boxes = [dict(center=list(b["center"]), half=[max(float(v), 0.005) for v in b["half"]], quat=list(b["quat"])) for b in app.solid_boxes]
    keep = [b for b, o in zip(boxes, overhead(boxes, PH[3], PH[:3], A.DEV, A.PHYS_CLEAR)) if not o] if boxes else []
    T = Terrain(["p"], {"p": keep}, A.DEV, "", world_slots=True)
    offs = [np.array([a, b]) * res for a in (-1, 0, 1) for b in (-1, 0, 1)]
    ctr = np.stack([PH[0] + np.round((P[:, 0] - PH[0]) / res) * res, PH[1] + np.round((P[:, 1] - PH[1]) / res) * res], -1)
    ph = np.stack([np.maximum(A.ras(PH, Q), A._th(T, 0, Q)) for Q in [P + o for o in offs] + [ctr]])
    zref = np.repeat(ph[4].reshape(-1, 5)[:, 2], 5) if len(P) % 5 == 0 else ph[4]           # the route centre line's ground
    stand, off, worst = A.judge(seen, ph, zref)
    k = np.argsort(-np.where(off, np.maximum(ph.min(0) - seen, seen - ph.max(0)), 0))[:5]
    ex = [dict(x=round(float(P[i, 0]), 2), y=round(float(P[i, 1]), 2), seen=round(float(seen[i]), 3), phys_lo=round(float(ph[:, i].min()), 3),
               phys_hi=round(float(ph[:, i].max()), 3)) for i in k if off[i]]
    return dict(course=name, n=int(stand.sum()), off=int(off.sum()), worst=worst, scan="scan_height" if getattr(app, "scan_height", None) else "walk raster",
                boxes=len(boxes), examples=ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("courses", nargs="*"); ap.add_argument("--all-ladder", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    names = a.courses or ["ours"]
    if a.all_ladder:
        import ladder
        names += ["ladder:" + t for s in (1, 2) for t in ladder.STEPS[s]]
    rows = []
    for n in names:
        try:
            r = audit_course(n)
        except Exception as e:                                        # a course that cannot be built here is reported, not skipped silently
            r = dict(course=n, error="%s: %s" % (type(e).__name__, e))
        rows.append(r)
        print(json.dumps(r)[:400], flush=True)
    good = [r for r in rows if "error" not in r]
    print("== eval courses: %d audited (%d errors), %d with points off, %d of %d points off, worst %.2f m"
          % (len(good), len(rows) - len(good), sum(r["off"] > 0 for r in good), sum(r["off"] for r in good), sum(r["n"] for r in good),
             max([r["worst"] for r in good] + [0.0])))
    if a.out:
        json.dump(rows, open(a.out, "w"))


if __name__ == "__main__":
    main()
