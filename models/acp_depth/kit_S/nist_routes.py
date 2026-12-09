"""Training routes for the depth student on the canonical NIST r3 geometry (student stairs plan 2026-12-06, section 2).

The training tile app_nist (r3) is the same 720 boxes and physics raster as the eval course ours_v4 (eval/nist_canonical.py), so the
student's NIST episodes are run on ours_v4 with ROUTE FILES OF THEIR OWN (APP_ROUTE=route_stu_*.json, eval/apparatus.py): random
spawns and targets, never the eval route's waypoint list, seeds 7000+ (eval seeds 2000-2049 never used). The canonical guard
(nist_canonical.check_data_dir) still checks every canonical file; the route files are new files next to them (local only, NIST
geometry stays local: eval/data/apparatus/ours_v4 is git-ignored).

Families (positions in the ours_v4 frame, read from its route.json; the eval route is only used for the section names):
  stairs : spawn 0.35-1.3 m before the foot (x 6.95-7.9), y 0.25-0.70, yaw toward the foot +-15 deg; foot (8.25, ys), up (9.6, ys),
           landing (10.3, 0.55), end station on the landing (10.36, 1.56, heading 86.6, hold 1 s); ys in 0.30-0.62
  curbs  : spawn behind the door (x 2.3-2.8, y 0.9-1.5); over a 4x4 to a random point in the A1 or A2 region (+-0.2 m), back over it
  wedges : spawn x 3.7-4.0, y 0.5-1.9, across the ramps to x 5.6-6.3, y 0.5-1.9; half of them the other way round

    python nist_routes.py N_STAIRS N_CURBS N_WEDGES SEED   -> writes route_stu_<fam>_<k>.json, prints the list as JSON
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import random
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
D = REPO / "eval/data/apparatus/ours_v4"


def wp(name, x, y, section, heading=None, hold=0.0, kind="pass"):
    return dict(name=name, x=round(x, 3), y=round(y, 3), heading_deg=heading, hold_s=hold, section=section, kind=kind, fixed=False)


def yaw_to(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def make(fam, rng):
    if fam == "stairs":
        sx, sy = rng.uniform(6.95, 7.9), rng.uniform(0.25, 0.70); ys = rng.uniform(0.30, 0.62)
        spawn = [sx, sy, yaw_to((sx, sy), (8.25, ys)) + rng.uniform(-15, 15)]
        W = [wp("foot of the stairs", 8.25, ys, "stairs"), wp("up the stairs", 9.6, ys, "stairs"),
             wp("landing, turn left", 10.3, 0.55, "landing"), wp("landing end", 10.36, 1.56, "landing", heading=86.6, hold=1.0, kind="station")]
    elif fam == "curbs":
        sx, sy = rng.uniform(2.3, 2.8), rng.uniform(0.9, 1.5)
        tx, ty = (3.25, 0.32) if rng.random() < 0.5 else (3.25, 2.1)
        tx, ty = tx + rng.uniform(-0.2, 0.2), ty + rng.uniform(-0.2, 0.2)
        spawn = [sx, sy, yaw_to((sx, sy), (tx, ty)) + rng.uniform(-15, 15)]
        W = [wp("over the 4x4", tx, ty, "4x4s", heading=None, hold=0.5, kind="station"), wp("back over the 4x4", sx, sy, "4x4s", hold=0.5, kind="station")]
    else:
        a = (rng.uniform(3.7, 4.0), rng.uniform(0.5, 1.9)); b = (rng.uniform(5.6, 6.3), rng.uniform(0.5, 1.9))
        if rng.random() < 0.5:
            a, b = b, a
        spawn = [a[0], a[1], yaw_to(a, b) + rng.uniform(-15, 15)]
        mid = ((a[0] + b[0]) / 2 + rng.uniform(-0.2, 0.2), (a[1] + b[1]) / 2 + rng.uniform(-0.3, 0.3))
        W = [wp("ramps, middle", mid[0], mid[1], "ramps"), wp("across the ramps", b[0], b[1], "ramps", hold=0.5, kind="station")]
    return [round(v, 3) for v in spawn], W


def main():
    ns, nc, nw, seed = (int(v) for v in sys.argv[1:5])
    base = json.load(open(D / "route.json"))
    rng = random.Random(seed)
    names = []
    for fam, n in (("stairs", ns), ("curbs", nc), ("wedges", nw)):
        for k in range(n):
            r = copy.deepcopy(base)
            r["name"] = "student training route %s %d (seed %d; not the eval route)" % (fam, k, seed)
            r["spawn"], r["waypoints"] = make(fam, rng)
            used = [w["section"] for w in r["waypoints"]]
            r["sections"] = [x for x in base["sections"] if x in used]          # the harness scores every listed section
            if "headline_sections" in r:
                r["headline_sections"] = [x for x in r["headline_sections"] if x in used]
            for key in ("vary", "zones", "beams"):   # the eval route's variation, scoring zones and 4x4 crossing list belong to its own waypoints
                r.pop(key, None)
            f = "route_stu_%s_%03d.json" % (fam, k)
            json.dump(r, open(D / f, "w"), indent=1)
            names.append([fam, f])
    print(json.dumps(names))


if __name__ == "__main__":
    main()
