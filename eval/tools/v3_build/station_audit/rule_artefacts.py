"""Counts of eval-rule artefacts over the two watcher plans (coordinator 2026-12-04, from the 36,000 failure review): beam crossings
< 8 cm from a beam end; start spot overlapping a step (ground 5+ cm above the spawn floor within 0.20 m: grid or box tops); a narrow
start lane (wall clearance at the spawn < 0.20 m, body height). Read-only."""
import json, sys, collections, pathlib
import numpy as np
sys.path.insert(0, "eval"); sys.path.insert(0, "eval/tools")
import ladder as L, check_routes as CR
from station_audit import disc_pts
from scipy.ndimage import map_coordinates
out = collections.defaultdict(list)
for plan in sys.argv[1:]:
    for c in json.load(open(plan))["courses"]:
        t, tid, ri = c[:3]; name = "%s_r%d" % (tid, ri)
        try:
            co = L.tile("x", t, tid, ri)
        except Exception as e:
            out["build failed"].append(name); continue
        _, bad = CR.check_beams(co)
        b = [x for x in CR.check_beams(co)[0] for cr in x["crossings"] if cr["end_clear"] < 0.08]
        if b: out["beam crossing < 8 cm from an end"].append(name)
        sx, sy = co.spawn[:2]
        hf = lambda X, Y: map_coordinates(co.grid, [(np.asarray(X) - co.x0) / co.res, (np.asarray(Y) - co.y0) / co.res], order=1, mode="nearest")
        X, Y = disc_pts(sx, sy, 0.20, 0.02)
        z0 = float(np.median(hf(X, Y)))
        top = hf(X, Y).max()
        for bx in co.boxes:
            lo, hi = bx["lo"], bx["hi"]
            m = (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1])
            if m.any() and hi[2] < z0 + 0.5: top = max(top, hi[2])
        if top - float(hf([sx], [sy])[0]) > 0.05: out["start spot overlaps a step (5+ cm within 0.20 m)"].append(name)
        g = co.height_patch(sx, sy, 0.10, np.max)
        if co.wall_clearance(sx, sy, g + 0.30, g + 1.5) < 0.20: out["start lane: wall < 0.20 m from the spawn"].append(name)
for k, v in out.items():
    print("%s: %d  %s" % (k, len(v), " ".join(v[:12])))
