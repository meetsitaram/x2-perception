"""Map error of a student against the truth on walks driven by the true maps (eval/adapters/acp_depth.py ACPD_MODE=shadow,
files ACPD_SHADOW/ep*.npy: t, x, y, yaw, est plan 187, true plan 187, est track 63, true track 63).

    python3 models/acp_depth/shadow_error.py DIR [DIR ...]

Per directory, on the cells AHEAD of the robot (x >= 0.1 m; planner 17 x 11 from x -0.8, tracker 9 x 7 from x -0.2, 0.1 m):
mean absolute error on flat cells and on obstacle cells (true height more than 3 cm off the step's floor = the median of the
true planner grid), and the signed error on obstacle cells (minus = the obstacle is drawn too low or too late), cm.
"""
import glob
import sys

import numpy as np

for d in sys.argv[1:]:
    E = [np.load(f) for f in sorted(glob.glob(d + "/ep*.npy"))]
    if not E:
        print("%-40s no episodes" % d); continue
    a = np.concatenate(E)
    ep, tp, et, tt = a[:, 4:191], a[:, 191:378], a[:, 378:441], a[:, 441:504]
    floor = np.median(tp, 1)[:, None]
    out = []
    for est, tru, nx, ny, x0 in ((ep, tp, 17, 11, -0.8), (et, tt, 9, 7, -0.2)):
        x = np.repeat(x0 + 0.1 * np.arange(nx), ny)[None]
        ahead = (x >= 0.1 - 1e-6) & np.ones_like(tru, bool)
        ob = np.abs(tru - floor) > 0.03
        e = est - tru
        out += [100 * np.abs(e[ahead & ~ob]).mean(), 100 * np.abs(e[ahead & ob]).mean() if (ahead & ob).any() else np.nan,
                100 * e[ahead & ob].mean() if (ahead & ob).any() else np.nan]
    print("%-40s %2d walks | planner ahead: flat %.2f obstacle %.2f (signed %+.2f) | tracker ahead: flat %.2f obstacle %.2f (signed %+.2f) cm"
          % (d.rstrip("/").split("/")[-1], len(E), *out))
