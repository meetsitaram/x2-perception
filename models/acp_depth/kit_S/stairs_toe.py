"""T5 (student stairs plan 5b, user rule 2026-12-06 "toe tucks under the next tread ... never do that"): per LANDING toe metric on the
ours_v4 (NIST r3) stairs, from harness runs with --keep-traj all (part_*/results.json, traj/<seed>.npz).

A landing = a foot's load rising through 50 N with its sole on a stair level (floor before tread 1, treads 1-5): sole bottom within
3 cm of that level's top and the sole centre on that level (x between its front - 5 cm and the next front). Measured over the first
0.1 s of the stance (the foot settles): toe tip x (front of the sole, FK) vs the NEXT nose x (front of the next level up; for tread 5
the landing deck's front, read off the r3 scan raster). Reports per level and in total: landings, share with the toe past the next
nose (toe x > nose x: toe under the next tread), share within 2 cm of it (toe x > nose x - 0.02).
Geometry constants are those of eval/out/nist_v4_app_20261206/tools/stairs_v4.py (checked against r3_walls.json 2026-12-06).

    PY stairs_toe.py [--json OUT] RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import glob
import json
import math
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
os.environ.setdefault("PA_ROBOT_DIR", str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
sys.path.insert(0, str(REPO / "eval"))
import mujoco  # noqa: E402
import x2 as X  # noqa: E402

FRONT = [8.525, 8.760, 8.995, 9.238, 9.478]; TOP = [0.201, 0.404, 0.608, 0.811, 1.014]
YLO, YHI = 0.01, 0.92
_R = np.load(REPO / "eval/data/apparatus/ours_v4/r3_scan_20mm.npz"); _G = _R["grid"]; _X0 = float(_R["x0"]); _Y0 = float(_R["y0"]); _RES = float(_R["res"])


def true_h(x, y):
    i = int(np.clip(round((x - _X0) / _RES), 0, _G.shape[0] - 1)); j = int(np.clip(round((y - _Y0) / _RES), 0, _G.shape[1] - 1))
    return float(_G[i, j])


def deck_front():
    for x in np.arange(FRONT[4] + 0.05, FRONT[4] + 0.6, 0.005):
        if true_h(x, 0.46) > TOP[4] + 0.05:
            return round(float(x), 3)
    return None


LEVEL_Z = [0.0] + TOP                                   # level 0 = floor before tread 1
NEXT = FRONT + [deck_front()]                           # next nose for level k = front of level k + 1
START = [FRONT[0] - 1.0] + FRONT                        # level k's own front (floor: 1 m before tread 1)

m = mujoco.MjModel.from_xml_path(str(X.robot_dir() / "mjcf" / "x2_ultra.xml")); d = mujoco.MjData(m)
feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
ys = np.linspace(-1, 1, 3) * X.SOLE_HALF[1]
toe = np.stack([np.full(3, X.SOLE_X + X.SOLE_HALF[0]), ys, np.full(3, -X.SOLE_Z)], 1)
sole = np.array([[sx * X.SOLE_HALF[0] + X.SOLE_X, sy * X.SOLE_HALF[1], -X.SOLE_Z] for sx in (-1, 0, 1) for sy in (-1, 1)])


def fk(Q):
    nq = min(m.nq, Q.shape[1]); T = np.zeros((len(Q), 2, 3)); S = np.zeros((len(Q), 2, 3))
    for k in range(len(Q)):
        d.qpos[:nq] = Q[k, :nq]; mujoco.mj_kinematics(m, d)
        for i, b in enumerate(feet):
            Rm = d.xmat[b].reshape(3, 3); p = d.xpos[b] + toe @ Rm.T; s = d.xpos[b] + sole @ Rm.T
            T[k, i] = [p[:, 0].max(), p[:, 1].mean(), p[:, 2].min()]; S[k, i] = [s[:, 0].mean(), s[:, 1].mean(), s[:, 2].min()]
    return T, S


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; dd = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / dd, (c + h) / dd)


def landings(trajf):
    z = np.load(trajf); t = z["t"]; Q = z["qpos"]; load = z["load"]
    on = np.nonzero((Q[:, 0] > 7.6) & (Q[:, 0] < 10.2) & (Q[:, 1] < 1.2))[0]
    if len(on) == 0:
        return []
    sel = np.arange(on[0], on[-1] + 1); T, S = fk(Q[sel]); tt = t[sel]
    dt = float(np.median(np.diff(tt))) if len(tt) > 1 else 0.02
    nset = max(1, int(round(0.1 / dt)))
    out = []
    for i in range(2):
        L = load[sel, i] if load.ndim == 2 else load[sel]
        td = np.nonzero((L[1:] > 50) & (L[:-1] <= 50))[0] + 1
        for j in td:
            w = slice(j, min(j + nset, len(sel)))
            sx, sy, sz = np.median(S[w, i, 0]), np.median(S[w, i, 1]), np.median(S[w, i, 2])
            if not (YLO < sy < YHI):
                continue
            for k in range(6):
                if NEXT[k] is None:
                    continue
                if abs(sz - LEVEL_Z[k]) < 0.03 and START[k] - 0.05 < sx < NEXT[k]:
                    tx = float(np.max(T[w, i, 0]))
                    out.append(dict(level=k, toe_minus_nose=round(tx - NEXT[k], 4), foot=i, t=round(float(tt[j]), 2)))
                    break
    return out


def summarise(D):
    parts = sorted(p for p in glob.glob(D + "/part_*") if os.path.isdir(p)) or [D + "/run"]
    trajf = {}
    for p in parts:
        if not os.path.exists(p + "/results.json"):
            continue
        for r in json.load(open(p + "/results.json")):
            if r["waypoints"] >= 29 and os.path.exists(p + "/traj/%d.npz" % r["seed"]):
                trajf[r["seed"]] = p + "/traj/%d.npz" % r["seed"]
    L = [dict(x, seed=s) for s, f in sorted(trajf.items()) for x in landings(f)]
    per = {}
    for k in range(6):
        v = np.array([x["toe_minus_nose"] for x in L if x["level"] == k])
        if len(v):
            per[k] = dict(n=int(len(v)), past=int((v > 0).sum()), within2=int((v > -0.02).sum()), p90_cm=round(100 * float(np.percentile(v, 90)), 1))
    v = np.array([x["toe_minus_nose"] for x in L if x["level"] >= 1])       # on treads (the floor before tread 1 apart)
    n = int(len(v)); past = int((v > 0).sum()) if n else 0
    lo, hi = wilson(past, n)
    return dict(run=D, trials_on_stairs=len(trajf), tread_landings=n, past=past, past_share=round(past / max(1, n), 4),
                past_ci=[round(lo, 4), round(hi, 4)], within2=int((v > -0.02).sum()) if n else 0,
                trials_with_past=len({x["seed"] for x in L if x["level"] >= 1 and x["toe_minus_nose"] > 0}), per_level=per,
                examples=[x for x in L if x["toe_minus_nose"] > 0][:5])


def main():
    a = sys.argv[1:]
    out = None
    if a and a[0] == "--json":
        out, a = a[1], a[2:]
    R = [summarise(D.rstrip("/")) for D in a]
    for r in R:
        print("%s: %d trials on the stairs, tread landings %d, toe past the next nose %d (%.1f %%, CI %.1f-%.1f), within 2 cm %d; trials with one %d; per level %s"
              % (r["run"], r["trials_on_stairs"], r["tread_landings"], r["past"], 100 * r["past_share"], 100 * r["past_ci"][0],
                 100 * r["past_ci"][1], r["within2"], r["trials_with_past"],
                 {k: "%d/%d (2cm %d)" % (v["past"], v["n"], v["within2"]) for k, v in r["per_level"].items()}))
    if out:
        pathlib.Path(out).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
