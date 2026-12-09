"""slab19W probe (CPU): does wedge19.face_cost (the training rule, on a 4 cm raster like the training scan) fire on the swings that
really hit a wedge face in the eval, and stay quiet on clean ones? Replays NIST r3 eval trajectories (wedge window), rasters the 1 cm
ray-cast grid of wedge_arcs.py to 4 cm (bilinear lookup as zones._height), computes the rule per 50 Hz step for each foot in the air
(ankle pose from MuJoCo), and compares per swing: max cost vs a foot-solid face contact (|n_z| < 0.6) in that swing.
    PY probe_W.py --runs DIR[,DIR] --out JSON [--max 60] [--workers 8]   -> PROBE_W_OK in the log if the rule separates (see main)"""
import argparse
import collections
import glob
import json
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wedge_arcs as WA  # noqa: E402

KIT = HERE.parent / "code"
sys.path.insert(0, str(KIT))
os.environ["ACP_WEDGE"] = "1"
import torch  # noqa: E402
from acp import wedge19 as WG  # noqa: E402

_R = {}


def raster():
    if _R:
        return _R
    g = WA.grid()
    step = 4
    Z = g["Z"][::step, ::step]
    _R.update(Z=torch.tensor(Z, dtype=torch.float32), x0=WA.GX0, y0=WA.GY0, res=WA.RES * step)
    return _R


def hfn(x, y, clip):
    r = raster()
    G = r["Z"]
    fi, fj = (x - r["x0"]) / r["res"], (y - r["y0"]) / r["res"]
    i0, j0 = fi.floor().long(), fj.floor().long()
    ax, ay = fi - i0, fj - j0
    nx, ny = G.shape

    def at(i, j):
        return G[i.clamp(0, nx - 1), j.clamp(0, ny - 1)]
    return at(i0, j0) * (1 - ax) * (1 - ay) + at(i0 + 1, j0) * ax * (1 - ay) + at(i0, j0 + 1) * (1 - ax) * ay + at(i0 + 1, j0 + 1) * ax * ay


def episode(job):
    import mujoco
    src, meta = job
    WA.grid()
    raster()
    S = WA.AD.scene(dict(family="nist", geom="nist"))
    m, d, feet = S["m"], S["d"], S["feet"]
    z = np.load(src)
    t, Q, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
    cmd = z["cmd"] if "cmd" in z.files else np.zeros((len(t), 3))
    nq = min(m.nq, Q.shape[1])
    inw = (Q[:, 0] > WA.X0) & (Q[:, 0] < WA.X1) & (Q[:, 1] > WA.Y0) & (Q[:, 1] < WA.Y1)
    if not inw.any():
        return []
    k0, k1 = int(np.argmax(inw)), len(inw) - int(np.argmax(inw[::-1]))
    pts = WG.outline("cpu")
    prev = [None, None]
    out = []
    sw = [dict(c=0.0, bump=False, turn=False, n=0) for _ in range(2)]
    for k in range(k0, min(k1, len(t))):
        d.qpos[:nq] = Q[k, :nq]
        mujoco.mj_fwdPosition(m, d)
        bumped = [False, False]
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            fg = g2 if (g1 in S["solid"] and g2 in S["fgeom"]) else (g1 if (g2 in S["solid"] and g1 in S["fgeom"]) else None)
            if fg is not None and abs(c.frame[2]) < 0.6:
                bumped[S["fgeom"][fg]] = True
        turn = abs(cmd[k, 2]) > 0.2 and np.linalg.norm(cmd[k, :2]) < 0.15
        for i in range(2):
            P = torch.tensor(d.xpos[feet[i]], dtype=torch.float32)
            R = torch.tensor(d.xmat[feet[i]].reshape(3, 3), dtype=torch.float32)
            W = (P[None] + pts @ R.T)[None]
            air = load[k, i] < 10.0
            if air and prev[i] is not None:
                c, face, hi, _ = WG.face_cost(W, prev[i], torch.zeros(1, dtype=torch.long), hfn, torch.ones(1, dtype=torch.bool))
                sw[i]["c"] = max(sw[i]["c"], float(c[0]))
                sw[i]["n"] += 1
                sw[i]["bump"] |= bumped[i]
                sw[i]["turn"] |= turn
            if not air and sw[i]["n"] > 0:
                out.append(dict(sw[i], ep=meta["ep"], success=meta["success"]))
                sw[i] = dict(c=0.0, bump=False, turn=False, n=0)
            prev[i] = W
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    J = []
    for r in a.runs.split(","):
        J += WA.jobs_of(r, pathlib.Path(r).name)[: a.max]
    WA.grid()
    raster()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        SW = [s for L in pool.imap_unordered(episode, J) for s in L]
    res = collections.OrderedDict()
    for nm, sel in (("all", lambda s: True), ("turn", lambda s: s["turn"]), ("walk", lambda s: not s["turn"])):
        b = [s for s in SW if sel(s) and s["bump"]]
        nb = [s for s in SW if sel(s) and not s["bump"]]
        res[nm] = dict(swings=len(b) + len(nb), bumped=len(b), fired_on_bumped=float(np.mean([s["c"] > 0 for s in b])) if b else None,
                       fired_on_clean=float(np.mean([s["c"] > 0 for s in nb])) if nb else None,
                       cost_bumped_mean=float(np.mean([s["c"] for s in b])) if b else None,
                       cost_clean_mean=float(np.mean([s["c"] for s in nb])) if nb else None)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))
    al = res["all"]
    ok = al["fired_on_bumped"] is not None and al["fired_on_bumped"] >= 0.5 and al["fired_on_bumped"] > 1.5 * (al["fired_on_clean"] or 0.0)
    print("PROBE_W_OK" if ok else "PROBE_W_FAIL")


if __name__ == "__main__":
    main()
