"""Check of the training's strike / graze detector (models/acp/code/acp/zones.py) against the eval's own contact events.

Recorded eval walks (ladder dirs with traj/<seed>.npz and events.csv) are replayed: foot contact forces from MuJoCo inverse dynamics
(qvel, qacc by finite differences of the 50 Hz qpos), heights from the course (with its obstacle boxes), then the training detector.
Its strike / graze events are matched (+-0.1 s, same foot) to the eval's foot_side events (side hits) and edge_landing events.

    python3 models/acp/strike_validate.py <ladder_dir> [<ladder_dir> ...]     (CPU; run in a memory-capped scope)
"""
from __future__ import annotations

import csv
import os
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.argv0 = sys.argv[:]
os.environ["ACP_ZONE_STAGES"] = "0:0:0:1"                # strike cost > 0 so strike_pen is filled (no effect on detection)
import zone_eval as E  # noqa: E402  (sets up paths and loads zones.py)
import torch  # noqa: E402

Z = E.Z


foot_forces = E.foot_forces


def run(ladder):
    import mujoco
    import ladder as L
    import x2 as X
    tot = dict(walks=0, strikes=0, grazes=0, eval_side=0, eval_edge=0, match_side=0, match_edge=0, extra=0)
    for p in sorted(pathlib.Path(ladder).glob("*/*")):
        if not (p / "traj").is_dir() or not (p / "events.csv").exists():
            continue
        course = next(L.STEPS[k][p.name] for k in L.STEPS if p.name in L.STEPS[k])()
        x = X.build(course); m = x.model; d = mujoco.MjData(m)
        ev = list(csv.DictReader(open(p / "events.csv")))
        for tr in sorted((p / "traj").glob("*.npz")):
            seed = tr.stem
            r = np.load(tr); q = r["qpos"].astype(float); t = r["t"]; wp = r["wp"].astype(int); load = r["load"]
            dt = float(np.median(np.diff(t)))
            F = foot_forces(m, d, x, q, dt)
            env = types.SimpleNamespace(dev="cpu", N=1, terrain=E._Terr(course), motion=types.SimpleNamespace(clip_id=torch.zeros(1, dtype=torch.long)),
                                        f=torch.zeros(1, dtype=torch.long))
            zn = Z.Zones(env); zn.F = 1
            mine = []
            c_prev = torch.ones(1, 9, dtype=torch.bool); air = torch.zeros(1, 9, dtype=torch.long)
            wps = course.waypoints
            for k in range(1, len(q) - 1):
                d.qpos[:] = q[k]; mujoco.mj_kinematics(m, d)
                P = torch.zeros(1, 9, 3); Rb = torch.eye(3).repeat(1, 9, 1, 1)
                for j, b in enumerate(x.foot_ids):
                    P[0, j] = torch.as_tensor(d.xpos[b]); Rb[0, j] = torch.as_tensor(d.xmat[b].reshape(3, 3))
                Rp = torch.as_tensor(d.xmat[1].reshape(3, 3)).float().unsqueeze(0)
                w = wps[min(wp[k], len(wps) - 1)]
                gxy = torch.tensor([[w["x"] - q[k, 0], w["y"] - q[k, 1]]], dtype=torch.float32)
                fz = np.abs(F[k, :, 2]); fxy = np.linalg.norm(F[k, :, :2], axis=-1)
                c = torch.zeros(1, 9, dtype=torch.bool); c[0, :2] = torch.as_tensor(fz > 1.0)
                Fz = torch.zeros(1, 9); Fxy = torch.zeros(1, 9); Fz[0, :2] = torch.as_tensor(fz); Fxy[0, :2] = torch.as_tensor(fxy)
                vel = torch.tensor([[(q[k + 1, 0] - q[k - 1, 0]) / (2 * dt), (q[k + 1, 1] - q[k - 1, 1]) / (2 * dt), 0.0]])
                before = (zn.hit_age.clone(),)
                zn.step(torch.ones(1, dtype=torch.bool), torch.as_tensor(q[k, :3]).float().unsqueeze(0), Rp, Rb, P, c, c_prev, air, Fz, Fxy,
                        gxy.norm(dim=-1), gxy, vel[:, :2].norm(dim=-1), torch.zeros(1, dtype=torch.long), 1, torch.tensor([k + 5]), 0.2, v=vel)
                newev = (zn.hit_age[0] == 0) & (before[0][0] != 0)
                for j in range(2):
                    if bool(newev[j]):
                        mine.append((float(t[k]), j))
                air = torch.where(c, torch.zeros_like(air), air + 1); c_prev = c
            ref_side = [(float(e["t_s"]), e["side"]) for e in ev if e["seed"] == seed and e["kind"] == "foot_side"]
            ref_edge = [(float(e["t_s"]), e["side"]) for e in ev if e["seed"] == seed and e["kind"] == "edge_landing"]
            tot["walks"] += 1; tot["eval_side"] += len(ref_side); tot["eval_edge"] += len(ref_edge); tot["strikes"] += len(mine)
            used = set()
            for tt, side in ref_side:
                hit = [i for i, (tm, j) in enumerate(mine) if abs(tm - tt) <= 0.1 and i not in used]
                if hit:
                    tot["match_side"] += 1; used.add(hit[0])
            for tt, side in ref_edge:
                hit = [i for i, (tm, j) in enumerate(mine) if abs(tm - tt) <= 0.1 and i not in used]
                if hit:
                    tot["match_edge"] += 1; used.add(hit[0])
            tot["extra"] += len(mine) - len(used)
            print(f"{p.name} seed {seed}: mine {[(round(a, 2), b) for a, b in mine]} eval side {[(round(a, 2), b) for a, b in ref_side]} edge {[(round(a, 2), b) for a, b in ref_edge]}", flush=True)
    print(ladder, tot, flush=True)


if __name__ == "__main__":
    for lad in sys.argv0[1:]:
        run(lad)
