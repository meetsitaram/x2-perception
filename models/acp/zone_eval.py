"""Buffer-zone geometry of desktop eval walks (user, 2026-11-29: "have a evaluation metric - that measures if the steps slowly start to
be away from these zones and learn to go higher above the zones"). Reads the recorded trajectories of a ladder run (route probe:
<out>/routes/ladder/tp/<test>/traj/*.npz), rebuilds each course, and runs the training's zone geometry (models/acp/code/acp/zones.py,
the same code, metrics at stage 0) on every walk: per section the toe-to-face distance at touchdown / lift-off, sole height over the
face top at the face line, the share of crossing swings within 5 / 10 / 15 cm of the edge, the share of crossings that land on the
obstacle, the share of steps standing still away from a station. Strikes come from the eval's own side hits (events.csv), not here.

    python3 models/acp/zone_eval.py <ladder_dir> --out <json>     (CPU only; run under systemd-run --user --scope -p MemoryMax=...)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ.setdefault("ACP_ZONE", "1")
os.environ["ACP_ZONE_STAGE"] = "0"
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(HERE / "code"))
import torch  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("acp_zones", HERE / "code" / "acp" / "zones.py")
Z = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(Z)


class _Terr:
    raster = None

    def __init__(self, app):
        self.app = app

    def height(self, wx, wy, clip):
        h = self.app.height(wx.numpy().ravel(), wy.numpy().ravel())
        return torch.as_tensor(np.asarray(h, np.float32)).view(wx.shape)


def walk(zn, x, m, d, app, tr, fam_i):
    import mujoco
    r = np.load(tr)
    q, wp, load, t = r["qpos"], r["wp"].astype(int), r["load"], r["t"]
    if len(q) < 3:
        return None
    wps = app.waypoints
    zf_sum = zh_sum = None
    c_prev = torch.ones(1, 9, dtype=torch.bool); air = torch.zeros(1, 9, dtype=torch.long)
    zn.reset(torch.tensor([0]))
    for k in range(1, len(q)):
        d.qpos[:] = q[k]; mujoco.mj_kinematics(m, d)
        P = torch.zeros(1, 9, 3); Rb = torch.eye(3).repeat(1, 9, 1, 1)
        for j, b in enumerate(x.foot_ids):
            P[0, j] = torch.as_tensor(d.xpos[b]); Rb[0, j] = torch.as_tensor(d.xmat[b].reshape(3, 3))
        Rp = torch.as_tensor(d.xmat[1].reshape(3, 3)).float().unsqueeze(0)
        w = wps[min(wp[k], len(wps) - 1)]
        gxy = torch.tensor([[w["x"] - q[k, 0], w["y"] - q[k, 1]]], dtype=torch.float32)
        dist = gxy.norm(dim=-1)
        dt = max(float(t[k] - t[k - 1]), 1e-3)
        speed = torch.tensor([float(np.hypot(*(q[k, :2] - q[k - 1, :2]))) / dt])
        c = torch.zeros(1, 9, dtype=torch.bool); c[0, :2] = torch.as_tensor(load[k] > 20.0)
        Fz = torch.zeros(1, 9); Fz[0, :2] = torch.as_tensor(load[k])
        pen, zf, zh = zn.step(torch.ones(1, dtype=torch.bool), torch.as_tensor(q[k, :3]).float().unsqueeze(0), Rp, Rb, P, c, c_prev, air,
                              Fz, torch.zeros(1, 9), dist, gxy, speed, torch.tensor([fam_i]), zn.F, torch.tensor([k + 5]), 0.2)
        air = torch.where(c, torch.zeros_like(air), air + 1); c_prev = c
        zf_sum = zf if zf_sum is None else zf_sum + zf
        zh_sum = zh if zh_sum is None else zh_sum + zh
    return zf_sum, zh_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ladder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import mujoco
    import ladder as L
    import x2 as X
    tests = sorted(p for p in pathlib.Path(a.ladder).glob("*/tp_*") if (p / "traj").is_dir())
    secs = sorted({re.match(r"tp_(.+)_([^_]+)_r(\d+)$", p.name).group(1) for p in tests})
    F = len(secs)
    ZF, ZH = torch.zeros(F, len(Z.COLS)), torch.zeros(F, 3, Z.NB)
    for p in tests:
        ttype, tid, route = re.match(r"tp_(.+)_([^_]+)_r(\d+)$", p.name).groups()
        try:
            course = L.tile(p.name, ttype, tid, int(route))
            x = X.build(course)
        except Exception as e:                                   # a course that does not build is skipped
            print("skip", p.name, str(e)[:100], flush=True)
            continue
        m = x.model; d = mujoco.MjData(m)
        env = types.SimpleNamespace(dev="cpu", N=1, terrain=_Terr(course), motion=types.SimpleNamespace(clip_id=torch.zeros(1, dtype=torch.long)),
                                    f=torch.zeros(1, dtype=torch.long))
        zn = Z.Zones(env); zn.F = F
        for tr in sorted((p / "traj").glob("*.npz")):
            res = walk(zn, x, m, d, course, tr, secs.index(ttype))
            if res is not None:
                ZF += res[0]; ZH += res[1]
    out = Z.family_logs(secs, ZF, ZH)
    json.dump(out, open(a.out, "w"), indent=1)
    for s in [""] + ["/" + f for f in secs]:
        keys = ("zone/crossings", "zone/cross_within_05cm", "zone/cross_within_10cm", "zone/margin_toe_mean", "zone/margin_toe_p10",
                "zone/touch_toe_to_face_p10", "zone/lift_toe_to_face_p10", "zone/landed_on_top_share", "zone/still_share")
        print((s or "/all").ljust(22), " ".join(f"{k.split('/')[1]}={out.get(k + s)}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
