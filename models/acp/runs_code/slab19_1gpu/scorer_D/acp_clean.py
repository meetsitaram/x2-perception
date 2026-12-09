"""ACPHandover with the slab19 foothold cleanup between the planner and the tracker (slab19 desktop scorer, 2026-12-05).

The pair's planner output for the two feet (body-yaw frame, relative to the pelvis) is turned into world targets, passed through
models/acp/runs_code/slab19_1gpu/code/acp/foothold_clean.clean with
  other = the other foot's contact point xy (ankle_roll_link + 0.038 m along the foot, the planner's foot point),
  u     = the pelvis heading (unit walking direction),
  hfn   = view.height_scan, the same walk raster the planner's 17 x 11 scan reads in this eval,
and written back in the same frame before the tracker sees it. Only valid (occupancy > 0.5) foot targets are cleaned.
Per-run counters in self.clean_stats (targets cleaned, moved, failed, mean |dz| planner z vs map z).
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code" / "acp"))
import foothold_clean as FC  # noqa: E402

from adapters.acp import ACPHandover, ContactSource  # noqa: E402
from adapters.common import heading_of  # noqa: E402

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SOLE_X = 0.038


class CleanSource(ContactSource):
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name + " + foothold_clean (slab19)"
        self.stats = dict(n=0, moved=0, failed=0, dz_sum=0.0, shift_sum=0.0)

    @property
    def adapter(self):
        return self.inner.adapter

    @adapter.setter
    def adapter(self, a):
        self.inner.adapter = a

    def reset(self, view, rng):
        self.inner.reset(view, rng)

    def __call__(self, view, cmd):
        out = self.inner(view, cmd)
        valid = np.asarray(out["valid"][:2], bool)
        if not valid.any():
            return out
        p, _, R = view.body_pose("pelvis")
        yaw = heading_of(R)
        c, s = math.cos(yaw), math.sin(yaw)
        t = np.asarray(out["target"], float).copy()
        tw = np.stack((p[0] + c * t[:2, 0] - s * t[:2, 1], p[1] + s * t[:2, 0] + c * t[:2, 1], p[2] + t[:2, 2]), 1)   # (2, 3) world
        fxy = []
        for n in FEET:
            fp, _, fR = view.body_pose(n)
            fxy.append(fp[:2] + SOLE_X * fR[:2, 0])
        other = np.stack((fxy[1], fxy[0]))                                  # left target -> right foot, right target -> left foot
        u = np.array([[c, s], [c, s]])

        def hfn(wx, wy):
            sh = wx.shape
            h = view.height_scan(np.stack((wx.reshape(-1).numpy(), wy.reshape(-1).numpy()), 1))
            return torch.as_tensor(np.asarray(h, np.float64), dtype=wx.dtype).view(sh)
        idx = np.nonzero(valid)[0]
        tt = torch.as_tensor(tw[idx], dtype=torch.float64)
        o, mv, fl = FC.clean(tt, torch.as_tensor(other[idx]), torch.as_tensor(u[idx]), hfn)
        o = o.numpy()
        h0 = hfn(tt[:, None, 0], tt[:, None, 1])[:, 0].numpy()
        st = self.stats
        st["n"] += len(idx); st["moved"] += int(mv.sum()); st["failed"] += int(fl.sum())
        st["dz_sum"] += float(np.abs(tw[idx, 2] - h0).sum())
        st["shift_sum"] += float(np.linalg.norm(o[:, :2] - tw[idx, :2], axis=1).sum())
        for k, i in enumerate(idx):                                         # back to the body-yaw frame, relative to the pelvis
            dx, dy = o[k, 0] - p[0], o[k, 1] - p[1]
            t[i] = (c * dx + s * dy, -s * dx + c * dy, o[k, 2] - p[2])
        out["target"] = t
        return out


class ACPHandoverClean(ACPHandover):
    def __init__(self):
        super().__init__()
        self.contacts = CleanSource(self.contacts)
        self.contacts.adapter = self
        self.checkpoint += " + foothold_clean"

    @property
    def clean_stats(self):
        st = dict(self.contacts.stats)
        n = max(st["n"], 1)
        return dict(targets=st["n"], moved=st["moved"], failed=st["failed"], mean_abs_dz_planner_vs_map=round(st["dz_sum"] / n, 4),
                    mean_shift_m=round(st["shift_sum"] / n, 4))
