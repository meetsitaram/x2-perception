"""Touchdown foothold log (Q_stairs, 2026-12-05; LOGGING ONLY: nothing here enters a reward, an observation or the planner).

User (2026-12-05): "if it is flat, our tracker is not learning as much as planner asked for". The planner-to-tracker miss read
from track_planned_contact (sigma 1 m) is a lower bound over every step, swing included. This logs it where it matters:

  touchdown miss   at contact onset of a foot (measured force goes over FORCE_MIN), |sole point - the planner's current target
                   for that foot|, horizontal (and 3-D), only when the planner marks that foot in contact (m_b); per goal family:
                   mean, and p90 from a 1 cm histogram (0-NB cm, last bin = NB cm and more).
  support share    at the same touchdowns, the share of a sole grid (the training foot box, heel -0.072 .. toe 0.148 m, +-0.065 m,
                   9 x 6 points, ~2.75 x 2.6 cm) whose ground (bilinear raster + boxes, as zones.py reads it) is within DROP below
                   the sole point; "edge" = support < EDGE_SUP.

ACP_FH_LOG=1 turns it on (default off: env and metrics unchanged). Pure torch; env.py calls FHLog.step, train.py sums info["fh_fam"]
and writes fh_metrics(...).
"""
from __future__ import annotations

import os

import torch

ON = os.environ.get("ACP_FH_LOG", "0") == "1"
TOE_X, HEEL_X, HALF_Y, SOLE_Z = 0.148, -0.072, 0.065, -0.073      # zones.py (training foot box in the ankle_roll frame)
NX, NY = 9, 6
DROP = float(os.environ.get("ACP_FH_DROP", "0.025"))               # m: a sole point more than this above its ground is unsupported
EDGE_SUP = 0.8
NB = 60                                                            # histogram bins of 1 cm
COLS = 6                                                           # touchdowns, with target, sum miss xy, sum miss 3d, sum support, edge count


def sole_grid(dev="cpu"):
    xs = torch.linspace(HEEL_X, TOE_X, NX)
    ys = torch.linspace(-HALF_Y, HALF_Y, NY)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.flatten(), gy.flatten(), torch.full((NX * NY,), SOLE_Z)), -1).to(dev)     # (K, 3)


def support_share(P, R, clip, height_fn, grid):
    """P (n, 3) ankle_roll link origins, R (n, 3, 3) their rotations, clip (n,) clip ids; height_fn(wx (n, K), wy (n, K), clip) ->
    ground (n, K). Returns (n,) share of sole points whose ground is within DROP below them."""
    W = P[:, None, :] + torch.einsum("nij,kj->nki", R, grid)
    h = height_fn(W[..., 0], W[..., 1], clip)
    return ((W[..., 2] - h) < DROP).float().mean(-1)


class FHLog:
    def __init__(self, N, dev, height_fn):
        self.cprev = torch.ones(N, 2, device=dev)
        self.grid = sole_grid(dev)
        self.height_fn = height_fn

    def step(self, gm, done, c, pts, pw, pm, P9, R9, fam, clip, F):
        """gm (N,) goal envs, done (N,), c (N, 2) measured foot contact 0/1, pts (N, 2, 3) foot sole points, pw (N, 2, 3) planner
        targets, pm (N, 2) planner contact marks, P9 / R9 (N, 2, 3) / (N, 2, 3, 3) ankle link poses, fam (N,), clip (N,).
        Returns (F, COLS + NB) sums of this step."""
        on = (c > 0.5) & (self.cprev < 0.5) & gm[:, None]
        self.cprev = c.float().clone()
        self.cprev[done] = 1.0                                     # the spawn stance after a reset is not a touchdown
        out = torch.zeros(F, COLS + NB, device=c.device)
        if not bool(on.any()):
            return out
        e, j = on.nonzero(as_tuple=True)
        fe = fam[e]
        has = pm[e, j].float()
        d = (pts[e, j, :2] - pw[e, j, :2]).norm(dim=-1)
        d3 = (pts[e, j] - pw[e, j]).norm(dim=-1)
        sup = support_share(P9[e, j], R9[e, j], clip[e], self.height_fn, self.grid)
        vals = torch.stack((torch.ones_like(d), has, d * has, d3 * has, sup, (sup < EDGE_SUP).float()), -1)
        out[:, :COLS].index_add_(0, fe, vals)
        b = (d * 100).long().clamp(0, NB - 1)
        out[:, COLS:].index_put_((fe, b), has, accumulate=True)
        return out


def _p90(hist):
    n = float(hist.sum())
    if n <= 0:
        return float("nan")
    cum = torch.cumsum(hist, 0)
    return float((cum < 0.9 * n).sum()) / 100.0 + 0.005              # bin centre, m


def fh_metrics(acc, fams):
    """acc (F, COLS + NB) summed over an iteration -> {metric: value}; per family and "all"."""
    out = {}
    rows = [(f, acc[i]) for i, f in enumerate(fams)] + [("all", acc.sum(0))]
    for f, a in rows:
        a = a.detach().float().cpu()
        n, nt = float(a[0]), float(a[1])
        if n <= 0:
            continue
        out["fh/touchdowns/" + f] = int(n)
        out["fh/td_support_mean/" + f] = round(float(a[4]) / n, 4)
        out["fh/td_edge_share/" + f] = round(float(a[5]) / n, 4)
        if nt > 0:
            out["fh/td_miss_mean_m/" + f] = round(float(a[2]) / nt, 4)
            out["fh/td_miss3d_mean_m/" + f] = round(float(a[3]) / nt, 4)
            out["fh/td_miss_p90_m/" + f] = round(_p90(a[COLS:]), 4)
            out["fh/td_target_share/" + f] = round(nt / n, 4)
    return out
