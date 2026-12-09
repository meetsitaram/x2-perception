"""Foothold cleanup between the planner and the tracker (slab19, 2026-12-05; user: "or ask the planner for some points, and then clean
them up ourselves?"). Pure torch, no simulator: the inputs are the planner's foot targets and a height lookup of the SAME map the
planner reads (on the robot: its elevation map; in training: terrain.height(seen=True), the raster the scans read), never contact
truth. Meant to be ported to deploy/acp/acp_deploy/core.py later (not touched now).

Per foot target t (world xy, the foot contact point = sole centre x 0.038 m in the ankle frame), along the walking direction u:
  footprint   [t - BACK, t + FRONT] along u (padded collision rear / front: 0.13 / 0.13 m), +-0.065 m across (3 lines)
  margins     MARGIN (0.03 m) added on both ends: heel >= 3 cm past an edge on a top, toe >= 3 cm from a far edge, a floor foothold's toe
              >= 3 cm from a face, a step-down landing whole on the floor with the heel >= 3 cm past the edge (its toe is then
              >= 0.29 m past the edge, which covers "toe >= 15 cm past the edge")
  level       the map height at the planner's target; the cleaned target keeps that level (a top stays a top, a floor stays a floor)
  stride      the target's distance ahead of the other foot along u is capped at STRIDE_MAX (0.55 m); a target already behind the
              cap is not moved forward (stride minimum 0.15 m is not forced: the planner's short / closing steps and stops stay)
  search      offsets -SEARCH..+SEARCH (0.30 m, 1 cm) along u; the nearest offset whose whole padded footprint is within LEVEL_TOL
              (0.02 m) of the level and respects the stride cap wins; if only candidates past the cap are supported, the nearest supported one (support before
              stride); none at all -> the planner's target unchanged (counted as failed)
  z           the level's height (the planner's z is replaced by the map height at the cleaned point)
"""
from __future__ import annotations

import torch

FRONT, BACK, HALF_W = 0.13, 0.13, 0.065
MARGIN, LEVEL_TOL, STRIDE_MAX, SEARCH, DS = 0.03, 0.02, 0.55, 0.30, 0.01
import os
# slab19E (2026-12-07): on the NIST r3 flight the seen tread is ~20-24 cm and the padded footprint 32 cm, so NO candidate is flat and the
# cleanup passed the raw planner target through (probe_slab19E F: failed on every tread). ACP_FC_OPEN=1 adds a fallback for that case only:
# the footprint from OPEN_BACK behind the target to the padded front + margin is flat at the level, and NO footprint point is above the level
# (the heel may hang over the tread's own front nose; the toe stays >= margin behind the next nose). Unset = unchanged.
FC_OPEN = os.environ.get("ACP_FC_OPEN", "0") == "1"
OPEN_BACK = float(os.environ.get("ACP_FC_OPEN_BACK", "") or 0.06)
OPEN_MARGIN = float(os.environ.get("ACP_FC_OPEN_MARGIN", "") or 0.01)   # padded toe front (toe tip + 2 cm) this far behind higher ground:
                                                                     # toe tip >= 3 cm behind the seen nose (user: >= 2 cm; 1 cm for the raster)


# slab19SA (2026-12-07, "Hold, add the fix": phase 2's garage descents overhang the lower edge): ACP_FC_CLOSED=1 adds a fallback before
# ACP_FC_OPEN's, used only when no padded candidate fits: the REAL sole from CL_BACK behind the target to CL_FRONT ahead (target = sole
# centre: heel rear 0.123 m behind, toe front 0.112 m ahead) plus CL_MARGIN (0.02 m) in front all at the level -> the whole sole on the
# tread, the toe >= 2 cm behind the edge it faces (going down: the lower edge; going up: the next riser). 25.5 cm: fits the 28-32 cm garage
# treads, not the ~24 cm NIST ones (open risers keep FC_OPEN). Unset = unchanged.
FC_CLOSED = os.environ.get("ACP_FC_CLOSED", "0") == "1"
CL_BACK, CL_FRONT, CL_MARGIN = 0.123, 0.112, float(os.environ.get("ACP_FC_CLOSED_MARGIN", "") or 0.02)


def clean(tgt, other, u, hfn, margin=MARGIN, stride_max=STRIDE_MAX):
    """tgt (B, 3) world foot targets, other (B, 2) the other foot's current xy, u (B, 2) unit walking direction, hfn(wx (B, K), wy (B, K))
    -> heights (B, K). Returns (cleaned (B, 3), moved (B,) bool, failed (B,) bool)."""
    dev = tgt.device
    B = tgt.shape[0]
    if B == 0:
        return tgt.clone(), torch.zeros(0, dtype=torch.bool, device=dev), torch.zeros(0, dtype=torch.bool, device=dev)
    n_ = torch.stack((-u[:, 1], u[:, 0]), -1)
    off = torch.arange(-SEARCH, SEARCH + 1e-6, DS, device=dev)                                         # (S,)
    S = len(off)
    along = torch.arange(-BACK - margin, FRONT + margin + 1e-6, 0.02, device=dev)                       # (A,) footprint samples
    across = torch.tensor([-HALF_W, 0.0, HALF_W], device=dev)
    A, L = len(along), len(across)
    lvl = hfn(tgt[:, None, 0], tgt[:, None, 1])[:, 0]                                                  # (B,) level at the target
    c = tgt[:, None, :2] + off[None, :, None] * u[:, None, :]                                          # (B, S, 2) candidate centres
    pts = (c[:, :, None, None, :] + along[None, None, :, None, None] * u[:, None, None, None, :]
           + across[None, None, None, :, None] * n_[:, None, None, None, :])                           # (B, S, A, L, 2)
    h = hfn(pts[..., 0].reshape(B, -1), pts[..., 1].reshape(B, -1)).view(B, S, A, L)
    flat = ((h - lvl[:, None, None, None]).abs() < LEVEL_TOL).flatten(2).all(-1)                       # (B, S)
    ahead = ((c - other[:, None, :]) * u[:, None, :]).sum(-1)                                          # (B, S) stride of each candidate
    a0 = ((tgt[:, :2] - other) * u).sum(-1)
    ok = flat & ((ahead <= stride_max) | (ahead <= a0[:, None]) & (a0[:, None] <= stride_max))
    ok = ok & ((ahead <= stride_max) | (off[None, :] < 0))                                              # past the cap: only backward moves
    ok = torch.where(ok.any(-1, keepdim=True), ok, flat)                 # no candidate within the cap: support first, stride second
    if FC_CLOSED:                                                        # slab19SA: closed-riser treads (garage 28-32 cm) too short for the
        none = ~ok.any(-1)                                               # padded 32 cm footprint: the real sole + a 2 cm toe margin, flat
        if bool(none.any()):
            inb_ = ((along >= -CL_BACK - 1e-6) & (along <= CL_FRONT + CL_MARGIN + 1e-6))[None, None, :, None]
            okc = ((h - lvl[:, None, None, None]).abs() < LEVEL_TOL) | ~inb_
            okc = okc.flatten(2).all(-1) & ((ahead <= stride_max) | (off[None, :] < 0))
            ok = torch.where(none[:, None], okc, ok)
    if FC_OPEN:                                                          # slab19E: short treads (open risers): front flat, nothing higher
        none = ~ok.any(-1)
        if bool(none.any()):
            dh = h - lvl[:, None, None, None]
            inb = (along <= FRONT + OPEN_MARGIN + 1e-6)[None, None, :, None]
            fr = (along >= -OPEN_BACK)[None, None, :, None] & inb
            okf = ((dh.abs() < LEVEL_TOL) | ~fr).flatten(2).all(-1) & ((dh < LEVEL_TOL) | ~inb).flatten(2).all(-1)
            okf = okf & ((ahead <= stride_max) | (off[None, :] < 0))
            ok = torch.where(none[:, None], okf, ok)
    cost = torch.where(ok, off.abs()[None, :].expand(B, S), torch.full((B, S), 1e9, device=dev))
    best = cost.argmin(-1)
    found = ok.any(-1)
    cxy = c[torch.arange(B, device=dev), best]
    out = tgt.clone()
    out[:, :2] = torch.where(found[:, None], cxy, tgt[:, :2])
    out[:, 2] = torch.where(found, hfn(out[:, None, 0], out[:, None, 1])[:, 0], tgt[:, 2])
    moved = found & (off[best].abs() > 1e-6)
    return out, moved, ~found


if __name__ == "__main__":                       # self-test on a 19 cm slab, face at x = 1.0, top 1.0-2.5 m
    def hfn(x, y):
        return torch.where((x >= 1.0) & (x <= 2.5), torch.full_like(x, 0.19), torch.zeros_like(x))
    u = torch.tensor([[1.0, 0.0]] * 4)
    other = torch.tensor([[0.6, -0.1], [0.6, 0.1], [2.2, -0.1], [2.2, 0.1]])
    t = torch.tensor([[0.92, 0.1, 0.0],          # floor target whose toe (0.92 + 0.13) is on the face -> back to toe <= 0.97
                      [1.02, -0.1, 0.19],        # top target with the heel over the edge -> heel >= 1.03 (centre >= 1.16)
                      [2.45, 0.1, 0.19],         # top target whose toe hangs past the far edge -> toe <= 2.47 (centre <= 2.34)
                      [2.60, -0.1, 0.0]])        # landing with the heel on the edge -> heel >= 2.53 (centre >= 2.66)
    o, mv, fl = clean(t, other, u, hfn)
    print(o, mv, fl)
    assert o[0, 0] + FRONT <= 1.0 - MARGIN + 0.011 and o[1, 0] - BACK >= 1.0 + MARGIN - 0.011
    assert o[2, 0] + FRONT <= 2.5 - MARGIN + 0.011 and o[3, 0] - BACK >= 2.5 + MARGIN - 0.011 and not fl.any()
    print("foothold_clean self-test ok")
