"""CPU test of slab19 step_d's wall-proximity term (2026-12-07, B1 panel; docs/FINDINGS.md X24).
(1) with the default radii and no arms the cost equals the code before the change (acp.slab19 of slab19WP, kept as _old_wall below);
(2) proposed radii: a foot whose link is 0.15 m from a 0.79 m panel pays 1 (it paid 0.58 before), at 0.35 m nothing;
(3) ACP_SLAB_WALL_ARMS=1: a wrist 0.03 m from the panel at 0.75 m pays WALL_ARM_W; a wrist above the panel top + ARM_DZ is not charged.
Run: python -m acp.wall_term_test (sets its own env; prints OK)."""
import importlib
import os
import sys

import torch


def _old_wall(P9, p, height_fn, WALL_H=0.45, WALL_R=0.25):
    ctr = torch.cat((P9[:, :, :2], p[:, None, :2]), 1)
    ref = torch.cat((P9[:, :, 2] - 0.073, height_fn(p[:, 0:1], p[:, 1:2], None)), 1)
    ang = torch.arange(8).float() * 0.7853981633974483
    rad = torch.arange(0.05, WALL_R + 0.041, 0.04)
    dx = (rad[:, None] * torch.cos(ang)[None]).flatten(); dy = (rad[:, None] * torch.sin(ang)[None]).flatten()
    n = P9.shape[0]
    px = (ctr[..., 0:1] + dx).reshape(n, -1); py = (ctr[..., 1:2] + dy).reshape(n, -1)
    hh = height_fn(px, py, None).reshape(n, 3, len(rad), 8)
    tall = (hh > (ref[..., None, None] + WALL_H)).any(-1)
    rmin = torch.where(tall, rad[None, None], torch.full_like(rad[None, None].expand_as(tall), 9.0)).amin(-1)
    return ((WALL_R + 0.04 - rmin) / (WALL_R + 0.04 - 0.05)).clamp(0.0, 1.0).sum(-1)


def panel(x, y, clip):                        # a 0.79 m panel one 4 cm cell wide at x 0.30-0.34 (as the stamped map holds it)
    return torch.where((x >= 0.30) & (x <= 0.34), torch.full_like(x, 0.79), torch.zeros_like(x))


def run(env):
    for k in [k for k in os.environ if k.startswith("ACP_SLAB_WALL")]:
        del os.environ[k]
    os.environ.update(env, ACP_SLAB_D="1", ACP_SLAB_W_WALL="30")
    import acp.slab19 as SL
    SL = importlib.reload(SL)
    return SL


def call(SL, P9, p, ARMS=None):
    N = P9.shape[0]
    q = SL.SlabQ.__new__(SL.SlabQ)
    q.N, q.dev, q.height_fn = N, "cpu", panel
    q.zg_n = torch.zeros(N, dtype=torch.long); q.lift_xy = torch.zeros(N, 2, 2); q.lift_ok = torch.zeros(N, 2, dtype=torch.bool)
    q.zg_seen = torch.zeros(N, dtype=torch.bool); q.grp = torch.zeros(N, dtype=torch.long)
    gm = torch.ones(N, dtype=torch.bool); z2 = torch.zeros(N, 2)
    out = q.step_d(gm, torch.zeros(N, dtype=torch.long), 1, torch.zeros(N, dtype=torch.bool), torch.zeros(N, 2), p, torch.zeros(N, 3),
                   torch.tensor([[1.0, 0.0]]).repeat(N, 1), torch.zeros(N, dtype=torch.bool), torch.zeros(N),
                   torch.zeros(N, 2, dtype=torch.bool), torch.zeros(N, 2, dtype=torch.bool), torch.zeros(N, 2, 2), P9=P9,
                   clip=torch.zeros(N, dtype=torch.long), ARMS=ARMS)
    return out["slab_wall"]


def call_l(SL, P9, p, hfun, wfun):
    N = P9.shape[0]
    q = SL.SlabQ.__new__(SL.SlabQ)
    q.N, q.dev, q.height_fn, q.wall_fn = N, "cpu", hfun, wfun
    q.zg_n = torch.zeros(N, dtype=torch.long); q.lift_xy = torch.zeros(N, 2, 2); q.lift_ok = torch.zeros(N, 2, dtype=torch.bool)
    q.zg_seen = torch.zeros(N, dtype=torch.bool); q.grp = torch.zeros(N, dtype=torch.long)
    out = q.step_d(torch.ones(N, dtype=torch.bool), torch.zeros(N, dtype=torch.long), 1, torch.zeros(N, dtype=torch.bool), torch.zeros(N, 2), p,
                   torch.zeros(N, 3), torch.tensor([[1.0, 0.0]]).repeat(N, 1), torch.zeros(N, dtype=torch.bool), torch.zeros(N),
                   torch.zeros(N, 2, dtype=torch.bool), torch.zeros(N, 2, dtype=torch.bool), torch.zeros(N, 2, 2), P9=P9,
                   clip=torch.zeros(N, dtype=torch.long))
    return out["slab_wall"]


def main():
    torch.manual_seed(0)
    N = 400
    P9 = torch.zeros(N, 2, 3); P9[..., 0] = torch.rand(N, 2) * 0.6; P9[..., 1] = torch.rand(N, 2) * 0.4 - 0.2; P9[..., 2] = 0.073
    p = torch.zeros(N, 3); p[:, 0] = torch.rand(N) * 0.6; p[:, 2] = 0.68
    SL = run({})
    new = call(SL, P9, p); old = _old_wall(P9, p, lambda x, y, c: panel(x, y, c))
    assert torch.allclose(new, old, atol=1e-5), "(1) defaults differ from the old term: max %.4f" % (new - old).abs().max()
    one = torch.zeros(1, 2, 3); one[0, :, 2] = 0.073; one[0, 1, 0] = -1.0; one[0, 1, 1] = 0.0
    pf = torch.tensor([[-1.0, 0.0, 0.68]])
    one[0, 0, 0] = 0.30 - 0.15
    c_old = float(call(SL, one, pf))
    SL = run({"ACP_SLAB_WALL_FOOT_R0": "0.17", "ACP_SLAB_WALL_FOOT_R1": "0.33", "ACP_SLAB_WALL_PELVIS_R0": "0.25", "ACP_SLAB_WALL_PELVIS_R1": "0.41"})
    c_new = float(call(SL, one, pf))
    assert abs(c_new - 1.0) < 1e-5 and c_old < 0.7, "(2) foot 0.15 m from the panel: new %.3f old %.3f" % (c_new, c_old)
    one[0, 0, 0] = 0.30 - 0.35
    assert float(call(SL, one, pf)) == 0.0, "(2) foot 0.35 m away is charged"
    SL = run({"ACP_SLAB_WALL_ARMS": "1", "ACP_SLAB_WALL_ARM_W": "1.0"})
    one[0, 0, 0] = -1.0
    A = torch.zeros(1, 4, 3); A[0, :, 0] = -1.0; A[0, :, 2] = 0.75
    A[0, 2] = torch.tensor([0.30 - 0.03, 0.0, 0.75])          # left wrist 3 cm from the panel at 0.75 m
    ca = float(call(SL, one, pf, A))
    assert abs(ca - 1.0) < 1e-5, "(3) wrist 3 cm from the panel: %.3f" % ca
    A[0, 2, 2] = 0.95                                          # wrist above the panel top + ARM_DZ (0.79 < 0.95 - 0.10)
    assert float(call(SL, one, pf, A)) == 0.0, "(3) wrist above the panel charged"
    # (4) ACP_SLAB_WALL_LABEL=1: a 1 m landing (height, label 0) is not a wall; the panel (label 0.79) is
    SL = run({"ACP_SLAB_WALL_LABEL": "1"})
    one[0, 0, 0] = 0.30 - 0.15
    land = lambda x, y, c: torch.where(x >= 0.30, torch.full_like(x, 1.0), torch.zeros_like(x))
    cl = float(call_l(SL, one, pf, land, lambda x, y, c: torch.zeros_like(x)))
    cw = float(call_l(SL, one, pf, land, panel))
    assert cl == 0.0 and cw > 0.0, "(4) label: landing %.2f panel %.2f" % (cl, cw)
    print("wall_term_test OK: defaults = old term on %d random poses; foot at 0.15 m old %.2f -> new %.2f; wrist at 3 cm %.2f" % (N, c_old, c_new, ca))


if __name__ == "__main__":
    sys.exit(main())
