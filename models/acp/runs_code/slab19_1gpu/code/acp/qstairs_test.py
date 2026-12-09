"""Q_stairs unit tests (2026-12-05): planned-contact sigma flag, touchdown foothold log (fh_log.py), garage family split (data.py).
Run from the code folder: python -m acp.qstairs_test   (CPU; prints ALL PASS)."""
import math
import os
import subprocess
import sys

import torch

from acp import fh_log as FH
from acp.data import fill_levels, split_family


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + str(info) if info else ""), flush=True)
    if not ok:
        check.bad += 1


check.bad = 0


def t_sigma():
    code = "from acp import env as E; print(E.SIG_PC, E.SIG_C)"
    envb = {k: v for k, v in os.environ.items() if k != "ACP_SIG_PLANNED_C"}
    envb["CUDA_VISIBLE_DEVICES"] = ""
    out0 = subprocess.run([sys.executable, "-c", code], env=envb, capture_output=True, text=True).stdout.split()
    out1 = subprocess.run([sys.executable, "-c", code], env=dict(envb, ACP_SIG_PLANNED_C="0.10"), capture_output=True, text=True).stdout.split()
    check("sigma default = SIG_C (1.0)", out0[-2:] == ["1.0", "1.0"], out0[-2:])
    check("sigma flag 0.10", out1[-2:] == ["0.1", "1.0"], out1[-2:])
    # keep shares at 5 / 10 / 20 cm (documented in env.py)
    k = [round(math.exp(-d * d / 0.01), 2) for d in (0.05, 0.10, 0.20)]
    check("sigma 0.10 keeps 78 / 37 / 2 %", k == [0.78, 0.37, 0.02], k)


def flat(wx, wy, clip):
    return torch.zeros_like(wx)


def step_fn(wx, wy, clip):                     # a 15 cm step: high for x < 0
    return torch.where(wx < 0, torch.full_like(wx, 0.15), torch.zeros_like(wx))


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def t_support():
    g = FH.sole_grid()
    check("sole grid 9 x 6 = 54, spacing ~2.75 / 2.6 cm", g.shape == (54, 3) and abs(float(g[6, 0] - g[0, 0]) - 0.0275) < 1e-4
          and abs(float(g[1, 1] - g[0, 1]) - 0.026) < 1e-4)
    P = torch.tensor([[0.3, 0.0, -FH.SOLE_Z + 0.005]])       # sole 5 mm over flat ground
    s = FH.support_share(P, torch.eye(3)[None], torch.zeros(1, dtype=torch.long), flat, g)
    check("flat ground: support 1.0", float(s) == 1.0, float(s))
    P = torch.tensor([[0.3, 0.0, -FH.SOLE_Z + 0.04]])        # 4 cm over the ground (> DROP 2.5 cm)
    s = FH.support_share(P, torch.eye(3)[None], torch.zeros(1, dtype=torch.long), flat, g)
    check("4 cm over flat: support 0", float(s) == 0.0, float(s))
    P = torch.tensor([[-0.04, 0.0, 0.15 - FH.SOLE_Z]])       # on the step top, heel side on the top, toe side over the drop
    s = FH.support_share(P, torch.eye(3)[None], torch.zeros(1, dtype=torch.long), step_fn, g)
    check("edge stance: support 5 / 9", abs(float(s) - 5 / 9) < 1e-6, float(s))
    s = FH.support_share(P, rotz(math.pi)[None], torch.zeros(1, dtype=torch.long), step_fn, g)
    check("edge stance turned 180 deg: support 7 / 9 (toe side on the top)", abs(float(s) - 7 / 9) < 1e-6, float(s))


def t_fhlog():
    N, F = 3, 2
    L = FH.FHLog(N, "cpu", flat)
    gm = torch.tensor([True, True, False]); fam = torch.tensor([0, 1, 0]); clip = torch.zeros(N, dtype=torch.long)
    P9 = torch.zeros(N, 2, 3); P9[..., 2] = -FH.SOLE_Z
    R9 = torch.eye(3).expand(N, 2, 3, 3).clone()
    pts = torch.zeros(N, 2, 3)
    pw = torch.zeros(N, 2, 3); pw[0, 0, 0] = 0.10; pw[1, 1, 0] = 0.234
    pm = torch.ones(N, 2, dtype=torch.bool); pm[1, 0] = False
    nd = torch.zeros(N, dtype=torch.bool)
    c0 = torch.zeros(N, 2)
    o = L.step(gm, nd, c0, pts, pw, pm, P9, R9, fam, clip, F)      # first step after construction: cprev = 1, nothing
    check("no touchdown while airborne", float(o.sum()) == 0.0)
    c1 = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    o = L.step(gm, nd, c1, pts, pw, pm, P9, R9, fam, clip, F)
    check("touchdowns counted on goal envs only: fam0 1, fam1 2", o[0, 0] == 1 and o[1, 0] == 2, o[:, 0].tolist())
    check("planner-marked share: fam1 1 of 2", o[1, 1] == 1, o[1, 1].item())
    check("miss fam0 0.10, fam1 0.234 (unmarked foot excluded)", abs(o[0, 2] - 0.10) < 1e-6 and abs(o[1, 2] - 0.234) < 1e-6, o[:, 2].tolist())
    check("support on flat = 1 per touchdown", o[0, 4] == 1 and o[1, 4] == 2)
    check("hist bins 10 and 23", o[0, FH.COLS + 10] == 1 and o[1, FH.COLS + 23] == 1)
    o = L.step(gm, nd, c1, pts, pw, pm, P9, R9, fam, clip, F)
    check("held contact is not a new touchdown", float(o.sum()) == 0.0)
    o = L.step(gm, torch.tensor([True, False, False]), c0, pts, pw, pm, P9, R9, fam, clip, F)
    o = L.step(gm, nd, c1, pts, pw, pm, P9, R9, fam, clip, F)
    check("after a reset (done) the spawn stance is not a touchdown", o[0, 0] == 0 and o[1, 0] == 2, o[:, 0].tolist())
    acc = torch.zeros(F, FH.COLS + FH.NB)
    acc[0, :FH.COLS] = torch.tensor([10.0, 10.0, 1.5, 1.6, 9.0, 1.0])
    acc[0, FH.COLS + 5] = 8; acc[0, FH.COLS + 30] = 1; acc[0, FH.COLS + 59] = 1
    m = FH.fh_metrics(acc, ["a", "b"])
    check("metrics: mean 0.15, p90 0.305, support 0.9, edge 0.1", m["fh/td_miss_mean_m/a"] == 0.15 and m["fh/td_miss_p90_m/a"] == 0.305
          and m["fh/td_support_mean/a"] == 0.9 and m["fh/td_edge_share/a"] == 0.1 and "fh/touchdowns/b" not in m
          and m["fh/touchdowns/all"] == 10, {k: v for k, v in m.items() if k.endswith("/a")})


def t_split():
    tiles = [dict(name="g_a", family="cap", level=0, info=dict(tile_id="garage_wall")),
             dict(name="g_b", family="cap", level=3, info=dict(tile_id="garage_rails")),
             dict(name="h_a", family="cap", level=1, info=dict(tile_id="home_wall")),
             dict(name="s_a", family="stairs", level=0, info=dict(tile_id="garage_x"))]
    fams = ["stairs", "cap"]
    fo, new = split_family(tiles, fams, "")
    check("empty spec = identity", new is None and [fo(t) for t in tiles] == ["cap", "cap", "cap", "stairs"] and fams == ["stairs", "cap"])
    fo, new = split_family(tiles, fams, "cap:garage:garage_st")
    check("split moves only the source family's matching tiles", new == "garage_st" and fams == ["stairs", "cap", "garage_st"]
          and [fo(t) for t in tiles] == ["garage_st", "garage_st", "cap", "stairs"])
    try:
        split_family(tiles, ["stairs", "cap"], "cap:zzz:n"); ok = False
    except AssertionError:
        ok = True
    check("no match refused", ok)
    p = [[1], [], [], [4, 5], [], []]
    fill_levels(p, 6)
    check("fill_levels nearest (lower on tie)", p == [[1], [1], [4, 5], [4, 5], [4, 5], [4, 5]], p)


if __name__ == "__main__":
    t_sigma(); t_support(); t_fhlog(); t_split()
    print("ALL PASS" if check.bad == 0 else f"FAILED {check.bad}", flush=True)
    sys.exit(1 if check.bad else 0)
