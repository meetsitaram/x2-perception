"""slab19P2, user 2026-12-07 "heel over nose" (NIST r3 open stairs: run 24 cm, foot 24.4 cm): CPU check of
 1. foothold_clean with ACP_FC_OPEN on the r3 seen map (4 cm raster, as fc_r3_test.py) for the cleanup margin ACP_FC_OPEN_MARGIN (old 0.01
    = toe 3 cm behind the seen nose, new -0.01 = toe ~1 cm behind): toe tip to the next nose and heel tip (real foot 24.4 cm) to the tread's
    own nose (negative = heel overhangs its own nose), for planner targets from 3 cm past to 4 cm behind the nose, treads 1-3;
 2. top_support (slab19E overhang cut, ACP_SLAB_NOSE_BACK from the env) on the reward's analytic profile (probe_slab19E noses / plateaus)
    with the toe at / 1 / 2 cm behind the next nose and the heel 1-2 cm over its own nose: must stay >= 0.75 (TS_HI).
 Usage: PYTHONPATH=<code> ACP_SLAB_NOSE_BACK=0.0 ACP_SLAB_E=1 ACP_SLAB_D=1 python heel_over_nose_P2.py"""
import importlib
import json
import os
import sys

import numpy as np
import torch

P = json.load(open(os.path.expanduser("~/acp_local/slab19E/probe_E.json")))
nz = next(c for c in P["cases"] if c["case"].startswith("NIST flight"))["value"]
noses, pl = nz["noses"], nz["plateaus"]
FOOT = 0.244                                     # real sole length (user)
z = np.load(os.path.expanduser("~/acp_local/nist_r3/r3/hmap_ext_v5zb_app_v3b_nistfix_r3_40mm.npz"))
G = torch.tensor(z["grid"]); x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
Y = 474.55


def hseen(wx, wy):
    i = ((wx - x0) / res).round().long().clamp(0, G.shape[0] - 1); j = ((wy - y0) / res).round().long().clamp(0, G.shape[1] - 1)
    return G[i, j]


ok = True
TOE, C = 0.148, 0.038                            # training toe (ankle frame) and the target point (sole centre x)
print("== 1. cleanup (ACP_FC_OPEN=1) on the r3 seen map; toe / heel in cm (toe vs NEXT nose, heel vs OWN nose; negative heel = overhang)")
FINAL = (os.environ.get("ACP_FC_OPEN_MARGIN", "-0.01"), os.environ.get("ACP_FC_OPEN_BACK", "0.10"))
for m, bk in (("0.01", "0.06"), FINAL):
    os.environ["ACP_FC_OPEN"] = "1"; os.environ["ACP_FC_OPEN_MARGIN"] = m; os.environ["ACP_FC_OPEN_BACK"] = bk
    import acp.foothold_clean as FC
    FC = importlib.reload(FC)
    rows = []
    for k in (1, 2, 3):
        for d in (0.03, 0.0, -0.01, -0.04):
            tx = noses[k] + d
            o, mv, fl = FC.clean(torch.tensor([[tx - (TOE - C), Y, pl[k][2]]]), torch.tensor([[tx - 0.45, Y - 0.1]]), torch.tensor([[1.0, 0.0]]), hseen)
            toe = float(o[0, 0]) + TOE - C
            rows.append((k, d, 100 * (toe - noses[k]), 100 * (toe - FOOT - noses[k - 1]), bool(fl[0])))
    t_ = [r[2] for r in rows if not r[4]]; h_ = [r[3] for r in rows if not r[4]]
    print("margin %s back %s: toe %+.1f..%+.1f cm from the next nose, heel %+.1f..%+.1f cm from its own nose, failed %d / %d" % (
        m, bk, min(t_), max(t_), min(h_), max(h_), sum(r[4] for r in rows), len(rows)))
    for r in rows:
        print("   tread %d planner toe %+3.0f cm -> toe %+5.1f, heel %+5.1f%s" % (r[0], 100 * r[1], r[2], r[3], "  FAILED" if r[4] else ""))
    if (m, bk) == FINAL:
        ok &= all(-2.5 <= t <= 0.0 for t in t_) and all(h >= -2.5 for h in h_) and not any(r[4] for r in rows)

print("== 2. top_support share with the overhang cut (ACP_SLAB_NOSE_BACK=%s), training sole box %.1f cm, reward profile" %
      (os.environ.get("ACP_SLAB_NOSE_BACK"), 100 * 0.22))
from acp import slab19 as SL
from acp import fh_log as FH


def hprof(wx, wy, clip):
    k = torch.zeros_like(wx, dtype=torch.long)
    for n in noses:
        k = k + (wx >= n).long()
    hz = torch.tensor([p[2] for p in pl])
    return hz[k.clamp(max=len(pl) - 1)]


g = SL.ts_grid("cpu")
for k in (1, 2, 3):
    for toe_back in (0.0, 0.01, 0.02):
        tt = noses[k] - toe_back                                         # training toe tip
        Pa = torch.tensor([[tt - FH.TOE_X, Y, pl[k][2] - FH.SOLE_Z]]); R = torch.eye(3)[None]
        sh, ot = SL.top_support(Pa, R, torch.zeros(1, dtype=torch.long), hprof, g, cut=torch.ones(1, dtype=torch.bool))
        heel_real = tt + (0.1505 - 0.148) - FOOT                          # real heel tip (eval toe 0.1505)
        print("   tread %d toe %.0f cm behind the next nose: real heel %+.1f cm from its own nose; share %.3f, on top %s %s" % (
            k, 100 * toe_back, 100 * (heel_real - noses[k - 1]), float(sh[0]), bool(ot[0]), "ok" if float(sh[0]) >= SL.TS_HI else "BELOW 0.75"))
        ok &= float(sh[0]) >= SL.TS_HI
print("HEEL_OVER_NOSE_OK" if ok else "HEEL_OVER_NOSE FAILED")
sys.exit(0 if ok else 1)
