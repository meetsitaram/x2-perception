"""slab19E foothold cleanup on the NIST r3 flight (seen map = the r3 scan raster, nearest cell, as terrain.height(seen=True)); noses from
probe_slab19E (reward's H). Usage: ACP_FC_OPEN=0|1 python fc_r3_test.py"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/acp_local/slab19E/code"))
from acp import foothold_clean as FC
z = np.load(os.path.expanduser("~/acp_local/nist_r3/r3/hmap_ext_v5zb_app_v3b_nistfix_r3_40mm.npz"))
G = torch.tensor(z["grid"]); x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
def hfn(wx, wy):
    i = ((wx - x0) / res).round().long().clamp(0, G.shape[0] - 1); j = ((wy - y0) / res).round().long().clamp(0, G.shape[1] - 1)
    return G[i, j]
P = json.load(open(os.path.expanduser("~/acp_local/slab19E/probe_E.json")))
nz = next(c for c in P["cases"] if c["case"].startswith("NIST flight"))["value"]
noses, pl = nz["noses"], nz["plateaus"]
TOE, C = 0.148, 0.038
y = float(sys.argv[1]) if len(sys.argv) > 1 else 474.55
xs = torch.arange(50.3, 51.8, 0.005); hs = hfn(xs, torch.full_like(xs, y))
sn = [float(xs[(hs >= pl[k][2] + 0.10) & (xs > pl[k][0])][0]) for k in range(len(noses))]
print("FC_OPEN", FC.FC_OPEN, "y", y, "seen-map noses", [round(v, 3) for v in sn], "reward noses", noses)
ok = True
for k in (1, 2, 3):
    for d in (0.03, 0.0, -0.01, -0.04):
        tx = noses[k] + d
        o, mv, fl = FC.clean(torch.tensor([[tx - (TOE - C), y, pl[k][2]]]), torch.tensor([[tx - 0.45, y - 0.1]]), torch.tensor([[1.0, 0.0]]), hfn)
        toe = float(o[0, 0]) + TOE - C; lvl_ok = abs(float(o[0, 2]) - pl[k][2]) < 0.03
        good = (not bool(fl[0])) and toe - noses[k] <= -0.02 and lvl_ok
        ok &= good
        print("tread %d toe in %+4.0f cm -> toe %+5.1f cm from the reward nose (%+5.1f from the seen nose), moved %s, failed %s, level kept %s %s" % (
            k, 100 * d, 100 * (toe - noses[k]), 100 * (toe - sn[k]), bool(mv[0]), bool(fl[0]), lvl_ok, "ok" if good else "FAIL"))
print("FC_R3_OK" if ok else "FC_R3 FAILED")
