"""slab19C CPU probe (2026-12-06; user "Yes, both"): the two step-down terms on real slab tiles, through the run's own height function
(zones.Zones._height over the data cfg's terrain: prop boxes + bilinear raster) and the run's own geometry code.
 1. desc_geometry (next_terms.py) as zones._descent calls it: a foot landed on the floor after stepping off the slab, heel back point g
    past the far edge -> heel_gap must be ~g (the slab face behind found as "the riser behind") and desc_land(g) as for stairs; a heel
    on the far edge during the step-down -> at_nosing True (the far edge is the "nosing").
 2. top_support (slab19.py): a foot standing on the top with its toe front d past the far edge -> share, on_top, cost; a foot inside
    -> no cost; a foot on the floor next to the face -> not on a top; a toe-off (heel lifted 25 deg) inside the edge -> no cost; a
    foot centred on the 25 cm tread of the 3-step blocks -> no cost.
Usage (from the run code dir): PYTHONPATH=. python ../probe_slab19C.py DATA_CFG [OUT.json] -> PROBE_OK / PROBE FAILED lines."""
import json
import math
import sys
import types

import torch

from acp import next_terms as NT
from acp import slab19 as SL
from acp import zones as ZN
from acp import fh_log as FH
from acp.data import Dataset

cfg = sys.argv[1]
out_p = sys.argv[2] if len(sys.argv) > 2 else ""
import os
data = Dataset(cfg, torch.device("cpu"), cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
fake = types.SimpleNamespace(env=types.SimpleNamespace(terrain=data.terrain))
H = lambda wx, wy, clip: ZN.Zones._height(fake, wx, wy, clip)          # noqa: E731
names = list(data.motion.names)
si = len(data.cfg["sets"]) - 1
gt = json.load(open(data.cfg["goal_tiles"]["file"]))
grid = SL.ts_grid("cpu")
TOE_X, HEEL_X, SOLE_Z = FH.TOE_X, FH.HEEL_X, FH.SOLE_Z
s_desc = torch.arange(41).float() * 0.01
res, ok = [], True


def chk(name, cond, val):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, ok=bool(cond), value=val))
    print(("ok   " if cond else "FAIL ") + name + "  " + json.dumps(val))


def pose(px, py, pz, th, pitch=0.0):
    c, s, cp, sp = math.cos(th), math.sin(th), math.cos(pitch), math.sin(pitch)
    Rz = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Ry = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return torch.tensor([[px, py, pz]]), (Rz @ Ry)[None]


slabs = [t for t in gt["tiles"] if t["family"] == "slab19"]
picked = [next(t for t in slabs if abs(t["info"]["slab"]["yaw_deg"]) < 0.5), next(t for t in slabs if abs(t["info"]["slab"]["yaw_deg"]) > 1.5)]
for t in picked:
    sl = t["info"]["slab"]; th = math.radians(sl["yaw_deg"]); top = sl["top"]
    clip = torch.tensor([names.index(f"s{si}/{t['name']}")])
    u = torch.tensor([math.cos(th), math.sin(th)])
    E = torch.tensor([sl["far_x0"], 0.0])                                   # far edge point at y = 0 (edge line x = far_x0 - y tan th)
    F0 = torch.tensor([sl["face_x0"], 0.0])
    tag = f"{t['name']} (yaw {sl['yaw_deg']:.1f} deg, top {100 * top:.1f} cm)"
    # 1. desc_land / desc_geometry: heel back point g past the far edge, foot on the floor
    for g in (0.02, 0.05, 0.09, 0.15, 0.26):
        hp = E + g * u
        back = ZN.Zones._ray_f(types.SimpleNamespace(_height=H), hp[None, None, 0], hp[None, None, 1], -u[None, None], s_desc, clip)
        fwd = ZN.Zones._ray_f(types.SimpleNamespace(_height=H), hp[None, None, 0], hp[None, None, 1], u[None, None], s_desc, clip)
        hg, sp = NT.desc_geometry(back, fwd, s_desc, 0.0, ZN.Zones._face)
        land = float(NT.desc_land(hg)[0, 0]); want = math.exp(-(max(0.0, g - NT.G0) / NT.G_SIG) ** 2)
        desc = bool(NT.is_descent(back[0, 0, 0], torch.tensor(top)))
        chk(f"{tag}: step-down landing heel {100 * g:.0f} cm past the far edge -> heel_gap {100 * float(hg[0, 0]):.1f} cm, desc_land "
            f"{land:.3f} (stairs formula {want:.3f}), descent {desc}, support {'none ahead' if float(sp[0, 0]) >= NT.INFD else round(float(sp[0, 0]), 3)}",
            abs(float(hg[0, 0]) - g) <= 0.011 and abs(land - want) < 0.08 and desc and float(sp[0, 0]) >= NT.INFD,
            dict(g=g, heel_gap=float(hg[0, 0]), desc_land=land, want=want))
    # far edge as the nosing: heel point on the edge line (+-1 cm), heel sole at the top level, stepping down from the top
    for a in (-0.01, 0.0, 0.01):
        hp = E + a * u
        hn = ZN.Zones._ray_f(types.SimpleNamespace(_height=H), (hp[0] - 0.04 * u[0])[None, None], (hp[1] - 0.04 * u[1])[None, None], u[None, None],
                             torch.tensor([-0.04, 0.0, 0.04]) + 0.04, clip)
        at = bool(NT.at_nosing(hn.amax(-1), hn.amin(-1), torch.tensor(top), torch.tensor(top + 0.01))[0, 0])
        chk(f"{tag}: heel {100 * a:+.0f} cm from the far edge at the top level while stepping down -> at_nosing {at}", at, dict(a=a, at=at))
    # 2. top_support: toe front d past the far edge, foot flat on the top
    for d, want_cost in ((-0.10, 0.0), (-0.02, 0.0), (0.04, None), (0.08, None), (0.11, 1.0), (0.17, 1.0)):
        ank = E + (d - TOE_X) * u
        P, R = pose(float(ank[0]), float(ank[1]), top - SOLE_Z, th)
        sh, ot = SL.top_support(P, R, clip, H, grid)
        cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
        geo = min(1.0, max(0.0, (TOE_X - HEEL_X - max(d, 0.0)) / (TOE_X - HEEL_X)))
        tol = 1.5 / grid.shape[0] * 6 / (SL.TS_HI - SL.TS_LO)     # one 1 cm grid row (+ half) of share, in cost units (~0.17): a row on the edge line counts as on the top
        good = bool(ot[0]) and abs(float(sh[0]) - geo) <= 0.06 and (want_cost is None or abs(cost - want_cost) <= tol)
        chk(f"{tag}: foot on the top, toe front {100 * d:+.0f} cm past the far edge -> on_top {bool(ot[0])}, share {float(sh[0]):.3f} "
            f"(geometric {geo:.3f}), cost {cost:.2f}", good, dict(d=d, share=float(sh[0]), on_top=bool(ot[0]), cost=cost))
    # heel hanging over the near edge after a short step-up: heel rear 8 cm before the face line
    ank = F0 + (-0.08 - HEEL_X) * u
    P, R = pose(float(ank[0]), float(ank[1]), top - SOLE_Z, th)
    sh, ot = SL.top_support(P, R, clip, H, grid); cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
    chk(f"{tag}: step-up landing with the heel 8 cm over the near edge -> share {float(sh[0]):.3f}, cost {cost:.2f}", bool(ot[0]) and cost > 0.2,
        dict(share=float(sh[0]), cost=cost))
    # floor next to the face (toe 2 cm before it): not on a top
    ank = F0 + (-0.02 - TOE_X) * u
    P, R = pose(float(ank[0]), float(ank[1]), -SOLE_Z, th)
    sh, ot = SL.top_support(P, R, clip, H, grid)
    chk(f"{tag}: foot on the floor, toe 2 cm before the face -> on_top {bool(ot[0])}", not bool(ot[0]), dict(share=float(sh[0]), on_top=bool(ot[0])))
    # toe-off: toe front 3 cm inside the far edge, heel lifted (pitched 25 deg about the toe)
    pitch = math.radians(25.0)
    toe_w = E + (-0.03) * u
    ank_xy = toe_w - (TOE_X * math.cos(pitch) + SOLE_Z * math.sin(pitch)) * u
    z = top - (-TOE_X * math.sin(pitch) + SOLE_Z * math.cos(pitch))
    P, R = pose(float(ank_xy[0]), float(ank_xy[1]), z, th, pitch=pitch)
    sh, ot = SL.top_support(P, R, clip, H, grid); cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
    chk(f"{tag}: toe-off (heel up 25 deg, toe 3 cm inside the far edge) -> share {float(sh[0]):.3f}, cost {cost:.2f}", cost == 0.0,
        dict(share=float(sh[0]), cost=cost))

# 3-step blocks: foot centred on the 25 cm first tread -> no cost; heel 6 cm over its nosing -> cost
st = next(t for t in gt["tiles"] if t["family"] == "slab19_stairs" and abs(t["info"]["slab"]["yaw_deg"]) < 0.5)
b1 = st["boxes"][0]; clip = torch.tensor([names.index(f"s{si}/{st['name']}")])
x_r1 = b1["center"][0] - b1["half"][0]; r1 = b1["center"][2] + b1["half"][2]
for off, want0 in ((0.125, True), (0.05, False)):
    xc = x_r1 + off                                                       # sole centre along the tread
    ank = xc - (TOE_X + HEEL_X) / 2
    P, R = pose(ank, 0.0, r1 - SOLE_Z, 0.0)
    sh, ot = SL.top_support(P, R, clip, H, grid); cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
    chk(f"{st['name']}: foot on the 25 cm first tread, sole centre {100 * off:.1f} cm past riser 1 -> on_top {bool(ot[0])}, share "
        f"{float(sh[0]):.3f}, cost {cost:.2f}", bool(ot[0]) and ((cost == 0.0) if want0 else cost > 0.0), dict(off=off, share=float(sh[0]), cost=cost))
print("PROBE_OK" if ok else "PROBE FAILED")
if out_p:
    json.dump(dict(ok=ok, cases=res), open(out_p, "w"), indent=1)
