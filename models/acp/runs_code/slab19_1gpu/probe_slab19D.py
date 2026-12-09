"""slab19D CPU probe (2026-12-06). The new terms on the D tiles, through the run's own height function (zones.Zones._height over the
data cfg's terrain: raster + prop boxes) and the run's own code (acp/slab19.py, acp/pad_routes.py, acp/next_terms.py).
 1. centred foot on 4x4 tops (top_support(..., centre=True)): foot centred across a 4x4 of an ext_single_beams tile -> cost 0; centre
    4 cm off -> ~0.5; toe tip only on the log -> ~1; foot on the floor beside it -> not on a top; a foot on a slab top -> no centre
    cost family-wise (the slab keeps top_support).
 2. landing support (top_support share on treads): whole sole on a block-stairs tread / a NIST tread / the NIST landing -> cost 0;
    half the sole over the next edge -> cost 1.
 3. desc_far: heel gap 5 / 10 / 20 / 30 cm -> 0 / 0 / 0.5 / 1; desc_land at its weight unchanged in shape.
 4. low-face gate height: a 4x4 (rise 8.9 cm) -> top + 6 cm; the slab (19 cm) and a 20 cm NIST riser -> top + 10 cm.
 5. step_d on synthetic states: zero goal + still -> 0; zero goal + 0.2 m/s -> zmove 1 (after the grace); a lift-off in a zero goal ->
    zlift 1; a step 10 cm back along the goal direction -> away 1; torso pitch -10 deg -> lean 0.5, +10 deg -> 0; a foot 5 cm from a 0.79 m
    wall -> wall proximity >= 0.8, 5 cm from a 19 cm riser -> 0 (proximity in the map, not contact).
 6. pad routes: START_P = 1 -> every pad episode starts in a stop phase of 1-3 s, goal (0, 0, held heading); NEAR_P = 1 and near ->
    a stop phase starts.
Usage (from the run code dir, flags of the run exported): PYTHONPATH=. python ../probe_slab19D.py DATA_CFG [OUT.json] -> PROBE_OK."""
import json
import math
import os
import sys
import types

import torch

from acp import slab19 as SL
from acp import zones as ZN
from acp import fh_log as FH
from acp import next_terms as NT
from acp import pad_routes as PR
from acp.data import Dataset

cfg = sys.argv[1]
out_p = sys.argv[2] if len(sys.argv) > 2 else ""
assert SL.D_ON, "export the run's flags (ACP_SLAB_D=1)"
data = Dataset(cfg, torch.device("cpu"), cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
fake = types.SimpleNamespace(env=types.SimpleNamespace(terrain=data.terrain))
H = lambda wx, wy, clip: ZN.Zones._height(fake, wx, wy, clip)          # noqa: E731
names = list(data.motion.names)
si = len(data.cfg["sets"]) - 1
gt = json.load(open(data.cfg["goal_tiles"]["file"]))
grid = SL.ts_grid("cpu")
TOE_X, HEEL_X, SOLE_Z = FH.TOE_X, FH.HEEL_X, FH.SOLE_Z
MID = 0.5 * (TOE_X + HEEL_X)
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
    return torch.tensor([[px, py, pz]], dtype=torch.float32), (Rz @ Ry)[None].float()


def clip_of(t):
    return torch.tensor([names.index(f"s{si}/{t['name']}")])


def foot_at(cx, cy, z, th):
    """ankle pose so that the sole grid's centre is at (cx, cy) on ground z, foot heading th"""
    return pose(cx - MID * math.cos(th), cy - MID * math.sin(th), z - SOLE_Z, th)


# ---- 1. centred foot on a 4x4 (find a log: a raster ridge of 7-11 cm on an ext_single_beams route)
sb = [t for t in gt["tiles"] if t["family"] == "ext_single_beams"]
found = None
for t in sb[:40]:
    cl = clip_of(t)
    p0 = torch.tensor(t["spawn"][:2]); p1 = torch.tensor(t["route"][-1][:2])
    s = torch.linspace(0, 1, 400)
    xy = p0[None] + s[:, None] * (p1 - p0)[None]
    h = H(xy[None, :, 0], xy[None, :, 1], cl)[0]
    on = (h > 0.07) & (h < 0.11)
    if bool(on.any()) and float(h.min()) < 0.01:
        i = int(on.nonzero()[0]); j = i
        while j + 1 < 400 and bool(on[j + 1]):
            j += 1
        d = (p1 - p0) / (p1 - p0).norm()
        c0 = 0.5 * (xy[i] + xy[j]); w = float((xy[j] - xy[i]).norm())
        if 0.06 < w < 0.14:
            found = (t, cl, c0, d, float(h[(i + j) // 2]), w)
            break
if found is None:
    chk("4x4 found on an ext_single_beams route", False, {})
else:
    t, cl, c0, d, top, w = found
    th = math.atan2(float(d[1]), float(d[0]))
    for off, lo, hi in ((0.0, 0.0, 0.15), (0.04, 0.3, 0.7), (0.095, 0.85, 1.0)):
        cxy = c0 + off * d
        P, R = foot_at(float(cxy[0]), float(cxy[1]), top, th)
        sh, ot, o = SL.top_support(P, R, cl, H, grid, rise=SL.CENTRE_RISE, centre=True)
        cost = (float(((o - SL.CENTRE_DEAD) / (SL.CENTRE_OMAX - SL.CENTRE_DEAD)).clamp(0, 1)[0]) if float(sh[0]) > 0 else 1.0) * float(ot[0])
        chk(f"{t['name']}: foot across the 4x4 (top {100 * top:.1f} cm, width {100 * w:.1f} cm), sole centre {100 * off:.1f} cm off the log's"
            f" centre line -> on_top {bool(ot[0])}, share {float(sh[0]):.2f}, offset {100 * float(o[0]):.1f} cm, cost {cost:.2f}",
            bool(ot[0]) and lo <= cost <= hi, dict(off=off, share=float(sh[0]), offset=float(o[0]), cost=cost))
    cxy = c0 - 0.30 * d
    P, R = foot_at(float(cxy[0]), float(cxy[1]), 0.0, th)
    sh, ot, o = SL.top_support(P, R, cl, H, grid, rise=SL.CENTRE_RISE, centre=True)
    chk(f"{t['name']}: foot on the floor 30 cm before the 4x4 -> on_top {bool(ot[0])}", not bool(ot[0]), dict(on_top=bool(ot[0])))
    # 4. low-face gate height: rise of this log
    hh = SL.GATE_H_LOW if top < SL.GATE_LOWRISE else SL.GATE_H
    chk(f"toe gate height over a {100 * top:.1f} cm 4x4: top + {100 * hh:.0f} cm (low faces < {100 * SL.GATE_LOWRISE:.0f} cm)",
        abs(hh - 0.06) < 1e-6, dict(rise=top, h=hh))
for rise in (0.19, 0.20):
    hh = SL.GATE_H_LOW if rise < SL.GATE_LOWRISE else SL.GATE_H
    chk(f"toe gate height over a {100 * rise:.0f} cm riser: top + {100 * hh:.0f} cm", abs(hh - 0.10) < 1e-6, dict(rise=rise, h=hh))

# ---- 2. landing support on treads
st = next(t for t in gt["tiles"] if t["family"] == "slab19_stairs_down" and abs(t["info"]["slab"]["yaw_deg"]) < 0.5)
cl = clip_of(st); b1 = st["boxes"][0]
x_r1 = b1["center"][0] - b1["half"][0]; y0 = b1["center"][1]; r1 = b1["center"][2] + b1["half"][2]
x_r2 = x_r1 + 0.25
for cx, want, lab in ((x_r1 + 0.125, 0.0, "whole sole centred on the 25 cm first tread"),
                      (x_r1 + 0.125 - 0.13, 1.0, "half the sole over the first tread's front edge (landing going down)")):
    P, R = foot_at(cx, y0, r1, 0.0)
    sh, ot = SL.top_support(P, R, cl, H, grid)
    cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
    chk(f"{st['name']}: {lab} -> share {float(sh[0]):.2f}, cost {cost:.2f}", bool(ot[0]) and abs(cost - want) <= 0.2, dict(share=float(sh[0]), cost=cost))
ns = next(t for t in gt["tiles"] if t["family"] == "nist_stairs")
cl = clip_of(ns); y = ns["spawn"][1]
for cx, z, want, lab in ((52.2, 1.16, 0.0, "NIST landing, whole sole"), (51.35, 0.95, None, "NIST top tread (x 51.25-51.45), centred"),
                         (51.42 + 0.06, 0.95, 1.0, "NIST 4th tread, sole centre 3 cm short of the tread's back = half on the riser above")):
    P, R = foot_at(cx, y, z, 0.0)
    sh, ot = SL.top_support(P, R, cl, H, grid)
    cost = float(SL.top_support_cost(sh)[0]) * float(ot[0])
    good = (cost <= 0.2 if want == 0.0 else True) if want != 1.0 else True
    chk(f"{ns['name']}: {lab} -> on_top {bool(ot[0])}, share {float(sh[0]):.2f}, cost {cost:.2f} (read only)", good, dict(share=float(sh[0]), cost=cost))

# ---- 3. desc_far and desc_land
for g_, want in ((0.05, 0.0), (0.10, 0.0), (0.20, 0.5), (0.30, 1.0), (0.40, 1.0)):
    c_ = min(1.0, max(0.0, (g_ - SL.DFAR_G0) / (SL.DFAR_G1 - SL.DFAR_G0)))
    dl = float(NT.desc_land(torch.tensor(g_)))
    chk(f"step-down landing heel gap {100 * g_:.0f} cm -> desc_far {c_:.2f} x {SL.W_DFAR:g}, desc_land {dl:.3f} x weight", abs(c_ - want) < 1e-6,
        dict(g=g_, far=c_, land=dl))

# ---- 5. step_d on synthetic states
env = types.SimpleNamespace(data=types.SimpleNamespace(goal_families=["a"]), zones=None, g_fam=torch.zeros(1, dtype=torch.long))
q = SL.SlabQ(1, torch.device("cpu"), lambda x, y, c: torch.where((x > 1.0) & (x < 1.1), torch.full_like(x, 0.79),
                                                                 torch.where((x < -1.0) & (x > -1.1), torch.full_like(x, 0.19), torch.zeros_like(x))))
q.env = env
gm = torch.ones(1, dtype=torch.bool); fam = torch.zeros(1, dtype=torch.long)
T = torch.ones(1, 2, dtype=torch.bool); Fz = torch.zeros(1, 9); Fxy = torch.zeros(1, 9)
P9 = torch.zeros(1, 2, 3); P9[..., 2] = 0.073
u = torch.tensor([[1.0, 0.0]])


def sd(zg, v, pitch, cn, cp, fxy, Fxy_=Fxy, P9_=P9, anc=torch.zeros(1, 2)):
    return q.step_d(gm, fam, 1, torch.tensor([zg]), anc, torch.zeros(1, 3), torch.tensor([[v, 0.0, 0.0]]), u, torch.zeros(1, dtype=torch.bool),
                    torch.tensor([pitch]), cn, cp, fxy, Fz=Fz, Fxy=Fxy_, P9=P9_, clip=torch.zeros(1, dtype=torch.long))


fx0 = torch.zeros(1, 2, 2)
for _ in range(SL.ZG_GRACE + 2):
    o = sd(True, 0.0, 0.0, T, T, fx0)
chk("zero goal, standing still (after the grace) -> zmove 0, zlift 0", float(o["slab_zmove"]) == 0 and float(o["slab_zlift"]) == 0,
    {k: float(v) for k, v in o.items()})
o = sd(True, 0.2, 0.0, T, T, fx0)
chk("zero goal, pelvis 0.2 m/s -> zmove 1", abs(float(o["slab_zmove"]) - 1.0) < 1e-5, {k: float(v) for k, v in o.items()})
o = sd(True, 0.0, 0.0, torch.tensor([[False, True]]), T, fx0)
chk("zero goal, one foot lifts -> zlift 1", float(o["slab_zlift"]) == 1.0, {k: float(v) for k, v in o.items()})
q.zg_n.zero_()
o = sd(False, 0.3, 0.0, torch.tensor([[False, True]]), T, fx0)                      # lift (walking goal)
fx1 = fx0.clone(); fx1[0, 0, 0] = -0.10
o = sd(False, 0.3, 0.0, T, torch.tensor([[False, True]]), fx1)                     # touchdown 10 cm back along the goal direction
chk("walking goal, a step 10 cm back -> away 1", abs(float(o["slab_away"]) - 1.0) < 1e-5, {k: float(v) for k, v in o.items()})
for pd, want in ((-10.0, 0.5), (-5.0, 0.0), (10.0, 0.0), (-20.0, 1.0)):
    o = sd(False, 0.3, math.radians(pd), T, T, fx0)
    chk(f"torso pitch {pd:+.0f} deg -> lean {float(o['slab_lean']):.2f}", abs(float(o["slab_lean"]) - want) < 1e-4, dict(pitch=pd))
for x, want, lab in ((0.95, 1.0, "0.79 m wall"), (-0.95, 0.0, "19 cm riser")):
    P9w = P9.clone(); P9w[0, 0, 0] = x; F2 = Fxy.clone(); F2[0, 0] = 220.0
    o = sd(False, 0.3, 0.0, T, T, fx0, Fxy_=F2, P9_=P9w)
    chk(f"foot 5-15 cm from a {lab} -> wall proximity {float(o['slab_wall']):.2f}", (float(o["slab_wall"]) >= 0.8) if want else float(o["slab_wall"]) == 0.0, dict(x=x))

# ---- 6. pad stop phases
if PR.START_P > 0:
    ps = PR.PadState(64, torch.device("cpu"), torch.Generator().manual_seed(0), 4)
    wp_ = torch.zeros(64, 4, 5); wp_[:, :, 0] = torch.arange(1, 5).float()
    m = ps.reset(torch.arange(64), torch.ones(64, dtype=torch.bool), wp_, torch.full((64,), 4), torch.zeros(64, 3), torch.zeros(64))
    stop = (ps.phase == PR.STOP) & m
    g_, a_ = ps.obs_goal(torch.zeros(64, 3), torch.zeros(64))
    secs = (ps.timer[stop].float() * PR.DT)
    chk(f"pad START_P {PR.START_P}: {int(stop.sum())} of {int(m.sum())} pad episodes start in a stop phase of {float(secs.min()):.1f}-"
        f"{float(secs.max()):.1f} s, goal (0, 0, e) |g| max {float(g_[stop][:, :2].abs().max()) if bool(stop.any()) else 0:.3f}",
        bool(stop.any()) and float(secs.min()) >= 0.98 and float(secs.max()) <= 3.02 and float(g_[stop][:, :2].abs().max()) == 0.0,
        dict(n=int(stop.sum()), m=int(m.sum())))
    if PR.NEAR_P > 0:
        ps.phase[:] = PR.WALK; ps.timer[:] = 100; ps.nph[:] = 0
        ps.near = torch.ones(64, dtype=torch.bool)
        ps.update(torch.zeros(64, 3), torch.zeros(64))
        ns_ = (ps.phase == PR.STOP) & m
        chk(f"pad NEAR_P {PR.NEAR_P}: near a face -> {int(ns_.sum())} of {int(m.sum())} start a stop", bool(ns_.any()), dict(n=int(ns_.sum())))
if PR.STYLE:                                                    # the user's stick: pulses through PadGoal, big pulses for in-place turns
    import math as _m
    N_ = 128; ps = PR.PadState(N_, torch.device("cpu"), torch.Generator().manual_seed(1), 8)
    th_ = torch.linspace(0, _m.pi / 2, 8); wp_ = torch.zeros(N_, 8, 5); wp_[:, :, 0] = 3 * torch.sin(th_); wp_[:, :, 1] = 3 * (1 - torch.cos(th_)); wp_[:, -1, 4] = 1
    p_ = torch.zeros(N_, 3); yw = torch.zeros(N_)
    m_ = ps.reset(torch.arange(N_), torch.ones(N_, dtype=torch.bool), wp_, torch.full((N_,), 8), p_.clone(), yw.clone())
    wl, tb, cur, prev = [], [], torch.zeros(N_), torch.zeros(N_, dtype=torch.bool)
    for _ in range(900):
        ps.update(p_, yw); g_, a_ = ps.obs_goal(p_, yw); b_ = g_[:, 2]
        wk = (ps.phase == PR.WALK) & a_; tn = (ps.phase == PR.TURN) & a_
        on = (ps.pt > 0) & wk
        cur = torch.where(on, cur + 1, cur); end_ = prev & ~on; wl += [float(x) * 0.02 for x in cur[end_]]; cur = torch.where(end_, 0 * cur, cur); prev = on
        tb += [float(x) for x in b_[tn & (ps.pt > 0)].abs()]
        yw = yw + b_.clamp(-1, 1) * 0.8 * (wk | tn).float() * 0.02
        p_[:, 0] += 0.4 * wk.float() * torch.cos(yw) * 0.02; p_[:, 1] += 0.4 * wk.float() * torch.sin(yw) * 0.02
    wl_ = torch.tensor(wl); tb_ = torch.tensor(tb) if tb else torch.zeros(1)
    chk(f"pad style: {len(wl)} walking pulses, duration p10 / p90 {float(wl_.quantile(0.1)):.2f} / {float(wl_.quantile(0.9)):.2f} s (0.2-0.6); "
        f"in-place turn pulses |b| p50 {float(tb_.median()):.2f} rad (big: raw 0.8-1.0 -> 0.64-1.0)",
        len(wl) > 100 and float(wl_.quantile(0.1)) >= 0.18 and float(wl_.quantile(0.9)) <= 0.62 and len(tb) > 0 and float(tb_.median()) >= 0.6,
        dict(n=len(wl), turn_pulse_steps=len(tb)))
print("PROBE_OK" if ok else "PROBE FAILED")
if out_p:
    json.dump(dict(ok=ok, cases=res), open(out_p, "w"), indent=1)
