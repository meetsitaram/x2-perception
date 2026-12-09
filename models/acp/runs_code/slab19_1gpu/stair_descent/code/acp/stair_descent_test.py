"""slab19SD unit test (CPU): descent landing support (judge / costs), the edge-stall timer and the edge starts on real training tiles
(the data cfg's goal file + scan raster: a garage_down, a slab19_stairs_down and a nist_stairs down tile).
    ACP_STAIR_ALIGN=1 ACP_SD_SUP=1 ACP_SD_STALL=1 ACP_SD_EDGE_P=1.0 python -m acp.stair_descent_test DATA_CFG.json  -> STAIR_DESCENT_TEST_OK"""
import json
import math
import sys
import types

import torch

from acp import stair_align as SA
from acp import stair_descent as SD

cfg = json.load(open(sys.argv[1]))
gt = json.load(open(cfg["goal_tiles"]["file"]))
h0 = SA.Scan(cfg["hmap"])
ok = True


def chk(name, cond, msg=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (" " + msg if msg else ""))
    ok = ok and bool(cond)


chk("flags on", SD.SUP and SD.STALL and SD.EDGE_P > 0 and SA.ON)
pick = {}
for fam, sub in (("garage_down", "_rev"), ("slab19_stairs_down", ""), ("nist_stairs", "_down_")):
    for t in gt["tiles"]:
        if t["family"] == fam and sub in t["name"] and "_cv" not in t["name"]:
            fl = SA.tile_flights(h0, t, (gt.get("tile_walls") or {}).get((t.get("info") or {}).get("tile_id")))
            if len(fl) == 1:
                u_, c_ = fl[0]["u"], fl[0]["c"]
                d0 = (t["spawn"][0] - c_[0]) * u_[0] + (t["spawn"][1] - c_[1]) * u_[1] - SD.TOE_OFF - fl[0]["s1"]
                if 0.0 <= d0 <= 1.2:                                 # a spawn on the top landing (descent tiles)
                    pick[fam] = (t, fl[0]); break
chk("tiles with one flight", len(pick) == 3, str({k: v[0]["name"] for k, v in pick.items()}))
tiles = [pick[f][0] for f in ("garage_down", "slab19_stairs_down", "nist_stairs")]
cfg2 = dict(cfg); cfg2["_goal_tiles"] = dict(gt, tiles=tiles); cfg2["sets"] = [0, 0]
env = types.SimpleNamespace(data=types.SimpleNamespace(cfg=cfg2), motion=types.SimpleNamespace(names=["s1/" + t["name"] for t in tiles]))
st = SA.StairAlign(env, 1, "cpu")
CID = dict(garage_down=0, slab19_stairs_down=1, nist_stairs=2)


def Rz(hd):
    return torch.tensor([[math.cos(hd), -math.sin(hd), 0.0], [math.sin(hd), math.cos(hd), 0.0], [0.0, 0.0, 1.0]])


def foot(fam, j, over, yaw_deg=0.0, dz=0.0, lat=0.0):
    """ankle pose of a foot facing down the flight on tread j (nose j = its lower edge), the toe's downhill end `over` m past nose j."""
    t, f = pick[fam]
    u = torch.tensor(f["u"]); nv = torch.tensor([-u[1], u[0]]); c = torch.tensor(f["c"])
    nose, top = f["noses"][j], f["tops"][j]
    hd = math.atan2(-float(u[1]), -float(u[0])) + math.radians(yaw_deg)
    R = Rz(hd)
    # downhill end of the sole (front corner on the downhill side): solve s of the ankle so that min_s(sole) = nose - over
    g = SD.sole_grid("cpu")
    W0 = torch.einsum("ij,kj->ki", R, g)
    smin0 = float((W0[:, :2] * u).sum(-1).min())
    s_ank = nose - over - smin0
    xy = c + s_ank * u + lat * nv
    return torch.tensor([[float(xy[0]), float(xy[1]), top - SD.SOLE_Z + dz]]), R[None]


def J(fam, *a, **k):
    P, R = foot(fam, *a, **k)
    ov, sh, okj, top, kk, dep = SD.judge(st, P, R, torch.tensor([CID[fam]]))
    return float(ov[0]), float(sh[0]), bool(okj[0]), bool(top[0]), float(dep[0])


# ---- 1. landing support
g_n = len(pick["garage_down"][1]["noses"])
for fam in ("garage_down", "slab19_stairs_down", "nist_stairs"):
    f = pick[fam][1]
    print("   %s: %d noses, tread depths %s" % (fam, len(f["noses"]), [round(b - a, 3) for a, b in zip(f["noses"][:-1], f["noses"][1:])]))
for name, fam, args, kw, e_ov, e_sh, e_ok in [
        ("garage, toe 6 cm behind the nose (clean)", "garage_down", (4, -0.06), {}, -0.06, 1.0, True),
        ("garage, toe 1 cm behind", "garage_down", (4, -0.01), {}, -0.01, 1.0, True),
        ("garage, toe 4 cm over", "garage_down", (4, 0.04), {}, 0.04, 0.83, True),
        ("garage, toe 8 cm over", "garage_down", (4, 0.08), {}, 0.08, 0.66, True),
        ("garage, toe 14 cm over (heel near the nose: the real slip)", "garage_down", (4, 0.14), {}, 0.14, 0.40, True),
        ("block stairs, toe 5 cm over", "slab19_stairs_down", (1, 0.05), {}, 0.05, 0.79, True),
        ("NIST, toe 2 cm behind", "nist_stairs", (2, -0.02), {}, -0.02, 1.0, True),
        ("garage, toe 3 cm behind, yawed 20 deg (corner)", "garage_down", (4, -0.03), dict(yaw_deg=20.0), -0.03, 1.0, True),
        ("garage, foot 9 cm below the tread top (no tread at its level): not judged", "garage_down", (4, 0.05), dict(dz=-0.09), None, None, False),
        ("garage, off the flight sideways: not judged", "garage_down", (4, 0.05), dict(lat=1.5), None, None, False)]:
    ov, sh, okj, top, dep = J(fam, *args, **kw)
    good = okj == e_ok and (not e_ok or (abs(ov - e_ov) < 0.012 and abs(sh - e_sh) < 0.045))
    co = float(SD.over_cost(torch.tensor(ov), torch.tensor(dep))) if okj else 0.0
    cs = float(SD.share_cost(torch.tensor(sh))) if okj else 0.0
    chk("judge: " + name, good, "ov %.3f share %.2f judged %s top %s depth %.3f roomy %s -> over %.2f share %.2f" % (
        ov, sh, okj, top, dep, bool(SD.roomy(torch.tensor(dep))), co, cs))
ov, sh, okj, top, dep = J("garage_down", g_n - 1, -0.05)
chk("judge: foot on the top landing, toe 5 cm behind the top edge -> judged on the top edge", okj and top and abs(ov + 0.05) < 0.012)
chk("over cost: 0 at -MARGIN, 0.5 at -MARGIN + RAMP / 2, 1 at RAMP - MARGIN",
    abs(float(SD.over_cost(torch.tensor(-SD.MARGIN)))) < 1e-6 and abs(float(SD.over_cost(torch.tensor(-SD.MARGIN + SD.RAMP / 2))) - 0.5) < 1e-6
    and abs(float(SD.over_cost(torch.tensor(SD.RAMP - SD.MARGIN))) - 1.0) < 1e-6)
chk("roomy treads: garage 30 / 32 cm and the top landing yes, 28 cm block and 24 cm NIST no",
    bool(SD.roomy(torch.tensor([0.30, 0.32, 9.0])).all()) and not bool(SD.roomy(torch.tensor([0.28, 0.24])).any()))
chk("share cost: 0 at 0.75, 0.5 at 0.625, 1 at 0.5", abs(float(SD.share_cost(torch.tensor(0.75)))) < 1e-6 and
    abs(float(SD.share_cost(torch.tensor(0.625))) - 0.5) < 1e-6 and abs(float(SD.share_cost(torch.tensor(0.5))) - 1.0) < 1e-6)

# ---- 2. edge stall (garage top edge, flight 0, intent down)
f = pick["garage_down"][1]
it = g_n - 1


def feet_at(lead, step_dz=(0.0, 0.0), back=0.10, down_foot=None):
    """two feet on the top landing facing down, the leading toe `lead` m behind the top nose (left), the other `back` m further back."""
    P1, R1 = foot("garage_down", it, -lead, lat=0.1)
    P2_, R2 = foot("garage_down", it, -(lead + back), lat=-0.1)
    P1 = P1.clone(); P2_ = P2_.clone()
    P1[0, 2] += step_dz[0]; P2_[0, 2] += step_dz[1]
    if down_foot is not None:
        P1, R1 = foot("garage_down", it - 1, -0.08, lat=0.1)
    return torch.stack((P1[0], P2_[0]))[None], torch.stack((R1[0], R2[0]))[None]


stl = SD.Stall(1, "cpu")
cid = torch.tensor([0]); k0 = torch.tensor([0]); pxy = torch.zeros(1, 2)
T = lambda: float(stl.t[0])  # noqa: E731


def run(n, lead, dn=True, **kw):
    cs = []
    for i in range(n):
        dz = kw.get("dz_fn", lambda i: (0.0, 0.0))(i)
        P, R = feet_at(lead, step_dz=dz, down_foot=kw.get("down_foot"))
        o = stl.step(st, cid, P, R, pxy, torch.tensor([dn]), k0)
        cs.append(float(o["sd_stall"][0]))
    return cs


cs = run(int(SD.T0 / SD.DT) - 1, 0.10)
chk("stall: standing at the edge, no cost before T0", max(cs) == 0.0, "t %.2f s" % T())
cs = run(int((SD.T1 - SD.T0) / SD.DT) + 5, 0.10)
chk("stall: the cost ramps to 1 by T1", 0.0 <= cs[0] < 0.1 and cs[-1] == 1.0, "first %.3f last %.3f t %.2f" % (cs[0], cs[-1], T()))
stl.reset(torch.tensor([0]))
cs = run(int(SD.T1 / SD.DT) + 5, 0.15, dz_fn=lambda i: (0.06, 0.0) if (i // 20) % 2 else (0.0, 0.06))
chk("stall: stepping in place at the edge counts (one sole in the air in turn)", cs[-1] == 1.0, "t %.2f s" % T())
t_ = T(); run(1, 0.10, down_foot=True)
chk("stall: a foot on the next lower tread zeroes the timer", T() == 0.0, "before %.2f" % t_)
stl.reset(torch.tensor([0])); run(100, 0.10); t_ = T(); run(100, 0.10, dn=False)
chk("stall: no descent intent (stop / turn / station) decays the timer at DECAY", abs(T() - (t_ - 100 * SD.DT * SD.DECAY)) < 1e-4,
    "%.2f -> %.2f" % (t_, T()))
stl.reset(torch.tensor([0])); cs = run(300, SD.EDGE_M + 0.15)
chk("stall: standing further back than EDGE_M is not at the edge", max(cs) == 0.0 and T() == 0.0)
stl.reset(torch.tensor([0])); run(100, 0.1); t1 = T(); run(100, SD.EDGE_M + 0.15); run(100, 0.1)
chk("stall: stepping back and returning does not reset the timer", T() > t1, "%.2f -> %.2f" % (t1, T()))

# ---- 2b. descent intent zone (garage flight 0)
uu = torch.tensor(f["u"]); cc = torch.tensor(f["c"]); s1g = f["noses"][-1]
def I(back, ivec_sign=-1.0, gate=True):
    pxy = (cc + (s1g + back) * uu)[None]
    dn, kk = SD.intent(st, torch.tensor([0]), pxy, ivec_sign * uu[None], torch.tensor([gate]))
    return bool(dn[0])
chk("intent: pelvis 1.2 m behind the top nose, intent down -> descent", I(1.2))
chk("intent: on the flight, intent down -> descent", I(-1.0))
chk("intent: intent up the flight -> no", not I(0.5, 1.0))
chk("intent: gate off (station / stop / big pulse) -> no", not I(0.5, gate=False))
chk("intent: 1.7 m behind the top nose -> no", not I(1.7))

# ---- 3. edge starts on the three tiles (spawn yaw +-0.4 rad as stage 3)
gen = torch.Generator().manual_seed(3)
for fam in ("garage_down", "slab19_stairs_down", "nist_stairs"):
    t, f = pick[fam]
    n = 400
    yaw = t["spawn"][3] + (torch.rand(n, generator=gen) * 2 - 1) * 0.4
    R = torch.stack([Rz(float(a)) for a in yaw])
    p = torch.tensor(t["spawn"][:3]).repeat(n, 1)
    p0 = p.clone()
    wp0 = torch.tensor(t["route"][0][:2]).repeat(n, 1)
    p, mv, dnew = SD.edge_shift(st, p, R, torch.full((n,), CID[fam]), torch.ones(n, dtype=torch.bool), gen, wp0)
    u = torch.tensor(f["u"])
    dsh = ((p - p0)[:, :2] * u).sum(-1)
    lat = ((p - p0)[:, :2] * torch.tensor([-u[1], u[0]])).sum(-1)
    ok_ = (dsh[mv] <= 1e-6).all() and (lat.abs() < 1e-5).all() and (dnew[mv] >= -1e-6).all() and (dnew[mv] <= SD.EDGE_HI + 1e-6).all()
    print("   %s: %s spawn toe %.2f m behind the top nose; moved %d / %d, toe after p10 / p50 / p90 %.2f / %.2f / %.2f m" % (
        fam, t["name"], float(dnew[~mv].mean()) if (~mv).any() else float("nan"), int(mv.sum()), n,
        *[float(dnew[mv].quantile(q)) if mv.any() else float("nan") for q in (0.1, 0.5, 0.9)]))
    chk("edge starts: %s moved toward the edge along the axis only, toe in [0, 0.9] m" % fam, bool(mv.sum() > 0.5 * n) and bool(ok_))
p = torch.tensor(pick["garage_down"][0]["spawn"][:3]).repeat(8, 1); p0 = p.clone()
R = torch.stack([Rz(pick["garage_down"][0]["spawn"][3] + math.pi)] * 8)
p, mv, _ = SD.edge_shift(st, p, R, torch.zeros(8, dtype=torch.long), torch.ones(8, dtype=torch.bool), gen, torch.zeros(8, 2))
chk("edge starts: a spawn facing up the flight is not moved", not bool(mv.any()) and torch.equal(p, p0))
p = torch.tensor(pick["garage_down"][0]["spawn"][:3]).repeat(8, 1); p0 = p.clone()
R = torch.stack([Rz(pick["garage_down"][0]["spawn"][3])] * 8)
p, mv, _ = SD.edge_shift(st, p, R, torch.zeros(8, dtype=torch.long), torch.zeros(8, dtype=torch.bool), gen, torch.zeros(8, 2))
chk("edge starts: not selected (other family / route env) -> not moved", not bool(mv.any()) and torch.equal(p, p0))
print("STAIR_DESCENT_TEST_OK" if ok else "STAIR_DESCENT_TEST_FAIL")
