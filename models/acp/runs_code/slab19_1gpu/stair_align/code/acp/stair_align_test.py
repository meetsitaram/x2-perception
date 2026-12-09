"""slab19SA unit test (CPU): flight geometry on a garage and a NIST training tile (the data cfg's goal file + scan raster) and on the
block stairs, then the term on synthetic poses (yaw error / lateral offset / gates), then the pad stair nudges.
    ACP_STAIR_ALIGN=1 python -m acp.stair_align_test DATA_CFG.json  -> STAIR_ALIGN_TEST_OK"""
import json
import math
import os
import sys
import types

import torch

from acp import stair_align as SA

cfg = json.load(open(sys.argv[1]))
gt = json.load(open(cfg["goal_tiles"]["file"]))
h0 = SA.Scan(cfg["hmap"])
ok = True


def chk(name, cond, msg=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (" " + msg if msg else ""))
    ok = ok and bool(cond)


pick = {}
for fam, sub in (("garage_up", "_D"), ("nist_stairs", "_up_"), ("slab19_stairs", "_up_")):
    pick[fam] = next(t for t in gt["tiles"] if t["family"] == fam and sub in t["name"] and "_cv" not in t["name"])
flt = {}
for fam, t in pick.items():
    fl = SA.tile_flights(h0, t, (gt.get("tile_walls") or {}).get((t.get("info") or {}).get("tile_id")))   # as the env (walls in)
    chk(fam + " one flight", len(fl) == 1, "%s: %d" % (t["name"], len(fl)))
    f = fl[0]; flt[fam] = (t, f)
    yaw = math.degrees(math.atan2(f["u"][1], f["u"][0]))
    route_dir = math.degrees(math.atan2(t["route"][-1][1] - t["spawn"][1], t["route"][-1][0] - t["spawn"][0]))
    sp = [round(b - a, 3) for a, b in zip(f["noses"][:-1], f["noses"][1:])]
    print("   %s: axis %.2f deg (route %.2f), centre (%.3f, %.3f), hw %.3f, %d risers %.3f m, nose spacing %s, ang_sd %.2f" % (
        fam, yaw, route_dir, f["c"][0], f["c"][1], f["hw"], f["n"], f["rise"], sp, f["ang_sd"]))
    chk(fam + " axis along the route (up)", abs(math.remainder(yaw - route_dir, 360)) < 3.0)
exp = dict(garage_up=(9, 0.18, 0.47, (0.27, 0.33)), nist_stairs=(5, 0.20, 0.37, (0.21, 0.26)), slab19_stairs=(3, 0.19, 0.59, (0.23, 0.30)))
for fam, (nr, rise, hw, spr) in exp.items():
    f = flt[fam][1]
    sp = [b - a for a, b in zip(f["noses"][:-1], f["noses"][1:])]
    chk(fam + " geometry", f["n"] == nr and abs(f["rise"] - rise) < 0.03 and abs(f["hw"] - hw) < 0.04 and all(spr[0] <= s <= spr[1] for s in sp),
        "n %d rise %.3f hw %.3f spacing %s" % (f["n"], f["rise"], f["hw"], [round(s, 3) for s in sp]))

# ---- the term on synthetic poses (one clip per tile)
tiles = [flt[f][0] for f in ("garage_up", "nist_stairs")]
cfg2 = dict(cfg); cfg2["_goal_tiles"] = dict(gt, tiles=tiles); cfg2["sets"] = [0, 0]
env = types.SimpleNamespace(data=types.SimpleNamespace(cfg=cfg2), motion=types.SimpleNamespace(names=["s1/" + t["name"] for t in tiles]))
st = SA.StairAlign(env, 1, "cpu")


def run(fam, ds, dl, de_deg, down=False, intent_deg=0.0, gate=True, pulse=0.0):
    t, f = flt[fam]
    cid = torch.tensor([0 if fam == "garage_up" else 1])
    u = torch.tensor(f["u"]); n = torch.tensor([-u[1], u[0]]); c = torch.tensor(f["c"])
    p = c + (f["s0"] + ds) * u + dl * n
    th = math.atan2(f["u"][1], f["u"][0]) + (math.pi if down else 0.0)
    ti = th + math.radians(intent_deg)
    r = st.step(cid, p[None], torch.tensor([th + math.radians(de_deg)]), torch.tensor([[math.cos(ti), math.sin(ti)]]),
                torch.tensor([gate]), torch.tensor([pulse]))
    return {k: float(v[0]) for k, v in r.items() if k != "dbg"}


band_g = flt["garage_up"][1]["hw"] - SA.CLEAR
band_n = max(SA.LAT_MIN, flt["nist_stairs"][1]["hw"] - SA.CLEAR)
print("   bands: garage %.3f m, NIST %.3f m" % (band_g, band_n))
des = lambda l: math.degrees(min(SA.DMAX_DES, max(0.0, SA.K_DES * (abs(l) - SA.C0_DES))))   # noqa: E731  desired |offset| deg
cyaw = lambda e: min(1.0, max(0.0, (math.radians(abs(e)) - SA.DB) / (SA.FULL - SA.DB)))         # noqa: E731
clat = lambda l, b: min(1.0, max(0.0, (abs(l) - b) / SA.LAT_FULL))                                # noqa: E731
rows = [
    ("garage up, aligned, centred", run("garage_up", 0.5, 0.0, 0.0), 0.0, 0.0),
    ("garage up, yaw +3 deg (dead band)", run("garage_up", 0.5, 0.0, 3.0), 0.0, 0.0),
    ("garage up, yaw +10 deg", run("garage_up", 0.5, 0.0, 10.0), 6 / 11, 0.0),
    ("garage up, yaw -20 deg (full)", run("garage_up", 0.5, 0.0, -20.0), 1.0, 0.0),
    ("garage up, 0.04 m off (inside C0): desired = axis", run("garage_up", 0.5, 0.04, 0.0), 0.0, 0.0),
    ("garage up, 0.25 m left, HOLDS THE AXIS: charged", run("garage_up", 0.5, 0.25, 0.0), cyaw(des(0.25)), clat(0.25, band_g)),
    ("garage up, 0.25 m left, angles back right at the desired heading: no yaw cost", run("garage_up", 0.5, 0.25, -des(0.25)), 0.0, clat(0.25, band_g)),
    ("garage up, 0.25 m left, angles further left (toward the rail)", run("garage_up", 0.5, 0.25, +6.0), cyaw(6 + des(0.25)), clat(0.25, band_g)),
    ("garage up, 0.20 m right, angles back left 6 deg: no yaw cost", run("garage_up", 0.5, -0.20, +des(0.20)), 0.0, clat(0.20, band_g)),
    ("garage down (travel -axis), yaw +10 deg", run("garage_up", 1.0, 0.0, 10.0, down=True, intent_deg=0.0), 6 / 11, 0.0),
    ("garage down, 0.25 m left of travel (l = -0.25), angles back at desired", run("garage_up", 1.0, -0.25, -des(0.25), down=True), 0.0, clat(0.25, band_g)),
    ("garage, 0.8 m before the first nose", run("garage_up", -0.8, 0.0, 10.0), 6 / 11, 0.0),
    ("garage, 1.3 m before the first nose (out of zone)", run("garage_up", -1.3, 0.0, 10.0), 0.0, 0.0),
    ("garage, intent 40 deg off the axis (a turn)", run("garage_up", 0.5, 0.0, 10.0, intent_deg=40.0), 0.0, 0.0),
    ("garage, not a walk (station / pad stop)", run("garage_up", 0.5, 0.3, 10.0, gate=False), 0.0, 0.0),
    ("garage, small pulse 0.2 rad: yaw off, lateral on", run("garage_up", 0.5, 0.3, 10.0, pulse=0.2), 0.0, 1.0),
    ("garage, turn pulse 0.4 rad: all off", run("garage_up", 0.5, 0.3, 10.0, pulse=0.4), 0.0, 0.0),
    ("NIST up, yaw +8 deg, lateral 0.10 m", run("nist_stairs", 0.4, 0.10, 8.0), cyaw(8 + des(0.10)), clat(0.10, band_n)),
]
for name, r, ey, el in rows:
    chk(name, abs(r["yaw"] - ey) < 0.02 and abs(r["lat"] - el) < 0.02,
        "e %.1f deg l %.3f m -> yaw %.3f (exp %.3f) lat %.3f (exp %.3f)" % (math.degrees(r["e"]), r["l"], r["yaw"], ey, r["lat"], el))
r = run("garage_up", 1.0, 0.2, 0.0, down=True)
chk("lateral to the travel direction flips going down", abs(r["lt"] + r["l"]) < 1e-6 and abs(r["l"] - 0.2) < 1e-4)
chk("desired heading: 0.20 m off -> 6 deg, cap 10 deg", abs(des(0.20) - 6.0) < 0.01 and abs(des(0.60) - 10.0) < 1e-6)
# ---- rail-side starts: side room on the training tiles of every family
import collections  # noqa: E402
tab = SA.table(cfg)
fam_of = {t["name"]: t["family"] for t in gt["tiles"]}
room = collections.defaultdict(list)
for nm, fl in tab.items():
    s_ = [f["side"] for f in fl if "side" in f]
    room[fam_of[nm]].append(max(s_[0]) if s_ else 0.0)
for fam in SA.FAMS:
    v = room.get(fam, [])
    ok_ = sum(1 for x in v if x >= SA.SIDE_LO)
    print("   side room %-20s %d / %d tiles (max fraction p50 %.2f)" % (fam, ok_, len(v), sorted(v)[len(v) // 2] if v else 0))
    if fam in ("garage_up", "garage_down", "nist_stairs", "slab19_stairs", "slab19_stairs_down"):
        chk("side starts possible on most %s tiles" % fam, len(v) > 0 and ok_ >= 0.5 * len(v))

# ---- landing overhang (ACP_STAIR_OVER) on the garage flight: foot on tread j, toe over its lower edge (down) / heel over it (up)
t_g, f_g = flt["garage_up"]
chk("garage flight has noses + tops", len(f_g.get("noses", [])) == 9 and len(f_g.get("tops", [])) == 9)


def foot(j, over, down=True, on_top=True):
    u = torch.tensor(f_g["u"]); n = torch.tensor([-u[1], u[0]]); c = torch.tensor(f_g["c"])
    nose, top = f_g["noses"][j], f_g["tops"][j]
    smin = nose - over
    s_ank = smin + (SA.SOLE_X[1] if down else -SA.SOLE_X[0])        # down: toe front downhill; up: heel rear downhill
    xy = c + s_ank * u
    z = (top if on_top else top - 0.18) - SA.SOLE_Z_
    hd = math.atan2(-float(u[1]), -float(u[0])) if down else math.atan2(float(u[1]), float(u[0]))
    R = torch.tensor([[math.cos(hd), -math.sin(hd), 0.0], [math.sin(hd), math.cos(hd), 0.0], [0.0, 0.0, 1.0]])
    ov, ok_ = st.overhang(torch.tensor([[float(xy[0]), float(xy[1]), z]]), R[None], torch.tensor([0]))
    return float(ov[0]), bool(ok_[0])


for name, args, exp_ov, exp_ok in [("down, toe 10 cm over tread 5's lower edge", (5, 0.10), 0.10, True),
                                   ("down, toe 20 cm over (P2 36,750's landings)", (5, 0.20), 0.20, True),
                                   ("down, toe 3 cm behind the edge (clean)", (5, -0.03), -0.03, True),
                                   ("up, heel 4 cm over tread 3's lower edge", (3, 0.04, False), 0.04, True),
                                   ("up, heel 2 cm behind the edge (clean)", (3, -0.02, False), -0.02, True)]:
    ov, ok_ = foot(*args)
    chk("overhang: " + name, ok_ == exp_ok and abs(ov - exp_ov) < 0.012, "ov %.3f judged %s cost %.2f" % (ov, ok_, float(SA.over_cost(torch.tensor(ov)))))
ov, ok_ = foot(5, 0.10, True, on_top=False)
chk("overhang: foot not at the tread's top -> not judged", not ok_)
chk("over cost 0 at 2 cm, 0.5 at 5 cm, 1 at 8 cm", abs(float(SA.over_cost(torch.tensor(0.02)))) < 1e-6 and abs(float(SA.over_cost(torch.tensor(0.05))) - 0.5) < 1e-6
    and abs(float(SA.over_cost(torch.tensor(0.08))) - 1.0) < 1e-6)

# ---- pad stair nudges (pad_routes ACP_STAIR_PULSE)
os.environ.update(ACP_PAD_ROUTES="1", ACP_PAD_STYLE="1", ACP_STAIR_PULSE="1", ACP_PAD_SHARE="1.0", ACP_STAIR_PULSE_P="1.0")
import importlib  # noqa: E402
from acp import pad_routes as PR  # noqa: E402
importlib.reload(PR)
N = 64
g = torch.Generator().manual_seed(1)
ps = PR.PadState(N, "cpu", g, 4)
wp = torch.zeros(N, 4, 5); wp[:, :, 0] = torch.arange(1, 5).float() * 5.0
ps.reset(torch.arange(N), torch.ones(N, dtype=torch.bool), wp, torch.full((N,), 4), torch.zeros(N, 3), torch.zeros(N))
ps.phase[:] = PR.WALK; ps.timer[:] = 10 ** 6
ps.sa_zone[:] = True; ps.sa_e[:] = 0.05; ps.sa_l[:] = 0.0          # yawed 2.9 deg left of the axis: corrective = right (b < 0)
p = torch.zeros(N, 3); yaw = torch.zeros(N)
starts, bs, lens, cur = 0, [], [], torch.zeros(N, dtype=torch.long)
for k in range(500):                                                # 10 s
    ps.update(p, yaw)
    nz = getattr(ps, "nz_last", torch.zeros(N, dtype=torch.bool))
    starts += int(nz.sum()); bs += ps.ub[nz].tolist()
    on = ps.pon
    lens += cur[(~on) & (cur > 0)].tolist(); cur = torch.where(on, cur + 1, torch.zeros_like(cur))
    p[:, 0] += 0.006
bs_ = torch.tensor(bs)
print("   nudges: %.2f per env per 10 s; |b| %.3f-%.3f rad; corrective (b < 0) share %.2f; pulse length p50 %.2f s" % (
    starts / N, bs_.abs().min(), bs_.abs().max(), float((bs_ < 0).float().mean()), float(torch.tensor(lens).float().median()) * PR.DT))
chk("nudges happen in the zone (2-5 per 10 s)", 2 <= starts / N <= 5)
chk("nudge |b| in [0.13, 0.31] rad (above the dead zone, below B_TURN)", float(bs_.abs().min()) >= 0.13 and float(bs_.abs().max()) <= 0.31)
chk("corrective share ~0.6 + 0.4 x 0.5 = 0.8", 0.7 <= float((bs_ < 0).float().mean()) <= 0.9)
ps.sa_zone[:] = False
s0 = 0
for k in range(300):
    ps.update(p, yaw); s0 += int(getattr(ps, "nz_last").sum())
chk("no nudges out of the zone", s0 == 0)
print("STAIR_ALIGN_TEST_OK" if ok else "STAIR_ALIGN_TEST_FAIL")
sys.exit(0 if ok else 1)
