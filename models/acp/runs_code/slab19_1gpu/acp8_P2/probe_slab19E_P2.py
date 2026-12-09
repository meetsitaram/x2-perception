"""[slab19P2 copy, 2026-12-07: criteria follow the flags (user "heel over nose": ACP_SLAB_NOSE_BACK=0, cleanup toe 1-2 cm behind the
nose via ACP_FC_OPEN_MARGIN / _BACK) instead of the fixed 2 cm / 3 cm of slab19E; everything else as probe_slab19E.py]
slab19E CPU probe + unit test (2026-12-07), through the run's own height function (zones.Zones._height over the data cfg's terrain:
raster + prop boxes, NIST r3) and the run's own code (acp/slab19.py, acp/foothold_clean.py).
 U. unit test, the user's hypothesis: on a NIST r3 tread (nist_stairs tile), foot heading up the flight, toe tip (TOE_X) at the next
    nose -10 / -5 / -2 / 0 / +3 cm: top_support share as D computes it (cut=None) and as E does (cut on), nose_past, nose cost.
    Expect: D share 1.0 with the toe under the nose (the overhang reads as support); E share drops there; nose cost 0 at <= -2 cm,
    0.4 at 0, 1.0 at +3 cm.
 F. foothold cleanup on the same treads (the planner's map, terrain.height(seen=True)): a target whose toe tip is 3 cm under the next
    nose is moved back to toe tip <= nose - 2 cm (nose = the reward's nose: first overhead point of H).
 R. routes: every nist_stairs / nist_curved / ext_app_nist route sampled every 5 cm, a foot along the route on the ground there:
    share of samples with nose cost > 0, on the stair flight (between its first and last nose) and elsewhere (closed faces of 8-30 cm
    within the toe + 2 cm: the rule also charges a toe within 2 cm of a closed riser on these families); a tread-centre foot on every
    stair route pays 0.
 B. beam size per level (parked with the 4x4 parts; single beams L4 measured 11.7 cm, not 8-9) (ext_single_beams, ext_beam_fields): beam rise along the routes (p50 of the route's max rise) -> the pinned
    levels ACP_LEVEL_PIN give 8-9 cm.
Usage (from the run code dir, E flags exported): PYTHONPATH=. python ../probe_slab19E.py DATA_CFG [OUT.json] -> PROBE_E_OK."""
import json
import math
import os
import sys
import types

import torch

from acp import slab19 as SL
from acp import zones as ZN
from acp import fh_log as FH
from acp import foothold_clean as FC
from acp.data import Dataset

cfg = sys.argv[1]
out_p = sys.argv[2] if len(sys.argv) > 2 else ""
assert SL.E_ON and SL.D_ON, "export the run's E flags (ACP_SLAB_D=1 ACP_SLAB_E=1)"
data = Dataset(cfg, torch.device("cpu"), cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
T = data.terrain
fake = types.SimpleNamespace(env=types.SimpleNamespace(terrain=T))
H = lambda wx, wy, clip: ZN.Zones._height(fake, wx, wy, clip)          # noqa: E731
names = list(data.motion.names)
si = len(data.cfg["sets"]) - 1
gt = json.load(open(data.cfg["goal_tiles"]["file"]))
grid = SL.ts_grid("cpu")
res, ok = [], True


def chk(name, cond, val):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, ok=bool(cond), value=val))
    print(("ok   " if cond else "FAIL ") + name + "  " + json.dumps(val), flush=True)


def clip_of(t):
    return torch.tensor([names.index(f"s{si}/{t['name']}")])


def pose(px, py, pz, th):
    c, s = math.cos(th), math.sin(th)
    return torch.tensor([[px, py, pz]], dtype=torch.float32), torch.tensor([[[c, -s, 0], [s, c, 0], [0, 0, 1.0]]])


def foot_toe(tx, ty, z, th):
    """ankle pose with the toe tip (TOE_X, sole centre line) at (tx, ty), sole on ground z, heading th"""
    return pose(tx - FH.TOE_X * math.cos(th), ty - FH.TOE_X * math.sin(th), z - FH.SOLE_Z, th)


# ---- U. the NIST flight on the first nist_stairs "up" tile: profile along +x at the spawn y (builder: stairs x 50.55-51.45, rising +x)
ns = next(t for t in gt["tiles"] if t["family"] == "nist_stairs" and "_up_" in t["name"])
cl = clip_of(ns); y = float(ns["spawn"][1])
xs = torch.arange(50.30, 52.00, 0.0025)
h = H(xs[None], torch.full_like(xs, y)[None], cl)[0]
hs = T.height(xs[None], torch.full_like(xs, y)[None], cl, seen=True)[0]
# treads = plateaus (5 cm long, flat to 5 mm); nose of tread k+1 (as the reward sees it) = first x where H >= top_k + NOSE_RISE
pl, i = [], 0
while i < len(xs):
    j = i
    while j + 1 < len(xs) and abs(float(h[j + 1] - h[i])) < 0.005:
        j += 1
    if float(xs[j] - xs[i]) >= 0.05 and (not pl or float(h[i]) > pl[-1][2] + 0.10):
        pl.append((float(xs[i]), float(xs[j]), float(h[i])))
    i = j + 1
print("plateaus (x0, x1, z):", [tuple(round(v, 3) for v in p) for p in pl])
noses = []
for k in range(len(pl) - 1):
    m = (xs > pl[k][0]) & (h >= pl[k][2] + SL.NOSE_RISE)
    noses.append(float(xs[m.nonzero()[0, 0]]))
sm = []
for k in range(len(pl) - 1):                                           # raster smear: H from top_k + 1 cm to top_{k+1} - 1 cm
    a = (xs > pl[k][0]) & (h > pl[k][2] + 0.01); b = (xs > pl[k][0]) & (h > pl[k + 1][2] - 0.01)
    sm.append(round(100 * float(xs[b.nonzero()[0, 0]] - xs[a.nonzero()[0, 0]]), 1))
chk(f"NIST flight found on {ns['name']}: {len(pl)} levels, noses (reward's H) {[round(v, 3) for v in noses]}, nose-to-nose "
    f"{[round(100 * (noses[k + 1] - noses[k]), 1) for k in range(len(noses) - 1)]} cm, H ramp widths {sm} cm",
    len(pl) >= 5 and all(18 <= 100 * (noses[k + 1] - noses[k]) <= 28 for k in range(len(noses) - 1)),
    dict(plateaus=pl, noses=noses, ramp_cm=sm, seen_vs_H_max_cm=round(100 * float((hs - h).abs().max()), 1)))
U = []
for k in (1, 2):                                                       # treads 1 and 2 (plateaus 1, 2); next nose = noses[k]
    zt, nx = pl[k][2], noses[k]
    for d in (-0.10, -0.05, -0.02, 0.0, 0.03):
        P, R = foot_toe(nx + d, y, zt, 0.0)
        shD, otD = SL.top_support(P, R, cl, H, grid)
        shE, otE = SL.top_support(P, R, cl, H, grid, cut=torch.tensor([True]))
        past, has = SL.nose_past(P, R, cl, H)
        nc = float(SL.nose_cost(past, has)[0])
        row = dict(tread=k, toe_minus_nose_cm=round(100 * d, 1), share_D=round(float(shD[0]), 3), share_E=round(float(shE[0]), 3),
                   on_top=bool(otE[0]), ts_cost_D=round(float(SL.top_support_cost(shD)[0]) * float(otD[0]), 3),
                   ts_cost_E=round(float(SL.top_support_cost(shE)[0]) * float(otE[0]), 3),
                   past_cm=round(100 * float(past[0]), 1), has=bool(has[0]), nose_cost=round(nc, 3))
        U.append(row)
        want = 0.0 if d <= -SL.NOSE_BACK + 1e-6 else min(1.0, (d + SL.NOSE_BACK) / (SL.NOSE_FULL + SL.NOSE_BACK))   # P2: from the flags
        chk(f"U tread {k}: toe {100 * d:+.0f} cm from the next nose -> D share {row['share_D']:.2f}, E share {row['share_E']:.2f}, "
            f"past {row['past_cm']:+.1f} cm, nose cost {nc:.2f} (want ~{want:.1f}), E support cost {row['ts_cost_E']:.2f}",
            bool(has[0]) and abs(nc - want) <= 0.15 and (d > -0.02 + 1e-6 or d < -0.06 or row["ts_cost_E"] == 0.0), row)
        # (2026-12-07: was share_E >= 0.95 for clean placements: wrong, the reward's tread between noses is ~24 cm for a 22 cm sole box, so
        # a toe 2-5 cm behind the next nose has the heel over its own nose: share 0.78-0.91, support cost 0. Toe -10 cm = heel 12 cm off: info)
dU = [r for r in U if r["tread"] == 1]
chk("U hypothesis: D share with the toe under the nose (+3 cm) >= D share with the toe 5 cm behind it (the overhang counted as support)",
    dU[-1]["share_D"] >= dU[1]["share_D"] - 1e-6, dict(D_plus3=dU[-1]["share_D"], D_minus5=dU[1]["share_D"]))
# P2 (user 2026-12-07 "heel over nose", NOSE_BACK 0): the intended placement is the toe AT / just behind the next nose with the heel over its
# own nose, so the reference is the toe at the nose (not 5 cm behind, which hangs the heel 5 cm off); toe under the next tread is charged by
# the nose cost (1.0 at +3 cm) and its share is below the at-nose share; both stay >= 0.75 (no support cost).
chk("U fix (P2): E share with the toe +3 cm under < E share with the toe at the nose, and the +3 cm landing pays the full nose cost",
    dU[-1]["share_E"] < dU[3]["share_E"] and dU[-1]["nose_cost"] >= 0.99 and dU[3]["share_E"] >= SL.TS_HI,
    dict(E_plus3=dU[-1]["share_E"], E_at_nose=dU[3]["share_E"], E_minus5=dU[1]["share_E"], nose_cost_plus3=dU[-1]["nose_cost"]))
# the toe-forward gradient of D: heel near the tread's own front nose -> toe under the next nose
sweep = []
for d in (-0.12, -0.09, -0.06, -0.03, 0.0, 0.03):
    P, R = foot_toe(noses[1] + d, y, pl[1][2], 0.0)
    sweep.append((round(100 * d), round(float(SL.top_support(P, R, cl, H, grid)[0][0]), 3),
                  round(float(SL.top_support(P, R, cl, H, grid, cut=torch.tensor([True]))[0][0]), 3)))
print("sweep tread 1 (toe - next nose cm, D share, E share):", sweep)
res.append(dict(case="sweep", ok=True, value=sweep))

# ---- F. foothold cleanup on the treads (planner's seen map); needs ACP_FC_OPEN=1 (without it no NIST candidate fits: failed on every tread)
hfn = lambda wx, wy: T.height(wx, wy, cl.expand(wx.shape[0]), seen=True)   # noqa: E731
FCX = 0.038                                                            # cleanup target = sole centre x 0.038 in the ankle frame
F_rows = []
for k in (1, 2, 3):
    if k >= len(noses):
        break
    for d in (0.03, 0.0, -0.01):
        tx = noses[k] + d
        tgt = torch.tensor([[tx - (FH.TOE_X - FCX), y, pl[k][2]]])
        o, mv, fl = FC.clean(tgt, torch.tensor([[tx - 0.45, y - 0.1]]), torch.tensor([[1.0, 0.0]]), hfn)
        toe_new = float(o[0, 0]) + (FH.TOE_X - FCX)
        r_ = dict(tread=k, toe_in_cm=round(100 * d, 1), toe_out_minus_nose_cm=round(100 * (toe_new - noses[k]), 1), z=round(float(o[0, 2]), 3),
                  moved=bool(mv[0]), failed=bool(fl[0]))
        F_rows.append(r_)
        chk(f"F tread {k}: cleanup of a target with the toe {100 * d:+.0f} cm from the next nose -> toe {r_['toe_out_minus_nose_cm']:+.1f} cm "
            f"(<= {-100 * (FC.OPEN_MARGIN + 0.02) + 0.05:.1f}, >= -2.5: heel over its own nose <= ~2.4 cm), level kept {abs(r_['z'] - pl[k][2]) < 0.02}",
            (not fl[0]) and -2.5 <= r_["toe_out_minus_nose_cm"] <= -100 * (FC.OPEN_MARGIN + 0.02) + 0.05 and abs(r_["z"] - pl[k][2]) < 0.02, r_)

# ---- R. routes of the open-riser families
R_out = {}
for fam in SL.OPEN_FAMS:
    tl = [t for t in gt["tiles"] if t["family"] == fam]
    n_all = n_pos = n_fl = n_flpos = 0
    pos_xy = []
    for t in tl:
        c_ = clip_of(t)
        pts = [t["spawn"][:2]] + [w[:2] for w in t["route"]]
        P_ = torch.tensor(pts, dtype=torch.float32)
        seg = []
        for a, b in zip(P_[:-1], P_[1:]):
            L = float((b - a).norm())
            if L < 1e-3:
                continue
            m = max(int(L / 0.05), 1)
            s_ = torch.arange(m).float()[:, None] / m
            seg.append(torch.cat((a + s_ * (b - a), ((b - a) / L).expand(m, 2)), -1))
        if not seg:
            continue
        S = torch.cat(seg)                                             # (M, 4) xy + direction
        th = torch.atan2(S[:, 3], S[:, 2])
        z = H(S[None, :, 0], S[None, :, 1], c_)[0]
        c, s = torch.cos(th), torch.sin(th)
        Rm = torch.zeros(len(S), 3, 3); Rm[:, 0, 0] = c; Rm[:, 0, 1] = -s; Rm[:, 1, 0] = s; Rm[:, 1, 1] = c; Rm[:, 2, 2] = 1
        mid = 0.5 * (FH.TOE_X + FH.HEEL_X)
        Pp = torch.stack((S[:, 0] - mid * c, S[:, 1] - mid * s, z - FH.SOLE_Z), -1)
        past, has = SL.nose_past(Pp, Rm, c_.expand(len(S)), H)
        cst = SL.nose_cost(past, has)
        onfl = (S[:, 0] > 50.40) & (S[:, 0] < 51.60) & ((S[:, 1] - y).abs() < 0.6)   # the NIST flight (builder: x 50.55-51.45)
        n_all += int((~onfl).sum()); n_pos += int(((cst > 0) & ~onfl).sum()); n_fl += int(onfl.sum()); n_flpos += int(((cst > 0) & onfl).sum())
        pos_xy += [(round(float(S[i, 0]), 2), round(float(S[i, 1]), 2)) for i in ((cst > 0) & ~onfl).nonzero().flatten()[:3].tolist()]
    R_out[fam] = dict(tiles=len(tl), off_flight=n_all, off_flight_cost=n_pos, flight=n_fl, flight_cost=n_flpos, examples=pos_xy[:12])
    print(f"R {fam}: {len(tl)} routes; off the flight {n_pos}/{n_all} samples with nose cost > 0; on the flight {n_flpos}/{n_fl}"
          f" (a foot centred on the route line, any phase); examples off the flight {pos_xy[:6]}", flush=True)
res.append(dict(case="routes", ok=True, value=R_out))
# tread-centre feet on every nist_stairs route pay 0 (the clean placement)
bad = 0; nn = 0
for t in [t for t in gt["tiles"] if t["family"] == "nist_stairs"]:
    c_ = clip_of(t); yy = float(t["spawn"][1])
    for k in range(1, len(noses)):
        tx = noses[k] - 0.035
        P, R = foot_toe(tx, yy, pl[k][2], 0.0)
        past, has = SL.nose_past(P, R, c_, H)
        bad += int(float(SL.nose_cost(past, has)[0]) > 0); nn += 1
chk(f"R clean placement (toe 3.5 cm behind the next nose, heading up) on every nist_stairs tile and tread: cost > 0 in {bad}/{nn}", bad == 0, dict(bad=bad, n=nn))

# ---- B. beam size per level
B_out = {}
for fam in ("ext_single_beams", "ext_beam_fields"):
    per = {}
    for t in [t for t in gt["tiles"] if t["family"] == fam]:
        c_ = clip_of(t)
        pts = torch.tensor([t["spawn"][:2]] + [w[:2] for w in t["route"]], dtype=torch.float32)
        ss = torch.linspace(0, 1, 200)[:, None]
        S = torch.cat([a + ss * (b - a) for a, b in zip(pts[:-1], pts[1:])])
        hh = H(S[None, :, 0], S[None, :, 1], c_)[0]
        per.setdefault(int(t["level"]), []).append(float(hh.max() - hh.min()))
    B_out[fam] = {lv: round(100 * float(torch.tensor(v).median()), 1) for lv, v in sorted(per.items())}
    print(f"B {fam}: beam rise p50 per level (cm) {B_out[fam]}", flush=True)
pin = {k: int(v) for k, v in (x.split(":") for x in os.environ.get("ACP_LEVEL_PIN", "").split(",") if x)}
for fam, lv in pin.items():
    r_ = B_out.get(fam, {}).get(lv)
    chk(f"B pinned level {fam} L{lv}: beam rise p50 {r_} cm (8-9.5 cm wanted)", r_ is not None and 7.5 <= r_ <= 9.5, dict(level=lv, rise_cm=r_, all=B_out[fam]))

print("PROBE_E_OK" if ok else "PROBE_E FAILED")
if out_p:
    json.dump(dict(ok=ok, cases=res, unit=U, cleanup=F_rows, routes=R_out, beams=B_out), open(out_p, "w"), indent=1, default=float)
