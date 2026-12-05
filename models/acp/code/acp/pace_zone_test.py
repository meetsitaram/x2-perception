"""Unit tests of acp/pace_zone.py (CPU, pure functions + a synthetic-terrain check of the ray geometry).  python -m acp.pace_zone_test"""
import math
import numpy as np
import torch
from acp import approach_terms as A
from acp import pace_zone as PZ

INF = float("inf")
fails = 0


def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (" [%s]" % (info,) if info != "" else ""))
    fails += 0 if ok else 1


def near(a, b, t=1e-6):
    return abs(float(a) - float(b)) <= t


# 1 inside an approach the penalty is unchanged (same ramp as pace_near_obstacle at the same speed)
for v in (0.15, 0.40, 0.45, 0.50, 0.60, 0.81):
    old = A.pace_near_obstacle(np.array(v), np.array(0.3))
    new = PZ.pace_in_zone(np.array(v), PZ.approach_zone(np.array(0.3), np.array(0.3), np.array(0.3)), A.V0, A.V1)
    check("in the approach (0.3 m, head-on) %.2f m/s: penalty unchanged" % v, near(old, new), "%.3f / %.3f" % (old, new))
t_ = PZ.pace_in_zone(torch.tensor([0.55]), PZ.approach_zone(torch.tensor([0.4]), torch.tensor([0.42]), torch.tensor([0.38])), A.V0, A.V1)
check("torch path, 0.55 m/s at 0.4 m: 0.75", near(t_[0], 0.75))
# 2 zone geometry from ray distances
z = lambda c, l, r: bool(PZ.approach_zone(np.array(c), np.array(l), np.array(r)))
check("face 0.5 m ahead: in the zone", z(0.5, 0.5, 0.5))
check("face 0.7 m ahead (old rule charged up to 1.0 m): free", not z(0.7, 0.7, 0.7))
check("no face on the pelvis ray (walking alongside): free", not z(INF, INF, INF))
check("pelvis over / past the face (no rise from under the pelvis): free", not z(INF, 0.2, 0.2))
check("face met at 30 deg from its normal: in the zone", z(0.3, 0.3 + 0.12 * math.tan(math.radians(30)), 0.3 - 0.12 * math.tan(math.radians(30))))
t60 = 0.12 * math.tan(math.radians(60))
check("face met at 60 deg (converging on it at a shallow angle): free", not z(0.3, 0.3 + t60, 0.3 - t60))
check("same, far side ray sees nothing: free", not z(0.3, INF, 0.3 - t60))
check("beam end (one side ray misses, the other agrees): in the zone", z(0.3, INF, 0.3))
check("d < 0 never", not z(-0.05, 0.0, 0.0))
# 3 open pace
op = lambda v, inz=False, dist=2.0, blk=None: float(PZ.open_pace(np.array(v), np.array(inz), np.array(dist), 0.2, None if blk is None else np.array(blk)))
check("open pace: standstill 0", near(op(0.0), 0.0))
check("open pace: 0.25 m/s shuffle 0.2", near(op(0.25), 0.2), op(0.25))
check("open pace: 0.45 / 0.50 / 0.60 m/s full", near(op(0.45), 1) and near(op(0.5), 1) and near(op(0.6), 1))
check("open pace: shuffle earns clearly less than a 0.5 m/s walk (<= 1/4)", op(0.25) <= 0.25 * op(0.5))
check("open pace: soft top, 0.70 half, 0.80 and above 0", near(op(0.7), 0.5) and near(op(0.8), 0) and near(op(1.2), 0))
check("open pace: backwards 0", near(op(-0.5), 0))
check("open pace: 0 inside the approach zone", near(op(0.5, inz=True), 0))
check("open pace: 0 at the arrival disc, half 0.15 m outside it", near(op(0.5, dist=0.2), 0) and near(op(0.5, dist=0.35), 0.5))
check("open pace: 0 when blocked (route finished / pad-driven)", near(op(0.5, blk=True), 0))
# 4 reward-hacking table (per second; weights applied). a = standing / stepping in place at an obstacle foot under a walking command,
#   b = approaching at 0.40 m/s and climbing; the new terms must not make a pay more than b.
W_P, W_O, M2G = A.W_BASE["pace_near_obstacle"], PZ.W_OPEN, 40.0
rows = [("stand at the face (v 0, in zone)", 0.0, True, 0.0), ("step in place at the face (v 0.05)", 0.05, True, 0.0),
        ("stand 0.6 m before the face (outside the zone)", 0.0, False, 0.0), ("shuffle 0.25 m/s in the open", 0.25, False, M2G),
        ("walk 0.50 m/s in the open", 0.50, False, M2G), ("approach 0.40 m/s in the zone", 0.40, True, M2G),
        ("approach 0.50 m/s in the zone", 0.50, True, M2G), ("run 0.80 m/s in the open", 0.80, False, M2G)]
tab = {}
for name, v, inz, m2g in rows:
    pen = -W_P * float(PZ.pace_in_zone(np.array(v), np.array(inz), A.V0, A.V1)); opn = W_O * op(v, inz=inz)
    tab[name] = m2g + pen + opn
    print("   %-48s move2goal %5.1f  pace %6.2f  open %5.2f  total %6.2f /s" % (name, m2g, pen, opn, tab[name]))
a_ = max(tab[rows[0][0]], tab[rows[1][0]], tab[rows[2][0]]); b_ = tab[rows[5][0]]
check("standing / stepping in place at an obstacle never pays more than approaching it", a_ < b_, "%.1f < %.1f" % (a_, b_))
check("the new terms pay nothing for standing anywhere", a_ <= 1e-9)
check("open walk 0.5 m/s beats the 0.25 m/s shuffle by 0.8 x W_OPEN", near(tab[rows[4][0]] - tab[rows[3][0]], 0.8 * W_O))
check("open pace stays <= 20 % of move2goal", W_O <= 0.2 * M2G, W_O)
check("slowing to 0.40 in the zone still beats 0.50 there", tab[rows[5][0]] > tab[rows[6][0]])
# 5 ray geometry on a synthetic beam (Tracker.step with a stub Zones): beam face at x = 1.0 .. 1.1, 9 cm high, along y
class Zs:
    @staticmethod
    def _h(x, y):
        return torch.where((x >= 1.0) & (x <= 1.1), torch.full_like(x, 0.09), torch.zeros_like(x))
    def _ray(self, px, py, u, s, clip):
        return self._h(px[..., None] + u[:, 0, None, None] * s, py[..., None] + u[:, 1, None, None] * s)
    @staticmethod
    def _face(h, s):
        rise = h - h[..., :1]; isf = (rise > 0.03) & (rise < 1.0); has = isf.any(-1); k = isf.float().argmax(-1)
        return torch.where(has, (s[k] - 0.02).clamp(min=0.0), torch.full_like(k, INF, dtype=h.dtype)), None, has
def run(px, vx, vy):
    tr = PZ.Tracker(1, "cpu"); gi = torch.tensor([0])
    p = torch.tensor([[px, 0.0, 0.7]]); v = torch.tensor([[vx, vy, 0.0]]); sp = v[:, :2].norm(dim=-1)
    u = torch.tensor([[1.0, 0.0]]); z2 = torch.zeros(1, 2, dtype=torch.bool)
    d_old = Zs._face(Zs()._ray(p[:, 0:1], p[:, 1:2], u, torch.arange(26).float() * 0.04, None), torch.arange(26).float() * 0.04)[0][:, 0]
    pc, po = tr.step(Zs(), gi, p, v, sp, u, d_old, None, torch.tensor([3.0]), 0.2, z2, z2, torch.zeros(1, 2, 2), torch.zeros(1, dtype=torch.bool),
                     torch.zeros(1, dtype=torch.bool), A)
    return bool(tr.in_zone[0]), float(A.pace_near_obstacle(sp, d_old)[0]), float(PZ.open_pace((v[:, :2] * u).sum(-1), tr.in_zone, torch.tensor([3.0]), 0.2)[0])
iz, old, opn = run(0.7, 0.5, 0.0)
check("beam: 0.3 m before, walking at it 0.5 m/s: in zone, old penalty 0.5, open 0", iz and near(old, 0.5) and near(opn, 0), (iz, old, opn))
iz, old, opn = run(0.3, 0.5, 0.0)
check("beam: 0.7 m before, 0.5 m/s: old rule charged 0.5, zone free, open pace full", (not iz) and near(old, 0.5) and near(opn, 1), (iz, old, opn))
iz, old, opn = run(0.9, 0.0, 0.5)
check("beam: 0.1 m beside it, walking alongside (waypoint across it): old rule charged, zone free", (not iz) and near(old, 0.5), (iz, old))
iz, old, opn = run(0.9, 0.5 * math.cos(math.radians(70)), 0.5 * math.sin(math.radians(70)))
check("beam: converging at 70 deg from its normal: zone free", not iz, iz)
iz, old, opn = run(0.8, 0.5 * math.cos(math.radians(30)), 0.5 * math.sin(math.radians(30)))
check("beam: walking at it 30 deg off its normal, 0.2 m before: in zone", iz, iz)
iz, old, opn = run(1.05, 0.5, 0.0)
check("beam: pelvis over the beam: free", (not iz) and near(old, 0), (iz, old))
iz, old, opn = run(1.3, 0.5, 0.0)
check("beam: crossed, walking away: free, open pace full", (not iz) and near(old, 0) and near(opn, 1), (iz, old, opn))
iz, old, opn = run(0.7, -0.5, 0.0)
check("beam: backing away from it: zone free", not iz, iz)
print("pace_zone_test: %d failed" % fails)
print("ALL PASS" if fails == 0 else "FAILED")
raise SystemExit(1 if fails else 0)
