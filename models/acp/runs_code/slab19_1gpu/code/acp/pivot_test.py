"""slab19WP unit test (CPU): python -m acp.pivot_test  (env ACP_PIVOT=1 ACP_PIVOT_W=3 ACP_PIVOT_W_SKATE=6) -> PIVOT_OK"""
import math
import os

os.environ.setdefault("ACP_PIVOT", "1")
os.environ.setdefault("ACP_PIVOT_W", "3")
os.environ.setdefault("ACP_PIVOT_W_SKATE", "6")
import torch  # noqa: E402

from acp import pivot as PV  # noqa: E402


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    ok = True
    # 1. side: left turn (heading error > 0, commanded yaw counter-clockwise) -> left foot (0) inner; right turn -> right (1)
    side = PV.inner_side(torch.tensor([0.8, -0.8, 2.5, -0.1]))
    ok &= side.tolist() == [0, 1, 0, 1]
    pt = torch.tensor([True, True, False, True])
    side = PV.inner_side(torch.tensor([-0.8, 0.8, -0.8, 0.8]), pt, torch.tensor([0.6, -0.6, -0.6, 0.0]))
    ok &= side.tolist() == [0, 1, 1, 0]           # pad: commanded yaw b wins; b == 0 -> heading error
    print("side", ok)
    # 2. costs
    lc = PV.land_cost(torch.tensor([0.0, 0.06, 0.11, 0.16, 0.30]))
    ok &= torch.allclose(lc, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]))
    sk = PV.skate_cost(torch.tensor([0.0, 0.03, 0.0, 0.13]), torch.tensor([0.0, 0.0, 1.0, 0.0]))
    ok &= torch.allclose(sk, torch.tensor([0.0, 0.0, 0.5, 1.0]), atol=1e-6)
    print("costs", ok)
    # 3. sequence: env 0 left turn, left foot re-placed 3 cm away (free) then 20 cm away (full); env 1 right turn, right foot (inner)
    #    planted and twisting 1 rad/s (skate); env 2 not turning (nothing); env 3 left turn on a family out of scope (nothing)
    fams = ["wedge_turn", "stairs_up"]
    q = PV.PivotQ(4, "cpu", fams)
    fam = torch.tensor([0, 0, 0, 1])
    P = torch.zeros(4, 9, 3); P[:, 0, 1] = 0.1; P[:, 1, 1] = -0.1
    R = torch.eye(3).repeat(4, 9, 1, 1)
    turning = torch.tensor([True, True, False, True])
    side = torch.tensor([0, 1, 0, 0])
    c = torch.ones(4, 2, dtype=torch.bool)
    tot = torch.zeros(4, 5)
    keys = ("pivot_land", "pivot_skate", "pivot_on", "pivot_lift_in", "pivot_lift_out")
    for k in range(60):
        P2, R2, c2 = P.clone(), R.clone(), torch.ones(4, 2, dtype=torch.bool)
        if 5 <= k < 10:
            c2[0, 0] = False                                   # env 0 inner lifts
        if k == 10:
            P2[0, 0, 0] += 0.03                                 # lands 3 cm away
        if 20 <= k < 25:
            c2[0, 0] = False
        if k >= 25:
            P2[0, 0, 0] = P[0, 0, 0] + 0.20 if k == 25 else P2[0, 0, 0]
        R2[1, 1] = rotz(0.02 * k)                               # env 1 right foot twists in contact, 1 rad/s
        tg = {}
        q.step(tg, turning, side, fam, P2, R2, c2, c)
        tot += torch.stack([tg[x] for x in keys], -1)
        P, R, c = P2, R2, c2
    print("totals", tot)
    ok &= abs(float(tot[0, 0]) - 1.0) < 1e-4                   # one free landing (3 cm), one full (20 cm)
    ok &= float(tot[0, 3]) == 2 and float(tot[0, 4]) == 0
    ok &= float(tot[1, 1]) > 50 and float(tot[1, 0]) == 0       # twist on the loaded sole: ~0.5 per step x 59 steps
    ok &= float(tot[2].abs().sum()) == 0 and float(tot[3].abs().sum()) == 0
    t = PV.terms()
    ok &= t["pivot_land"] < 0 and t["pivot_skate"] < 0 and PV.EVENT_TERMS == ("pivot_land",)
    print("PIVOT_OK" if ok else "PIVOT_FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
