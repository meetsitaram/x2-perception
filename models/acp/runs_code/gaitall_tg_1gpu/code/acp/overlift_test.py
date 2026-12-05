"""fix31ol CPU unit test (acp/overlift.py): python -m acp.overlift_test  (PYTHONPATH = the patched code dir). "ALL PASS" or FAIL lines.
Reference surface on synthetic terrain (flat, 4x4 of 8.9 and 15 cm, stairs up / down, stacked beams, beam pile, wedge, backward swing),
the cost curve, and whole swings through zones_step (the zones.py swing latch): zero cost for normal swings (flat 6 cm, 4x4 crossing at
7 cm, stair steps up / down), a cost for a 25 cm overlift, one payment per swing at the touchdown. Also: with ACP_OVERLIFT unset the
module and acp.approach_terms are inert (no term), with it set the term is an EVENT penalty of weight W."""
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import torch

os.environ.setdefault("ACP_OVERLIFT_W", "3.0")
from acp import overlift as OL                      # noqa: E402
from acp.zones import TOE_X, HEEL_X, HALF_Y, SOLE_Z  # noqa: E402

R = {}


def check(name, ok, detail=""):
    R[name] = bool(ok)
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""), flush=True)


PTS = torch.tensor([[TOE_X, HALF_Y, SOLE_Z], [TOE_X, -HALF_Y, SOLE_Z], [HEEL_X, 0.0, SOLE_Z], [TOE_X, 0.0, SOLE_Z]])
LINE = torch.stack((torch.linspace(HEEL_X, TOE_X, 5), torch.zeros(5), torch.full((5,), SOLE_Z)), -1)


def boxes(*bx):
    """bx: (x0, x1, z_bottom, z_top[, y0, y1]): the highest top of the boxes containing (x, y); floor 0."""
    def h(x, y):
        out = torch.zeros_like(x)
        for b in bx:
            x0, x1, _zb, zt = b[:4]
            y0, y1 = (b[4], b[5]) if len(b) > 4 else (-9.0, 9.0)
            out = torch.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), torch.maximum(out, torch.full_like(x, zt)), out)
        return out
    return h


def wedge(x0, x1, z1):
    return lambda x, y: torch.where((x >= x0) & (x <= x1), (x - x0) / (x1 - x0) * z1, torch.zeros_like(x))


def foot(px, pz, py=0.0, yaw=0.0):
    """Sole points (1, 2, 4, 3) and line (1, 2, 5, 3) of a flat foot whose link origin is at (px, py, pz); both feet identical."""
    c, s = math.cos(yaw), math.sin(yaw)
    Rb = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    o = torch.tensor([px, py, pz])
    wp = (o + PTS @ Rb.T)[None, None].expand(1, 2, 4, 3).clone()
    lw = (o + LINE @ Rb.T)[None, None].expand(1, 2, 5, 3).clone()
    return wp, lw, o


def ref_at(hfun, px, tx=None, vx=0.0, z_lift=0.0, pz=0.30):
    """Reference surface for a foot at link x = px moving +x (target tx, or velocity vx when tx is None)."""
    wp, lw, o = foot(px, pz)
    fxy = o[:2][None, None].expand(1, 2, 2)
    txy = torch.tensor([tx if tx is not None else px, 0.0])[None, None].expand(1, 2, 2)
    tok = torch.full((1, 2), tx is not None)
    vxy = torch.tensor([vx, 0.0])[None, None].expand(1, 2, 2)
    d, L = OL.look_dir(fxy, vxy, txy, tok, torch.tensor([[1.0, 0.0]]))
    hf = lambda x, y: hfun(x, y)                                             # noqa: E731
    sole = torch.cat((wp, lw), 2)
    under = OL.under_foot(hf, sole); look = OL.lookahead(hf, wp[..., :2], d, L)
    return float(torch.maximum(torch.maximum(torch.full_like(under, z_lift), under), look)[0, 0])


class FakeZ:
    def __init__(self, hfun, plan=None):
        self.dev = torch.device("cpu"); self.hfun = hfun
        self.env = SimpleNamespace(plan_w=plan, plan_m=None if plan is None else torch.ones(1, 9, dtype=torch.bool))

    def _height(self, x, y, clip):
        return self.hfun(x, y)


def swing(hfun, x0, x1, z0, z1, apex, plan=True, n_air=30, n_stance=3):
    """One swing of the left foot from link x0 (stance on surface z0) to x1 (surface z1), the sole's lowest point following a parabola
    z0 -> z1 plus 4 s (1 - s) (apex - (z0 + z1) / 2): peak ~apex (exact when z0 = z1). Returns (costs paid per step list, ol_stats)."""
    plan_w = torch.zeros(1, 9, 3)
    plan_w[0, 0] = torch.tensor([x1, 0.0, 0.0]); plan_w[0, 1] = torch.tensor([x0, 0.0, 0.0])
    z = FakeZ(hfun, plan_w if plan else None)
    gi = torch.tensor([0]); fam = torch.tensor([0]); u = torch.tensor([[1.0, 0.0]])
    pays = []
    traj = [(x0, z0, True)] * n_stance
    amp = apex - (z0 + z1) / 2
    for k in range(1, n_air + 1):
        s_ = k / (n_air + 1)
        traj.append((x0 + (x1 - x0) * s_, z0 + (z1 - z0) * s_ + amp * 4 * s_ * (1 - s_), False))
    traj += [(x1, z1, True)] * n_stance
    c_prev = torch.tensor([[True, True]])
    for i, (x, zs, ct) in enumerate(traj):
        wp, lw, o = foot(x, zs - SOLE_Z)
        P = torch.zeros(1, 9, 3); P[0, 0] = o; P[0, 1] = torch.tensor([x0, 0.3, z0 - SOLE_Z])
        wp[0, 1] = foot(x0, z0 - SOLE_Z, py=0.3)[0][0, 1]; lw[0, 1] = foot(x0, z0 - SOLE_Z, py=0.3)[1][0, 1]
        contact = torch.tensor([[ct, True]])
        lift = c_prev & ~contact
        fr = torch.tensor([[i == 0]])
        pays.append(float(OL.zones_step(z, gi, 1, 1, 1, fam, None, P, wp, lw, u, contact, lift, fr)[0]))
        c_prev = contact
    return pays, z.ol_stats[0].tolist()


def main():
    # ---- cost curve
    e = torch.tensor([-0.05, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20])
    c = OL.cost(e).tolist()
    check("cost: 0 below / at the threshold", c[0] == 0.0 and c[1] == 0.0, c[:2])
    check("cost: 10 cm excess = 1.0 (x W)", abs(c[4] - 1.0) < 1e-6, c[4])
    check("cost: monotone, smooth at the knee", all(c[i] <= c[i + 1] for i in range(6)) and abs(c[3] - 1 / 3) < 1e-6, [round(v, 3) for v in c])
    g1 = float((OL.cost(torch.tensor(0.05 + 1e-4)) - OL.cost(torch.tensor(0.05 - 1e-4))) / 2e-4)
    check("cost: slope continuous at 5 cm (Huber)", abs(g1 - 1 / 0.075) < 0.05, round(g1, 3))
    W = OL.W
    print(f"W = {W}: cost 5 / 10 / 15 / 20 cm excess = {W * c[3]:.2f} / {W * c[4]:.2f} / {W * c[5]:.2f} / {W * c[6]:.2f}", flush=True)
    # ---- reference surfaces
    flat = boxes()
    check("ref flat: the floor", abs(ref_at(flat, 0.0, tx=0.4)) < 1e-6)
    b89 = boxes((0.40, 0.489, 0.0, 0.089))
    check("ref 4x4 (8.9 cm): 0.25 m ahead of the toe on the approach -> its top", abs(ref_at(b89, 0.10, tx=0.70) - 0.089) < 1e-6, ref_at(b89, 0.10, tx=0.70))
    check("ref 4x4: farther than the lookahead -> floor", abs(ref_at(b89, -0.05, tx=0.70)) < 1e-6, ref_at(b89, -0.05, tx=0.70))
    check("ref 4x4: foot over it -> its top", abs(ref_at(b89, 0.38, tx=0.70) - 0.089) < 1e-6)
    b15 = boxes((0.40, 0.55, 0.0, 0.15))
    check("ref 15 cm beam: its top", abs(ref_at(b15, 0.20, tx=0.75) - 0.15) < 1e-6)
    b4 = boxes((0.40, 0.44, 0.0, 0.05))
    check("ref 4 cm wide L0 beam is not skipped by the samples", abs(ref_at(b4, 0.08, tx=0.70) - 0.05) < 1e-6, ref_at(b4, 0.08, tx=0.70))
    st = boxes((0.30, 9.0, 0.0, 0.15), (0.57, 9.0, 0.0, 0.30), (0.84, 9.0, 0.0, 0.45))
    check("ref stairs up, approach: the next tread (rise free)", abs(ref_at(st, 0.10, tx=0.38) - 0.15) < 1e-6, ref_at(st, 0.10, tx=0.38))
    r_mid = ref_at(st, 0.30, tx=0.38)
    check("ref stairs up, mid-swing: the landing tread, NOT the tread after it (lookahead capped at the planned landing)", abs(r_mid - 0.15) < 1e-6, r_mid)
    r_np = ref_at(st, 0.30, tx=None, vx=0.8)
    print(f"  (without a plan, velocity direction, full 0.25 m: ref {r_np:.3f} - the cap matters)", flush=True)
    sd = boxes((-9.0, 0.30, 0.0, 0.30), (-9.0, 0.57, 0.0, 0.15))      # stairs down (+x): tread 0.30 until x 0.30, then 0.15, then floor
    check("ref stairs down: the tread being left", abs(ref_at(sd, 0.15, tx=0.42, z_lift=0.30) - 0.30) < 1e-6)
    check("ref stairs down, over the lower tread: still the lift-off tread", abs(ref_at(sd, 0.40, tx=0.42, z_lift=0.30) - 0.30) < 1e-6)
    stk = boxes((0.40, 0.489, 0.0, 0.089), (0.40, 0.489, 0.089, 0.178))
    check("ref stacked beams: the upper top", abs(ref_at(stk, 0.12, tx=0.70) - 0.178) < 1e-6, ref_at(stk, 0.12, tx=0.70))
    pile = boxes((0.40, 0.489, 0.0, 0.089), (0.45, 0.54, 0.089, 0.178), (0.52, 0.609, 0.0, 0.089))
    check("ref beam pile: its highest point near the path", abs(ref_at(pile, 0.30, tx=0.75) - 0.178) < 1e-6)
    wd = wedge(0.30, 0.90, 0.20)
    rw = ref_at(wd, 0.10, tx=0.40)
    check("ref wedge: the slope height at the far end of the lookahead (<= landing)", 0.0 < rw <= 0.20 * (0.40 + TOE_X - 0.30) / 0.60 + 1e-6, round(rw, 4))
    bk = boxes((-0.50, -0.30, 0.0, 0.15))
    check("ref backward swing (no plan, velocity -x): the box behind", abs(ref_at(bk, 0.0, tx=None, vx=-0.5) - 0.15) < 1e-6, ref_at(bk, 0.0, tx=None, vx=-0.5))
    check("ref backward swing to a planned landing behind the box: the box", abs(ref_at(bk, 0.0, tx=-0.45) - 0.15) < 1e-6)
    check("ref backward swing landing short of the box: floor (the box lies beyond the landing)", abs(ref_at(bk, 0.0, tx=-0.20)) < 1e-6)
    # ---- whole swings (zones_step latch: lift-off -> touchdown, paid once at the touchdown)
    p, s = swing(flat, 0.0, 0.40, 0.0, 0.0, apex=0.06)
    check("swing flat, 6 cm: cost 0, graded once", sum(p) == 0.0 and s[0] == 1 and s[1] == 0, (sum(p), s))
    p, s = swing(flat, 0.0, 0.40, 0.0, 0.0, apex=0.25)
    pays = [x for x in p if x > 0]
    check("swing flat, 25 cm: one payment at the touchdown, cost(0.15)", len(pays) == 1 and p.index(pays[0]) == len(p) - 3
          and abs(pays[0] - float(OL.cost(torch.tensor(0.15)))) < 0.02 and s[1] == 1 and s[4] == 1, (pays, s))
    p, s = swing(b89, 0.10, 0.75, 0.0, 0.0, apex=0.089 + 0.07)
    check("swing over a 4x4 at 7 cm clearance: cost 0", sum(p) == 0.0 and s[0] == 1 and s[1] == 0, (sum(p), s))
    p, s = swing(b89, 0.10, 0.75, 0.0, 0.0, apex=0.089 + 0.25)
    check("swing over a 4x4, sole 25 cm above its top: cost(0.15)", abs(sum(p) - float(OL.cost(torch.tensor(0.15)))) < 0.02 and s[1] == 1
          and s[4] == 0, (round(sum(p), 4), s))
    p, s = swing(b15, 0.15, 0.80, 0.0, 0.0, apex=0.15 + 0.08)
    check("swing over a 15 cm beam at 8 cm: cost 0 (look-back keeps the beam the reference on the way down)", sum(p) == 0.0, sum(p))
    p, s = swing(b15, 0.15, 0.80, 0.0, 0.0, apex=0.15 + 0.25)
    check("swing over a 15 cm beam, 25 cm above its top: cost(0.15)", abs(sum(p) - float(OL.cost(torch.tensor(0.15)))) < 0.02, round(sum(p), 4))
    p, s = swing(st, 0.10, 0.38, 0.0, 0.15, apex=0.15 + 0.07)
    check("swing stairs up, 7 cm over the next tread: cost 0", sum(p) == 0.0 and s[0] == 1, (sum(p), s))
    p, s = swing(st, 0.10, 0.38, 0.0, 0.15, apex=0.15 + 0.25)
    check("swing stairs up, 25 cm over the next tread: cost > 0", sum(p) > 0.5 and s[1] == 1, (round(sum(p), 4), s))
    p, s = swing(sd, 0.15, 0.42, 0.30, 0.15, apex=0.30 + 0.05)
    check("swing stairs down, 5 cm over the tread left: cost 0", sum(p) == 0.0, (sum(p), s))
    p, s = swing(stk, 0.12, 0.75, 0.0, 0.0, apex=0.178 + 0.07)
    check("swing over stacked beams at 7 cm over the upper top: cost 0", sum(p) == 0.0, sum(p))
    # ---- flags: inert when unset, EVENT term of weight W when set
    code = os.path.dirname(os.path.dirname(os.path.abspath(OL.__file__)))
    env0 = {k: v for k, v in os.environ.items() if not k.startswith("ACP_OVERLIFT")}
    q = "import acp.approach_terms as A, acp.overlift as O; print('overlift' in A.TERMS, O.ON)"
    o0 = subprocess.run([sys.executable, "-c", q], env={**env0, "PYTHONPATH": code}, capture_output=True, text=True).stdout.strip()
    check("flags off: no overlift term, module off", o0 == "False False", o0)
    q1 = q + "; print(A.SIGN['overlift'], A.EVENT['overlift'], A.W_BASE['overlift'], A.ApproachWeights().weights(0.02)['app_overlift'])"
    o1 = subprocess.run([sys.executable, "-c", q1], env={**env0, "PYTHONPATH": code, "ACP_OVERLIFT": "1", "ACP_OVERLIFT_W": "3"},
                        capture_output=True, text=True)
    check("flags on: EVENT penalty of weight W (G = -W / dt)", o1.stdout.split() == ["True", "True", "-1", "True", "3.0", "-150.0"], (o1.stdout.split(), o1.stderr[-300:]))
    o2 = subprocess.run([sys.executable, "-c", q], env={**env0, "PYTHONPATH": code, "ACP_OVERLIFT": "1", "ACP_OVERLIFT_W": "0"},
                        capture_output=True, text=True).stdout.strip()
    check("W = 0: metric only (no term)", o2 == "False True", o2)
    bad = [k for k, v in R.items() if not v]
    print("ALL PASS" if not bad else f"FAILED {len(bad)}: {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
