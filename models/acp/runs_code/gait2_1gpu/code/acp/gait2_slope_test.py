"""gait2 ramp rule tests (CPU): python -m acp.gait2_slope_test   (ACP_GAIT_SLOPE=1; the _HI variant in a subprocess)
Pays on a 10 deg ramp up and down at 0.40 m; zero on stairs, at a step edge, next to a beam and within 1 m of a face (pelvis ray);
unchanged on the flat (same pay as with the switch off); zero above 20 deg; ramp start (flat -> 10 deg kink) still walkable;
ACP_GAIT_SLOPE_HI: at 20 deg a 0.30 m stride gets full pay, at 5 deg it does not."""
import math
import os
import subprocess
import sys

os.environ.update(ACP_GAIT_STRIDE="1", ACP_PQ_SHORT="1", ACP_ARM_SWING="1", ACP_GAIT_SLOPE="1")
import torch  # noqa: E402

from acp import gait as GA  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


t = torch.tensor
tan = lambda d: math.tan(math.radians(d))  # noqa: E731
names = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]


class _Z:
    gait_hpv = None


class _E:
    zones = _Z()


def pay(hf, stride=0.40, ray=None):
    """One goal env walking (g_v 1) at the origin, heading +x, last two strides = stride; hf(x, y) terrain; ray heights default = hf
    sampled 0-1 m along +x every 4 cm."""
    e = _E()
    s_ = torch.arange(26).float() * 0.04
    e.zones.gait_hpv = (ray if ray is not None else hf(s_[None, :], torch.zeros(1, 26)))
    g = GA.Gait(e, names, 1, "cpu"); g.fresh[:] = False; g.last2[:] = stride
    tg = {}
    c = torch.ones(1, 2, dtype=torch.bool)
    g.step(tg, t([True]), torch.zeros(1, 3), torch.zeros(1, 4), torch.zeros(1, 9, 3), c, c, t([1.0]), t([True]),
           lambda x, y, gi: hf(x, y))
    return float(tg["gait_stride"][0]), float(g.slope_deg[0])


flat = lambda x, y: torch.zeros_like(x)  # noqa: E731
ramp = lambda d: (lambda x, y: x * tan(d))  # noqa: E731
p_flat, _ = pay(flat)
check("flat, 0.40 m: full pay", p_flat == 1.0, p_flat)
for d in (10, -10):
    p_, deg = pay(ramp(d))
    check(f"10 deg ramp {'up' if d > 0 else 'down'} at 0.40 m: full pay (slope {deg:.1f} deg)", p_ == 1.0 and abs(deg - 10) < 0.5, p_)
p_, deg = pay(lambda x, y: x * tan(10) * (x > 0).float())
check("ramp start (flat -> 10 deg kink under the robot): walkable", p_ > 0.99, (p_, round(deg, 1)))
p_, deg = pay(ramp(25))
check("25 deg ramp: zero (above 20 deg)", p_ == 0.0, round(deg, 1))
stairs = lambda x, y: (torch.floor((x + 0.3) / 0.28).clamp(min=0) * 0.15)  # noqa: E731
check("stairs (15 cm risers): zero", pay(stairs)[0] == 0.0)
check("step edge down 15 cm 0.3 m ahead: zero", pay(lambda x, y: -0.15 * (x > 0.3).float())[0] == 0.0)
check("step edge up 10 cm 0.8 m behind: zero", pay(lambda x, y: 0.10 * (x < -0.8).float())[0] == 0.0)
check("4x4 beam (8.9 cm) 0.7 m to the side: zero", pay(lambda x, y: 0.089 * ((y > 0.65) & (y < 0.74)).float())[0] == 0.0)
narrow = lambda x, y: 0.04 * ((x > 0.62) & (x < 0.665)).float()  # noqa: E731   L0 beam 4.5 cm wide between grid points
check("4.5 cm L0 beam 0.62 m ahead, between grid points: zero through the pelvis ray", pay(narrow)[0] == 0.0)
check("beam 1.3 m ahead (outside 1 m): pays", pay(lambda x, y: 0.089 * ((x > 1.3) & (x < 1.39)).float())[0] == 1.0)
check("ramp side drop 0.6 m to the left: zero", pay(lambda x, y: x * tan(10) - 0.2 * (y > 0.6).float())[0] == 0.0)
off = subprocess.run([sys.executable, "-c", "import os\nos.environ.update(ACP_GAIT_STRIDE='1')\nos.environ.pop('ACP_GAIT_SLOPE', None)\n"
                      "import torch\nfrom acp import gait as G\n"
                      "class E: zones=None\n"
                      "g=G.Gait(E(), ['left_hip_pitch_joint','right_hip_pitch_joint','left_shoulder_pitch_joint','right_shoulder_pitch_joint'], 1, 'cpu')\n"
                      "g.fresh[:]=False; g.last2[:]=0.40; tg={}; c=torch.ones(1,2,dtype=torch.bool)\n"
                      "g.step(tg, torch.tensor([True]), torch.zeros(1,3), torch.zeros(1,4), torch.zeros(1,9,3), c, c, torch.tensor([1.0]), torch.tensor([True]), lambda x,y,gi: torch.zeros_like(x))\n"
                      "print('PAY', float(tg['gait_stride'][0]))"], capture_output=True, text=True)
check("flat unchanged: same pay with the switch off", off.stdout.strip().endswith("PAY " + str(p_flat)), (off.stdout.strip()[-30:], off.stderr[-200:]))
hi = subprocess.run([sys.executable, "-c", "import os, math\nos.environ.update(ACP_GAIT_STRIDE='1', ACP_GAIT_SLOPE='1', ACP_GAIT_SLOPE_HI='1')\n"
                     "import torch\nfrom acp import gait as G\n"
                     "print('HI', [round(float(G.slope_hi(torch.tensor(d))), 3) for d in (0.0, 8.0, 14.0, 20.0, 25.0)], "
                     "round(float(G.stride_score(torch.tensor(0.30), G.slope_hi(torch.tensor(20.0)))), 3), "
                     "round(float(G.stride_score(torch.tensor(0.30), G.slope_hi(torch.tensor(5.0)))), 3))"], capture_output=True, text=True)
check("ACP_GAIT_SLOPE_HI: full-pay stride 0.40 (< 8 deg) -> 0.35 (14) -> 0.30 (>= 20); 0.30 m pays 1 at 20 deg, < 1 at 5 deg",
      hi.stdout.strip().endswith("HI [0.4, 0.4, 0.35, 0.3, 0.3] 1.0 0.648"), (hi.stdout.strip(), hi.stderr[-200:]))
print("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
