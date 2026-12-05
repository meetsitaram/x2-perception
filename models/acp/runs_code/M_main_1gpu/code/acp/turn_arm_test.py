"""Unit tests of acp/turn_arm.py on the recorded apparatus replays (ours_v2 fixed 2005 / vary 2006, 50 Hz; turn_arm_cases.npz built by
dev/turn_arm/cases.py on the desktop from eval/out/render_review_C_app). usage: python -m acp.turn_arm_test <turn_arm_cases.npz>"""
import math
import os
import sys

os.environ.update(ACP_TURN_RATE_CAP="1", ACP_ARM_SYM="1")
import numpy as np
import torch

from acp import turn_arm as TA

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + " " + str(info))
    if not ok:
        fails.append(name)


def run(wz, L, R):
    n = len(wz)
    ta = TA.TurnArm(TA.JN, 1, "cpu")
    out = np.zeros((n, 3))
    one = torch.ones(1, dtype=torch.bool)
    for i in range(n):
        tg = {}
        c = ta.step(tg, one, one, torch.tensor([float(wz[i])]), torch.tensor([[float(L[i]), float(R[i])]]))
        out[i] = [float(x) for x in c]
    return out


Z = np.load(sys.argv[1])
res = {}
for n in sorted(set(k.split("/")[0] for k in Z.files)):
    c = run(Z[n + "/wz"], Z[n + "/spL"], Z[n + "/spR"])
    tm, st, mv = Z[n + "/turn"], Z[n + "/stairs"], ~Z[n + "/hold"]
    f = lambda v, m: float(v[m].mean()) if m.any() else float("nan")
    res[n] = dict(turn=f(c[:, 0], tm), turn_all=float((c[:, 0] * tm).mean()), sym=float(c[:, 1].mean()), sym_mv=f(c[:, 1], mv), sym_st=f(c[:, 1], st),
                  fwd=float(c[:, 2].mean()), fwd_st=f(c[:, 2], st))
    print("CASE %-16s turn cost in turns %.3f (whole run %.4f) | arm_sym all %.3f moving %.3f stairs %.3f | arm_fwd all %.3f stairs %.3f" % (
        n, res[n]["turn"], res[n]["turn_all"], res[n]["sym"], res[n]["sym_mv"], res[n]["sym_st"], res[n]["fwd"], res[n]["fwd_st"]))
    print("PAY  %-16s per second at the default weights: turn (in turns) %.2f, whole run turn %.3f + arm_sym %.3f + arm_fwd %.3f = %.3f" % (
        n, TA.W_T * res[n]["turn"], TA.W_T * res[n]["turn_all"], TA.W_S * res[n]["sym"], TA.W_F * res[n]["fwd"],
        TA.W_T * res[n]["turn_all"] + TA.W_S * res[n]["sym"] + TA.W_F * res[n]["fwd"]))
b = [res[k] for k in res if k.startswith("base31000")]
c = [res[k] for k in res if k.startswith("Capp35500")]
mx, mn = (lambda L, k: max(x[k] for x in L)), (lambda L, k: min(x[k] for x in L))
check("turn cost: 31,000 small", mx(b, "turn") < 0.05, mx(b, "turn"))
check("turn cost: C_app 35,500 at least 20 x 31,000 and > 0.5", mn(c, "turn") > 0.5 and mn(c, "turn") > 20 * mx(b, "turn"), (mn(c, "turn"), mx(b, "turn")))
check("arm_sym: C_app 35,500 at least 3 x 31,000 (whole run)", mn(c, "sym") > 3 * mx(b, "sym"), (mn(c, "sym"), mx(b, "sym")))
check("arm_sym on stairs: 31,000 < 0.05, C_app 35,500 > 0.8", mx(b, "sym_st") < 0.05 and mn(c, "sym_st") > 0.8, (mx(b, "sym_st"), mn(c, "sym_st")))
check("arm_fwd: 31,000 zero, C_app 35,500 on stairs > 0.3", mx(b, "fwd") < 0.002 and mn(c, "fwd_st") > 0.3, (mx(b, "fwd"), mn(c, "fwd_st")))
# synthetic
t = np.arange(0, 12, 0.02)
sw = 0.25 * np.sin(2 * math.pi * 0.9 * t)
o = run(np.full_like(t, 0.8), 0.1 + sw, 0.1 - sw)
check("symmetric counter-swing at 0.8 rad/s costs nothing", float(o.max()) < 1e-6, float(o.max()))
o = run(np.zeros_like(t), np.full_like(t, 0.15), np.full_like(t, 0.15))
check("standing still, arms level: 0 on all three (reward-hack check a)", float(o.max()) == 0.0, float(o.max()))
o = run(np.full_like(t, 1.4), 0.1 + sw, 0.1 - sw)
check("steady 1.4 rad/s costs (0.6 / 0.4)^2 = 2.25", abs(float(o[-1, 0]) - 2.25) < 0.02, float(o[-1, 0]))
o = run(np.full_like(t, 6.0), 0.1 + sw, 0.1 - sw)
check("cost is capped at 9", abs(float(o[-1, 0]) - 9.0) < 1e-4, float(o[-1, 0]))
o = run(np.zeros_like(t), 0.1 + 0.1 * np.sin(2 * math.pi * 0.9 * t), -0.4 - 0.35 * np.sin(2 * math.pi * 0.9 * t))
check("right arm 3.5 x range, 0.5 rad forward offset: arm_sym > 1.0, arm_fwd > 0", float(o[300:, 1].mean()) > 1.0 and float(o[300:, 2].mean()) > 0.0, (float(o[300:, 1].mean()), float(o[300:, 2].mean())))
need, ok = TA.gate_ok()
check("turn gate allowance: (180 - 15) deg at the cap + 1 s hold fits 8 s", ok, "%.2f s" % need)
need2, ok2 = TA.gate_ok(turn_deg=180.0, gate_deg=0.0)
check("full 180 deg at the cap: %.2f s" % (math.pi / TA.CAP), abs(math.pi / TA.CAP - 3.93) < 0.01)
off = __import__("subprocess").run([sys.executable, "-c", "import os\nfor k in ('ACP_TURN_RATE_CAP','ACP_ARM_SYM'): os.environ.pop(k, None)\n"
                                    "from acp import turn_arm as T\nprint(T.ON, T.G_terms())"], capture_output=True, text=True).stdout.strip()
check("flags off: no terms", off == "False {}", off)
print("ALL PASS" if not fails else "FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
