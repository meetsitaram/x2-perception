"""fix31g unit tests (CPU): python -m acp.gait_test   (sets the gait switches itself; the switches-off checks run in subprocesses)
Stride score, stride bookkeeping, level rule (flat / 4x4 / stair / box beyond 1 m), zero pay near faces, standing and stepping in
place, arm-swing sign, the planner short-step part, the per-group std ceiling in train.py, and the reward-hacking table
(per second, (a) standing / stepping in place at an obstacle under a walking command vs (b) crossing it)."""
import os
import subprocess
import sys

os.environ.update(ACP_GAIT_STRIDE="1", ACP_PQ_SHORT="1", ACP_ARM_SWING="1")
import torch  # noqa: E402

from acp import gait as GA  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


t = torch.tensor
# 1 stride score
sc = GA.stride_score(t([0.0, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.80]))
check("stride score 0 at <= 0.15 m, 1 at >= 0.40 m (capped)", float(sc[:3].abs().max()) == 0 and float((sc[5:] - 1).abs().max()) < 1e-6, sc.tolist())
check("stride score monotone", bool((sc[1:] >= sc[:-1]).all()))
# gait2: expectation fixed (smoothstep(0.15, 0.40, 0.315) = 0.732, as in the findings table 5.8 / 8)
check("stride score 31,000 gait (0.315 m) ~0.73, shuffle (0.138 m) 0", abs(float(GA.stride_score(t(0.315))) - 0.73) < 0.03 and float(GA.stride_score(t(0.138))) == 0)

# 2 stride bookkeeping: two feet, lift / touchdown sequences
N = 3
lxy = torch.full((N, 2, 2), float("nan")); last2 = torch.zeros(N, 2); fresh = torch.zeros(N, dtype=torch.bool)
F = lambda a: torch.zeros(N, 2, dtype=torch.bool) | t(a)  # noqa: E731
f0 = torch.zeros(N, 2, 2); f0[:, 1, 1] = -0.2
# env 0 walks (left foot 0 -> 0.4), env 1 steps in place (lift and land on the spot), env 2 lands with no recorded lift-off
lift = t([[True, False], [True, False], [False, False]])
lxy, last2, s, done = GA.stride_step(lxy, last2, f0, lift, torch.zeros(N, 2, dtype=torch.bool), fresh)
f1 = f0.clone(); f1[0, 0, 0] = 0.4; f1[1, 0, 0] = 0.01
td = t([[True, False], [True, False], [True, False]])
lxy, last2, s, done = GA.stride_step(lxy, last2, f1, td & False | td, td, fresh) if False else GA.stride_step(lxy, last2, f1, torch.zeros(N, 2, dtype=torch.bool), td, fresh)
check("stride = lift-off to touchdown travel (0.40 m walking, 0.01 in place)", abs(float(s[0, 0]) - 0.4) < 1e-6 and abs(float(s[1, 0]) - 0.01) < 1e-6, s[:, 0].tolist())
check("touchdown without a recorded lift-off is not a stride", not bool(done[2, 0]))
check("last two strides kept newest first", abs(float(last2[0, 0]) - 0.4) < 1e-6 and float(last2[0, 1]) == 0)
fr = t([True, True, True])
lxy, last2, s, done = GA.stride_step(lxy, last2, f1, torch.ones(N, 2, dtype=torch.bool), torch.zeros(N, 2, dtype=torch.bool), fr)
check("reset clears strides and lift-offs", float(last2.abs().max()) == 0 and bool(torch.isnan(lxy).all()))

# 3 level rule
off = GA.disc_offsets()
check("level disc: centre + rings to 1.0 m, <= 0.16 m apart", off.shape[0] > 90 and abs(float(off.norm(dim=-1).max()) - 1.0) < 1e-6, off.shape[0])


def hf_box(x0, x1, y0, y1, h):
    return lambda x, y: torch.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), torch.full_like(x, h), torch.zeros_like(x))


pxy = torch.zeros(1, 2)
cases = [("flat floor", lambda x, y: torch.zeros_like(x), True),
         ("4x4 beam (8.9 cm) 0.9 m ahead", hf_box(0.86, 0.95, -1, 1, 0.089), False),
         ("4x4 beam 0.9 m behind", hf_box(-0.95, -0.86, -1, 1, 0.089), False),
         ("small 9 cm block 0.7 m to the side", hf_box(-0.045, 0.045, 0.655, 0.745, 0.089), False),
         ("stair riser up 0.6 m ahead", hf_box(0.6, 9, -9, 9, 0.15), False),
         ("stair edge down 0.6 m ahead", hf_box(0.6, 9, -9, 9, -0.15), False),
         ("4 cm L0 beam 0.5 m ahead", hf_box(0.5, 0.55, -1, 1, 0.04), False),
         ("beam 1.2 m ahead (outside the disc)", hf_box(1.2, 1.3, -1, 1, 0.089), True),
         ("2 cm floor bump", hf_box(0.3, 0.4, -1, 1, 0.02), True)]
for nm, hf, exp in cases:
    got = bool(GA.level_mask(hf, pxy, off)[0])
    check(f"level rule: {nm} -> {exp}", got == exp)

# 4 Gait.step: zero pay near faces, when standing, stepping in place; full pay for long strides on the flat


class _E:
    zones = None


names = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_knee_joint"]
g = GA.Gait(_E(), names, 4, "cpu")
g.last2[:] = t([[0.45, 0.45], [0.45, 0.45], [0.02, 0.02], [0.45, 0.45]])
g.fresh[:] = False
tg = {}
p = torch.zeros(4, 3); q = torch.zeros(4, 5); P9 = torch.zeros(4, 9, 3)
c = torch.ones(4, 2, dtype=torch.bool)
gv = t([1.0, 1.0, 1.0, 0.0])
gm = torch.ones(4, dtype=torch.bool)
walking = torch.ones(4, dtype=torch.bool)
hf_env = lambda x, y, gi: torch.where((gi[:, None] == 1) & (x > 0.5), torch.full_like(x, 0.15), torch.zeros_like(x))  # noqa: E731  env 1 at a stair
g.step(tg, gm, p, q, P9, c, c, gv, walking, hf_env)
gs = tg["gait_stride"]
check("stride pay: long strides on the flat = 1 (x W)", abs(float(gs[0]) - 1) < 1e-6, gs.tolist())
check("stride pay 0 within 1 m of a face (env at a stair)", float(gs[1]) == 0)
check("stride pay 0 when stepping in place (0.02 m strides)", float(gs[2]) == 0)
check("stride pay 0 when standing (g_v = 0)", float(gs[3]) == 0)
check("arm swing pay 0 near a face / standing", float(tg["arm_swing"][1]) == 0 and float(tg["arm_swing"][3]) == 0)
# gait2: expectation fixed - dbg_gait_walk = level and outside the arrival disc at any speed (env 3 stands on the flat: marked; its
# pay is 0 through g_v, checked above)
check("dbg level walking marks only level envs", tg["dbg_gait_walk"].tolist() == [1.0, 0.0, 1.0, 1.0])

# 5 arm-swing sign: left hip forward/back offset -> right shoulder follows with +K
mu, k = GA.MU, GA.K
hip_opp = t([[0.3, 0.3]]); hm = torch.zeros(1, 2)
r_follow = float(GA.swing_reward(t([[mu + k * 0.3, mu + k * 0.3]]), hip_opp, hm))
r_still = float(GA.swing_reward(t([[mu, mu]]), hip_opp, hm))
r_oppo = float(GA.swing_reward(t([[mu - k * 0.3, mu - k * 0.3]]), hip_opp, hm))
check("arm swing: following K x opposite hip = 1 > still > opposite sign", abs(r_follow - 1) < 1e-6 and r_follow > r_still > r_oppo, (r_follow, r_still, r_oppo))
check("arm swing K = 0.31, MU = 0.05, SIG = 0.15", (GA.K, GA.MU, GA.SIG) == (0.31, 0.05, 0.15))
qg = torch.zeros(1, 5); qg[0, 1] = 0.3; qg[0, 2] = mu + k * 0.3   # right hip +0.3 -> left shoulder target mu + 0.093
g2 = GA.Gait(_E(), names, 1, "cpu"); g2.fresh[:] = False; tg2 = {}
g2.step(tg2, torch.ones(1, dtype=torch.bool), torch.zeros(1, 3), qg, torch.zeros(1, 9, 3), torch.ones(1, 2, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool), t([1.0]), torch.ones(1, dtype=torch.bool), lambda x, y, gi: torch.zeros_like(x))
check("Gait.step pairs left shoulder with the RIGHT hip", float(GA.swing_reward(qg[:, [2, 3]], qg[:, [1, 0]], g2.hip_m.flip(-1))) > 0.6,
      round(float(tg2["arm_swing"][0]), 3))

# 6 planner short-step part
from acp import pool as POOL  # noqa: E402

check("PQ_PARTS ends with short_n, short_td", POOL.PQ_PARTS[-2:] == ("short_n", "short_td"))
m = 3
p2 = torch.zeros(m, len(POOL.PQ_PARTS)); I = {n: i for i, n in enumerate(POOL.PQ_PARTS)}
p2[:, I["short_n"]] = t([0.0, 10.0, 20.0]); p2[:, I["short_td"]] = t([20.0, 20.0, 20.0])
_, Q, parts = POOL.walk_quality_v2(p2, torch.zeros(m), torch.zeros(m), torch.zeros(m), torch.zeros(m))
check("walk score: short = 0.25 x share of short level steps (0 / 0.125 / 0.25), lower = better", torch.allclose(parts["short"], t([0.0, 0.125, 0.25])), parts["short"].tolist())
from acp import zones as Z  # noqa: E402

check("zones.PQ_COLS = 45 with ACP_PQ_SHORT (= len(PQ_PARTS) - 1)", Z.PQ_COLS == 45 == len(POOL.PQ_PARTS) - 1, Z.PQ_COLS)
off_ = subprocess.run([sys.executable, "-c", "import os\nfor k in ('ACP_PQ_SHORT','ACP_GAIT_STRIDE','ACP_ARM_SWING'): os.environ.pop(k, None)\n"
                       "from acp import pool as P, zones as Z, gait as G, env as E\n"
                       "print(len(P.PQ_PARTS), Z.PQ_COLS, G.ON, 'short' in P.PQ_W, [k for k in E.G if 'gait' in k or 'arm_swing' in k])"],
                      capture_output=True, text=True, cwd=os.getcwd())
check("switches off: PQ_PARTS 44, PQ_COLS 43, gait off, no G terms", off_.stdout.strip().endswith("44 43 False False []"), (off_.stdout.strip()[-60:], off_.stderr[-300:]))

# 7 train.py per-group std ceiling (text checks; the run itself is checked in the sim smoke / launch log)
ts = open(os.path.join(os.path.dirname(GA.__file__), "train.py")).read()
check("train.py: group ceiling only when ACP_FT_STD_MULT_ARM / _LEG set, from the start std", 'if _fe("ACP_FT_STD_MULT_ARM") or _fe("ACP_FT_STD_MULT_LEG")' in ts
      and 'ft_lstd = ft_ref.log_std.detach().clone() + torch.where(ft_grp' in ts and ts.index("fix31g: ceiling per group") > ts.index('ACP_FT_STD_MULT")))'))
check("train.py: arm group = shoulder / elbow / wrist", '("shoulder", "elbow", "wrist")' in ts)

# 8 reward-hacking table (per second, x W), the TRACK rule of 2026-11-14
W_S, W_A = GA.W_S, GA.W_A
rows = [("(a) standing at an obstacle foot, walk command", 0.0, 0.0, 0.0),        # g_v 0, level 0
        ("(a') stepping in place at an obstacle foot", 0.0, 0.02, 0.0),           # g_v ~0 (no progress), level 0
        ("(b) approaching / climbing the obstacle", 1.0, 0.30, 0.0),              # level 0 within 1 m of a face
        ("flat: shuffle (0.138 m, fix31 32,500)", 1.0, 0.138, 1.0),
        ("flat: 31,000 gait (0.315 m)", 1.0, 0.315, 1.0),
        ("flat: Pico-like (>= 0.40 m)", 1.0, 0.45, 1.0)]
print("reward hacking, per second: situation | gait_stride | arm_swing (max) | sum")
pay = {}
for nm, gv_, st_, lv_ in rows:
    a = W_S * gv_ * float(GA.stride_score(t(st_))) * lv_
    b = W_A * gv_ * lv_
    pay[nm] = a + b
    print(f"  {nm:52s} | {a:5.2f} | {b:5.2f} | {a + b:5.2f}")
check("(a) standing / stepping in place at an obstacle never pays more than (b) crossing it",
      max(pay[rows[0][0]], pay[rows[1][0]]) <= pay[rows[2][0]])
check("flat shuffle earns no stride pay", W_S * float(GA.stride_score(t(0.138))) == 0)
print("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
