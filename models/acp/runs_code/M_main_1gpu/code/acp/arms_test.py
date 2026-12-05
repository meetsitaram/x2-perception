"""CPU checks of acp/arms.py (no simulator): poses inside the joint ranges and mirrored, swing opposite the legs, modes and payloads
drawn as specified, reward 1 on the command and falling off with the error, and that widening a checkpoint for the 28 new inputs
leaves the network's output unchanged.    python -m acp.arms_test"""
import math, torch
from acp import arms as A

names = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
         "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
         "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"] + A.ARM_NAMES + ["head_yaw_joint", "head_pitch_joint"]
lo = torch.tensor([-2.7, -0.24, -1.68, 0, -0.8, -0.26, -2.7, -2.91, -3.43, 0, -0.8, -0.26, -3.43, -0.35, -0.52,
                   -3.08, -0.06, -2.56, -2.36, -2.56, -0.56, -1.57, -3.08, -2.99, -2.56, -2.36, -2.56, -0.56, -0.72, -0.37, -0.38])
hi = torch.tensor([2.56, 2.91, 3.43, 2.41, 0.45, 0.26, 2.56, 0.24, 1.68, 2.41, 0.45, 0.26, 2.38, 0.35, 0.52,
                   2.04, 2.99, 2.56, 0, 2.56, 0.56, 0.72, 2.04, 0.06, 2.56, 0, 2.56, 0.56, 1.57, 0.37, 0.38])
d0 = torch.zeros(31); d0[[15, 22]] = 0.2; d0[16], d0[23] = 0.2, -0.2; d0[[18, 25]] = -0.6
N = 4000; g = torch.Generator().manual_seed(0); mass = torch.ones(N, 40)
arm = A.ArmCommand(names, d0, lo, hi, N, g, "cpu", mass, [30, 31])
ids = torch.arange(N); goal = torch.arange(N) % 2 == 0
arm.reset(ids, goal)
fr = torch.bincount(arm.mode[goal], minlength=5).float() / goal.sum()
assert all(abs(float(f) - p) < 0.03 for f, p in zip(fr, A.MODE_P)), fr
assert (arm.mode[~goal] == 0).all()
pl = arm.payload
assert (pl[arm.mode == 0] == 0).all() and (pl[arm.mode == 1] == 0).all() and float(pl.max()) <= A.PAYLOAD_MAX + 1e-6
assert (pl[arm.mode == 3][:, 1] == 0).all() and (pl[arm.mode == 4][:, 0] == 0).all() and float(pl[arm.mode == 3][:, 0].mean()) > 1.0
assert torch.allclose(mass[:, 30:32], 1.0 + pl)
q = d0.expand(N, -1).clone(); q[:, 6] = -0.5                          # right leg forward
ref = d0.expand(N, -1).clone(); ref[:, 15:29] = 0.1
o = arm.update(q, ref, goal)
assert o.shape == (N, A.DIM)
c = arm.cmd
assert ((c >= arm.lo - 1e-6) & (c <= arm.hi + 1e-6)).all()
sw = goal & (arm.mode == 0)
dl = c[sw, 0] - (d0[15] + arm.jit[sw, 0]); dr = c[sw, 7] - (d0[22] + arm.jit[sw, 7])
assert float(dl.mean()) < -0.3 and abs(float(dr.mean())) < 0.02, (dl.mean(), dr.mean())   # left arm forward with the right leg
assert torch.allclose(c[~goal], ref[~goal][:, 15:29].clamp(arm.lo, arm.hi))
t = arm.tucked; assert abs(float(t[1] + t[8])) < 1e-6 and abs(float(t[2] + t[9])) < 1e-6 and float(t[0] - t[7]) == 0   # mirrored
qa = q.clone(); qa[:, arm.idx] = arm.cmd
assert torch.allclose(arm.reward(qa), torch.ones(N))
qb = qa.clone(); qb[:, arm.idx] += A.SIG_A
assert torch.allclose(arm.reward(qb), torch.full((N,), math.exp(-1.0)), atol=1e-5)
# widening: same output
import torch.nn as nn
mlp = lambda i, o: nn.Sequential(nn.Linear(i, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, o))
old = mlp(100, 31); st = {"actor." + k: v for k, v in old.state_dict().items()}
pad = A.widen(st, "actor", 128); assert pad == 28
new = mlp(128, 31); new.load_state_dict({k[6:]: v for k, v in st.items()})
x = torch.randn(64, 100); xn = torch.cat((x, torch.randn(64, 28)), -1)
assert torch.allclose(old(x), new(xn), atol=1e-6)
assert A.widen(st, "actor", 128) is False
print("arms_test: all checks passed (modes %s, mean payload in carry %.2f kg)" % ([round(float(f), 3) for f in fr], float(pl[arm.mode == 2].sum(-1).mean())))
