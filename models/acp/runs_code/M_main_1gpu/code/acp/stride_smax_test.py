"""stride_smax unit test: python -m acp.stride_smax_test (code patched by patch_stride_smax.py). Off: a 150 m jump enters last2;
ACP_GAIT_SMAX=1.0: it does not, a normal 0.3 m stride still does."""
import importlib
import os
import torch

R = []
for smax, want_big in (("", True), ("1.0", False)):
    os.environ["ACP_GAIT_SMAX"] = smax
    from acp import gait as GA
    GA = importlib.reload(GA)
    n = 2
    lxy = torch.full((n, 2, 2), float("nan")); last2 = torch.zeros(n, 2); fr = torch.zeros(n, dtype=torch.bool)
    f0 = torch.zeros(n, 2, 2); f0[:, 1, 1] = 0.2
    lift = torch.tensor([[True, False], [True, False]]); no = torch.zeros(n, 2, dtype=torch.bool)
    lxy, last2, s, d = GA.stride_step(lxy, last2, f0, lift, no, fr)
    f1 = f0.clone(); f1[0, 0, 0] = 0.3; f1[1, 0, 0] = 150.0               # env 0: normal stride, env 1: a 150 m jump
    td = torch.tensor([[True, False], [True, False]])
    lxy, last2, s, d = GA.stride_step(lxy, last2, f1, no, td, fr)
    ok = abs(float(last2[0, 0]) - 0.3) < 1e-6 and (float(last2[1, 0]) > 100) == want_big and bool(d[1, 0]) == want_big
    R.append(ok)
    print(("ok   " if ok else "FAIL ") + f"SMAX={smax or 'off'}: last2 {last2[:, 0].tolist()} done {d[:, 0].tolist()}")
print("ALL PASS" if all(R) else "FAILED")
