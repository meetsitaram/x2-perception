"""pqv3 unit test (CPU): per-foothold outcome weights reach the right planner targets; flags off = unchanged label weights; gap bins.
Run: ACP_PQ3_FHW=1 python -m acp.pq3_test"""
import os
import sys

os.environ.setdefault("ACP_PQ3_FHW", "1")
import torch  # noqa: E402

from acp import planner as P  # noqa: E402
from acp import pq3 as PQ3  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + info if info else ""))
    if not ok:
        fails.append(name)


T, N, NB = 100, 2, P.NB
c = torch.zeros(T, N, NB, dtype=torch.bool)
# env 0: foot 0 stands 10-29, 40-59, 70-99; foot 1 stands 0-19 (start), 25-44, 55-84
for a, b in ((10, 30), (40, 60), (70, 100)):
    c[a:b, 0, 0] = True
for a, b in ((0, 20), (25, 45), (55, 85)):
    c[a:b, 0, 1] = True
c[:, 1] = c[:, 0]                                    # env 1: same walk, graded clean
valid = torch.ones(T, N, dtype=torch.bool)
ev = torch.zeros(T, N, 2, dtype=torch.int8); kind = torch.zeros_like(ev); gap = torch.full((T, N, 2), 9.0)
ev[69, 0, 0] = 1; gap[69, 0, 0] = 0.01               # env 0: foot 0 lands at 70 after a BAD crossing, planned toe gap 1 cm
ev[69, 1, 0] = 2; gap[69, 1, 0] = 0.12               # env 1: clean, 12 cm
ow, onset, out = PQ3.onset_weights(c, valid, ev, gap, kind)
check("onsets found (foot 0 at 10/40/70, foot 1 at 25/55)", bool(onset[40, 0, 0] and onset[70, 0, 0] and onset[25, 0, 1] and onset[55, 0, 1]))
check("bad: landing 70, pre-crossing 40 (foot 0) and stance 55 (foot 1) get W_BAD",
      abs(float(ow[70, 0, 0]) - PQ3.W_BAD) < 1e-6 and abs(float(ow[40, 0, 0]) - PQ3.W_BAD) < 1e-6 and abs(float(ow[55, 0, 1]) - PQ3.W_BAD) < 1e-6)
check("bad: other onsets stay 1", float(ow[10, 0, 0]) == 1.0 and float(ow[25, 0, 1]) == 1.0)
check("clean: same footholds get W_GOOD", abs(float(ow[40, 1, 0]) - PQ3.W_GOOD) < 1e-6 and abs(float(ow[55, 1, 1]) - PQ3.W_GOOD) < 1e-6)
pre, e_, f_, g_, gp_, kd_ = out
check("metrics event: pre-crossing onset index 40 for both envs", pre.tolist() == [40, 40], str(pre.tolist()))
evn = torch.zeros(T, N, dtype=torch.bool)
lw0 = P.label_weights(c, valid, evn, 2)
lw1 = P.label_weights(c, valid, evn, 2, ow=None)
check("ow=None gives the pqv2 weights (all 1 without events)", torch.equal(lw0, lw1) and bool((lw0 == 1).all()))
lw = P.label_weights(c, valid, evn, 2, ow=ow)
# observation steps 30..38 (even) target foot 0's next onset at 40 -> W_BAD in env 0, W_GOOD in env 1
check("planner targets of the pre-crossing foothold weighted (steps 30-38)",
      bool(torch.allclose(lw[15:20, 0, 0], torch.full((5,), PQ3.W_BAD))) and bool(torch.allclose(lw[15:20, 1, 0], torch.full((5,), PQ3.W_GOOD))),
      str(lw[14:21, 0, 0].tolist()))
check("targets of the foothold at 10 untouched (steps 0-8)", bool((lw[0:5, :, 0] == 1).all()))
evn2 = torch.zeros(T, N, dtype=torch.bool); evn2[40, 0] = True
lw2 = P.label_weights(c, valid, evn2, 2, ow=ow)
check("near-event factor multiplies (0.25 x W_BAD)", abs(float(lw2[16, 0, 0]) - 0.25 * PQ3.W_BAD) < 1e-6)
L = PQ3.Log(); L.events(out, ow, evn); r = L.rows()
check("weight by bin: 0-2 cm bin = W_BAD, 10-15 cm bin = W_GOOD", r.get("pq3/w_bin_0_2") == round(PQ3.W_BAD, 4) and r.get("pq3/w_bin_10_15") == round(PQ3.W_GOOD, 4), str(r))
b = PQ3.gap_bin(torch.tensor([-0.01, 0.0, 0.019, 0.02, 0.05, 0.08, 0.12, 0.17, 0.3]))
check("gap bins", b.tolist() == [0, 0, 0, 1, 2, 3, 4, 5, 6], str(b.tolist()))
check("clear value saturates (0 at <= 0, 0.5 at 2 cm, 1 at >= 4 cm)", PQ3.clear_value(torch.tensor([-0.01, 0.0, 0.02, 0.04, 0.1])).tolist() == [0.0, 0.0, 0.5, 1.0, 1.0])
du = PQ3.down_unsafe(torch.tensor([0.20, 0.17, 0.12, 0.02, 0.20]), torch.tensor(0.22), torch.tensor([False, False, False, False, True]))
check("stairs down: 91 % support clean, 77 % clean, 55 % bad (SUP_DOWN 0.75), heel 2 cm bad, nosing contact bad",
      du.tolist() == [False, False, True, True, True], str(du.tolist()))
print("pq3_test: %d failed" % len(fails))
sys.exit(1 if fails else 0)
