"""smpf unit test (CPU, 2026-12-02, docs/PLAN_STEP_MARKED_PLANNER_FEEDBACK.md Part B): with ACP_PQ3_W_BAD=0 / ACP_PQ3_W_GOOD=1 a
BAD-marked foothold's planner targets get weight exactly 0 and drop out of the affordance loss (no division by zero, no re-weighting
of the others beyond the weighted mean), clean and ungraded targets keep weight 1; the per-bin BAD share and the weight-0 target share
metrics count what they say. Run: python -m acp.smpf_test"""
import os
import sys

os.environ["ACP_PQ3_FHW"] = "1"
os.environ["ACP_PQ3_W_BAD"] = "0"
os.environ["ACP_PQ3_W_GOOD"] = "1"
import torch  # noqa: E402

from acp import planner as P  # noqa: E402
from acp import pq3 as PQ3  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + info if info else ""))
    if not ok:
        fails.append(name)


check("flags read: W_BAD 0, W_GOOD 1", PQ3.W_BAD == 0.0 and PQ3.W_GOOD == 1.0, f"{PQ3.W_BAD} {PQ3.W_GOOD}")
T, N, NB = 100, 3, P.NB
c = torch.zeros(T, N, NB, dtype=torch.bool)
for a, b in ((10, 30), (40, 60), (70, 100)):             # foot 0 stands 10-29, 40-59, 70-99
    c[a:b, 0, 0] = True
for a, b in ((0, 20), (25, 45), (55, 85)):               # foot 1 stands 0-19, 25-44, 55-84
    c[a:b, 0, 1] = True
c[:, 1] = c[:, 0]
c[:, 2] = c[:, 0]
valid = torch.ones(T, N, dtype=torch.bool)
ev = torch.zeros(T, N, 2, dtype=torch.int8); kind = torch.zeros_like(ev); gap = torch.full((T, N, 2), float("inf"))
ev[69, 0, 0] = 1; gap[69, 0, 0] = 0.01                   # env 0: BAD crossing landing at 70, planned toe gap 1 cm
ev[69, 1, 0] = 2; gap[69, 1, 0] = 0.12                   # env 1: CLEAN crossing, 12 cm
#                                                          env 2: nothing graded
ow, onset, out = PQ3.onset_weights(c, valid, ev, gap, kind)
check("BAD: landing 70, pre-crossing 40 (foot 0), other foot's stance 55 get weight exactly 0",
      float(ow[70, 0, 0]) == 0.0 and float(ow[40, 0, 0]) == 0.0 and float(ow[55, 0, 1]) == 0.0)
check("BAD walk: ungraded footholds keep 1", float(ow[10, 0, 0]) == 1.0 and float(ow[25, 0, 1]) == 1.0)
check("CLEAN: graded footholds weight 1", float(ow[40, 1, 0]) == 1.0 and float(ow[70, 1, 0]) == 1.0 and float(ow[55, 1, 1]) == 1.0)
check("ungraded walk: all 1", bool((ow[:, 2] == 1).all()))
evn = torch.zeros(T, N, dtype=torch.bool)
lw = P.label_weights(c, valid, evn, 2, ow=ow)
check("planner targets of the BAD pre-crossing foothold (steps 30-38) = 0, CLEAN = 1, ungraded = 1",
      bool((lw[15:20, 0, 0] == 0).all()) and bool((lw[15:20, 1, 0] == 1).all()) and bool((lw[15:20, 2, 0] == 1).all()),
      str(lw[14:21, 0, 0].tolist()))
check("no weight other than 0 / 1 / 0.25 appears", set(torch.unique(lw).tolist()) <= {0.0, 1.0})
evn2 = torch.zeros(T, N, dtype=torch.bool); evn2[40, 0] = True; evn2[40, 1] = True
lw2 = P.label_weights(c, valid, evn2, 2, ow=ow)
check("near-event factor: 0.25 x 0 = 0 (BAD), 0.25 x 1 (CLEAN)", float(lw2[16, 0, 0]) == 0.0 and abs(float(lw2[16, 1, 0]) - 0.25) < 1e-6)


class FakeNet:
    """fixed log-probabilities over 187 points, occupancy logits 0"""

    def __init__(self, B):
        g = torch.Generator().manual_seed(0)
        self.logp = torch.log_softmax(torch.randn(B, NB, 187, generator=g), -1)
        self.pts = torch.randn(B, 187, 3, generator=g)

    def __call__(self, hist, goal, scan):
        return self.logp, torch.zeros(self.logp.shape[:2])

    def points(self, scan):
        return self.pts


B = 6
net = FakeNet(B)
pos = torch.randn(B, NB, 3, generator=torch.Generator().manual_seed(1))
occ = torch.ones(B, NB, dtype=torch.bool)
w = torch.ones(B, NB); w[0, 0] = 0.0; w[3, 1] = 0.0
_, la, _ = P.planner_loss_w(net, None, None, None, pos, occ, w)
pos2 = pos.clone(); pos2[0, 0] += 5.0; pos2[3, 1] -= 3.0     # move the weight-0 targets far away
_, la2, _ = P.planner_loss_w(net, None, None, None, pos2, occ, w)
check("weight-0 targets do not change the affordance loss", abs(float(la) - float(la2)) < 1e-6, f"{float(la):.6f} {float(la2):.6f}")
occ_rm = occ.clone(); occ_rm[0, 0] = False; occ_rm[3, 1] = False
_, la_ref, _ = P.planner_loss(net, None, None, None, pos, occ_rm)
check("weight 0 = target removed (equals the unweighted loss without it)", abs(float(la) - float(la_ref)) < 1e-5, f"{float(la):.6f} {float(la_ref):.6f}")
_, la0, _ = P.planner_loss_w(net, None, None, None, pos, occ, torch.zeros(B, NB))
check("all weights 0: finite loss (no division by zero)", bool(torch.isfinite(la0)) and float(la0) == 0.0, str(float(la0)))
L = PQ3.Log(); L.events(out, ow, evn)
L.add("tgt_n", 40); L.add("tgt_w0", 6)
r = L.rows()
check("bin metrics: 0-2 cm BAD share 1 and weight 0; 10-15 cm BAD share 0 and weight 1",
      r.get("pq3/bad_bin_0_2") == 1.0 and r.get("pq3/w_bin_0_2") == 0.0 and r.get("pq3/bad_bin_10_15") == 0.0 and r.get("pq3/w_bin_10_15") == 1.0, str(r))
check("weight-0 target share", r.get("pq3/tgt_w0_share") == 0.15 and r.get("pq3/tgt_n") == 40, str(r))
# smpf r2 (ACP_PQ3_W0_CLAUSES=stance): grade code 3 = BAD for a non-stance clause (clearance / brush / on top) -> weight kept (1),
# counted as BAD in the metrics, not in the weight-0 share; code 1 (stance clause) -> weight 0
ev3 = torch.zeros(T, N, 2, dtype=torch.int8); gap3 = torch.full((T, N, 2), float("inf"))
ev3[69, 0, 0] = 1; gap3[69, 0, 0] = 0.01                 # env 0: stance-tied BAD at 1 cm
ev3[69, 1, 0] = 3; gap3[69, 1, 0] = 0.17                 # env 1: clearance-only BAD at 17 cm
ev3[69, 2, 0] = 2; gap3[69, 2, 0] = 0.17                 # env 2: clean at 17 cm
ow3, _, out3 = PQ3.onset_weights(c, valid, ev3, gap3, kind)
check("r2: code 3 keeps weight 1 on all three footholds, code 1 gives 0",
      float(ow3[40, 1, 0]) == 1.0 and float(ow3[70, 1, 0]) == 1.0 and float(ow3[55, 1, 1]) == 1.0 and float(ow3[40, 0, 0]) == 0.0)
check("r2: metrics count code 3 as BAD", out3[3].tolist() == [1, 1, 2], str(out3[3].tolist()))
L3 = PQ3.Log(); L3.events(out3, ow3, evn); r3 = L3.rows()
check("r2: w0 share by bin: 0-2 cm 1.0, 15-20 cm 0.0 while BAD share there 0.5",
      r3.get("pq3/w0_bin_0_2") == 1.0 and r3.get("pq3/w0_bin_15_20") == 0.0 and r3.get("pq3/bad_bin_15_20") == 0.5, str(r3))
lw3 = P.label_weights(c, valid, evn, 2, ow=ow3)
check("r2: planner targets of the code-3 pre-crossing foothold stay 1", bool((lw3[15:20, 1, 0] == 1).all()) and bool((lw3[15:20, 0, 0] == 0).all()))
# smpf r4 (ACP_PQ3_CLOSE_W0): lift-off toe-to-face 3 cm, no contact -> the crossing is BAD (stance clause, code 1) -> weight 0 on the
# touchdown the crossing foot lifted from (foot 0 onset 40, lift-off at 60), its landing 70 and the other foot's stance 55; foot 1's
# earlier touchdown 25 untouched. 8 cm clean -> code 2 -> weight 1. Latch per swing: set at the toe crossing, reset at the next lift-off.
def _grade(df):
    latch = torch.zeros(1, 2, dtype=torch.bool); dfl = torch.full((1, 2), float("inf"))
    code = 0
    for t in range(60, 70):
        lift = torch.tensor([[t == 60, False]]); ct = torch.tensor([[t == 63, False]])
        if t == 60:
            dfl[0, 0] = df
        latch = PQ3.close_latch(latch, lift, ct, dfl)
        if t == 69:                                          # landing step: g_bad = ... | close_, w0_ = ... | close_ (no contact, no hit)
            code = 1 if bool(latch[0, 0]) else 2
    return code, latch
g3, l3 = _grade(0.03); g8, l8 = _grade(0.08)
check("CLOSE latch: 3 cm -> BAD code 1, 8 cm -> clean code 2", g3 == 1 and g8 == 2, f"{g3} {g8}")
lr = PQ3.close_latch(l3, torch.tensor([[True, False]]), torch.tensor([[False, False]]), torch.full((1, 2), 0.08))
check("CLOSE latch reset at the next lift-off", not bool(lr[0, 0]))
evc = torch.zeros(T, N, 2, dtype=torch.int8); gapc = torch.full((T, N, 2), float("inf"))
evc[69, 0, 0] = g3; gapc[69, 0, 0] = 0.03
evc[69, 1, 0] = g8; gapc[69, 1, 0] = 0.08
owc, _, outc = PQ3.onset_weights(c, valid, evc, gapc, kind)
check("CLOSE 3 cm: pre-crossing touchdown of the SAME foot (foot 0, onset 40) weight 0",
      float(owc[40, 0, 0]) == 0.0 and int(outc[0][0]) == 40 and int(outc[2][0]) == 0, f"{float(owc[40, 0, 0])} pre={outc[0].tolist()} foot={outc[2].tolist()}")
check("CLOSE 3 cm: landing 70 and other foot's stance 55 weight 0, other foot's earlier touchdown 25 kept 1",
      float(owc[70, 0, 0]) == 0.0 and float(owc[55, 0, 1]) == 0.0 and float(owc[25, 0, 1]) == 1.0)
check("CLOSE 8 cm clean: all weight 1", float(owc[40, 1, 0]) == 1.0 and float(owc[70, 1, 0]) == 1.0 and float(owc[55, 1, 1]) == 1.0)
lwc = P.label_weights(c, valid, evn, 2, ow=owc)
check("CLOSE: planner targets of the 3 cm stance foothold are 0, of the 8 cm one 1",
      bool((lwc[15:20, 0, 0] == 0).all()) and bool((lwc[15:20, 1, 0] == 1).all()))
# smpf r4 per-source rows
Ls = PQ3.Log(); Ls.add("tgt_n_goal", 10); Ls.add("tgt_w0_goal", 1); Ls.add("tgt_n_ref", 50); Ls.add("tgt_w0_ref", 5)
PQ3.ARCH[0], PQ3.ARCH[1] = 2.0, 8.0
rs = Ls.rows()
check("per-source weight-0 rows", rs.get("pq3/tgt_w0_share_goal") == 0.1 and rs.get("pq3/tgt_w0_share_ref") == 0.1
      and "pq3/tgt_w0_share_harvest" not in rs and rs.get("pq3/tgt_w0_share_archive") == 0.25, str(rs))
PQ3.ARCH[0], PQ3.ARCH[1] = 0.0, 0.0
print("smpf_test: %d failed" % len(fails))
sys.exit(1 if fails else 0)
