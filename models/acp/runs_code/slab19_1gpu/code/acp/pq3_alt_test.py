"""smpf Part C unit tests (CPU, no simulator; acp/pq3_alt.py): ring buffer, radius match, override probability and its latch, the MAXD
cap, ranks 2 / 2-3, first / last step guards, grade attribution and bad-spot position, planner decode candidates (ALT never changes the
decoded output; rank 1 of the candidates = the decoded target), default off. Run: python -m acp.pq3_alt_test"""
import os
import subprocess
import sys

os.environ.update(ACP_PQ3_ALT="1", ACP_PQ3_ALT_SLOTS="4", ACP_PQ3_ALT_KEEP="300", ACP_PQ3_ALT_P="0.3", ACP_PQ3_ALT_R="0.3",
                  ACP_PQ3_ALT_MAXD="0.25", ACP_PQ3_ALT_RANKS="2")
import torch  # noqa: E402

from acp import pq3_alt as A  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""))
    if not ok:
        fails.append(name)


torch.manual_seed(0)
# ---------------------------------------------------------------- 1 ring buffer
M = A.Mem(3, 4)
M.add(torch.tensor([0, 0, 1]), torch.tensor([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]]), 10)
check("ring: two spots on route 0, one on route 1", M.count(10) == 3 and int(M.ptr[0]) == 2 and int(M.ptr[1]) == 1, M.ptr.tolist())
M.add(torch.tensor([0, 0, 0]), torch.tensor([[2.0, 0], [3.0, 0], [4.0, 0]]), 11)       # 5 spots into 4 slots: the oldest goes
xs = sorted(M.xy[0, :, 0].tolist())
check("ring: wrap keeps the last 4 of route 0", xs == [1.0, 2.0, 3.0, 4.0] and int(M.ptr[0]) == 1, xs)
M2 = A.Mem(2, 4)
M2.add(torch.zeros(6, dtype=torch.long), torch.arange(6.0).unsqueeze(-1).expand(6, 2).clone(), 5)   # 6 spots in one call
check("ring: one call with more spots than slots keeps the last 4", sorted(M2.xy[0, :, 0].tolist()) == [2.0, 3.0, 4.0, 5.0], M2.xy[0, :, 0].tolist())
check("ring: spots expire after KEEP iterations", M.count(10 + 300) == 5 and M.count(11 + 301) == 0 and M.count(9) == 0,
      (M.count(310), M.count(312)))
# ---------------------------------------------------------------- 2 radius match
M = A.Mem(2, 4)
M.add(torch.tensor([0]), torch.tensor([[1.0, 1.0]]), 0)
q = torch.tensor([[[1.29, 1.0], [1.31, 1.0]], [[1.0, 1.0], [1.0, 1.0]]])
nr = M.near(torch.tensor([0, 1]), q, 0)
check("radius: 0.29 m near, 0.31 m not, other route never", nr.tolist() == [[True, False], [False, False]], nr.tolist())

# ---------------------------------------------------------------- helpers for State
def mk(N, spot=(0.5, 0.0), alt_dx=0.10):
    st = A.State(N, 2, "cpu")
    st.mem.add(torch.tensor([0]), torch.tensor([spot]), 0)
    st.ntd[:] = 1
    st.cur_xy[:] = 0.0                                          # feet at the origin
    tgt = torch.zeros(N, 9, 3); tgt[:, 0, 0] = 0.5; tgt[:, 1, 0] = 0.5   # both feet's rank-1 at the bad spot (root at origin, yaw 0)
    occ = torch.ones(N, 9)
    cand = torch.zeros(N, 2, 4, 3)
    for r, dx in enumerate((0.0, alt_dx, 0.2, 0.3)):
        cand[:, :, r, 0] = 0.5 + dx
    return st, tgt, occ, cand


A.IT[0] = 1
N = 20000
p0, H0 = torch.zeros(N, 3), torch.eye(3).expand(N, 3, 3)
ep = torch.full((N,), 50, dtype=torch.long)
no_last = torch.zeros(N, dtype=torch.bool)
route0 = torch.zeros(N, dtype=torch.long)
# ---------------------------------------------------------------- 3 override probability, latch
st, tgt, occ, cand = mk(N)
out = st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
fr = float(st.app.float().mean())
check("probability: share substituted ~ P = 0.3", abs(fr - 0.3) < 0.015, round(fr, 4))
sub = st.app[:, 0]
check("override: substituted feet get rank 2 (+0.10 m), others keep rank 1", bool((out[sub, 0, 0] - 0.6).abs().max() < 1e-6)
      and bool((out[~sub, 0, 0] - 0.5).abs().max() < 1e-6) and bool((out[:, 2:] == tgt[:, 2:]).all()))
app1 = st.app.clone()
out2 = st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("latch: the decision is held while the foot stays at the bad spot (no per-step redraw)", bool((st.app == app1).all()))
far = tgt.clone(); far[:, :2, 0] = 2.0
st.apply(far, occ, cand, p0, H0, route0, ep, no_last)
check("latch: a target off the spot is never substituted", not bool(st.app.any()))
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("latch: back within HOLD steps (radius-edge jitter) keeps the same decision", bool((st.app == app1).all()))
for _ in range(A.HOLD):
    st.apply(far, occ, cand, p0, H0, route0, ep, no_last)
check("latch: cleared after HOLD steps away", not bool(st.latch.any()) and not bool(st.app.any()))
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("latch: a new visit draws again (~P)", abs(float(st.app.float().mean()) - 0.3) < 0.015 and not bool((st.app == app1).all()))
# ---------------------------------------------------------------- 4 MAXD cap, ranks
st, tgt, occ, cand = mk(N, alt_dx=0.30)
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("cap: rank 2 0.30 m from rank 1 (> MAXD 0.25) is never substituted", not bool(st.app.any()) and bool(st.latch.any()))
st, tgt, occ, cand = mk(N, alt_dx=0.24)
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("cap: rank 2 0.24 m away is substituted", bool(st.app.any()))
st, tgt, occ, cand = mk(8)
cand[:, :, 1] = cand[:, :, 0]                                   # rank 2 duplicates rank 1: skipped (MIND), the next point is "rank 2"
pick, ok, rank = A.choose(cand, tgt[:, :2], torch.zeros(8, 2, dtype=torch.bool))
check("ranks: a duplicate of rank 1 is skipped", bool((pick[..., 0] - 0.7).abs().max() < 1e-6) and bool(ok.all()))
st, tgt, occ, cand = mk(8)
pick3, ok3, r3 = A.choose(cand, tgt[:, :2], torch.ones(8, 2, dtype=torch.bool))
check("ranks: RANKS 23 second draw takes rank 3", bool((pick3[..., 0] - 0.7).abs().max() < 1e-6) and bool((r3 == 3).all()), r3[0].tolist())
# ---------------------------------------------------------------- 5 first / last step, stance target, occupancy
st, tgt, occ, cand = mk(N)
st.ntd[:] = 0
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("guard: no substitution before the walk's first step has landed", not bool(st.app.any()))
st, tgt, occ, cand = mk(N)
st.apply(tgt, occ, cand, p0, H0, route0, ep, torch.ones(N, dtype=torch.bool))
check("guard: no substitution on the walk's last step", not bool(st.app.any()))
st, tgt, occ, cand = mk(N)
st.cur_xy[:] = torch.tensor([0.5, 0.0])
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("guard: a target where the foot already stands is not substituted", not bool(st.app.any()))
st, tgt, occ, cand = mk(N)
occ[:, :2] = 0.2
st.apply(tgt, occ, cand, p0, H0, route0, ep, no_last)
check("guard: unoccupied foot targets are not substituted", not bool(st.app.any()))
# yaw: the match is done in the world frame
st, tgt, occ, cand = mk(4, spot=(0.0, 0.5))
Hy = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).expand(4, 3, 3)    # yaw +90 deg: body x = world y
nr = st.mem.near(torch.zeros(4, dtype=torch.long), A.to_world_xy(torch.zeros(4, 3), Hy, tgt[:, :2]), 1)
check("frame: body-yaw targets are matched in world xy", bool(nr.all()))
# ---------------------------------------------------------------- 6 grading attribution, bad-spot position
N2 = 4
st = A.State(N2, 3, "cpu")
e50 = torch.full((N2,), 50, dtype=torch.long)
c = torch.ones(N2, 2, dtype=torch.bool)
xy = torch.zeros(N2, 2, 2)
for t in range(5):                                             # both feet stand at x = 0 (foot 0) / 0.1 (foot 1)
    xy[:, 1, 0] = 0.1
    st.track(c, xy, e50)
c2 = c.clone(); c2[:, 0] = False                                # foot 0 lifts off
xy2 = xy.clone(); xy2[:, 0, 0] = 0.15
st.track(c2, xy2, e50)
xy3 = xy.clone(); xy3[:, 0, 0] = 0.45
st.track(c, xy3, e50)                                          # lands at 0.45
check("track: stance before the swing kept, real step counted", bool((st.pre_xy[:, 0, 0] == 0.0).all()) and bool((st.ntd == 1).all()))
st.app = torch.tensor([[True, False], [False, False], [False, False], [False, False]])
st.near = torch.tensor([[True, False], [True, False], [False, False], [False, False]])
st.elig = torch.ones(N2, 2, dtype=torch.bool)
st.rank = torch.full((N2, 2), 2, dtype=torch.long)
st.used(torch.ones(N2, dtype=torch.bool), e50)
g = torch.tensor([[2, 0], [1, 0], [2, 0], [1, 0]])             # env 0 substituted -> clean; env 1 top-1 at bad -> bad; 2, 3 elsewhere
k = torch.tensor([[0, 0], [0, 0], [0, 0], [1, 0]])             # env 3: a bad stair-down landing
A.IT[0] = 7
st.grade(g, k, torch.tensor([0, 1, 1, 2]), e50 + 3)
r = st.rows()
check("grade: substituted step counted with its grade", r["pq3/alt_graded"] == 1 and r["pq3/alt_clean"] == 1.0 and r["pq3/alt_n"] == 1, r)
check("grade: top-1 at a bad spot counted separately", r["pq3/top1_graded_at_bad"] == 1 and r["pq3/top1_clean_at_bad"] == 0.0)
check("grade: all grades counted", r["pq3/all_graded"] == 4 and r["pq3/all_clean"] == 0.5)
check("bad spot: crossing -> stance before the obstacle (x 0), stair landing -> landing (x 0.45)",
      st.mem.count(7) == 2 and abs(float(st.mem.xy[1, 0, 0]) - 0.0) < 1e-6 and abs(float(st.mem.xy[2, 0, 0]) - 0.45) < 1e-6,
      (st.mem.xy[1, 0].tolist(), st.mem.xy[2, 0].tolist()))
r2 = st.rows()
check("rows: per-window counts reset, totals kept", r2["pq3/alt_n"] == 0 and r2["pq3/alt_n_tot"] == 1 and r2["pq3/alt_graded_tot"] == 1)
st.used(torch.ones(N2, dtype=torch.bool), e50)
st.grade(g, k, torch.tensor([0, 1, 1, 2]), e50 + A.LAT_T + 10)
check("grade: a substitution older than LAT_T steps is not attributed", st.rows()["pq3/alt_graded"] == 0)
# ---------------------------------------------------------------- 7 planner decode: candidates never change the output
from acp import planner as P  # noqa: E402
torch.manual_seed(1)
net = P.build("attn", 40).eval()
B = 6
h, gl, sc = torch.randn(B, 40), torch.randn(B, 3), torch.randn(B, P.NP) * 0.05
with torch.no_grad():
    t0, p0_ = net.decode(h, gl, sc)
    net.alt_kc = 4
    t1, p1_ = net.decode(h, gl, sc)
    cand = net.alt_cand
    net.alt_kc = 0
check("decode: output bit-identical with candidates on", torch.equal(t0, t1) and torch.equal(p0_, p1_))
occm = (p1_[:, :2] > 0.5).unsqueeze(-1)
check("decode: candidate rank 1 = the decoded foot target", cand.shape == (B, 2, 4, 3) and torch.equal(cand[:, :, 0] * occm, t1[:, :2]))
keep = P.DECODE_CHUNK
P.DECODE_CHUNK = 4
with torch.no_grad():
    net.alt_kc = 4
    t2, p2_ = net.decode(h, gl, sc)
    net.alt_kc = 0
P.DECODE_CHUNK = keep
check("decode: chunked call keeps every chunk's candidates", torch.equal(t2, t0) and torch.equal(net.alt_cand, cand))
# ---------------------------------------------------------------- 8 default off
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
envc = {k_: v for k_, v in os.environ.items() if not k_.startswith("ACP_PQ3_ALT")}
o = subprocess.run([sys.executable, "-c", "from acp import pq3_alt as A; print(A.ON)"], cwd=here, env=envc, capture_output=True, text=True)
check("default: ACP_PQ3_ALT unset -> off", o.stdout.strip() == "False", o.stdout.strip() + o.stderr[-200:])
print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}")
sys.exit(1 if fails else 0)
