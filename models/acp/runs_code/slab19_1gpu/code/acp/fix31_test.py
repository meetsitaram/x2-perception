"""fix31 unit tests (CPU, 2026-12-02): python -m acp.fix31_test  -> "fix31_test: 0 failed".
Flag defaults, Fix A top_edge term wiring and the edge-vs-stable event rule, Fix B stair mask (expression and the stance-gap rate in
train.py), stair_land up-only gate, std ceiling multiplier. Flags are tested in subprocesses (module-level switches)."""
import os
import subprocess
import sys

fails = []
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        fails.append(name)


def sub(code, **env):
    e = {k: v for k, v in os.environ.items() if not (k.startswith("ACP_") or k.startswith("X2_"))}
    e.update(env); e["PYTHONPATH"] = HERE + ":" + e.get("PYTHONPATH", ""); e["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, cwd=HERE)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1], r.stderr[-300:]


# ---- defaults: every new switch off with no flags
rc, out, err = sub("from acp import pq3 as P, approach_terms as A; print(P.TOP_PEN, P.STAIR_MASK, P.LAND_UP_ONLY, 'top_edge' in A.TERMS, 'stair_land' in A.TERMS)")
check("flags unset: TOP_PEN, STAIR_MASK, LAND_UP_ONLY off; no top_edge / stair_land term", rc == 0 and out == "False False False False False", (rc, out, err))
# ---- Fix A wiring
rc, out, err = sub("from acp import pq3 as P\nprint(P.TOP_PEN)", ACP_FIX_TOP_EDGE_W="30")
check("ACP_FIX_TOP_EDGE_W without ACP_PQ3_TOP_OK refused", rc != 0 and "needs ACP_PQ3_TOP_OK" in (out + err), (rc, out, err[-120:]))
rc, out, err = sub("from acp import approach_terms as A\nw = A.ApproachWeights().weights(0.02)\nprint(A.SIGN['top_edge'], A.EVENT['top_edge'], round(w['app_top_edge'], 3), A.W_BASE['top_edge'])",
                   ACP_FIX_TOP_EDGE_W="30", ACP_PQ3_TOP_OK="1")
check("top_edge: sign -1, event, G weight -30 / dt = -1500, no multiplier", rc == 0 and out == "-1 True -1500.0 30.0", (rc, out, err))
# edge vs stable: the event rule of zones (land & on_top & ~stair & ~top_stable) on synthetic tops (sole frame, no yaw)
rc, out, err = sub(r'''
import torch
from acp import pq3 as P
from acp.zones import TOE_X, HEEL_X, HALF_Y
pts, foot, edge = P.top_points(TOE_X, HEEL_X, HALF_Y, 0.0)
def h(x0, x1, y0=-9.0, y1=9.0, z=0.15):
    x, y = pts[:, 0], pts[:, 1]
    return torch.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), torch.full_like(x, z), torch.zeros_like(x))
cases = dict(stable=h(-0.20, 0.25), toe_2cm=h(-0.20, TOE_X + 0.02), toe_4cm=h(-0.20, TOE_X + 0.04), heel_past=h(-0.05, 0.25),
             half=h(0.02, 0.25), narrow_9cm=h(-0.20, 0.25, -0.045, 0.045))
H = torch.stack(list(cases.values())); top = torch.full((len(cases),), 0.15)
ok = P.top_stable(H, top, foot, edge)
land = torch.ones(len(cases), dtype=torch.bool); on_top = land.clone(); stair = torch.zeros_like(land)
ev = land & on_top & ~stair & ~ok
print({k: int(e) for k, e in zip(cases, ev)})
''', ACP_FIX_TOP_EDGE_W="30", ACP_PQ3_TOP_OK="1")
want = "{'stable': 0, 'toe_2cm': 1, 'toe_4cm': 0, 'heel_past': 1, 'half': 1, 'narrow_9cm': 1}"
lines = out
check("edge event: stable / toe tip 4 cm from the edge -> 0; toe 2 cm, heel past, half on, 9 cm wide top -> 1", rc == 0 and want in lines, (rc, out, err))
rc, out2, err = sub(r'''
import torch
from acp import pq3 as P
pts, foot, edge = P.top_points(0.13, -0.09, 0.045, 0.0)
H = torch.zeros(1, pts.shape[0]); ok = P.top_stable(H, torch.zeros(1), foot, edge)
land = torch.ones(1, dtype=torch.bool); print(int((land & land & ~torch.ones(1, dtype=torch.bool) & ~ok).sum()))
''', ACP_FIX_TOP_EDGE_W="30", ACP_PQ3_TOP_OK="1")
check("edge event never on a stair family", rc == 0 and out2 == "0", (rc, out2, err))
# ---- Fix B: the zones mask expression on (n, 2) terms with a family mask (n, 1)
import torch  # noqa: E402
st = torch.tensor([[1.0, 0.5], [0.3, 0.0], [0.7, 0.7]]); smB = torch.tensor([[True], [False], [True]])
m = torch.where(smB, torch.zeros_like(st), st)
check("stair mask: stair-family rows zeroed, others untouched", torch.equal(m, torch.tensor([[0.0, 0.0], [0.3, 0.0], [0.0, 0.0]])), m.tolist())
# patched source: the mask covers exactly st_, pl_, lf_ and is behind the switch; face contact / strike / clearance untouched
zs = open(os.path.join(HERE, "acp", "zones.py")).read()
i0 = zs.index("if PQ3.STAIR_MASK:                                              # fix31 B: no stance")
blk = zs[i0:zs.index("\n            cl_ = ", i0)]
check("stair mask block: masks st_, pl_, lf_ only", all(f"{v} = torch.where(smB_" in blk for v in ("st_", "pl_", "lf_")) and "fc_" not in blk and "cl_ =" not in blk, blk[-200:])
check("stair mask applied before the capped payout (cap_step) and before app_raw", zs.index("fix31 B: no stance") < zs.index("if NT.CAP_ON:") < zs.index('self.app_raw = {}'))
# stance-gap rate in train.py: the replacement logic on a counts vector
ts = open(os.path.join(HERE, "acp", "train.py")).read()
check("train.py: stance gap = c13 / c14 rate under ACP_FIX_STAIR_MASK", 'rates["stance_gap"] = c_[14] / c_[13]' in ts and 'os.environ.get("ACP_FIX_STAIR_MASK", "0") == "1"' in ts)
rc, out, err = sub("from acp import zones as Z\nimport torch\nprint(Z.PQ3.STAIR_MASK)", ACP_FIX_STAIR_MASK="1")
check("ACP_FIX_STAIR_MASK=1 -> PQ3.STAIR_MASK", rc == 0 and out == "True", (rc, out, err))


def rate_logic(c_, flag):
    rates = dict(stance_gap=c_[1] / c_[0], face_before_lift=c_[2] / c_[0], swing_brush=c_[6] / c_[0]) if c_[0] > 0 else {}
    if flag and len(c_) > 14 and rates:
        if c_[13] > 0:
            rates["stance_gap"] = c_[14] / c_[13]
        else:
            rates.pop("stance_gap", None)
    return rates


c = [100, 80, 10, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 20, 3]
r1, r0 = rate_logic(c, True), rate_logic(c[:13], False)
check("rate: stance gap 3/20 = 0.15 with the mask (0.80 counting stairs), face-before-lift still over all crossings",
      abs(r1["stance_gap"] - 0.15) < 1e-9 and abs(r0["stance_gap"] - 0.8) < 1e-9 and r1["face_before_lift"] == r0["face_before_lift"], (r1, r0))
c2 = list(c); c2[13] = 0; c2[14] = 0
check("rate: no non-stair crossings -> stance gap not updated (lambda held)", "stance_gap" not in rate_logic(c2, True))
# ---- stair_land up-only
rc, out, err = sub("from acp import pq3 as P\nprint(P.STAIR_LAND, P.LAND_UP_ONLY)", ACP_PQ3_STAIR_LAND="1", ACP_PQ3_STAIR_LAND_UP_ONLY="1")
check("up-only switch read", rc == 0 and out == "True True", (rc, out, err))
check("zones: stair_land gated by (isup or not LAND_UP_ONLY)", "if PQ3.STAIR_LAND and (isup or not PQ3.LAND_UP_ONLY):" in zs)
gate = lambda sl, isup, uo: bool(sl and (isup or not uo))  # noqa: E731
check("gate truth table: up paid, down not paid with up-only; both paid without",
      [gate(1, 1, 1), gate(1, 0, 1), gate(1, 1, 0), gate(1, 0, 0), gate(0, 1, 0)] == [True, False, True, True, False])
# ---- std ceiling multiplier
check("train.py: std ceiling x ACP_FT_STD_MULT after the start/anchor log_std", 'ft_lstd = ft_lstd + __import__("math").log(float(_fe("ACP_FT_STD_MULT")))' in ts
      and ts.index("ft_lstd = ft_ref.log_std.detach().clone()") < ts.index("ACP_FT_STD_MULT\")))"))
import math  # noqa: E402
ls = torch.log(torch.tensor([0.068, 0.221, 1.23])) + math.log(1.6)
check("std ceiling 1.6 x: 0.068 -> 0.109, 0.221 -> 0.354, 1.23 -> 1.97", torch.allclose(ls.exp(), torch.tensor([0.1088, 0.3536, 1.968]), atol=1e-3), ls.exp().tolist())
# ---- fix31b: defaults
rc, out, err = sub("from acp import pq3 as P, approach_terms as A\nprint(P.TOP_GRADED, P.SO_ON, P.LB_ON, A.D_STANCE, A.D_PLAN, A.LIFT_NEAR, A.CONSTRAINTS['stance_gap']['target'], 'step_over' in A.TERMS)")
check("fix31b flags unset: no graded tops / step-over / liftbin, D 0.15 / 0.15, old lift-off curve, gap target 0.2", rc == 0 and out == "False False False 0.15 0.15 None 0.2 False", (rc, out, err))
rc, out, err = sub("from acp import approach_terms as A\nprint([round(float(A.liftoff_distance(x)), 3) for x in (0.04, 0.05, 0.10, 0.15, 0.30, 0.40, 0.45)])")
check("default lift-off curve unchanged (5 / 15 / 30 / 45 cm trapezoid)", rc == 0 and out == "[0.0, 0.0, 0.5, 1.0, 1.0, 0.333, 0.0]", (rc, out, err))
FB = dict(ACP_AT_D_STANCE="0.02", ACP_AT_D_PLAN="0.02", ACP_AT_LIFT_NEAR="0.02,0.03,0.30", ACP_AT_GAP_TARGET="0.05,0.02")
rc, out, err = sub("from acp import approach_terms as A\nimport torch\n"
                   "print([round(float(A.liftoff_distance(torch.tensor(x))), 3) for x in (0.01, 0.02, 0.025, 0.03, 0.05, 0.10, 0.25, 0.30)], "
                   "round(float(A.stance_near_face(torch.tensor(0.01), torch.tensor(True))), 3), float(A.stance_near_face(torch.tensor(0.025), torch.tensor(True))), "
                   "float(A.planned_near_face(torch.tensor(0.03), torch.tensor(True))), A.CONSTRAINTS['stance_gap']['target'], A.CONSTRAINTS['stance_gap']['band'])", **FB)
check("near-face flags: lift-off 0 at <= 2 cm, 0.5 at 2.5, full at 3, 0.926 at 5, 0.741 at 10, 0.185 at 25, 0 at 30; stance 0.25 at 1 cm, 0 at 2.5 cm; plan 0 at 3 cm; target 0.05 / 0.02",
      rc == 0 and out == "[0.0, 0.0, 0.5, 1.0, 0.926, 0.741, 0.185, 0.0] 0.25 0.0 0.0 0.05 0.02", (rc, out, err))
zs = open(os.path.join(HERE, "acp", "zones.py")).read()
check("zones: stance-gap rate counts lift-offs within AT.D_STANCE (no literal 0.15 left in the counts)",
      "(cnt_ & (self.df_lift_a[gi] < AT.D_STANCE))" in zs and "(cB_ & (self.df_lift_a[gi] < AT.D_STANCE))" in zs and "df_lift_a[gi] < 0.15)).float().sum(), (cnt_" not in zs)
rc, out, err = sub("from acp import pq3 as P\nprint(P.TOP_GRADED, P.TW_S, P.TW_E)", ACP_PQ3_TOP_W="0.5,0.25")
check("ACP_PQ3_TOP_W without TOP_OK refused", rc != 0 and "needs ACP_PQ3_TOP_OK" in err, (rc, err[-100:]))
OW = "\n".join([
    "import torch",
    "from acp import pq3 as P",
    "from acp import planner as PL",
    "T, N, NB = 100, 1, PL.NB",
    "c = torch.zeros(T, N, NB, dtype=torch.bool); c[10:30, 0, 0] = True; c[40:60, 0, 0] = True; c[70:100, 0, 0] = True; c[0:20, 0, 1] = True; c[25:45, 0, 1] = True; c[55:85, 0, 1] = True",
    "valid = torch.ones(T, N, dtype=torch.bool)",
    "res = []",
    "for code in (2, 4, 5, 1, 3):",
    "    ev = torch.zeros(T, N, 2, dtype=torch.int8); ev[69, 0, 0] = code; kind = torch.zeros_like(ev); gap = torch.full((T, N, 2), 0.12)",
    "    ow, onset, out = P.onset_weights(c, valid, ev, gap, kind)",
    "    res.append((round(float(ow[70, 0, 0]), 3), int(out[3][0]) if out is not None else -1))",
    "print(res)"])
rc, out, err = sub(OW, ACP_PQ3_TOP_OK="1", ACP_PQ3_TOP_W="0.5,0.25", ACP_PQ3_W_BAD="0", ACP_PQ3_W_GOOD="1", ACP_PQ3_FHW="1")
check("planner weights at the graded landing: clean 1, stable top 0.5, edge top 0.25, BAD 0, code-3 1; metrics code 4 -> clean (2), 5 -> bad (1)",
      rc == 0 and out == "[(1.0, 2), (0.5, 2), (0.25, 1), (0.0, 1), (1.0, 1)]", (rc, out, err))
check("zones: top grade override keeps the weight-0 clauses (strike / graze / trip, toe on face, giant, close)",
      "tg_ = land_g & on_top & ~stf_ & ~(hs | giant_ | close_ | fsx_)" in zs)
rc, out, err = sub("from acp import pq3 as P\nprint(P.SO_ON)", ACP_FIX_STEP_OVER_W="12")
check("ACP_FIX_STEP_OVER_W without crossing grades refused", rc != 0 and "needs the crossing grades" in err, (rc, err[-100:]))
rc, out, err = sub("from acp import approach_terms as A\nprint(A.SIGN['step_over'], A.EVENT['step_over'], round(A.ApproachWeights().weights(0.02)['app_step_over'], 3))",
                   ACP_FIX_STEP_OVER_W="12", ACP_PQ3_FHW="1")
check("step_over: sign +1, event, G weight +12 / dt = 600", rc == 0 and out == "1 True 600.0", (rc, out, err))
check("zones: step_over = land & ~stair & ~on_top & ~g_bad & heel past the face line, latched on waypoint distance",
      "so_ = land_g & ~stf_ & ~on_top & ~g_bad & (pc[..., 1] > self.pq3_line[gi])" in zs and "pay_ = so_.any(-1) & (dist < sod_ - PQ3.SO_DMIN)" in zs
      and "self.so_d[ids] = INF; self.so_dp[ids] = INF" in zs)
INF = float("inf")


def latch_seq(seq, dmin=0.2):
    so_d, so_dp, pays = INF, INF, []
    for dist, so in seq:
        sod = INF if dist > so_dp + 0.5 else so_d
        pay = so and dist < sod - dmin
        so_d = dist if pay else sod; so_dp = dist; pays.append(int(pay))
    return pays


# over beam 1 (3.0 -> 2.7 pays), step back (2.9), over it again (2.7 / 2.69: no pay), next beam (2.3 pays), waypoint switch (0.1 -> 4.0:
# new latch), step-over there pays; repeated "clean" landings at one spot pay once
seq = [(3.0, False), (2.7, True), (2.9, False), (2.7, True), (2.69, True), (2.3, True), (0.1, False), (4.0, False), (3.7, True), (3.7, True), (3.7, True)]
p = latch_seq(seq)
check("step-over latch: back-and-forth over one beam pays once, next beam pays, waypoint switch resets, same spot pays once",
      p == [0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0], p)
print(f"fix31_test: {len(fails)} failed" + (f" {fails}" if fails else ""), flush=True)
sys.exit(1 if fails else 0)
