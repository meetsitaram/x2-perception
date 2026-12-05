"""Unit tests of acp/gait_style.py on the recorded walks (Phase A summaries; motion data stays on the shared FS).
  python -m acp.gait_style_test [A_DIR]      (default $GS_A_DIR or /mnt/filesystem-g4/tracks/acp/dev/gait_style/A)"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

os.environ["ACP_GAIT_STYLE"] = "1"
os.environ["ACP_PQ_GSTYLE"] = "1"
os.environ.setdefault("ACP_POOL_QV2", "1")
from acp import gait_feats as GF  # noqa: E402
from acp import gait_style as GS  # noqa: E402

A = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GS_A_DIR", "/mnt/filesystem-g4/tracks/acp/dev/gait_style/A")
fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        fails.append(name)


def auc(a, b):
    x = np.concatenate([a, b]); r = x.argsort().argsort().astype(np.float64) + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


I = GS.I
S = {k[5:-4]: torch.tensor(np.load(os.path.join(A, k))) for k in os.listdir(A) if k.startswith("summ_")}
sc = {k: GS.score(v).numpy() for k, v in S.items()}
m = {k: round(float(v.mean()), 3) for k, v in sc.items()}
print("mean score per source (steady windows):", json.dumps(m))
good = np.concatenate([sc["good_21000"], sc["good_23000"]]); bad = np.concatenate([sc["shuf_34000"], sc["shuf_tg34500"]])
check("good 21,000 / 23,000 above the shuffle (34,000, tg 34,500) by >= 0.2", min(m["good_21000"], m["good_23000"]) - max(m["shuf_34000"], m["shuf_tg34500"]) >= 0.2,
      (m["good_21000"], m["good_23000"], m["shuf_34000"], m["shuf_tg34500"]))
check("23,000 >= 2.5 x each shuffle", m["good_23000"] >= 2.5 * max(m["shuf_34000"], m["shuf_tg34500"]))
check("AUC good vs shuffle >= 0.85 (AMP discriminator in training: 0.48)", auc(good, bad) >= 0.85, round(float(auc(good, bad)), 3))
check("31,000 between good and shuffle", max(m["shuf_34000"], m["shuf_tg34500"]) < m["shuf_31000"] < min(m["good_21000"], m["good_23000"]), m["shuf_31000"])
check("standing scores 0", m["stand"] < 1e-3, m["stand"])
check("stepping in place with high steps scores 0", m["hack_in_place_high_steps"] < 0.01, m["hack_in_place_high_steps"])


def upright(s):                                                       # the same gait with the torso upright and the robot's stance width
    s = s.clone()
    s[:, I["pitch_mean"]] = 0.02; s[:, I["roll_mean"]] = 0.0; s[:, I["feet_gap"]] = 0.19; s[:, I["pitch_sd"]] = s[:, I["pitch_sd"]].clamp(max=0.045)
    return s


pu = float(torch.cat([GS.score(upright(S[k])) for k in ("pico_cross_flat", "pico_c_cross_flat")]).mean())
pr = float(np.concatenate([sc["pico_cross_flat"], sc["pico_c_cross_flat"]]).mean())
check("Pico gait with an upright torso scores near 1 (>= 0.8); as captured (leaning 0.13 rad, wide stance) it is lower by design", pu >= 0.8, dict(upright=round(pu, 3), as_captured=round(pr, 3)))
check("relaxed walk loses on roll sway (not a target): below the upright Pico gait", m["bones_relaxed"] < pu - 0.2, m["bones_relaxed"])
top = float(np.quantile(sc["good_23000"], 0.9))
check("23,000: best windows near 1 (p90 >= 0.7)", top >= 0.7, round(top, 3))
s0 = S["good_23000"]


def case(**kw):
    s = s0.clone()
    for n, f in kw.items():
        s[:, I[n]] = f(s[:, I[n]])
    return float(GS.score(s).mean())


b0 = case()
syn = dict(giant_steps=case(spread=lambda x: x * 0 + 1.0, cadence=lambda x: x * 0 + 1.0, knee_rng=lambda x: x * 0 + 1.0, hip_rng=lambda x: x * 0 + 0.9, clear=lambda x: x * 0 + 0.12),
           tilted=case(pitch_mean=lambda x: x + 0.30), roll_sway=case(roll_sd=lambda x: x + 0.10), roll_lean=case(roll_mean=lambda x: x + 0.16),
           giant_tilted=case(spread=lambda x: x * 0 + 1.0, pitch_mean=lambda x: x + 0.30, roll_sd=lambda x: x + 0.06))
for k, v in syn.items():
    check("synthetic %s scores below the 23,000 walk (x 0.6)" % k, v < 0.6 * b0, (round(v, 3), round(b0, 3)))
check("giant + tilted steps earn almost nothing (< 0.05)", syn["giant_tilted"] < 0.05, round(syn["giant_tilted"], 4))
longer = case(spread=lambda x: (x * 1.3).clamp(max=0.72)); toolong = case(spread=lambda x: x * 0 + 0.95)
check("a longer step up to the Pico line pays more, beyond the relaxed limit less (two-sided)", longer > b0 and toolong < b0, (round(b0, 3), round(longer, 3), round(toolong, 3)))
f = os.path.join(A, "polST_amp_late.npz")
if os.path.exists(f):
    sm = GF.summaries(GF.from67(torch.tensor(np.load(f)["policy"])))
    st = sm[(sm[:, I["v_fwd"]] > 0.15) & (sm[:, I["yaw_rate"]].abs() < 0.25) & (sm[:, I["v_lat"]].abs() < 0.12) & (sm[:, I["spread"]] > 0.05)]
    v = float(GS.score(st).mean())
    print("ST_amp late walk:", len(sm), "windows,", len(st), "steady;", {n: round(float(st[:, j].mean()), 3) for n, j in I.items()})
    check("ST_amp's late walk (giant, tilted steps) scores below the 23,000 walk", v < m["good_23000"], (round(v, 3), m["good_23000"]))
else:
    print("note: no ST_amp recording (%s); the synthetic giant / tilted cases stand in" % f)
# speed scaling: a slow walk with a step that fits its speed is not punished
lo = S["bones_loco_flat"]; v = lo[:, I["v_fwd"]]
bins = {"%.2f-%.2f" % (a, b): round(float(GS.score(upright(lo[(v >= a) & (v < b)])).mean()), 3) for a, b in ((0.15, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 0.8))}
check("speed scaling: BONES-SEED library walks at 0.15-0.30 m/s score >= 0.75 x those at 0.45-0.60 m/s", bins["0.15-0.30"] >= 0.75 * bins["0.45-0.60"], bins)
sl = s0.clone(); sl[:, I["v_fwd"]] = 0.2
check("fixed-stride trap avoided: the shuffle's step at 0.2 m/s scores higher than at 0.37 m/s", float(GS.score(torch.cat([S["shuf_34000"][:, :1] * 0 + 0.2, S["shuf_34000"][:, 1:]], 1)).mean()) >= m["shuf_34000"])

# class mechanics: hold / fresh, pay only on level steps, planner columns, log without the x 50
class Z:
    pass


N = 6
env = Z(); env.zones = Z(); env.zones.pq_step = torch.zeros(N, 47)
names = GS.JN + ["x"]
g = GS.GaitStyle(env, names, N, torch.device("cpu"), torch.zeros(len(names)))
W = np.load(os.path.join(A, "windows_compact.npz"))
wk = [k for k in W.files if k.startswith("good_21000")][0]
win = torch.tensor(W[wk])[:N]                                              # (N, 13, 19) recorded windows
eye = torch.eye(3).expand(N, 3, 3)
gm = torch.ones(N, dtype=torch.bool); lv = torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.bool); g_v = torch.ones(N)
S0 = (torch.zeros(N, 3), eye, torch.zeros(N, 3), torch.zeros(N, 3), torch.zeros(N, len(names)), None)
tg = {}
for t in range(GS.L):
    lvt = lv.clone()
    if t == 5:
        lvt[4] = False                                                    # env 4 leaves level ground once: its window is not clean
    g.step(tg, gm, lvt, g_v, S0, torch.zeros(N, 9, 3))
for j in range(1, GF.NF):                                                 # frames 0.1 s apart behind the one the next step pushes
    g.ring[:, (g.ptr - GS.HOP * j) % GS.L] = win[:, GF.NF - 1 - j]
_c = GS.compact
GS.compact = lambda *a: win[:, GF.NF - 1]
g.step(tg, gm, lv, g_v, S0, torch.zeros(N, 9, 3))
GS.compact = _c
check("the window read back is the recorded one", torch.allclose(g.window(torch.arange(N)), win))
exp = GS.score(GF.summaries(g.window(torch.arange(N))))
check("fresh windows pay their score (> 0)", float(exp[:3].min()) > 0.01 and torch.allclose(tg["gait_style"][:3], exp[:3]) and bool((tg["dbg_gs_fresh"][:3] == 1).all()), tg["gait_style"].tolist())
check("non-level env pays 0", float(tg["gait_style"][3]) == 0.0 and float(tg["dbg_gs_level"][3]) == 0.0)
check("window with a non-level step in it: held score (0 after reset), not a fresh one", float(tg["dbg_gs_fresh"][4]) == 0.0 and float(tg["gait_style"][4]) == 0.0)
check("planner columns: last two of pq_step = score sum, level steps", float(env.zones.pq_step[0, -1]) == GS.L + 1 and abs(float(env.zones.pq_step[0, -2]) - float(exp[0])) < 1e-5 and float(env.zones.pq_step[3, -1]) == 0.0 and float(env.zones.pq_step[:, :-2].abs().sum()) == 0.0)
g.acc = torch.tensor([1000.0, 200.0, 150.0, 80.0, 80.0])
lg = g.log()
check("log: pay_per_s_goal = W x pay / goal steps (no extra x 50)", abs(lg["gait_style/pay_per_s_goal"] - GS.W * 0.08) < 1e-3 and abs(lg["gait_style/level_share_goal"] - 0.2) < 1e-6, lg)
check("log: tilt95 / roll95 / giant windows present and finite", all(k in lg for k in ("gait_style/tilt95_deg", "gait_style/roll95_deg", "gait_style/giant_per_100_windows")) and lg["gait_style/tilt95_deg"] == 0.5, {k: v for k, v in lg.items() if "95" in k or "per_100" in k})
g.reset(torch.tensor([0])); check("reset clears run and held", int(g.run[0]) == 0 and float(g.held[0]) == 0.0)
# flags off: nothing registered
code = "from acp import gait_style as G; print(G.ON, G.PQ_ON, G.G_terms())"
env0 = {k: v for k, v in os.environ.items() if k not in ("ACP_GAIT_STYLE", "ACP_PQ_GSTYLE")}
o = subprocess.run([sys.executable, "-c", code], env=env0, capture_output=True, text=True).stdout.strip().splitlines()[-1]
check("flags unset: off, no G terms", o == "False False {}", o)
# pool: gstyle part; a walk without level walking is not preferred over an average level walk
from acp import pool as P  # noqa: E402
ix = {n: i for i, n in enumerate(P.PQ_PARTS)}
check("pool: gstyle parts on with ACP_PQ_GSTYLE=1", "gstyle_n" in ix and ix["gstyle_n"] == len(P.PQ_PARTS) - 1)
p2 = torch.zeros(3, len(P.PQ_PARTS)); P.GS_PRIOR[0] = 0.3
p2[0, ix["gstyle_sum"]], p2[0, ix["gstyle_n"]] = 0.6 * 400, 400          # good gait
p2[1, ix["gstyle_sum"]], p2[1, ix["gstyle_n"]] = 0.05 * 400, 400         # shuffle
_, Q, parts = P.walk_quality_v2(p2, torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(3))
check("pool: good gait < no level walking < shuffle in cost", float(Q[0]) < float(Q[2]) < float(Q[1]), [round(float(x), 3) for x in Q])
check("pool: walk without level walking costs the running mean (no tax on level walking)", abs(float(parts["gstyle"][2]) - P.PQ_W["gstyle"] * (1 - P.GS_PRIOR[0])) < 1e-6)
print("ALL PASS" if not fails else "FAILED %d: %s" % (len(fails), fails))
sys.exit(1 if fails else 0)
