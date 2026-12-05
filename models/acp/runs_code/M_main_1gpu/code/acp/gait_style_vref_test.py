"""Unit test of the stride fix switches of acp/gait_style.py (ACP_GAIT_STYLE_VREF, ACP_GAIT_STYLE_SMULT). Synthetic gait summaries.
Usage: python -m acp.gait_style_vref_test   (sets the flags itself; a second import with the flags off checks the old score is unchanged)"""
import importlib, os, sys, torch
os.environ.pop("ACP_GAIT_STYLE_VREF", None); os.environ.pop("ACP_GAIT_STYLE_SMULT", None)
from acp import gait_style as GS
I = GS.I
def summ(v, spread, cad=None, pitch=0.02, roll=0.0):
    s = torch.zeros(1, len(I))
    T = lambda k: float(min(max(GS.LOW[k][0] + GS.LOW[k][1] * v, GS.LOW[k][2]), GS.LOW[k][3]))
    s[0, I["v_fwd"]] = v; s[0, I["spread"]] = spread; s[0, I["cadence"]] = cad if cad is not None else 1.8 + 0.9 * v
    for k in ("knee_rng", "hip_rng", "clear", "arm_swing"): s[0, I[k]] = 0.8 * T(k)
    s[0, I["feet_gap"]] = 0.20; s[0, I["pitch_mean"]] = pitch; s[0, I["roll_mean"]] = roll; s[0, I["roll_sd"]] = 0.03; s[0, I["pitch_sd"]] = 0.02; s[0, I["dsup"]] = 0.5
    return s
cases = dict(base=summ(0.40, 0.45), slow_short=summ(0.20, 0.29), slow_shuffle=summ(0.20, 0.20), fast_short=summ(0.40, 0.29), stand=summ(0.0, 0.0),
             giant=summ(0.40, 1.0), tilted=summ(0.40, 0.45, pitch=0.30), slow_long=summ(0.20, 0.40), slow_giant=summ(0.20, 0.62))
old = {k: float(GS.score(v)) for k, v in cases.items()}
os.environ["ACP_GAIT_STYLE_VREF"] = "0.35"; os.environ["ACP_GAIT_STYLE_SMULT"] = "1"
GS = importlib.reload(GS)
new = {k: float(GS.score(v)) for k, v in cases.items()}
fail = 0
def chk(name, ok):
    global fail
    print(("ok   " if ok else "FAIL ") + name); fail += 0 if ok else 1
print("old", {k: round(v, 3) for k, v in old.items()}); print("new", {k: round(v, 3) for k, v in new.items()})
chk("a normal walk at 0.40 m/s keeps its score", abs(new["base"] - old["base"]) < 1e-6)
chk("slowing down with a shorter step no longer keeps the score (old: full marks; new: at most 0.6 of it)", old["slow_short"] > 0.9 * old["base"] and new["slow_short"] < 0.6 * old["slow_short"])
chk("the slow shuffle scores under a fifth of the normal walk", new["slow_shuffle"] < 0.2 * new["base"])
chk("a slow walk with a long step still scores (>= 0.9 of the old score)", new["slow_long"] >= 0.9 * old["slow_long"])
chk("standing pays 0", new["stand"] == 0.0)
chk("giant steps and a tilted torso are not paid more than before", new["giant"] <= old["giant"] + 1e-9 and new["tilted"] <= old["tilted"] + 1e-9)
chk("the upper step limit of a slow walk is unchanged (slow giant step not paid more than before)", new["slow_giant"] <= old["slow_giant"] + 1e-9)
sp = torch.linspace(0.05, 0.60, 56); sc = torch.stack([GS.score(summ(0.25, float(x)))[0] for x in sp])
chk("at a fixed speed the score never rises when the step shrinks (below the target)", bool((sc[1:] - sc[:-1])[sp[1:] <= 0.59 * 1.0].min() >= -1e-6))
vs = torch.linspace(0.16, 0.60, 45); sv = torch.stack([GS.score(summ(float(x), 0.25, cad=2.9))[0] for x in vs])
chk("at a fixed short step (0.25 m) slowing down from 0.35 m/s to 0.16 m/s gains under 0.03 of score", float(sv[0] - sv[vs.sub(0.35).abs().argmin()]) < 0.03)
os.environ["ACP_GAIT_STYLE_V1"] = "0.50"
GS = importlib.reload(GS)
p2 = {k: float(GS.score(v)) for k, v in cases.items()}
w50, w25 = float(GS.score(summ(0.50, 0.55))), float(GS.score(summ(0.25, 0.40)))
print("V1 0.50", {k: round(v, 3) for k, v in p2.items()}, "walk 0.50 m/s", round(w50, 3), "walk 0.25 m/s", round(w25, 3))
chk("pace ramp: a good walk at 0.50 m/s scores over 1.8 x a good walk at 0.25 m/s", w50 > 1.8 * w25 and w50 > 0.8)
chk("pace ramp: nothing is paid more than without it (ramp <= 1), standing 0", all(p2[k] <= new[k] + 1e-9 for k in cases) and p2["stand"] == 0.0)
chk("pace ramp: giant / tilted steps at speed stay under a tenth of the good walk", max(p2["giant"], p2["tilted"]) < 0.1 * w50)
print("ALL PASS" if fail == 0 else "FAILED %d" % fail); sys.exit(0 if fail == 0 else 1)
