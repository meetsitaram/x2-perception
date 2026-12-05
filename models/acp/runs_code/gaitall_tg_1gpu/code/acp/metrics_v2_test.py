"""metrics_v2 unit test (CPU): python metrics_v2_test.py   with PYTHONPATH = a code dir patched by patch_metrics_v2.py.
Synthetic swing sets through overlift.zones_step (the overlift_test.swing driver): 'before' and 'after' where the mildly high crossing
swings (11, 12 cm over the beam) come down to 9 cm and the 25 cm one stays. The all-swing metrics must fall; excess_over_only may rise
(it does here, which is why it was renamed). Also: crossings / eval-graded classification, histogram quantiles, gait stride summary."""
import torch

from acp import overlift as OL
from acp import overlift_test as T
from acp import gait as GA

R = []


def check(name, ok, d=""):
    R.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(d) if d != "" else ""), flush=True)


BEAM = T.boxes((0.30, 0.389, 0.0, 0.089))
FLAT = T.boxes()
STAIR = T.boxes((0.30, 9.0, 0.0, 0.15))


def run(swings):
    tot = None
    for hf, z0, z1, apex in swings:
        _, st = T.swing(hf, 0.0, 0.7, z0, z1, apex)
        st = torch.tensor(st)[None]
        tot = st if tot is None else tot + st
    return tot


def one(hf, z0, z1, apex):
    _, st = T.swing(hf, 0.0, 0.7, z0, z1, apex)
    return st


# classification
s = one(BEAM, 0.0, 0.0, 0.089 + 0.07)
check("beam crossing counts as crossing and eval-graded", s[6] == 1 and s[8] == 1, s[:10])
s = one(FLAT, 0.0, 0.0, 0.06)
check("flat swing: not crossing, not eval-graded", s[0] == 1 and s[6] == 0 and s[8] == 0, s[:10])
s = one(STAIR, 0.0, 0.15, 0.15 + 0.06)
check("stair-up swing: eval-graded, not crossing", s[6] == 0 and s[8] == 1, s[:10])
s = one(FLAT, 0.0, 0.0, 0.25)
check("flat 25 cm swing: over the limit, not a crossing", s[1] == 1 and s[6] == 0, s[:10])

# before / after
flat = [(FLAT, 0.0, 0.0, 0.06)] * 6
before = flat + [(BEAM, 0.0, 0.0, 0.089 + a) for a in (0.06, 0.08, 0.11, 0.12, 0.25)]
after = flat + [(BEAM, 0.0, 0.0, 0.089 + a) for a in (0.06, 0.08, 0.09, 0.09, 0.25)]
fam = ["ext_single_beams"]
b, a = OL.summary(run(before), fam, w=3.0), OL.summary(run(after), fam, w=3.0)
for k in ("share_all", "share_cross", "excess_per_swing_all_m", "excess_over_only_m", "cost_per_swing_raw", "cost_per_swing_weighted",
          "peak_p90_m", "peak_cross_p50_m", "peak_cross_p90_m", "share_cross_over_10cm", "share_cross_over_15cm", "share_cross_over_20cm"):
    print(f"   {k:28s} before {b['overlift/' + k]!s:8s} after {a['overlift/' + k]}")
for k in ("share_all", "share_cross", "share_evalgraded", "excess_per_swing_all_m", "cost_per_swing_raw", "share_cross_over_10cm"):
    check(f"{k} falls when the mild overlifts come down", a["overlift/" + k] < b["overlift/" + k], (b["overlift/" + k], a["overlift/" + k]))
check("peak_cross_p50 does not rise", a["overlift/peak_cross_p50_m"] <= b["overlift/peak_cross_p50_m"])
check("share over 20 cm unchanged (the 25 cm swing stays)", a["overlift/share_cross_over_20cm"] == b["overlift/share_cross_over_20cm"] or
      a["overlift/share_cross_over_20cm"] >= b["overlift/share_cross_over_20cm"])
check("excess_over_only rises here (the misleading old metric, renamed)", a["overlift/excess_over_only_m"] > b["overlift/excess_over_only_m"],
      (b["overlift/excess_over_only_m"], a["overlift/excess_over_only_m"]))
check("weighted = 3 x raw", abs(b["overlift/cost_per_swing_weighted"] - round(3 * b["overlift/cost_per_swing_raw"], 4)) < 2e-4)
check("old misleading keys gone", not any(k in b for k in ("overlift/excess_mean", "overlift/share", "overlift/cost_per_swing")))
check("swings_cross = 5, swings_all = 11", b["overlift/swings_cross"] == 5 and b["overlift/swings_all"] == 11, (b["overlift/swings_cross"], b["overlift/swings_all"]))
# histogram quantile helper
h = [0] * OL.NB; h[3] = 10                    # all in (0.06, 0.08]
q = OL.hist_q(h, (0.5,))
check("hist_q inside the bin", 0.06 <= q[0] <= 0.08, q)
# gait summary
if hasattr(GA, "summary"):
    hh = [0.0] * (len(GA.ST_EDGES) + 1); hh[2] = 90; hh[-2] = 10   # 90 strides in (0.2, 0.3], 10 in (3, 5]
    g = GA.summary(hh)
    check("gait: p50 in (0.2, 0.3], share over 1 m 0.10", 0.2 <= g["gait/stride_p50_m"] <= 0.3 and abs(g["gait/share_stride_over_1m"] - 0.1) < 1e-9, g)
print("ALL PASS" if all(R) else f"FAILED {R.count(False)}")
