"""slab19C reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14). Arm B's terms (reward_table.py: move2goal 40, standatgoal 20,
track_planned_contact 1.5 at sigma 1.0, stall / in_place 50 / s after a 2 s window, face 88 / s, slab_gate 60 / s at a 10 cm deficit, a
miss = cost only) plus the two slab19C changes:
  top_support  (slab19.py, ACP_SLAB_W_TOPSUP) W_TS / s per foot in stance on a raised top at full cost (share of the sole over the top
               <= 0.50), linear from 0 at 0.75; a foot fully on the top or on the floor pays nothing.
  desc_land    (next_terms.py, now also on slab19 / slab19_stairs) +8 per step-down landing x exp(-((heel_gap - 0.03) / 0.06)^2), times its
               adaptive multiplier (desc_far, 0.5-1.5; 1.5 used here = the most it can pay).
Checks: (1) the user's bar: a foot half on the lip (share 0.5) for one 0.5 s stance costs clearly more than ~1 s of stall-free walking
(the price of one more short step back); (2) no behaviour that refuses, stays on the top, stalls or stands on the lip beats a clean
up-and-down; refusing never beats crossing with the lip fault (the term must not make refusing pay).
    python reward_table_C.py [W_TS]   -> markdown tables; asserts the checks."""
import math
import sys

W_M2G, W_SAG, W_PC, SIG, W_STALL, W_GATE = 40.0, 20.0, 1.5, 1.0, 50.0, 60.0
W_TS = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
DL, DL_MULT = 8.0, 1.5
pc = lambda d: W_PC * math.exp(-d * d / SIG ** 2)                    # noqa: E731
dl = lambda g: DL * DL_MULT * math.exp(-(max(0.0, g - 0.03) / 0.06) ** 2)   # noqa: E731
walk_s = W_M2G * 0.8 + pc(0.25)                                       # one second of stall-free walking
lip_stance = W_TS * 1.0 * 0.5                                          # one foot at share 0.5 for a 0.5 s stance
print(f"W_TS = {W_TS:g} / s.  One foot half on the lip for one 0.5 s stance: {lip_stance:.0f}; one more short step (~1 s of stall-free "
      f"walking): {walk_s:.1f}; ratio {lip_stance / walk_s:.2f}")
assert lip_stance >= 1.4 * walk_s, "lip standing must cost clearly more than one more short step"

# 15 s goal episodes from rest at the slab foot (the slab19 curriculum: start 0.02-0.95 m, step up, 1 s station on the top near the far
# edge, step down, goal station 0.8 m past the far edge). Moving 10 s at g_v 0.8, 2 s at the stations (move2goal + standatgoal).
EP = 15.0
clean_base = W_M2G * 0.8 * 10 + (W_M2G + W_SAG) * 2 + pc(0.25) * EP
tot = {
    "refuse / stand / step in place at the slab foot the whole episode": pc(0.4) * EP - W_STALL * (EP - 2.0),
    "walk up, stall at the face (1 s walk)": W_M2G * 1.0 + pc(0.3) * EP - W_STALL * (EP - 3.0),
    "step up, then stay on the top (feet fully on it, 1 s station, 12 s standing)": W_M2G * 0.8 * 2 + (W_M2G + W_SAG) * 1 + pc(0.3) * EP - W_STALL * (12 - 2.0),
    "step up, then stand on the lip (both feet share 0.5) the rest": W_M2G * 0.8 * 2 + (W_M2G + W_SAG) * 1 + pc(0.3) * EP - W_STALL * 10.0 - W_TS * 2 * 12,
    "B now: crossing, both feet half on the lip for the 1 s station + one foot 0.5 s at the step-off, landing heel 26 cm out":
        clean_base - W_TS * (2 * 1.0 + 0.5) + 2 * dl(0.26),
    "B now + heel 8 cm over the near edge at the step-up landing (share 0.64, 0.5 s)": clean_base - W_TS * (2 * 1.0 + 0.5) - W_TS * 0.44 * 0.5 + 2 * dl(0.26),
    "crossing with 2 extra short steps back on the top (+2 s), feet fully on, landing heel 26 cm out":
        clean_base - walk_s * 2 + 2 * dl(0.26),
    "step down, back up and down again for 2 extra desc_land landings (+4 s)": clean_base - walk_s * 4 + 4 * dl(0.03),
    "clean crossing, landing heel 3 cm from the slab (both feet)": clean_base + 2 * dl(0.03),
}
clean = list(tot.values())[-1]
print("\n| 15 s goal episode from rest at the slab | goal reward | < clean? |")
print("|---|---|---|")
for k, v in tot.items():
    print("| %s | %+.0f | %s |" % (k, v, "-" if k.startswith("clean") else ("yes" if v < clean else "NO")))
v = list(tot.values())
assert all(x < clean for x in v[:-1]), "a fault beats the clean crossing"
assert v[0] < v[4] and v[0] < v[5] and v[1] < v[4], "refusing / stalling beats crossing with the lip fault"
assert v[2] < v[6] and v[3] < v[2], "staying on the top beats stepping down"
print(f"\nrefusing ({v[0]:+.0f}) < crossing with B's lip fault ({v[4]:+.0f}) < crossing with extra steps back ({v[6]:+.0f}) < clean ({clean:+.0f}): OK")
