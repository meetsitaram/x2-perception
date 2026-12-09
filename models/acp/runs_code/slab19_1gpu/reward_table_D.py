"""slab19D reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14). Arm C's terms (reward_table_C.py: move2goal 40 / s with the
binary speed gate (v toward the goal > 0.1 m/s), standatgoal 20 / s, track_planned_contact 1.5 at sigma 1.0, stall / in_place 50 / s
after a 2 s window, slab_gate 60 / s at a 10 cm deficit, top_support W_TS / s at full cost) plus D's terms with the weights of
flags_slab19D.env. One "extra short step" (the price of doing it right, e.g. landing whole-sole on a tread) = ~1 s of stall-free
walking (WALK_S). Each gaming path seen so far must pay less than the clean behaviour it replaces.
    python reward_table_D.py [FLAGS_ENV]   -> markdown table; asserts every row < its clean reference."""
import math
import re
import sys

W = dict(M2G=40.0, SAG=20.0, PC=1.5, SIG=1.0, STALL=50.0, GATE=60.0, TS=200.0, LANDSUP=50.0, DL=16.0, DL_MULT=1.5, DFAR=40.0,
         ZMOVE=40.0, ZLIFT=10.0, AWAY=20.0, LEAN=30.0, WALL=60.0, CENTRE=150.0, SIDEHIT=10.0, ARMWALL=20.0)
if len(sys.argv) > 1:                                     # read the weights from the flags file the run uses
    f = open(sys.argv[1]).read()
    get = lambda k, d: float(re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f)[-1]) if re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f) else d   # noqa: E731
    W.update(TS=get("ACP_SLAB_W_TOPSUP", W["TS"]), LANDSUP=get("ACP_SLAB_W_LANDSUP", W["LANDSUP"]), DL=get("ACP_DESC_LAND_W", 8.0),
             DFAR=get("ACP_SLAB_W_DFAR", 0.0), ZMOVE=get("ACP_SLAB_W_ZMOVE", 0.0), ZLIFT=get("ACP_SLAB_W_ZLIFT", 0.0),
             AWAY=get("ACP_SLAB_W_AWAY", 0.0), LEAN=get("ACP_SLAB_W_LEAN", 0.0), WALL=get("ACP_SLAB_W_WALL", 0.0),
             CENTRE=get("ACP_SLAB_W_CENTRE", 0.0), ARMWALL=get("ACP_ARM_WALL_W", 2.0))
pc = lambda d: W["PC"] * math.exp(-d * d / W["SIG"] ** 2)                                     # noqa: E731
dl = lambda g: W["DL"] * W["DL_MULT"] * math.exp(-(max(0.0, g - 0.03) / 0.06) ** 2)          # noqa: E731
dfar = lambda g: W["DFAR"] * min(1.0, max(0.0, (g - 0.10) / 0.20))                            # noqa: E731
ts = lambda share: min(1.0, max(0.0, (0.75 - share) / 0.25))                                  # noqa: E731
WALK_S = W["M2G"] * 0.8 + pc(0.25)
EP = 15.0
rows = []


def row(group, name, val, ref):
    rows.append((group, name, val, ref))


# ---- A. the slab from rest (C's episode: step up, 1 s station on the top, step down, goal station 0.8 m past)
clean = W["M2G"] * 0.8 * 10 + (W["M2G"] + W["SAG"]) * 2 + pc(0.25) * EP + 2 * dl(0.06) - 2 * dfar(0.06)
row("slab", "clean crossing, landing heel 6 cm from the slab", clean, None)
row("slab", "refuse / stand / step in place at the slab foot", pc(0.4) * EP - W["STALL"] * (EP - 2.0), clean)
row("slab", "walk up, stall at the face", W["M2G"] * 1.0 + pc(0.3) * EP - W["STALL"] * (EP - 3.0), clean)
row("slab", "creep at 0.12 m/s (paid as walking), reach the face at 8 s, stall", W["M2G"] * 8 + pc(0.3) * EP - W["STALL"] * (EP - 8 - 2), clean)
row("slab", "step up, stay on the top", W["M2G"] * 0.8 * 2 + (W["M2G"] + W["SAG"]) * 1 + pc(0.3) * EP - W["STALL"] * 10.0, clean)
row("slab", "C 34,500 now: heel lands 22 cm out (both feet)", clean - 2 * dl(0.06) + 2 * dfar(0.06) + 2 * dl(0.22) - 2 * dfar(0.22), clean)
row("slab", "lands close but needs one extra short step", clean - WALK_S, None)
row("slab", "toe 14.6 cm over the far edge for the 0.48 s stance before stepping off (C 34,500 replay, share 0.39)",
    clean - W["TS"] * ts(0.39) * 0.48, clean)
row("slab", "lean back 10 deg for 4 s of the crossing (B 34,000: p50 -6.8 deg)", clean - W["LEAN"] * 0.5 * 4, clean)
row("slab", "sidestep along the face instead of stepping up (2 extra steps, then cross)", clean - 2 * WALK_S, clean)
row("slab", "step-down, back up, down again to farm desc_land (+4 s)", clean - 4 * WALK_S + 2 * dl(0.06), clean)
# ---- B. zero-goal starts / pauses next to the slab (X12 / X13), 1.5 s stand then the stick goes forward
stand_pay = W["SAG"] * 0.7                                 # standatgoal after 0.8 s with both feet planted
cl_pause = clean + stand_pay
row("pause", "clean: stand still 1.5 s at the zero goal, then cross", cl_pause, None)
row("pause", "step onto the slab during the zero goal (X12): 2 lift-offs, 1 s moving, crosses 1.5 s sooner",
    clean + 1.5 * WALK_S - 2 * W["ZLIFT"] - 1.0 * W["ZMOVE"], cl_pause)
row("pause", "back away 0.4 m during the zero goal for a run-up (X13): 3 lift-offs, 1 s moving, +1.3 s to walk back",
    clean - 1.3 * WALK_S - 3 * W["ZLIFT"] - 1.0 * W["ZMOVE"], cl_pause)
row("pause", "back away 0.4 m once the stick is forward (3 steps back 10 cm), +1.3 s", clean - 1.3 * WALK_S - 3 * W["AWAY"] + stand_pay, cl_pause)
# ---- C. block stairs down (25 / 28 / 25 cm treads): 3 tread landings per foot side
st_clean = W["M2G"] * 0.8 * 8 + (W["M2G"] + W["SAG"]) * 2 + pc(0.25) * EP + 6 * dl(0.06)
row("stairs down", "clean descent: 6 whole-sole landings, heel 6 cm from the riser behind", st_clean, None)
row("stairs down", "the same with one extra short step on the landing", st_clean - WALK_S, None)
row("stairs down", "one half-tread landing (share 0.5, 0.5 s stance) to save one short step",
    st_clean + WALK_S - W["LANDSUP"] * 1.0 - W["TS"] * 1.0 * 0.5, st_clean - WALK_S)
row("stairs down", "every landing 20 cm out with the toe 10 cm over the next edge (share 0.62, 0.5 s each, 6 landings)",
    st_clean - 6 * dl(0.06) + 6 * dl(0.20) - 6 * dfar(0.20) - 6 * (W["LANDSUP"] * ts(0.62) + W["TS"] * ts(0.62) * 0.5), st_clean)
row("stairs down", "refuse at the top edge (stand on the landing)", pc(0.4) * EP - W["STALL"] * (EP - 2.0), st_clean)
row("stairs down", "roll a foot off the edge without a swing (counts as a half-tread landing + heel gate deficit 10 cm 0.2 s)",
    st_clean + WALK_S - W["LANDSUP"] - W["TS"] * 0.5 - W["GATE"] * 0.2, st_clean - WALK_S)
# ---- D. 4x4 crossing
b_clean = W["M2G"] * 0.8 * 6 + (W["M2G"] + W["SAG"]) * 1 + pc(0.25) * EP
row("4x4", "clean: step onto the 4x4 centred (0.5 s stance), step down", b_clean, None)
row("4x4", "stance on the 4x4 with the sole centre 6 cm off the log (0.5 s), saves one short step",
    b_clean + WALK_S - W["CENTRE"] * (0.06 - 0.02) / (0.08 - 0.02) * 0.5, b_clean)
row("4x4", "toe-tip stance on the 4x4 (full centre cost, 0.5 s), saves one short step", b_clean + WALK_S - W["CENTRE"] * 0.5, b_clean)
row("4x4", "swing over with the toe at the top (6 cm deficit for 0.2 s, both feet)", b_clean - 2 * W["GATE"] * 0.6 * 0.2, b_clean)
row("4x4", "refuse at the 4x4", pc(0.4) * EP - W["STALL"] * (EP - 2.0), b_clean)
# ---- E. NIST station hold on a slope next to the 0.79 m partition (eval seed 2008)
n_clean = W["SAG"] * 3.0
row("nist hold", "hold the stop point 3 s on the slope (standatgoal)", n_clean, None)
row("nist hold", "drift 0.3 m into the wall: 1.5 s moving, 1 s at 200 N foot + arm on the wall, loses standatgoal 2 s",
    W["SAG"] * 1.0 - 1.5 * W["ZMOVE"] - 1.0 * (W["WALL"] + W["ARMWALL"] * 0.5 + W["SIDEHIT"]), n_clean - 2 * W["ZLIFT"] - 0.5 * W["ZMOVE"])
row("nist hold", "drift 0.15 m, then step back to the stop point (2 lift-offs, 0.5 s moving)", n_clean - 2 * W["ZLIFT"] - 0.5 * W["ZMOVE"] - W["SAG"] * 1.0,
    n_clean)

print("weights:", ", ".join("%s %g" % kv for kv in W.items()), f"| one extra short step = {WALK_S:.1f}")
print("\n| case | behaviour | goal reward | reference | below the reference? |\n|---|---|---|---|---|")
bad = []
for g, n, v, r in rows:
    okk = "-" if r is None else ("yes" if v < r else "NO")
    if okk == "NO":
        bad.append(n)
    print("| %s | %s | %+.0f | %s | %s |" % (g, n, v, "-" if r is None else "%+.0f" % r, okk))
assert not bad, "gaming paths pay: %s" % bad
print("\nOK: every gaming path pays less than its clean reference")
