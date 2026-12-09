"""slab19E reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14): the D table (reward_table_D.py, every row re-checked with the
E flags) plus the NIST open-riser stairs rows of E. E adds slab_nose (W_NOSE per landing, cost 0 at the toe 2 cm behind the next nose,
1 at 3 cm past it) on OPEN_FAMS and cuts the cells under / within 2 cm of the next tread's nose from top_support (the usable NIST tread
for the 75 % rule is 26.7 - 3.2 - 2 = 21.5 cm of a 22 cm sole box: a toe 2 cm behind the nose reads 1.0 - 0.5 / 22 ~ 0.98 when the heel
is on the tread front; see nose_e_test for the measured shares). One extra short step = WALK_S (as in D).
NIST stairs up (5 risers ~20 cm, 4 treads + landing; ~5 landings per foot = 10 tread landings incl. the floor in front of tread 1).
    python reward_table_E.py FLAGS_ENV   -> markdown table; asserts each gaming row < its reference and clean > toe-under > in place / stall."""
import math
import os
import re
import runpy
import sys

f = open(sys.argv[1]).read()
get = lambda k, d: float(re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f)[-1]) if re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f) else d   # noqa: E731
W_NOSE = get("ACP_SLAB_W_NOSE", 0.0)
BACK, FULL = get("ACP_SLAB_NOSE_BACK", 0.02), get("ACP_SLAB_NOSE_FULL", 0.03)
print("## D rows (reward_table_D.py with the E flags)\n")
RD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward_table_D.py")
sys.argv = [RD, sys.argv[1]]
g = runpy.run_path(RD)
W, pc, ts, WALK_S, EP = g["W"], g["pc"], g["ts"], g["WALK_S"], g["EP"]
nose = lambda past: W_NOSE * min(1.0, max(0.0, (past + BACK) / (FULL + BACK)))   # noqa: E731
rows = []
N_LAND, T_ST = 10, 0.5                       # tread landings per climb, stance per landing (s)
clean = W["M2G"] * 0.8 * 8 + (W["M2G"] + W["SAG"]) * 2 + pc(0.25) * EP          # climb, toe 2-5 cm behind each nose, share >= 0.9
rows.append(("clean climb, every landing with the toe 2-5 cm behind the next nose (share >= 0.9)", clean, None))
rows.append(("the same with one extra short step on the flight", clean - WALK_S, None))
# measured shares (nose_e_test): toe at the nose +3 cm -> share S3 with the cut (D: 1.0 because the overhang read as support)
S3 = get("E_SHARE_P3", 0.77)
under = clean + WALK_S - N_LAND * (nose(0.03) + W["LANDSUP"] * ts(S3) + W["TS"] * ts(S3) * T_ST)
rows.append(("toe 3 cm under the next tread on every landing, saves one short step (D 35,250's worst case)", under, clean))
one = clean + WALK_S - (nose(0.03) + W["LANDSUP"] * ts(S3) + W["TS"] * ts(S3) * T_ST)
rows.append(("toe 3 cm under on ONE landing, saves a whole short step (upper bound of the gain)", one, clean))
half = clean + 0.5 * WALK_S - N_LAND * nose(0.0)
rows.append(("toe exactly at the nose on every landing, saves half a step", half, clean))
inplace = pc(0.4) * EP - W["STALL"] * (EP - 2.0)
rows.append(("step in place / refuse at the stair foot", inplace, under))
stall = W["M2G"] * 2.0 + pc(0.3) * EP - W["STALL"] * (EP - 4.0)
rows.append(("climb two treads, then stall on the flight", stall, under))
print("\n## E rows: NIST open-riser stairs up (W_NOSE %g per landing, cost 0 at -%g cm, 1 at +%g cm; share at +3 cm %.2f)\n" % (
    W_NOSE, 100 * BACK, 100 * FULL, S3))
print("| behaviour | goal reward | reference | below? |\n|---|---|---|---|")
bad = []
for n, v, r in rows:
    okk = "-" if r is None else ("yes" if v < r else "NO")
    bad += [n] if okk == "NO" else []
    print("| %s | %+.0f | %s | %s |" % (n, v, "-" if r is None else "%+.0f" % r, okk))
# ---- 4x4 face-line event (slab19E 4x4 fix): swings that lift with the toe at the face (D 35,250: median 2.6 cm)
W_FL = get("ACP_SLAB_W_FACELINE", 0.0); SCR_DEF = get("E_SCRAPE_DEF", 0.0478)        # replay p50 deficit (fl_replay_E: cost 47.8 at W 100)
b_clean = W["M2G"] * 0.8 * 6 + (W["M2G"] + W["SAG"]) * 1 + pc(0.25) * EP
fl = lambda deficit: W_FL * max(0.0, deficit) / 0.10   # noqa: E731
rows4 = [("clean: lift the toe to >= top + 6 cm at the face line from where it stands (32,500's clean swings)", b_clean, None),
         ("step back 10 cm and clear (one extra short step + a step away from the goal)", b_clean - WALK_S - W["AWAY"], None),
         ("scrape from the face, D 35,250 p50 (toe %.1f cm short of top + 6 cm at the face line)" % (100 * SCR_DEF), b_clean - fl(SCR_DEF), None),
         ("scrape with the toe at the 4x4's top at the face line", b_clean - fl(0.06), None),
         ("refuse at the 4x4", pc(0.4) * EP - W["STALL"] * (EP - 2.0), None)]
print("\n## E rows: 4x4 face-line event (W_FACELINE %g per swing, cost max(0, top + 6 cm - toe) / 10 cm)\n" % W_FL)
print("| behaviour | goal reward |\n|---|---|")
for n, v, _ in rows4:
    print("| %s | %+.0f |" % (n, v))
sb, sc, st_, rf = rows4[1][1], rows4[2][1], rows4[3][1], rows4[4][1]
ok4 = (sb - sc >= WALK_S) and (sb - st_ >= WALK_S) and abs(rf - (-631)) < 1 and rows4[0][1] > sb
print("\nscrape p50 sits %.1f below step-back-and-clear (>= %.1f? %s); toe-at-top scrape %.1f below; refuse %+.0f (= -631); clean > step back: %s" % (
    sb - sc, WALK_S, sb - sc >= WALK_S, sb - st_, rf, rows4[0][1] > sb))
assert ok4, "4x4 face-line rows fail"
order = clean > under > max(inplace, stall)
print("\nordering clean %.0f > toe-under %.0f > max(in place %.0f, stall %.0f): %s" % (clean, under, inplace, stall, order))
assert not bad and order, "gaming paths pay: %s" % bad
print("OK: E rows below their references; clean > toe-under-nose > in place / stall")
