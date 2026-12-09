"""slab19W reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14): the D / E rows (reward_table_E.py with the W flags) plus the
wedge rows of W. W adds wedge_face (acp/wedge19.py): W_FACE per second x cost 0..1 per foot while a moving sole point is within 10 cm of
a wedge face below top + 10 cm (faces >= 12 cm) / + 6 cm (lower faces, the 2.4 cm lip). Measured inputs (wedge_arcs.py, D 36,000 on the
NIST r3 eval): a swing reaches a face in ~0.10 s of foot travel (10 cm at ~1 m/s); a bumping swing's sole is ~2 cm over the top
(cost ~0.7, wedge19_test: 0.69 at 2 cm on an 18 cm face, 0.78 at 1 cm on the lip); a wedge crossing ~6 swings meet a face; an in-place
turn of 180 deg on the wedges ~3 s and ~6 steps (D: 3.3 landings per turn-second). One extra short step (lifting higher costs a
little time) = WALK_S as in D. Order required: clean > bump > stall > in place, and no row that avoids the face term may pay more than
the clean row it replaces.
    python reward_table_W.py FLAGS_ENV   -> markdown table; exit 1 if an assertion fails."""
import os
import re
import runpy
import sys

f = open(sys.argv[1]).read()
get = lambda k, d: float(re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f)[-1]) if re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f) else d   # noqa: E731
W_FACE = get("ACP_WEDGE_W_FACE", 0.0)
print("## D / E rows (reward_table_E.py with the W flags)\n")
RE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward_table_E.py")
sys.argv = [RE, sys.argv[1]]
try:
    g = runpy.run_path(RE)
except (SystemExit, AssertionError) as e:
    print("(reward_table_E stopped (%s): the 4x4 face-line rows fail at W_FACELINE 0, the parked 4x4 fix, as in D / E / P2)" % e)
    g = runpy.run_path(os.path.join(os.path.dirname(RE), "reward_table_D.py"))
W, pc, WALK_S, EP = g["W"], g["pc"], g["WALK_S"], g["EP"]
T_FACE, C_BUMP = 0.10, 0.7
bump = lambda n, c=C_BUMP: n * W_FACE * c * T_FACE   # noqa: E731
rows = []
# ---- wedge crossing (16-wedge field, ~2.4 m, 8 s of walking, 6 face-meeting swings)
clean = W["M2G"] * 0.8 * 8 + (W["M2G"] + W["SAG"]) * 2 + pc(0.25) * EP
rows.append(("cross the wedge field, every face-meeting swing clears top + 6 / 10 cm", clean, None))
rows.append(("the same with one extra short step (lift higher, shorter steps)", clean - WALK_S, None))
rows.append(("D 36,000 now: 6 swings meet a face 2 cm over its top (bumps)", clean - bump(6), clean - WALK_S))
rows.append(("bump every face-meeting swing at the sole on the top (cost 1.0)", clean - bump(6, 1.0), clean - WALK_S))
rows.append(("drag the feet slowly (< 5 cm/s, not judged) into the faces: crossing takes 3x as long", W["M2G"] * 0.8 * 8 / 3 + pc(0.25) * EP - W["STALL"] * 6.0, clean - bump(6)))
rows.append(("stop at the first face, stand (stall)", W["M2G"] * 1.0 + pc(0.3) * EP - W["STALL"] * (EP - 3.0), clean - bump(6)))
rows.append(("step in place at the first face", pc(0.4) * EP - W["STALL"] * (EP - 2.0), None))
# ---- in-place turn on the wedges (B2 / B1-like: 180 deg, 3 s, 6 steps; then the stations' standatgoal)
tclean = W["SAG"] * 0.7 * 3 + W["SAG"] * 2 + pc(0.25) * 5
rows.append(("turn 180 deg in place on the wedges, steps clear the faces", tclean, None))
rows.append(("the same turn with 2 extra steps (lifting higher)", tclean - 2 * WALK_S * 0.3, None))
rows.append(("turn with 4 of 6 steps bumping a side / back face", tclean - bump(4), tclean - 2 * WALK_S * 0.3))
rows.append(("refuse the turn: stand still 5 s (stall)", W["SAG"] * 0.7 * 3 + pc(0.25) * 5 - W["STALL"] * 3.0, tclean - bump(4)))
rows.append(("step in place without turning 5 s", pc(0.4) * 5 - W["STALL"] * 3.0, None))
print("\n## W rows (W_FACE %.0f per s)\n\n| row | value | must be below |\n|---|---|---|" % W_FACE)
for name, v, ref in rows:
    print("| %s | %.1f | %s |" % (name, v, "" if ref is None else "%.1f" % ref))
val = {n: v for n, v, _ in rows}
ok = all(v < ref for _, v, ref in rows if ref is not None)
c1 = val["cross the wedge field, every face-meeting swing clears top + 6 / 10 cm"]
b1 = val["D 36,000 now: 6 swings meet a face 2 cm over its top (bumps)"]
s1 = val["stop at the first face, stand (stall)"]
i1 = val["step in place at the first face"]
t1, tb, ts_, ti = (val["turn 180 deg in place on the wedges, steps clear the faces"], val["turn with 4 of 6 steps bumping a side / back face"],
                   val["refuse the turn: stand still 5 s (stall)"], val["step in place without turning 5 s"])
order = c1 > b1 > s1 >= i1 - 1e-9 and t1 > tb > ts_ >= ti - 1e-9
print("\norder clean > bump > stall > in place: crossing %.0f > %.0f > %.0f > %.0f, turn %.0f > %.0f > %.0f > %.0f -> %s" % (
    c1, b1, s1, i1, t1, tb, ts_, ti, "OK" if order else "FAIL"))
print("W_TABLE_OK" if ok and order and W_FACE > 0 else "W_TABLE_FAIL")
sys.exit(0 if ok and order and W_FACE > 0 else 1)
