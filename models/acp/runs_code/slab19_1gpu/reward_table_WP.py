"""slab19WP reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14): reward_table_W.py (must pass) + the pivot rows.
WP adds (acp/pivot.py), while turning in place: pivot_land = W_LAND per landing of the turn-side (inner) foot x clamp((d - 6 cm) / 10 cm, 0, 1),
d = distance from its spot at the turn start; pivot_skate = W_SKATE per second per loaded foot x clamp((edge speed - 3 cm/s) / 10 cm/s, 0, 1).
Measured (wedges_D/pivot_probe.py, eval/out/slab19W/pivot, D 36,000 NIST r3 eval, 920 wedge turn bouts, per 180 deg of pelvis yaw):
inner-foot full-cost landings p50 5.35 / p90 20.9; loaded skate cost-seconds (both feet) p50 2.7 / p90 9.0. A clean pivot turn: the inner
foot re-placed twice within 6 cm (0), residual skate 0.2 cost-s per foot. Order required (turn on the wedges, 180 deg):
clean pivot > D now (p50) > D now (p90) > refuse > in place, and the skating pivot / inner-walks-around rows below the clean pivot.
    python reward_table_WP.py FLAGS_ENV   -> markdown; exit 1 if an assertion fails."""
import os
import re
import subprocess
import sys

f = open(sys.argv[1]).read()
get = lambda k, d: float(re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f)[-1]) if re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f) else d   # noqa: E731
WL, WS = get("ACP_PIVOT_W", 0.0), get("ACP_PIVOT_W_SKATE", 0.0)
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "reward_table_W.py"), sys.argv[1]], capture_output=True, text=True)
print(r.stdout)
w_ok = r.returncode == 0 and "W_TABLE_OK" in r.stdout
m = re.search(r"turn (-?[0-9.]+) > (-?[0-9.]+) > (-?[0-9.]+) > (-?[0-9.]+)", r.stdout)   # reward_table_W's turn rows: clean, bump, refuse, in place
tclean, tb, refuse, inplace = (float(x) for x in m.groups()) if m else (0.0, 0.0, 0.0, 0.0)
cost = lambda land, skate: WL * land + WS * skate   # noqa: E731
rows = [
    ("clean pivot turn: inner foot re-placed twice within 6 cm, outer foot steps around, residual skate 0.2 cost-s per foot", tclean - cost(0, 0.4), None),
    ("D 36,000 now (p50 bout): bumping as in W + 5.35 inner full-cost landings + 2.7 skate cost-s", tb - cost(5.35, 2.7), "clean"),
    ("D 36,000 now (p90 bout): bumping + 20.9 landings + 9.0 skate cost-s", tb - cost(20.9, 9.0), "D50"),
    ("skating pivot: inner foot planted and twisting the whole 3 s (cost 1), outer steps", tclean - cost(0, 3.0), "clean"),
    ("inner foot walks around: 4 full-cost landings, no skate", tclean - cost(4, 0), "clean"),
    ("refuse the turn: stand still 5 s (stall; no pivot cost)", refuse, "D90"),
    ("step in place without turning 5 s", inplace, "refuse"),
]
val = {}
print("\n## WP rows (W_LAND %.1f per landing, W_SKATE %.1f per s per foot)\n\n| row | value | must be below |\n|---|---|---|" % (WL, WS))
names = dict(clean=rows[0][0], D50=rows[1][0], D90=rows[2][0], refuse=rows[5][0])
for n, v, ref in rows:
    val[n] = v
ok = True
for n, v, ref in rows:
    rv = val[names[ref]] if ref else None
    print("| %s | %.1f | %s |" % (n, v, "" if rv is None else "%.1f" % rv))
    if rv is not None and not v < rv + 1e-9:
        ok = False
print("\nflat turn180 (D p50 / p90 per 180 deg: 2.4 / 7.1 landings, 1.7 / 2.8 skate cost-s): pivot cost %.1f / %.1f" % (cost(2.4, 1.7), cost(7.1, 2.8)))
ok = ok and WL > 0 and WS > 0
print("reward_table_W %s; WP order %s" % ("OK" if w_ok else "FAIL", "OK" if ok else "FAIL"))
print("WP_TABLE_OK" if ok and w_ok else "WP_TABLE_FAIL")
sys.exit(0 if ok and w_ok else 1)
