"""slab19SA reward-hacking table (CPU; TRACK_RULES lesson of 2026-11-14). Goal reward per flight (zone walk time T: garage 14 s, NIST
4 s from probe_SA.py on D 36,000), base terms as reward_table.py: move2goal 40 / s while moving toward the target, turn_head 15 / s x
exp(-(e_h / 0.35)^2) (e_h = heading error to the target; with ACP_STAIR_ALIGN_HEAD to the flight axis in the zone), stall 50 / s after a
2 s window. SA: stair_yaw W_YAW / s x clamp((|e| - DB) / (FULL - DB)), stair_lat W_LAT / s x clamp((|l| - band) / LAT_FULL).
The heading hold of the pad (deploy PadGoal) keeps the yaw the operator's last pulse left: "held" rows = the robot obeys the hold.
Order required per flight: starts 25 cm off-centre and drifts back > stays 25 cm off straight > hugs the rail; aligned climb > D now > misaligned climb (10 deg) > misaligned 20 deg > stall at the flight foot, aligned
climb > rail-hugging climb, and the aligned climb must beat holding a 10 deg heading also WITHOUT the head redirect (term alone).
    python reward_table_SA.py FLAGS_ENV -> markdown; SA_TABLE_OK / exit 1"""
import math
import re
import sys

f = open(sys.argv[1]).read()
get = lambda k, d: float(re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f)[-1]) if re.findall(r"(?:^|\s)%s=([0-9.]+)" % k, f) else d   # noqa: E731
WY, WL = get("ACP_STAIR_ALIGN_W_YAW", 0.0), get("ACP_STAIR_ALIGN_W_LAT", 0.0)
DB, FULL = math.radians(get("ACP_STAIR_ALIGN_DB_DEG", 4.0)), math.radians(get("ACP_STAIR_ALIGN_FULL_DEG", 15.0))
CLEAR, LF = get("ACP_STAIR_ALIGN_CLEAR", 0.30), get("ACP_STAIR_ALIGN_LAT_FULL", 0.10)
HEAD = get("ACP_STAIR_ALIGN_HEAD", 1.0) > 0.5
M2G, TH, STALL = 40.0, 15.0, 50.0
cy = lambda e: min(1.0, max(0.0, (math.radians(e) - DB) / (FULL - DB)))   # noqa: E731
th = lambda e: math.exp(-(math.radians(e) / 0.35) ** 2)                    # noqa: E731
ok = True
for fl, T, hw in (("garage flight (9 x 18 cm, hw 0.47)", 14.0, 0.47), ("NIST r3 flight (5 x 20 cm, hw 0.37)", 4.0, 0.37)):
    band = max(0.05, hw - CLEAR)
    cl = lambda l: min(1.0, max(0.0, (l - band) / LF))                     # noqa: E731

    def climb(e, l, held, head=HEAD, sa=True):
        """yaw error e (deg) to the axis, lateral l (m), held = the target heading the policy is asked to keep (deg off the axis)."""
        eh = e if (head and sa) else (e - held)
        return T * (M2G + TH * th(eh) - (WY * cy(e) + WL * cl(l) if sa else 0.0))
    rows = [
        ("aligned climb (|e| 2 deg, centred), operator held 10 deg", climb(2, 0.0, 10), None),
        ("D 36,000 now (probe p50 / p90 mix: 70 % at 2 deg, 30 % at 10 deg, lat 4 cm)", 0.7 * climb(2, 0.04, 2) + 0.3 * climb(10, 0.04, 10), "aligned"),
        ("misaligned climb: obeys the 10 deg hold", climb(10, 0.0, 10), "D"),
        ("misaligned climb: obeys a 20 deg hold", climb(20, 0.0, 20), "mis10"),
        ("drifts to the rail: aligned, lateral band + 0.10 m", climb(2, band + 0.10, 0), "aligned"),
        ("stall at the flight foot (aligned, 2 s free)", T * (TH * th(0)) - STALL * (T - 2.0), "mis20"),
        ("step in place at the flight foot", T * (TH * th(0)) - STALL * (T - 2.0), "mis20"),
    ]
    val = {}
    key = dict(aligned=rows[0][1], D=rows[1][1], mis10=rows[2][1], mis20=rows[3][1])
    print("\n## %s, zone walk %.0f s (W_YAW %.1f, W_LAT %.1f, band %.2f m, head redirect %s)\n\n| row | value | must be below |\n|---|---|---|"
          % (fl, T, WY, WL, band, HEAD))
    for n, v, ref in rows:
        rv = key[ref] if ref else None
        good = rv is None or v < rv - 1e-9
        ok = ok and good
        print("| %s | %.0f | %s %s |" % (n, v, "" if rv is None else "%.0f" % rv, "" if good else "FAIL"))
    KD, C0, DM = math.radians(get("ACP_STAIR_ALIGN_K_DEG_M", 40.0)), get("ACP_STAIR_ALIGN_C0", 0.05), math.radians(get("ACP_STAIR_ALIGN_DMAX_DEG", 10.0))
    des = lambda l: min(DM, max(0.0, KD * (abs(l) - C0)))               # noqa: E731  rad, toward the centre

    def side(l0, mode, v=0.3, dt=0.02):
        """T s on the flight starting l0 m left of the centre line: 'drift' = heads at the desired heading (back to the centre),
        'straight' = holds the axis, 'rail' = holds the axis at l0. Yaw / turn_head measured to the desired heading."""
        l, tot = l0, 0.0
        for _ in range(int(T / dt)):
            d = des(l)
            yaw = -d if mode == "drift" else 0.0                          # right of the axis = toward the centre
            e = math.degrees(yaw + d)
            tot += dt * (M2G + TH * th(e) - WY * cy(e) - WL * cl(l))
            if mode == "drift":
                l += v * math.sin(yaw) * dt
        return tot
    l25, lr = 0.25, hw - 0.10
    sr = [("starts 25 cm off-centre, drifts back to the centre (at the desired heading)", side(l25, "drift")),
          ("stays 25 cm off-centre, straight along the axis", side(l25, "straight")),
          ("hugs the rail (%.2f m off, 0.10 m from the flight edge), straight" % lr, side(lr, "rail"))]
    for i, (n_, v_) in enumerate(sr):
        good = i == 0 or v_ < sr[i - 1][1] - 1e-9
        ok = ok and good
        print("| %s | %.0f | %s %s |" % (n_, v_, "" if i == 0 else "%.0f" % sr[i - 1][1], "" if good else "FAIL"))
    no_head_al, no_head_mis = climb(2, 0, 10, head=False), climb(10, 0, 10, head=False)
    base_al, base_mis = climb(2, 0, 10, head=False, sa=False), climb(10, 0, 10, head=False, sa=False)
    print("| term without the head redirect: aligned %.0f vs holding 10 deg %.0f (no SA at all: %.0f vs %.0f = holding the hold pays more) | | %s |"
          % (no_head_al, no_head_mis, base_al, base_mis, "OK" if no_head_al > no_head_mis else "FAIL"))
    ok = ok and no_head_al > no_head_mis
    print("| SA cost per s: 10 deg %.1f, 20 deg %.1f, rail %.1f; reference move2goal 40 / s | | |" % (WY * cy(10), WY * cy(20), WL))
# ---- landing overhang on closed-riser descents (ACP_STAIR_OVER): garage descent flight, 9 landings, base = the aligned climb's rate
WO = get("ACP_STAIR_OVER_W", 0.0)
if WO > 0:
    T, base = 14.0, 14.0 * (M2G + TH)
    rows = [("clean descent: whole sole on each tread, toe >= 2 cm behind the lower edge", base, None),
            ("P2 36,750 now (probe_over: 2.2 full-cost overhangs per 2-flight episode -> 1.1 per flight)", base - WO * 1.1, "clean"),
            ("overhang-and-roll on every step (toe 20 cm over, 9 landings at full cost; no time gained: P2 t_goal 21.6 s vs D 20.4 s)", base - WO * 9, "now"),
            ("stall at the top edge (2 s free, stall 50 / s)", TH * T - STALL * (T - 2.0), "roll")]
    key = dict(clean=rows[0][1], now=rows[1][1], roll=rows[2][1])
    print("\n## Garage descent flight, landing overhang (W_OVER %.0f per landing, 0 at 2 cm, full at 8 cm)\n\n| row | value | must be below |\n|---|---|---|" % WO)
    for n, v, ref in rows:
        rv = key[ref] if ref else None
        good = rv is None or v < rv - 1e-9
        ok = ok and good
        print("| %s | %.0f | %s %s |" % (n, v, "" if rv is None else "%.0f" % rv, "" if good else "FAIL"))
    print("| D 36,000 garage ascent: heel 2-5 cm over its own lower edge on 18 %% of landings: %.0f per 2-flight episode (probe_over) | | |" % (WO / 40.0 * 41.7))
ok = ok and WY > 0 and WL > 0
print("\nSA_TABLE_OK" if ok else "\nSA_TABLE_FAIL")
sys.exit(0 if ok else 1)
