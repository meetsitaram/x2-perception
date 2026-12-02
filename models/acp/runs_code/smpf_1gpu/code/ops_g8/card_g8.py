"""Scorecard of one scored pair (ops_g8/score_g8.sh): apparatus /50 (perfect maps, waist students fine_y1 / fine_w3 in the loop),
crossing grades per route family, 4x4 log courses, strike test."""
import glob, json, os, re, sys
O, label = sys.argv[1], sys.argv[2]
STUD = [(k, n) for k, n in (("y3", "fine_y3_last"), ("y1", "fine_y1"), ("w3", "fine_w3")) if os.path.isdir(os.path.join(O, "app_" + k)) or os.path.exists(os.path.join(O, "zone_%s.json" % k))]


def app(name):
    k = n = 0; side = 0.0
    for f in glob.glob(os.path.join(O, name, "c*.log")):
        m = None
        for l in open(f):
            mm = re.search(r"final-station stop: headline (\d+) / (\d+)", l)
            if mm:
                m = mm
        if m:
            k += int(m.group(1)); n += int(m.group(2))
    return "%d / %d" % (k, n) if n else "-"


def head(p, pat):
    try:
        for l in open(p):
            if re.match(pat, l):
                m = re.search(r"run\s+(\d+ / \d+) success.*clean\s+(\d+), penalty ([\d.]+)", l)
                return "%s success, %s clean, stumble penalty %s" % m.groups() if m else l.strip()[:120]
    except Exception:
        pass
    return "-"


def z(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


print("### %s" % label)
HDR = " | ".join("%s in the loop" % n for _, n in STUD)
print("| apparatus /50 | perfect maps | %s |\n%s|" % (HDR, "|---" * (len(STUD) + 2)))
print("| success (final-station rule) | %s | %s |" % (app("app_perfect"), " | ".join(app("app_" + k) for k, _ in STUD)))
print()
for t in ("acp_log_L1", "acp_log_L2", "acp_log_L3"):
    print("- %s, true maps (12 walks): %s" % (t, head(os.path.join(O, "truth_%s.log" % t), r"^" + t)))
for s, nm in STUD:
    print("- acp_log_L2, %s in the loop: %s" % (nm, head(os.path.join(O, "student_%s_acp_log_L2.log" % s), r"^acp_log_L2")))
for d in (0, 100):
    zz = z(os.path.join(O, "strike_d%d.zone.json" % d))
    print("- acp_log_L2 + strike perturbation, true maps, %d ms: %s; strikes / crossing %s, trips / crossing %s" % (
        d, head(os.path.join(O, "strike_d%d.log" % d), r"^acp_log_L2"), zz.get("zone/strikes_per_crossing"), zz.get("zone/trips_per_crossing")))
zs = {n: z(os.path.join(O, "zone_%s.json" % n)) for n in ["perfect"] + [k for k, _ in STUD]}
print("\nCrossing grades on the 126 routes, clean / low quality / failed (strikes per crossing; lift-off toe-to-face p10 cm; toe over the top at the face line, mean cm):\n")
print("| family | perfect maps | %s |\n%s|" % (HDR, "|---" * (len(STUD) + 2)))
for f in ["", "/single_beams", "/beam_fields", "/beam_pile", "/log_corridors", "/stairs", "/nosed_stairs", "/real_stairs"]:
    def g(d):
        v = [d.get("zone/grade_%s%s" % (k, f)) for k in ("clean", "low_quality", "failed")]
        if v[0] is None:
            return "-"
        a, b, c = d.get("zone/strikes_per_crossing" + f), d.get("zone/lift_toe_to_face_p10" + f), d.get("zone/margin_toe_mean" + f)
        return "%.2f / %.2f / %.2f (%s; %s; %s)" % (v[0], v[1], v[2], "-" if a is None else "%.2f" % a, "-" if b is None else "%.1f" % (100 * b),
                                                    "-" if c is None else "%.1f" % (100 * c))
    print("| %s | %s | " % (f.strip("/") or "all", g(zs["perfect"])) + " | ".join(g(zs[k]) for k, _ in STUD) + " |")
