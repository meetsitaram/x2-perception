"""Checks health_dry_run.sh's three runs; prints PASS / FAIL lines and exits non-zero on any FAIL."""
import csv
import glob
import math
import re
import sys

out, bad = sys.argv[1], 0


def check(ok, msg):
    global bad
    bad += not ok
    print(("PASS " if ok else "FAIL ") + msg)


def rows(run, stream):
    f = glob.glob("%s/%s/bb/run_*/%s.csv" % (out, run, stream))
    return list(csv.reader(open(f[0]))) if f else None


def steps(run):
    """Step time of the policy steps (tick.csv step_ms, state STAND / WALK, after 3 s of warm-up): p50, p99, max, count."""
    r = rows(run, "tick")
    v = sorted(float(x[2]) for x in r[1:] if x[1] in ("STAND", "WALK"))[:]
    t = [float(x[0]) for x in r[1:] if x[1] in ("STAND", "WALK")]
    v = sorted(float(x[2]) for x in r[1:] if x[1] in ("STAND", "WALK") and float(x[0]) > t[0] + 3.0)
    return v[len(v) // 2], v[int(0.99 * len(v))], v[-1], len(v)


eff = rows("A", "joint_effort")
for run in ("A", "C"):
    for s in ("joint_temp_coil", "joint_temp_motor", "joint_volt"):
        r = rows(run, s)
        check(r is not None and r[0] == eff[0], "%s %s.csv: header = joint_effort.csv's (%d joints)" % (run, s, len(eff[0]) - 1))
        dt = (float(r[-1][0]) - float(r[1][0])) / (len(r) - 2)
        check(0.08 < dt < 0.125, "%s %s.csv: %d rows, %.1f Hz" % (run, s, len(r) - 1, 1 / dt))
    t_e, t_h = [float(x[0]) for x in eff[1:]], [float(x[0]) for x in rows("A", "joint_temp_coil")[1:]]
check(t_e[0] - 1 < t_h[0] and t_h[-1] < t_e[-1] + 1, "A: health rows on the black box's clock (%.1f..%.1f s within %.1f..%.1f)" % (t_h[0], t_h[-1], t_e[0], t_e[-1]))
a = rows("A", "joint_temp_coil")
check(all(math.isnan(float(x)) for r in a[1:] for x in r[1:]), "A (sim bus, temperatures 0): every value NaN")
check(all(math.isnan(float(x)) for r in rows("A", "power")[1:] for x in r[1:]), "A (no power board): power.csv all NaN")
c = rows("C", "joint_temp_coil")
i = c[0].index("left_ankle_pitch_joint")
last = [float(x) for x in c[-1][1:]]
check(not any(math.isnan(x) for x in last) and max(last) == last[i - 1] and 60 <= max(last) <= 75,
      "C (bus with temperatures): last row max %.0f C at left_ankle_pitch" % max(last))
p = rows("C", "power")
check(12 < float(p[-1][p[0].index("bus_48v_current")]) < 18, "C: power.csv bus_48v_current %.1f A" % float(p[-1][p[0].index("bus_48v_current")]))
check(rows("B", "joint_temp_coil") is None and rows("B", "tick") is not None, "B (--no-health-log): no health CSVs, the others written")
logc = open("%s/C/deploy.log" % out).read()
h = re.findall(r"health 10 s: .*", logc)
check(len(h) >= 3 and "left_ankle_pitch" in h[-1], "C: %d summary lines; last: %s" % (len(h), h[-1] if h else ""))
ha = re.findall(r"health 10 s: .*", open("%s/A/deploy.log" % out).read())
check(len(ha) >= 3 and "coil max n/a" in ha[-1], "A: summary says n/a: %s" % (ha[-1] if ha else ""))
for run in "ABC":
    t = open("%s/%s/deploy.log" % (out, run)).read()
    check("Traceback" not in t and "health log:" not in t, "%s: no traceback, no health-log warning" % run)
sa, sb, sc = steps("A"), steps("B"), steps("C")
for n, s in zip("ABC", (sa, sb, sc)):
    print("     %s policy step: p50 %.2f ms, p99 %.2f ms, max %.2f ms over %d steps" % (n, *s))
check(abs(sa[0] - sb[0]) < 0.3 and sa[1] - sb[1] < 1.0, "step time unchanged: health on - off: p50 %+.2f ms, p99 %+.2f ms" % (sa[0] - sb[0], sa[1] - sb[1]))
sys.exit(1 if bad else 0)
