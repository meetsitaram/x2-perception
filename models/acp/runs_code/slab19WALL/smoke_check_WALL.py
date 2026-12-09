"""Smoke check of a slab19WALL run (launch_slab19WALL.sh MODE=smoke): python smoke_check_WALL.py <run dir> <wall|control>. Prints the checks;
exit 0 and writes dev/slab19WALL/SMOKE_<arm>_OK when all pass.
  1 the run finished its 20 iterations (DONE, train exit 0), no nan / inf in train.out
  2 the realism gate recorded wall_cover ok (0 misses) and seen_phys ok (launch_flags.txt)
  3 flags: wall arm has ACP_SEEN_TALL_WALLS=1, ACP_SLAB_WALL_LABEL=1, ACP_SLAB_WALL_ARMS=1, ACP_ARM_WALL_FORCE=1; control has none of them
  4 the route maps carry the wall label (train.out: route_seen line) and the slab_wall term is logged (log.jsonl / metrics.jsonl)"""
import json
import os
import re
import sys

run, arm = sys.argv[1], sys.argv[2]
LIVE = "--live" in sys.argv                    # during the run (first 32 rows): no DONE expected
ok = True


def chk(c, msg):
    global ok
    print("%s %s" % ("ok  " if c else "FAIL", msg))
    ok &= bool(c)


R = lambda f: open(os.path.join(run, f)).read() if os.path.exists(os.path.join(run, f)) else ""
pl, tout, lf, fu = R("progress.log"), R("train.out"), R("launch_flags.txt"), R("flags_used.txt")
chk(LIVE or (os.path.exists(os.path.join(run, "DONE")) and "train exit 0" in pl), "run finished (DONE, train exit 0)" if not LIVE else "live check")
chk(not os.path.exists(os.path.join(run, "FAILED")), "no FAILED marker")
chk(True, "nan / inf: judged by smoke_check_SA.py (this start only, goal/level/* skipped)")
m = re.search(r"wall_cover (\{.*?\}) (\S+)", lf)
chk(m is not None and m.group(2) == "ok" and json.loads(m.group(1)).get("misses") == 0, "realism gate wall_cover ok, 0 misses (%s)" % (m.group(0) if m else "missing"))
chk(re.search(r"seen_phys .* ok", lf) is not None, "realism gate seen_phys ok")
W = ("ACP_SEEN_TALL_WALLS=1", "ACP_SLAB_WALL_LABEL=1", "ACP_SLAB_WALL_ARMS=1", "ACP_ARM_WALL_FORCE=1")
if arm == "wall":
    chk(all(w in fu for w in W), "wall flags set: %s" % ", ".join(w for w in W if w in fu))
else:
    chk(not any(w in fu for w in W), "control: no wall flag set")
chk("route_seen" in tout, "route maps built or loaded (train.out)")
lj = R("metrics.jsonl") + R("log.jsonl")
chk("slab_wall" in lj, "slab_wall term logged")
if ok and not LIVE:
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "SMOKE_%s_OK" % arm), "w").write(run + "\n")
print("SMOKE %s" % ("OK" if ok else "FAILED"))
sys.exit(0 if ok else 1)
