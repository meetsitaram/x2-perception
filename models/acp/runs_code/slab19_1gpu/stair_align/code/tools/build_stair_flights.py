"""slab19SA: the stair-flight table (acp/stair_align.py find_flights) of a data cfg's goal tiles, for audit (the env computes the same
table at start). CPU, numpy.
    python tools/build_stair_flights.py DATA_CFG.json OUT.json [FAMS]
Prints per family: tiles, tiles with 0 / 1 / 2+ flights, axis yaw p50, hw p50, risers p50, ang_sd p90."""
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acp import stair_align as SA  # noqa: E402

cfg = json.load(open(sys.argv[1]))
fams = sys.argv[3].split(",") if len(sys.argv) > 3 else SA.FAMS
gt = json.load(open(cfg["goal_tiles"]["file"]))
fam_of = {t["name"]: t["family"] for t in gt["tiles"]}
tab = SA.table(cfg, fams)
json.dump(dict(cfg=sys.argv[1], goal_file=cfg["goal_tiles"]["file"], hmap=cfg["hmap"], fams=fams, flights=tab), open(sys.argv[2], "w"))
by = collections.defaultdict(list)
for nm, fl in tab.items():
    by[fam_of[nm]].append(fl)
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")   # noqa: E731
for f in fams:
    L = by.get(f, [])
    nf = collections.Counter(min(len(x), 2) for x in L)
    allf = [x for fl in L for x in fl]
    yaw = [math.degrees(math.atan2(x["u"][1], x["u"][0])) for x in allf]
    print("%-20s tiles %4d  flights 0/1/2+ %d/%d/%d  yaw p50 %7.2f  hw p50 %.3f [%.3f..%.3f]  risers p50 %.0f  rise %.3f  ang_sd p90 %.2f deg"
          % (f, len(L), nf[0], nf[1], nf[2], q(yaw, .5), q([x["hw"] for x in allf], .5), q([x["hw"] for x in allf], 0),
             q([x["hw"] for x in allf], 1), q([x["n"] for x in allf], .5), q([x["rise"] for x in allf], .5), q([x["ang_sd"] for x in allf], .9)))
print("STAIR_FLIGHTS_OK ->", sys.argv[2])
