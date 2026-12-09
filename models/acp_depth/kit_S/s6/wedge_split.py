"""Wedge (ramps) section failures of NIST r3 runs, split by station: B1 = next waypoint 13-17, B2 = 18-22 (fence.py / notouch_rescore ST),
other = elsewhere in the ramps section; each as fall / stall. Also the event wall rule (headline_success_nowall / _notouch) when present.
python3 wedge_split.py RUNROOT TAG..."""
import json, math, sys, collections
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return "%d-%d %%" % (round(100 * (c - h)), round(100 * (c + h)))
root = sys.argv[1]
for t in sys.argv[2:]:
    R = []
    import os
    for v in ("fixed", "vary", "padall" if os.path.isdir("%s/%s_padall" % (root, t)) else "pad"):   # padall: 2026-12-08 protocol
        R += json.load(open("%s/%s_%s/run/results.json" % (root, t, v)))
    ok = sum(r["headline_success"] for r in R); c = collections.Counter()
    for r in R:
        if r["headline_success"] or r.get("stopped_section") != "ramps":
            continue
        w = r["waypoints"]; st = "B1" if 13 <= w <= 17 else "B2" if 18 <= w <= 22 else "other"
        c[(st, "stall" if r["reason"].startswith("stall") else "fall" if r["reason"].startswith("fall") else "x")] += 1
    nw = [r.get("headline_success_nowall") for r in R]; npn = [r.get("headline_success_notouch") for r in R]
    print("%s | %d/%d (%s) | wedge fails %d: B1 %d (fall %d, stall %d) / B2 %d (fall %d, stall %d) / other %d (fall %d, stall %d) | nowall %s | nopanel %s" % (
        t, ok, len(R), wil(ok, len(R)), sum(c.values()), c["B1", "fall"] + c["B1", "stall"], c["B1", "fall"], c["B1", "stall"], c["B2", "fall"] + c["B2", "stall"],
        c["B2", "fall"], c["B2", "stall"], c["other", "fall"] + c["other", "stall"] + sum(v for (s, k), v in c.items() if s == "other" and k not in ("fall", "stall")),
        c["other", "fall"], c["other", "stall"], "-" if None in nw else sum(nw), "-" if None in npn else sum(npn)))
