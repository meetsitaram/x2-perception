#!/usr/bin/env bash
# Score S4 + R3 38,000 robot-mode NIST gate (node acp fixed + vary, acp2 padall) once all three DONE; runs on node acp (python3 only).
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; R=$T/students/student_S; NV=$HOME/x2p_eval/eval/out/nist_v4_app_20261206; A2=$NV/S4_R3_38000_padall
until [ -f $NV/S4_R3_38000_fixed/DONE ] && [ -f $NV/S4_R3_38000_vary/DONE ] && [ -f $A2/DONE ]; do sleep 30; done
python3 - $NV $A2 $HOME/x2p_eval/eval/out/p2_nist150 > $R/S4_R3_38000_gates.md <<'PY'
import json, sys, os, collections
NV, A2, TP = sys.argv[1:]
print("# S4 + R3 38,000 robot-mode NIST r3 (vs S4 + R3 37,750 49/49/45 = 143; S4 + R2 37,500 133; teacher T = R3 38,000 true maps)")
for t, dirs in (("S4R38", {"fixed": NV + "/S4_R3_38000_fixed", "vary": NV + "/S4_R3_38000_vary", "padall": A2}),
                ("T", {v: TP + "/R3_38000_" + v for v in ("fixed", "vary", "padall")})):
    tot = n = 0
    for v, d in dirs.items():
        fn = d + "/run/results.json"
        if not os.path.exists(fn): print("%s %s: not available" % (t, v)); continue
        R = json.load(open(fn)); k = sum(r["headline_success"] for r in R); tot += k; n += len(R); c = collections.Counter()
        for r in R:
            if r["headline_success"]: continue
            w = r["waypoints"]; s = "B1" if 13 <= w <= 17 else "B2" if 18 <= w <= 22 else "other"
            c["%s %s %s" % (r.get("stopped_section"), s, r["reason"].split()[0].rstrip(":"))] += 1
        print("%s %s: %d/%d  fails %s" % (t, v, k, len(R), dict(c)))
    print("%s total: %d/%d" % (t, tot, n))
PY
echo "$(date -u +%F_%T) GATE: $(grep total $R/S4_R3_38000_gates.md | tr '\n' ' ')" >> $R/status_r38.txt; touch $R/S4_R3_38000.GATE_DONE
