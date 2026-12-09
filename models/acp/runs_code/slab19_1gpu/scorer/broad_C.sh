#!/usr/bin/env bash
# slab19C primary score (eval monitor, 2026-12-06): the broad eval for one C pair, then primary_<it>.md =
#   1. broad eval (100 random approaches: start 0.02-0.95 m, yaw +-30 deg, height 17-21 cm; deterministic and noisy) - the score
#   2. the same eval's reference rows: B 34,000 (slab19C's start) and the 32,500 baseline (eval/out/slab19_broad)
#   3. the narrow course table (score_<it>.md, 6 square starts x 5 seeds) - secondary
# and refreshes compare_C.md / toe_rule_C.png over every scored C pair.
#   broad_C.sh IT PAIR_DIR      (called by loop.sh inside the slab19-scorer unit; 8 workers = its CPU quota)
set -uo pipefail
IT=$1; PAIR=$2
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OC=$REPO/eval/out/slab19C; O=$OC/broad; REF=$REPO/eval/out/slab19_broad; mkdir -p $O
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
STD=$(ls $PAIR/tracker_ckpt_*.pt 2>/dev/null | head -1)
[ -n "$STD" ] || { echo "$(date -u +%FT%TZ) broad C$IT: no tracker_ckpt_*.pt in $PAIR (needed for the policy std)" >> $O/broad.log; touch $O/BROAD_FAILED_C$IT; exit 1; }
bash $S/broad_one.sh C$IT $PAIR $STD $O 100 ${BROAD_WORKERS:-8} || exit 1
S=$S $PY - $IT $O $REF $OC <<'PYEOF'
import json, os, sys
it, O, REF, OC = sys.argv[1:5]
sys.path.insert(0, os.environ["S"])
import broad_analyze as BA
L = ["# slab19C %s: primary score = broad eval (100 random approaches, start 0.02-0.95 m, yaw +-30 deg, step 17-21 cm, planner + cleanup)" % "{:,}".format(int(it)), ""]
for mode in ("det", "noisy"):
    L += ["## %s" % {"det": "Deterministic (mean action, as on the robot)", "noisy": "Noisy (action noise at the policy's std, as in training)"}[mode], "",
          BA.HDR % "checkpoint"]
    for lab, pre in (("C %s" % "{:,}".format(int(it)), "%s/C%s_%s.json" % (O, it, mode)), ("B 34,000 (start of C)", "%s/B34000_%s.json" % (REF, mode)),
                     ("32,500 baseline", "%s/32500_%s.json" % (REF, mode))):
        if os.path.exists(pre):
            L.append(BA.row(lab, json.load(open(pre))["all"]))
    L.append("")
for mode in ("det", "noisy"):
    p = "%s/C%s_%s.md" % (O, it, mode)
    if os.path.exists(p):
        L += [open(p).read().replace("### ", "### Breakdown, "), ""]
n = "%s/score_%s.md" % (OC, it)
L += ["## Secondary: narrow course (6 fixed square starts x 5 seeds, deterministic)", ""]
L += [open(n).read().replace("\n# ", "\n### ").lstrip("# ")] if os.path.exists(n) else ["(narrow score not available)"]
open("%s/primary_%s.md" % (OC, it), "w").write("\n".join(L) + "\n")
PYEOF
ITEMS="32,500=$REF/32500 B34,000=$REF/B34000"
for f in $(ls $O/BROAD_DONE_C* 2>/dev/null | sed 's/.*BROAD_DONE_C//' | sort -n); do ITEMS="$ITEMS C$(printf "%'d" $f)=$O/C$f"; done
$PY $S/broad_analyze.py --compare $OC/compare_C.md $OC/toe_rule_C.png $ITEMS > $O/compare.log 2>&1
echo "$(date -u +%FT%TZ) broad C$IT: primary_$IT.md written" >> $O/broad.log
