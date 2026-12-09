#!/usr/bin/env bash
# slab19 desktop scorer: score ONE pair (course -> analysis -> report -> arcs). CPU only, 8 workers, under the shared CPU eval lock.
#   score_one.sh IT PAIR_DIR        (outputs in eval/out/slab19; marker DONE_<it> or FAILED_<it>)
# Memory: run inside the slab19-scorer service (MemoryMax set on the unit, SLAB19_CAPPED=1) or, standalone, in its own cgroup scope.
set -uo pipefail
IT=$1; PAIR=$2
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=${SLAB19_OUT:-$REPO/eval/out/slab19}; RUN=$O/runs/$IT; ARM=${SLAB19_ARM:-}; W=$O; mkdir -p $RUN $O/arcs
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
GATE=${SLAB19_GATE:-0.10}; CLEAR=${SLAB19_CLEAR:-0.10}
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
cap() { if [ "${SLAB19_CAPPED:-0}" = 1 ]; then nice -n 10 "$@"; else systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 "$@"; fi; }
log() { echo "$(date -u +%FT%TZ) $IT $*" >> $O/scorer.log; }
CPU_LOCK=$REPO/eval/out/cpu_eval.lock
exec 9>>$CPU_LOCK; log "waiting for the CPU eval lock"; flock 9; log "lock held, scoring $PAIR"
t0=$(date +%s)
cap $PY $S/course.py --pair "$PAIR" --out $RUN --workers 8 > $RUN/course.log 2>&1 || { log "course FAILED (see $RUN/course.log)"; touch $O/FAILED_$IT; exit 1; }
cap $PY $S/analyze.py $RUN $RUN/analysis --workers 8 --gate $GATE --clear $CLEAR > $RUN/analyze.log 2>&1 || { log "analyze FAILED"; touch $O/FAILED_$IT; exit 1; }
flock -u 9; exec 9>&-
NOTE="mp4 of the 0.05 m start skipped: rendering needs MuJoCo EGL (the GPU, busy with the user's sim) and this desktop has no OSMesa; trajectories for a later render: runs/$IT/traj/clean__single__r0.05__hold__0.npz (eval/out/block_step_20261205/tools/render_job.py layout)"
BASE=${SLAB19_BASE:-$O/runs/32500/analysis}
$PY $S/report.py $RUN/analysis.json $IT $O --base $BASE.json --note "$NOTE" > $RUN/report.log 2>&1 || { log "report FAILED"; touch $O/FAILED_$IT; exit 1; }
[ -f $BASE"_arcs.pkl" ] || BASE=$RUN/analysis
$PY $S/arcs.py $RUN/analysis_arcs.pkl $BASE"_arcs.pkl" $O/arcs/arc_$IT.png "$(printf "%'d" $IT)${ARM:+ (arm $ARM)}" "32,500 baseline" --gate $GATE --clear $CLEAR > $RUN/arcs.log 2>&1 || log "arcs FAILED"
$PY - $O/score_$IT.json $O/arcs/arc_$IT.txt $IT <<'PYEOF'
import json, sys
S = json.load(open(sys.argv[1])); a = S["groups"]["clean/single"]["all"]
f = lambda v: "-" if v is None else "%+.1f" % (100 * v)
open(sys.argv[2], "w").write("%s planner+cleanup single step: lead-toe height over the top at 10/5/0 cm before the face p50 %s/%s/%s cm, up peak p50 %s cm, "
    "toe-rule fails %d/%d, face contacts %.2f per step-up, heel-rule fails %d/%d, step-down landing past the edge heel p50/p90 %s/%s cm, "
    "toe p50/p90 %s/%s cm, toe > 25 cm %s\n" % ("{:,}".format(int(sys.argv[3])), f(a["toe_at_0.10_p50"]),
    f(a["toe_at_0.05_p50"]), f(a["toe_at_0.00_p50"]), f(a["up_peak_p50"]), a["toe_fail"], a["n_up_checked"], a["face_per_up"] or 0, a["heel_fail"], a["n_down_checked"],
    f(a.get("dn_land_heel_p50")), f(a.get("dn_land_heel_p90")), f(a.get("dn_land_toe_p50")), f(a.get("dn_land_toe_p90")),
    "-" if a.get("dn_land_toe_over25_share") is None else "%.0f %%" % (100 * a["dn_land_toe_over25_share"])))
PYEOF
log "mp4 skipped: needs the GPU (EGL), no OSMesa"
log "DONE in $(( $(date +%s) - t0 )) s"
echo "$IT $(date -u +%FT%TZ) $(( $(date +%s) - t0 ))s" > $O/DONE_$IT
