#!/usr/bin/env bash
# Deterministic-only slab19D episodes for the arc panels of a pair that has no broad_D run (e.g. the 32,500 baseline, which has no
# tracker_ckpt for the noisy mode). Same episode tables as scorer_D/broad_D.sh (broad.py slab 100, sim_D.py families), det mode only,
# families the arc panels use. Holds the shared CPU eval lock (eval/out/cpu_eval.lock). CPU only.
#   sim_det.sh PAIR_DIR OUT_DIR TAG [WORKERS]   -> OUT_DIR/TAG/{slab,fam}/det, OUT_DIR/TAG_{slabside,fam}_det{.json,_swings.json},
#                                                  marker OUT_DIR/SIMDET_DONE_TAG or SIMDET_FAILED_TAG, log OUT_DIR/sim_det.log
# Run capped: systemd-run --user --unit=<name> -p MemoryMax=40G -p MemorySwapMax=0 -p CPUQuota=800% -p Nice=10 bash sim_det.sh ...
set -uo pipefail
PAIR=$1; O=$2; TAG=$3; NW=${4:-8}
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd); SD=$S/../scorer_D
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O/$TAG
log() { echo "$(date -u +%FT%TZ) simdet $TAG $*" >> $O/sim_det.log; }
fail() { log "$1 FAILED"; touch $O/SIMDET_FAILED_$TAG; exit 1; }
exec 9>>$REPO/eval/out/cpu_eval.lock; log "waiting for the CPU eval lock"; flock 9; log "lock held ($PAIR)"
t0=$(date +%s)
timeout 7200 $PY $SD/broad.py --pair $PAIR --mode det --out $O/$TAG/slab/det --episodes 100 --workers $NW > $O/$TAG/slab_det.log 2>&1 || fail "slab sim"
timeout 7200 $PY $SD/sim_D.py --family stairs_up,stairs_down,log1,garage_up,garage_down --pair $PAIR --mode det --out $O/$TAG/fam/det --workers $NW > $O/$TAG/fam_det.log 2>&1 || fail "families sim"
n_err=$(ls $O/$TAG/fam/det/errors 2>/dev/null | wc -l); [ $n_err = 0 ] || fail "families sim: $n_err episodes raised"
timeout 3600 $PY $SD/analyze_D.py $O/$TAG/slab/det $O/${TAG}_slabside_det --workers $NW > $O/$TAG/slabside_det_analyze.log 2>&1 || fail "slab analyze"
timeout 3600 $PY $SD/analyze_D.py $O/$TAG/fam/det $O/${TAG}_fam_det --workers $NW > $O/$TAG/fam_det_analyze.log 2>&1 || fail "families analyze"
flock -u 9; exec 9>&-
log "DONE in $(( $(date +%s) - t0 )) s"; echo "$(date -u +%FT%TZ) $(( $(date +%s) - t0 )) s" > $O/SIMDET_DONE_$TAG
