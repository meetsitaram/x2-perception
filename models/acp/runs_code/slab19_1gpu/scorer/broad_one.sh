#!/usr/bin/env bash
# slab19 broad eval for ONE pair: 100 random approaches, deterministic and noisy, then the consistency analysis (eval monitor 2026-12-06).
#   broad_one.sh LABEL PAIR_DIR STD_CKPT OUT_DIR [EPISODES] [WORKERS]
# -> OUT_DIR/<LABEL>/{det,noisy}/ (jobs, traj, plan), OUT_DIR/<LABEL>_{det,noisy}.{json,md}; marker OUT_DIR/BROAD_DONE_<LABEL> or BROAD_FAILED_<LABEL>.
# Holds the shared CPU eval lock (eval/out/cpu_eval.lock, as score_one.sh) while simulating. Memory: run inside a capped unit
# (BROAD_CAPPED=1) or it puts itself in a 40 GB scope.
set -uo pipefail
LAB=$1; PAIR=$2; STD=$3; O=$4; NE=${5:-100}; NW=${6:-20}
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O/$LAB
cap() { if [ "${BROAD_CAPPED:-0}" = 1 ]; then timeout 7200 nice -n 10 "$@"; else systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 timeout 7200 nice -n 10 "$@"; fi; }
log() { echo "$(date -u +%FT%TZ) broad $LAB $*" >> $O/broad.log; }
fail() { log "$1 FAILED"; touch $O/BROAD_FAILED_$LAB; exit 1; }
exec 9>>$REPO/eval/out/cpu_eval.lock; log "waiting for the CPU eval lock"; flock 9; log "lock held ($PAIR)"
t0=$(date +%s)
for md in det noisy; do
  cap $PY $S/broad.py --pair $PAIR --std-ckpt $STD --mode $md --out $O/$LAB/$md --episodes $NE --workers $NW > $O/$LAB/$md.log 2>&1 || fail "sim $md"
  cap $PY $S/broad_analyze.py $O/$LAB/$md $O/${LAB}_$md --workers $(( NW < 8 ? NW : 8 )) --title "$LAB $md" > $O/$LAB/${md}_analyze.log 2>&1 || fail "analyze $md"
  log "$md: $(tail -1 $O/$LAB/${md}_analyze.log | cut -c1-400)"
done
flock -u 9; exec 9>&-
log "DONE in $(( $(date +%s) - t0 )) s"
echo "$(date -u +%FT%TZ) $(( $(date +%s) - t0 ))s" > $O/BROAD_DONE_$LAB
