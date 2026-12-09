#!/usr/bin/env bash
# slab19D broad eval ("primary score") for ONE exported pair (2026-12-06). Families (episode counts per mode; det and noisy each):
#   a  slab         single 19 cm slab up and down, broad.py unchanged (100)                      -> broad_analyze.py + analyze_D.py
#   b  stairs_up    block stairs 3 x 19 cm ascent, random near / far starts (40)                 -> analyze_D.py
#      stairs_down  the same stairs, descent from the top landing (40)
#   c  log1 / log2  one 4x4 / two parallel 4x4s 0.30 m apart, approach 0.1-1.0 m, yaw +-30 (20 + 20)
#   d  nist         NIST apparatus official route, randomised protocol (50 since 2026-12-06 23:00 PT, seeds 0-9 = the earlier 10; provisional course, see report_D.py notes)
#   e  garage_up / garage_down   captured garage staircase, eval route (20 + 20)
# planner + foothold_clean + tracker (course.py "clean"), CPU only, fixed episode tables (every checkpoint gets the same episodes).
#   broad_D.sh PAIR_DIR OUT_DIR TAG [WORKERS]
# -> OUT_DIR/TAG/{slab,fam}/{det,noisy}/ (jobs, traj, plan), OUT_DIR/TAG_{slab,slabside,fam}_{det,noisy}.json (+ .md for slab);
#    marker OUT_DIR/BROADD_DONE_TAG ("<utc> <seconds> s") or BROADD_FAILED_TAG; log OUT_DIR/broad_D.log.
# Holds the shared CPU eval lock (eval/out/cpu_eval.lock) while simulating. Memory: run inside a capped unit (BROAD_CAPPED=1, as
# loop_D.sh's unit) or it puts each step in a 40 GB scope. Never uses the GPU (CUDA_VISIBLE_DEVICES="").
set -uo pipefail
PAIR=$1; O=$2; TAG=$3; NW=${4:-8}
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1
mkdir -p $O/$TAG
STD=$(ls $PAIR/tracker_ckpt_*.pt 2>/dev/null | head -1)
cap() { if [ "${BROAD_CAPPED:-0}" = 1 ]; then timeout 10800 nice -n 10 "$@"; else systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 timeout 10800 nice -n 10 "$@"; fi; }
log() { echo "$(date -u +%FT%TZ) broadD $TAG $*" >> $O/broad_D.log; }
fail() { log "$1 FAILED"; touch $O/BROADD_FAILED_$TAG; exit 1; }
[ -n "$STD" ] || fail "no tracker_ckpt_*.pt in $PAIR (the policy std for the noisy mode)"
[ -f $HOME/acp_local/apparatus_D/nist/route.json ] || fail "NIST data missing: rsync -a <acp2>:/mnt/filesystem-g4/data/apparatus/nist \$HOME/acp_local/apparatus_D/ (loop_D.sh does it)"
exec 9>>$REPO/eval/out/cpu_eval.lock; log "waiting for the CPU eval lock"; flock 9; log "lock held ($PAIR, $NW workers)"
t0=$(date +%s)
for md in det noisy; do
  t1=$(date +%s)
  cap $PY $S/broad.py --pair $PAIR --std-ckpt $STD --mode $md --out $O/$TAG/slab/$md --episodes 100 --workers $NW > $O/$TAG/slab_$md.log 2>&1 || fail "slab sim $md"
  t2=$(date +%s)
  cap $PY $S/sim_D.py --family stairs_up,stairs_down,log1,log2,garage_up,garage_down,nist --pair $PAIR --std-ckpt $STD --mode $md \
      --out $O/$TAG/fam/$md --workers $NW > $O/$TAG/fam_$md.log 2>&1 || fail "families sim $md"
  n_err=$(ls $O/$TAG/fam/$md/errors 2>/dev/null | wc -l); [ $n_err = 0 ] || fail "families sim $md: $n_err episodes raised (see $O/$TAG/fam/$md/errors)"
  t3=$(date +%s)
  cap $PY $S/broad_analyze.py $O/$TAG/slab/$md $O/${TAG}_slab_$md --workers $NW --title "$TAG $md" > $O/$TAG/slab_${md}_analyze.log 2>&1 || fail "slab analyze $md"
  cap $PY $S/analyze_D.py $O/$TAG/slab/$md $O/${TAG}_slabside_$md --workers $NW > $O/$TAG/slabside_${md}_analyze.log 2>&1 || fail "slab side analyze $md"
  cap $PY $S/analyze_D.py $O/$TAG/fam/$md $O/${TAG}_fam_$md --workers $NW > $O/$TAG/fam_${md}_analyze.log 2>&1 || fail "families analyze $md"
  t4=$(date +%s)
  log "$md: slab sim $((t2-t1)) s, families sim $((t3-t2)) s, analysis $((t4-t3)) s"
done
flock -u 9; exec 9>&-
log "DONE in $(( $(date +%s) - t0 )) s wall with $NW workers"
echo "$(date -u +%FT%TZ) $(( $(date +%s) - t0 )) s" > $O/BROADD_DONE_$TAG
