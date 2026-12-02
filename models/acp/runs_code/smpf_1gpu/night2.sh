#!/bin/bash
# smpf night 2 (2026-12-02, coordinator tasks 1-3), tmux smpf_night2. Logs "night2:" lines in progress.log, state in night2_state.txt.
# (1) r6 (Part C, ALT_MIND 0.10, KC 16, from ckpt_034500) judged on its own segment window [34500, 35000) (seg_report.py):
#     keep only if alt_clean - top1_clean_at_bad >= 0.05 AND success >= 0.508 - 0.05 AND stairs-up unsafe <= 0.415 (r5: 0.410, rising);
#     else roll Part C back (ACP_PQ3_ALT=0) and restart from ckpt_034500.
# (2) stair_land: if stairland_build/tests_summary.txt passed and the reward-hacking table is in progress.log (STAIR_LAND_TABLE line),
#     patch code/ in place (backups *.pre_sl), in-place unit tests, and the SAME restart carries ACP_PQ3_STAIR_LAND=1 with IT0 = start it.
#     15 min after: traceback / FAILED -> restore *.pre_sl, restart without STAIR_LAND. Else delete *.pre_sl.
# (3) stair_land judged at S+500 and S+1000 (seg windows) vs the r5 window 34000-34500 (success 0.508 ckpt_report; in-place 0.072,
#     stall 0.003): rollback (restart from ckpt S with the verdict flags, STAIR_LAND off) if success < base - 0.05 in both windows, or
#     in-place >= 2 x base (0.144) or stall >= max(2 x base, 0.01) in either window. Logs only otherwise.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; B=$N/stairland_build; PY=$HOME/acp_env/bin/python
BASE_SUCC=0.508; BASE_UPU=0.410; BASE_INP=0.072; BASE_STALL=0.003
log(){ echo "$(date -u +%FT%TZ) night2: $*" >> $N/progress.log; echo "$*" >> $N/night2_state.txt; }
waitck(){ c=$N/ckpt_$(printf %06d $1).pt; while [ ! -f $c ] || { [ -f $N/.night2_t0 ] && [ ! $c -nt $N/.night2_t0 ]; }; do sleep 120; done; sleep 300; }   # a ckpt written after the last restart
mvlater(){ mkdir -p $N/$2; for c in $N/ckpt_*.pt; do i=$((10#$(basename $c .pt | sed "s/ckpt_//"))); [ $i -gt $1 ] && mv $c $N/$2/; done; true; }
stop_train(){ PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
  [ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
  kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
  tmux kill-session -t smpf_train 2>/dev/null || true; }
start_train(){ touch $N/.night2_t0; cp $1 $N/latest.pt; cp $2 $N/flags_smpf.env; rm -f $N/DONE $N/FAILED; tmux new-session -d -s smpf_train "bash $N/run.sh"
  sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
  tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"; }
J(){ python3 -c "import json,sys; d=json.load(open('$1')); print(eval(sys.argv[1]))" "$2"; }

# ---- (1) r6 verdict
waitck 35000
python3 $N/seg_report.py $N 35000 34500 > $N/night2_r6_35000.json
log "r6 window 34500-35000 (own segment): $(cut -c1-700 $N/night2_r6_35000.json)"
AC=$(J $N/night2_r6_35000.json "d['alt']['alt_clean']"); TC=$(J $N/night2_r6_35000.json "d['alt']['top1_clean_at_bad']")
SU=$(J $N/night2_r6_35000.json "d.get('success', 0)"); UP=$(J $N/night2_r6_35000.json "d.get('stairs_up_unsafe', 1)")
KEEP=$(python3 -c "print(int($AC - $TC >= 0.05 and $SU >= $BASE_SUCC - 0.05 and $UP <= 0.415))")
if [ "$KEEP" = 1 ]; then
  VF=$N/flags_r6_mind.env; S=35000; log "r6 verdict KEEP Part C MIND 0.10: alt clean $AC vs top1 $TC, success $SU, up unsafe $UP"
else
  grep -v "^ACP_PQ3_ALT" $N/flags_r6_mind.env > $N/flags_r7_noalt.env; echo "ACP_PQ3_ALT=0" >> $N/flags_r7_noalt.env
  VF=$N/flags_r7_noalt.env; S=34500
  log "r6 verdict ROLLBACK Part C (ALT=0, from ckpt_034500): alt clean $AC vs top1 $TC (need +0.05), success $SU (r5 $BASE_SUCC), up unsafe $UP (r5 $BASE_UPU)"
fi
CK=$N/ckpt_$(printf %06d $S).pt

# ---- (2) stair_land switch in the same restart
SL=0
if grep -q "^DONE" $B/tests_summary.txt && ! grep -qE "rc=[1-9]|identical=NO|FAIL" $B/tests_summary.txt && grep -q "STAIR_LAND_TABLE" $N/progress.log; then
  for f in pq3.py approach_terms.py zones.py; do cp $N/code/acp/$f $N/code/acp/$f.pre_sl; done
  if python3 $B/patch_stairland.py $N/code > $B/tlog/apply_live.log 2>&1 && \
     (cd $N/code && CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.stairland_test > $B/tlog/live_stairland_test.log 2>&1) && \
     (cd $N/code && env -u ACP_GOAL_FAM_W CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.pq3_test > $B/tlog/live_pq3_test.log 2>&1); then
    SL=1
  else
    for f in pq3.py approach_terms.py zones.py; do mv $N/code/acp/$f.pre_sl $N/code/acp/$f; done; rm -f $N/code/acp/stairland_*.py
    log "stair_land in-place apply/tests FAILED (tlog/apply_live.log, live_*_test.log): code restored, stair_land NOT switched on"
  fi
else
  log "stair_land NOT switched on: tests not all passed or no STAIR_LAND_TABLE in progress.log ($(tr '\n' ' ' < $B/tests_summary.txt | cut -c1-300))"
fi
if [ $SL = 1 ]; then
  cp $VF $N/flags_r8_sl.env; printf "# smpf r8 (2026-12-02, user-approved overnight step 4): stair-landing reward\nACP_PQ3_STAIR_LAND=1\nACP_PQ3_STAIR_LAND_IT0=$S\n" >> $N/flags_r8_sl.env
  RF=$N/flags_r8_sl.env
else
  RF=$VF
fi
if [ "$KEEP" = 1 ] && [ $SL = 0 ]; then log "no restart needed (Part C kept, stair_land not on)"; else
  stop_train; cp $N/flags_smpf.env $N/flags_smpf_r6.env; [ "$KEEP" = 1 ] || mvlater $S rb_r6; start_train $CK $RF
  log "restart from $(basename $CK) with $(basename $RF) (ALT $(grep -c '^ACP_PQ3_ALT=1' $RF), STAIR_LAND $SL)"
fi
[ $SL = 1 ] || exit 0

# ---- verify after 15 min
sleep 900
if grep -q Traceback $N/train.out || [ -f $N/FAILED ] || ! grep -q "ACP_PQ3_STAIR_LAND=1" $N/flags_used.txt; then
  stop_train; for f in pq3.py approach_terms.py zones.py; do mv $N/code/acp/$f.pre_sl $N/code/acp/$f; done; mvlater $S rb_slfail
  start_train $CK $VF; log "stair_land restart FAILED (traceback / FAILED / flag missing): code restored, restarted from $(basename $CK) with $(basename $VF)"; exit 3
fi
find $N/code -name "*.pre_sl" -delete
log "stair_land verified (no traceback, flags_used has STAIR_LAND=1, $(tail -1 $N/train.out | cut -c1-60)); .pre_sl deleted"

# ---- (3) judge stair_land at S+500, S+1000
nbad=0
for W in 500 1000; do
  E=$((S + W)); waitck $E
  python3 $N/seg_report.py $N $E $((E - 500)) > $N/night2_sl_$E.json
  log "stair_land window $((E - 500))-$E: $(cut -c1-700 $N/night2_sl_$E.json)"
  SU=$(J $N/night2_sl_$E.json "d.get('success', 0)"); INP=$(J $N/night2_sl_$E.json "d['clean'].get('inplace_rate', 0)")
  STL=$(J $N/night2_sl_$E.json "d['clean'].get('stall_rate', 0)")
  [ "$(python3 -c "print(int($SU < $BASE_SUCC - 0.05))")" = 1 ] && nbad=$((nbad + 1))
  DBL=$(python3 -c "print(int($INP >= 2 * $BASE_INP or $STL >= max(2 * $BASE_STALL, 0.01)))")
  if [ $nbad -ge 2 ] || [ "$DBL" = 1 ]; then
    stop_train; mvlater $S rb_sl; start_train $CK $VF
    log "stair_land ROLLBACK at $E (success $SU, in-place $INP, stall $STL; base $BASE_SUCC / $BASE_INP / $BASE_STALL): restarted from $(basename $CK) with $(basename $VF); later ckpts moved to rb_sl/"
    exit 4
  fi
done
log "stair_land kept after 1,000 its (no rollback trigger). Agent to read night2_sl_*.json."
