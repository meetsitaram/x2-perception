#!/bin/bash
# smpf r9 watcher (2026-12-02, user decision: loosened fine-tune limits from ckpt_034500), tmux smpf_r9w. "r9w:" lines in progress.log.
# Windows on the own restart segment (seg_report.py): 34,500-35,000 and 35,000-35,500 vs r5 window 34,000-34,500 (success 0.508,
# mean fall over the 7 families 0.373, in-place 0.072, stall 0.003). Rollback (restart from ckpt_034500 with flags_r7_noalt.env = the
# previous FT limits, ALT off; r9 ckpts moved to rb_r9/) if success < 0.458 in both windows, mean fall > 0.423 in both or > 0.453 in one,
# in-place >= 0.144 or stall >= 0.01 in either.
# (2026-12-02 coordinator: the stair_land auto-switch below is DISABLED by the exit 0 after the windows; user's word only.)
# After two windows without rollback: stair_land step (separate restart from the newest ckpt, flags_r9_ft.env + ACP_PQ3_STAIR_LAND=1),
# same gates as night2.sh (tests passed + STAIR_LAND_TABLE line), judged at +500 / +1,000 vs the r9 second window.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; B=$N/stairland_build; PY=$HOME/acp_env/bin/python
log(){ echo "$(date -u +%FT%TZ) r9w: $*" >> $N/progress.log; }
waitck(){ c=$N/ckpt_$(printf %06d $1).pt; while [ ! -f $c ] || [ ! $c -nt $N/.r9_t0 ]; do sleep 120; done; sleep 300; }
mvlater(){ mkdir -p $N/$2; for c in $N/ckpt_*.pt; do i=$((10#$(basename $c .pt | sed "s/ckpt_//"))); [ $i -gt $1 ] && mv $c $N/$2/; done; true; }
stop_train(){ PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
  [ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
  kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
  tmux kill-session -t smpf_train 2>/dev/null || true; }
start_train(){ touch $N/.r9_t0; cp $1 $N/latest.pt; cp $2 $N/flags_smpf.env; rm -f $N/DONE $N/FAILED; tmux new-session -d -s smpf_train "bash $N/run.sh"
  sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
  tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"; }
J(){ python3 -c "import json,sys; d=json.load(open('$1')); print(eval(sys.argv[1]))" "$2"; }
FALL="sum(d['clean'][k]['fall'] for k in d['clean'] if k.startswith('fam_'))/7"
judge(){ # $1 json, $2 base success, $3 base fall, $4 base inplace, $5 base stall -> sets SU FA INP STL BADS BADF HARD
  SU=$(J $1 "d.get('success', 0)"); FA=$(J $1 "round($FALL, 4)"); INP=$(J $1 "d['clean'].get('inplace_rate', 0)"); STL=$(J $1 "d['clean'].get('stall_rate', 0)")
  BADS=$(python3 -c "print(int($SU < $2 - 0.05))"); BADF=$(python3 -c "print(int($FA > $3 + 0.05))")
  HARD=$(python3 -c "print(int($FA > $3 + 0.08 or $INP >= 2 * $4 or $STL >= max(2 * $5, 0.01)))"); }
[ -f $N/.r9_t0 ] || touch -d "$(stat -c %y $N/r9_start_ckpt.txt)" $N/.r9_t0
grep -v "^ACP_PQ3_ALT" $N/flags_r6_mind.env > $N/flags_r7_noalt.env; echo "ACP_PQ3_ALT=0" >> $N/flags_r7_noalt.env
S=34500; CK=$N/ckpt_034500.pt; nS=0; nF=0
for E in 35000 35500; do
  waitck $E; python3 $N/seg_report.py $N $E $((E - 500)) > $N/r9_win_$E.json
  log "window $((E - 500))-$E: $(cut -c1-900 $N/r9_win_$E.json)"
  judge $N/r9_win_$E.json 0.508 0.373 0.072 0.003; nS=$((nS + BADS)); nF=$((nF + BADF))
  log "window $E: success $SU (r5 0.508), mean fall $FA (r5 0.373), in-place $INP (0.072), stall $STL (0.003)"
  if [ $nS -ge 2 ] || [ $nF -ge 2 ] || [ "$HARD" = 1 ]; then
    stop_train; mvlater $S rb_r9; start_train $CK $N/flags_r7_noalt.env
    log "ROLLBACK r9 at $E -> ckpt_034500 with flags_r7_noalt.env (previous FT limits, ALT off); r9 ckpts in rb_r9/"; exit 4
  fi
done
log "r9 kept after two windows; stair_land auto-switch DISABLED (coordinator 2026-12-02: on the user's word only)"
exit 0
B2S=$SU; B2F=$FA; B2I=$INP; B2T=$STL
# ---- stair_land step
if ! { grep -q "^DONE" $B/tests_summary.txt && ! grep -qE "rc=[1-9]|identical=NO|FAIL" $B/tests_summary.txt && grep -q "STAIR_LAND_TABLE" $N/progress.log; }; then
  log "stair_land NOT switched on: tests not all passed or no STAIR_LAND_TABLE"; exit 0; fi
for f in pq3.py approach_terms.py zones.py; do cp $N/code/acp/$f $N/code/acp/$f.pre_sl; done
if ! { python3 $B/patch_stairland.py $N/code > $B/tlog/apply_live.log 2>&1 && (cd $N/code && CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.stairland_test > $B/tlog/live_stairland_test.log 2>&1) && \
       (cd $N/code && env -u ACP_GOAL_FAM_W CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m acp.pq3_test > $B/tlog/live_pq3_test.log 2>&1); }; then
  for f in pq3.py approach_terms.py zones.py; do mv $N/code/acp/$f.pre_sl $N/code/acp/$f; done; rm -f $N/code/acp/stairland_*.py
  log "stair_land in-place apply/tests FAILED: code restored, not switched on"; exit 0; fi
S=$(ls $N/ckpt_*.pt | sort | tail -1 | sed 's/.*ckpt_0*//; s/.pt//'); CK=$N/ckpt_$(printf %06d $S).pt
cp $N/flags_r9_ft.env $N/flags_r10_sl.env; printf "# smpf r10 (2026-12-02, user-approved overnight step 4, after r9's two windows): stair-landing reward\nACP_PQ3_STAIR_LAND=1\nACP_PQ3_STAIR_LAND_IT0=$S\n" >> $N/flags_r10_sl.env
stop_train; cp $N/flags_smpf.env $N/flags_smpf_r9.env; start_train $CK $N/flags_r10_sl.env
log "stair_land switch (r10): restart from $(basename $CK) with flags_r10_sl.env (ramp 250 its from $S)"
sleep 900
if grep -q Traceback $N/train.out || [ -f $N/FAILED ] || ! grep -q "ACP_PQ3_STAIR_LAND=1" $N/flags_used.txt; then
  stop_train; for f in pq3.py approach_terms.py zones.py; do mv $N/code/acp/$f.pre_sl $N/code/acp/$f; done; mvlater $S rb_slfail
  start_train $CK $N/flags_r9_ft.env; log "stair_land restart FAILED: code restored, restarted from $(basename $CK) with flags_r9_ft.env"; exit 3; fi
find $N/code -name "*.pre_sl" -delete; log "stair_land verified (no traceback, flags_used has STAIR_LAND=1); .pre_sl deleted"
nS=0
for W in 500 1000; do
  E=$((S + W)); waitck $E; python3 $N/seg_report.py $N $E $((E - 500)) > $N/r10_win_$E.json
  log "stair_land window $((E - 500))-$E: $(cut -c1-900 $N/r10_win_$E.json)"
  judge $N/r10_win_$E.json $B2S $B2F $B2I $B2T; nS=$((nS + BADS))
  log "stair_land window $E: success $SU (r9 $B2S), mean fall $FA ($B2F), in-place $INP ($B2I), stall $STL ($B2T)"
  INPD=$(python3 -c "print(int($INP >= 2 * $B2I or $STL >= max(2 * $B2T, 0.01)))")
  if [ $nS -ge 2 ] || [ "$INPD" = 1 ]; then
    stop_train; mvlater $S rb_sl; start_train $CK $N/flags_r9_ft.env
    log "stair_land ROLLBACK at $E -> $(basename $CK) with flags_r9_ft.env; ckpts in rb_sl/"; exit 4; fi
done
log "stair_land kept after 1,000 its"
