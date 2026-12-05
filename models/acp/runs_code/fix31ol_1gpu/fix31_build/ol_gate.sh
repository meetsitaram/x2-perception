#!/bin/bash
# fix31ol gate (2026-12-03): waits for the fix31ol tests; if ALL green: stops fix31_1gpu cleanly (watcher and export tmux, TERM to the
# trainer's own PID - never pkill -f), refreshes and verifies the checkpoint backup (backups/fix31_1gpu_20261203, SHA256SUMS), then
# launches fix31ol_1gpu from ckpt_031000 (launch_ol.sh). A failed test: logs it, stops nothing, launches nothing.
T=/mnt/filesystem-g4/tracks/acp; O=$T/runs/fix31_1gpu; N=$T/runs/fix31ol_1gpu; FB=$O/fix31_build; S=$FB/tests_summary_flags_fix31_ring_ol.txt
log(){ echo "$(date -u +%FT%TZ) olgate: $*" | tee -a $O/progress.log >> $N/progress.log; }
for i in $(seq 1 1080); do [ -f $FB/DONE_flags_fix31_ring_ol ] && break; sleep 10; done
[ -f $FB/DONE_flags_fix31_ring_ol ] || { log "tests not done after 3 h: no restart"; echo TIMEOUT > $FB/OLGATE_RESULT; exit 3; }
if grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_ring=NO|FAIL" $S > /dev/null; then
  log "a test FAILED ($S): fix31_1gpu keeps running, no restart"; echo TESTS_FAILED > $FB/OLGATE_RESULT; exit 3; fi
log "fix31ol tests all green; stopping fix31_1gpu (watcher, export, trainer)"
tmux kill-session -t fix31_watch 2>/dev/null
for i in $(seq 1 120); do pgrep -u $(id -u) -f "export_pair.sh $O " > /dev/null || break; sleep 10; done
tmux kill-session -t fix31_export 2>/dev/null
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $O " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { log "trainer PID $PID still alive after TERM: abort, nothing launched"; echo STOP_FAILED > $FB/OLGATE_RESULT; exit 2; }
tmux kill-session -t fix31_train 2>/dev/null
log "fix31_1gpu stopped (trainer PID $PID, last ckpt $(ls $O/ckpt_*.pt | sort | tail -1 | xargs basename)); refreshing backup"
rm -f $T/backups/fix31_1gpu_20261203/DONE $T/backups/fix31_1gpu_20261203/FAILED
cp $O/latest.pt $T/backups/fix31_1gpu_20261203/ckpt/latest.pt
bash $FB/backup_fix31.sh
[ -f $T/backups/fix31_1gpu_20261203/DONE ] || { log "backup verify FAILED: nothing launched"; echo BACKUP_FAILED > $FB/OLGATE_RESULT; exit 4; }
log "backup $(cat $T/backups/fix31_1gpu_20261203/DONE) (backups/fix31_1gpu_20261203/SHA256SUMS)"
touch $O/STOPPED_FOR_FIX31OL
sleep 20
bash $N/launch_ol.sh >> $N/progress.log 2>&1; rc=$?
log "launch_ol rc=$rc"; echo "LAUNCH rc=$rc" > $FB/OLGATE_RESULT
