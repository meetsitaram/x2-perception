#!/bin/bash
# fix31ol go-gate (2026-12-03, user: "restart the training run from 31k with the overlift fixes only"). tmux ol_go. Waits for the fix31ol tests
# (DONE_flags_fix31_ring_ol) and the 600-step hash (DONE_hash600); requires: every summary line green except the 60-step differs line, which
# needs the 600-step hash to differ; both overlift sim smokes ALL PASS with paid swings > 0. Then: stop fix31_1gpu cleanly (watcher tmux, then
# TERM to the trainer's own PID, never pkill -f; then its export tmux), back up its new checkpoints + latest.pt (overwrite latest only),
# verify sha256 against the source, and run launch_ol.sh. Any red -> GO_REFUSED + progress.log line, fix31_1gpu keeps running.
B=/mnt/filesystem-g4/tracks/acp; O=$B/runs/fix31_1gpu; N=$B/runs/fix31ol_1gpu; FB=$O/fix31_build; S=$FB/tests_summary_flags_fix31_ring_ol.txt
TL=$FB/tlog_flags_fix31_ring_ol; D=$B/backups/fix31_1gpu_20261203
log(){ echo "$(date -u +%FT%TZ) olgo: $*" >> $N/progress.log; }
refuse(){ log "REFUSED: $*"; echo "$*" > $N/GO_REFUSED; exit 3; }
rm -f $N/GO_REFUSED
while [ ! -f $FB/DONE_flags_fix31_ring_ol ] || [ ! -f $FB/DONE_hash600 ]; do sleep 60; done
grep -q "^DONE" $S || refuse "tests summary has no DONE line"
grep -E "rc=[1-9]|match=NO|identical=NO|FAIL" $S && refuse "a test line is red ($S)"
grep -q "differs_from_ring=yes" $FB/hash600_summary.txt || refuse "600-step on-flags hash equals the ring hash: overlift not reaching the reward ($FB/hash600_summary.txt)"
for f in $TL/ol_smoke_31000.log $TL/ol_smoke_newest.log; do
  grep -q "^ALL PASS" $f || refuse "$(basename $f) not ALL PASS"
  P=$(grep "^SUMMARY" $f | python3 -c "import json,sys; print(json.loads(sys.stdin.read()[8:])['paid'])" 2>/dev/null)
  [ "${P:-0}" -gt 0 ] || refuse "$(basename $f): no paid swings"
done
log "tests green ($(grep -c . $S) summary lines; $(cat $FB/hash600_summary.txt)); stopping fix31_1gpu"
tmux kill-session -t fix31_watch 2>/dev/null
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $O " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 90); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && refuse "fix31 trainer PID $PID still alive after TERM"
sleep 20; tmux kill-session -t fix31_train 2>/dev/null; tmux kill-session -t fix31_export 2>/dev/null
echo "$(date -u +%FT%TZ) stopped by olgo (user 2026-12-03: restart from 31,000 with the overlift penalty)" > $O/STOPPED_FOR_OL
log "fix31_1gpu stopped (trainer PID $PID); newest $(ls $O/ckpt_*.pt | sort | tail -1 | xargs basename)"
mkdir -p $D/ckpt
for c in $O/ckpt_*.pt; do cp -n --preserve=timestamps $c $D/ckpt/; done
cp --preserve=timestamps $O/latest.pt $D/ckpt/latest.pt
cp --preserve=timestamps $O/flags_*.env $O/flags_used.txt $O/approach_state.json $O/zone_state.json $O/progress.log $D/ 2>/dev/null
( cd $D/ckpt && sha256sum *.pt > ../SHA256SUMS )
( cd $O && sha256sum ckpt_*.pt latest.pt ) > $D/SOURCE_SHA256SUMS
if diff <(sort -k2 $D/SHA256SUMS) <(sort -k2 $D/SOURCE_SHA256SUMS) > $D/verify.diff; then rm -f $D/FAILED; echo "VERIFIED $(ls $D/ckpt | wc -l) files $(date -u +%FT%TZ)" > $D/DONE
else refuse "backup verify mismatch ($D/verify.diff); fix31 is stopped, nothing launched"; fi
log "backup verified: $(cat $D/DONE)"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && refuse "GPU still busy after the stop"
bash $N/launch_ol.sh >> $N/progress.log 2>&1 || refuse "launch_ol.sh refused (progress.log)"
log "launched"
