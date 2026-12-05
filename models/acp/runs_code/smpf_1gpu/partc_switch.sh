#!/bin/bash
# smpf step 3 (Part C, ACP_PQ3_ALT=1; coordinator plan 2026-12-02): once r4 (started at S1, from the "r4 switch:" line) has its first
# 500-it window report, wait 5 min for the night_plan verdict, stop night_plan, test Part C on a /tmp copy (partc_build/run_tests.sh),
# apply it IN PLACE to code/ (one code folder), restart from the newest ckpt with the step-1 flags (r4, or r3 if night_plan rolled r4 back)
# + ACP_PQ3_ALT=1, verify (no traceback, flags_used has ALT=1), then delete the .pre_partc backups. Any failure: log and leave r4 running.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; P=$N/partc_build; PY=$HOME/acp_env/bin/python
log() { echo "$(date -u +%FT%TZ) partc: $*" >> $N/progress.log; }
until grep -q "r4 switch:.*restart from ckpt_" $N/progress.log; do sleep 60; done
S1=$((10#$(grep "r4 switch:.*restart from ckpt_" $N/progress.log | tail -1 | sed "s/.*restart from ckpt_\([0-9]*\).*/\1/")))
W=$((S1 + 500)); log "waiting for the r4 window report at $W"
until grep -q "\"it\": $W," $N/ckpt_reports.jsonl; do sleep 60; done
sleep 300
BASE=$N/flags_r4.env; python3 -c "import json,sys; sys.exit(0 if json.load(open('$N/night_state.json')).get('rolled1') else 1)" 2>/dev/null && BASE=$N/flags_smpf_r3.env
tmux kill-session -t smpf_night 2>/dev/null
log "r4 window $W reported; base flags $(basename $BASE); running partc_build/run_tests.sh on a /tmp copy of code/"
bash $P/run_tests.sh $N/code > $P/run_tests_live.out 2>&1
S=$P/tests_summary.txt; ok=1
for t in "patch_dry rc=0" "patch rc=0" "patch_rerun rc=0" "pq3_alt_test rc=0" "pq3_test rc=0" "smpf_test rc=0" "pad_routes_test rc=0 25 / 25" "identical=yes" "alt_smoke rc=0" "pq3_sim_smoke(off) rc=0" "pq3_sim_smoke(alt) rc=0"; do grep -qF "$t" $S || { ok=0; log "test missing / failed: $t"; }; done
[ $ok = 1 ] || { log "Part C NOT applied (tests); r4 keeps running"; exit 1; }
python3 $P/patch_partc.py $N/code > $P/apply_live.log 2>&1 || { log "patch apply FAILED (apply_live.log); r4 keeps running"; exit 1; }
cd $N/code; for t in pq3_alt_test pq3_test smpf_test pad_routes_test; do r=$(env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$N/code CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.$t 2>&1 | tail -1); log "in place $t: $r"; done
cp $BASE $N/flags_r5_alt.env; printf "# smpf step 3 (2026-12-02, coordinator plan): Part C alternative contact point at bad spots\nACP_PQ3_ALT=1\n" >> $N/flags_r5_alt.env
PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true)
[ -n "$PID" ] && { kill -TERM $PID; for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 2; done; }
kill -0 ${PID:-999999} 2>/dev/null && { log "train PID $PID still alive; abort"; exit 2; }
tmux kill-session -t smpf_train 2>/dev/null
CK=$(ls $N/ckpt_*.pt | sort | tail -1); cp $CK $N/latest.pt; cp $N/flags_r5_alt.env $N/flags_smpf.env; rm -f $N/DONE $N/FAILED
log "step 3 switch: ACP_PQ3_ALT=1 on $(basename $BASE), Part C applied in place, restart from $(basename $CK)"
tmux new-session -d -s smpf_train "bash $N/run.sh"
sleep 5; tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
sleep 5; tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
sleep 900
if tail -300 $N/train.out | grep -q Traceback || [ -f $N/FAILED ]; then log "step 3 run shows a Traceback / FAILED: restoring .pre_partc files and the step-1 flags, restart from the newest ckpt"
  PID=$(pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " || true); [ -n "$PID" ] && kill -TERM $PID; sleep 60
  for f in $(find $N/code -name "*.pre_partc"); do mv $f ${f%.pre_partc}; done; cp $BASE $N/flags_smpf.env
  CK=$(ls $N/ckpt_*.pt | sort | tail -1); cp $CK $N/latest.pt; rm -f $N/DONE $N/FAILED; tmux kill-session -t smpf_train 2>/dev/null
  tmux new-session -d -s smpf_train "bash $N/run.sh"; log "rolled back Part C (code restored, $(basename $BASE)) from $(basename $CK)"; exit 3; fi
grep -q "ACP_PQ3_ALT=1" $N/flags_used.txt && find $N/code -name "*.pre_partc" -delete && log "step 3 verified (no traceback, flags_used has ALT=1, $(tail -1 $N/train.out | cut -c1-40)); .pre_partc backups deleted"
