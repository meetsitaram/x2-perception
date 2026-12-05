#!/bin/bash
# M_main_1gpu switch (2026-12-04): wait for the preflight (label cache under the new cfg name), wait for a fresh latest.pt of the main
# run (no save on TERM), stop T_anchor_1gpu cleanly, launch M_main_1gpu. Log switch.log; marker SWITCH_DONE / SWITCH_FAILED.
# If the launcher refuses, T_anchor_1gpu is resumed with its own run.sh so the GPU does not idle.
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/m_main_1gpu; S=$B/runs/T_anchor_1gpu; export HOME=/var/tmp/acp2home
L=$D/switch.log; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
rm -f $D/SWITCH_DONE $D/SWITCH_FAILED
for i in $(seq 1 360); do { [ -f $D/PRE_DONE ] || [ -f $D/PRE_FAILED ]; } && break; sleep 10; done
[ -f $D/PRE_DONE ] && grep -q "PREFLIGHT DONE" $D/preflight.out && [ -f $D/cfg/labels_ft_s3_df_v5zb_app_rs.json.pt ] || { say "preflight failed or timed out: no switch"; touch $D/SWITCH_FAILED; exit 1; }
say "preflight ok: $(grep LABEL $D/preflight.out | cut -c1-200)"
M0=$(stat -c %Y $S/latest.pt)
for i in $(seq 1 150); do [ "$(stat -c %Y $S/latest.pt)" != "$M0" ] && break; sleep 10; done
sleep 20   # let the save finish
PID=$(ps -eo pid,cmd | grep -E "python -m [a]cp\.train" | grep "T_anchor_1gpu" | awk '{print $1}')
[ -n "$PID" ] || { say "no T_anchor trainer found: no switch"; touch $D/SWITCH_FAILED; exit 1; }
say "latest.pt saved $(date -u -d @$(stat -c %Y $S/latest.pt) +%T); last line: $(tail -1 $S/train.out | cut -c1-60)"
echo "$(date -u +%FT%TZ) STOP T_anchor_1gpu (user 2026-12-04: add the apparatus tiles and the ramp-standing routes to the main run now, on acp2): the run continues as runs/M_main_1gpu from this folder's latest.pt; TERM to acp.train, checkpoints and folder kept" >> $S/progress.log
kill -TERM $PID
for i in $(seq 1 60); do ps -eo cmd | grep -E "python -m [a]cp\.train" | grep -q "T_anchor_1gpu" || break; sleep 2; done
ps -eo cmd | grep -E "python -m [a]cp\.train" | grep -q "T_anchor_1gpu" && { say "trainer alive 120 s after TERM: KILL"; kill -KILL $PID; sleep 5; }
for i in $(seq 1 30); do tail -3 $S/progress.log | grep -q "train exit" && break; sleep 2; done
tmux kill-session -t T_anchor_gs100 2>/dev/null; tmux kill-session -t T_anchor_gait100 2>/dev/null
for i in $(seq 1 30); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 2; done
say "T_anchor stopped: $(tail -1 $S/progress.log | cut -c1-80); newest $(ls $S/ckpt_0*.pt | tail -1 | sed 's#.*/##'); GPU apps $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
bash $D/launch_M_main_1gpu.sh >> $L 2>&1; rc=$?
if [ $rc != 0 ]; then
  say "launcher rc=$rc: resuming T_anchor_1gpu with its own run.sh"
  tmux new-session -d -s T_anchor_train "HOME=$HOME bash $S/run.sh"; touch $D/SWITCH_FAILED; exit 1
fi
say "launcher rc=0"; touch $D/SWITCH_DONE
