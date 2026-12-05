#!/usr/bin/env bash
# 2026-12-05 05:05 UTC: when data_e3 is done, stop the round driver before C_f trains, so C_f trains with TRACK_W=4 (diagnosis: the
# tracker scan costs most of the apparatus gap); restart the driver as run_rounds_v2.sh (finished rounds and data are skipped).
R=/mnt/filesystem-g4/tracks/acp/runs/student_Cd_1gpu; K=/mnt/filesystem-g4/tracks/acp/students/kit_C
until grep -q "data_e3: DONE" $R/status.txt; do sleep 5; done
tmux kill-session -t studRounds; sleep 2; pkill -f "train_fine.py .*--out $R/C_f" ; sleep 5
rm -rf $R/C_f $R/C_f.train.log
printf "%s\n" "# 2026-12-05 05:05 UTC: C_d apparatus fixed: planner-only student 44/50, tracker-only student 40/50 -> tracker scan loss 4x" "export TRACK_W=4" > $R/round_C_f.env
echo "$(date -u +%F_%T) rounds: driver stopped after data_e3 to train C_f with TRACK_W=4; restarting as run_rounds_v2.sh" >> $R/status.txt
tmux new -d -s studRounds "bash $K/run_rounds_v2.sh >> $R/rounds.out 2>&1"
