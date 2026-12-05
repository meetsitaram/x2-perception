#!/usr/bin/env bash
# Waist round 3 (2026-11-29): fine_y3 = fine_y1 continued on the cut old sets + y1, y1d, y2d + y3d (DAgger on the robot's pair),
# 200 epochs at lr 3e-4; scored as the others (best and last epoch). Waits for data_y3d. Log: runs/run_delay_dr_y3.log
set -uo pipefail
cd "$(dirname "$0")/../.."
R=models/acp_depth/runs; PY_GPU="$HOME/miniconda3/envs/g1_train/bin/python"
log() { echo "$(date +%F_%T) $*"; }
until grep -q "^DONE" $R/data_y3d.log 2>/dev/null; do systemctl --user is-active -q acpd-dr-y3c || { grep -q "^DONE" $R/data_y3d.log || { log "FAILED: collection stopped"; exit 1; }; }; sleep 60; done
log "data_y3d: $(grep '^DONE' $R/data_y3d.log)"
out=$R/fine_y3; mkdir -p $out
systemd-run --user --scope -q -p MemoryMax=28G -p MemorySwapMax=0 "$PY_GPU" models/acp_depth/train_fine.py --data $R/data_w2t/data $R/data_w2d/data $R/data_w3d/data $R/data_x1/data $R/data_x1d/data $R/data_x2d/data \
  $R/data_y1/data $R/data_y1d/data $R/data_y2d/data $R/data_y3d/data --out $out --epochs 200 --lr 3e-4 --init $R/fine_y1/best_state.pt \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 > $out.train.log 2>&1 || { log "FAILED: train"; exit 1; }
log "trained: $(tail -1 $out.train.log | cut -c1-200); last $(cat $out/last.json | tr -d '\n' | cut -c1-200)"
mkdir -p ${out}_last; cp $out/student_last.pt ${out}_last/student.pt; cp $out/last_state.pt ${out}_last/best_state.pt
bash models/acp_depth/score_delay_dr.sh $out waist & bash models/acp_depth/score_delay_dr.sh ${out}_last waist & wait
log "$("$HOME/Projects/gwbc-x2/.venv/bin/python" models/acp_depth/score_delay_dr_table.py $out ${out}_last)"
log DONE
