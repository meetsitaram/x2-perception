#!/usr/bin/env bash
# S4 fine-tune (fallback, node acp GPU): warm start S4/last_state.pt, lr 1e-4, 20 epochs x 400 steps, S4's train flags; data = the
# fallback shards + the newest DAgger sets (s4d, s4n, s5p, partial s6r with R 36,750) + a capped share of the older sets (--max-gb 20).
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo; PY=$HOME/acp_env/bin/python
D=($R/data_fb_tiles/data $R/data_fb_wedges/data $R/data_fb_nist/data $R/data_s6r/data $R/data_s5p/data $R/data_s4d/data $R/data_s4n/data $R/data_s3d/data $R/data_s3n/data)
for d in "${D[@]}"; do [ -d $d ] || { echo "missing $d" >> $R/status_fb.txt; exit 1; }; done
mkdir -p $R/S4ft; echo "$(date -u +%F_%T) fine-tune S4 -> S4ft on ${#D[@]} sets" >> $R/status_fb.txt
nice -n 5 $PY models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S4ft --epochs 20 --lr 1e-4 --init $R/S4/last_state.pt --max-gb 20 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S4ft.train.log 2>&1 \
  && { touch $R/S4ft/TRAINED; echo "$(date -u +%F_%T) S4ft trained: $(tr -d '\n ' < $R/S4ft/best.json | cut -c1-200)" >> $R/status_fb.txt; } \
  || echo "$(date -u +%F_%T) S4ft FAILED: $(tail -2 $R/S4ft.train.log | cut -c1-200)" >> $R/status_fb.txt
