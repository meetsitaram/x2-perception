#!/usr/bin/env bash
# S4b (2026-12-07 ~10:45 UTC, coordinator: if S3 itself raised the toe share, round 4 must not build on S3): train from S2/last_state.pt
# on all data of rounds 1-4 (same flags as every round), pair 36,000 recorded. Started at once because acp2 was idle (no-idle rule);
# the S3 x 35,750 check decides whether S4b or S4 goes on. Yields on $R/YIELD_ACP2 (epoch end, state saved).
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PYG="env PYTHONPATH=/var/tmp/acp2home/evalpkgs /var/tmp/acp2home/acp_env/bin/python"
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status_node4b.txt; }
set -a; source $K/flags_S_node.env; set +a
[ -f $R/YIELD_ACP2 ] && { st "YIELD_ACP2 present: S4b not started"; touch $R/S4b.YIELDED; exit 0; }
O=$T/runs; D=($O/student_C_1gpu/data_r1/data $O/student_C_1gpu/data_d1/data $O/student_C_1gpu/data_d2/data $O/student_Cd_1gpu/data_e1/data
   $O/student_Cd_1gpu/data_e2/data $O/student_Cd_1gpu/data_e3/data)
for x in $R/data_s1r $(ls -d $R/data_s[0-9]*[dn] 2>/dev/null | sort -V); do [ -d $x/data ] && [ "$(ls $x/data | head -1)" ] && D+=($x/data); done
mkdir -p $R/S4b; st "train S4b from S2/last_state.pt on ${#D[@]} sets: ${D[*]}"
YIELD_FILE=$R/YIELD_ACP2 $PYG models/acp_depth/train_fine.py --data "${D[@]}" --out $R/S4b --epochs 100 --lr 3e-4 --init $R/S2/last_state.pt --max-gb 80 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/S4b.train.log 2>&1 \
  || { st "FAILED: $(tail -3 $R/S4b.train.log | cut -c1-200)"; echo failed > $R/S4b.FAILED; exit 1; }
echo 36000 > $R/S4b/pair_it.txt
[ -f $R/S4b/YIELDED ] && { st "yielded during training"; touch $R/S4b.YIELDED; exit 0; }
st "S4b trained: $(tr -d '\n ' < $R/S4b/best.json | cut -c1-240)"; touch $R/S4b/TRAINED
