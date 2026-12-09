#!/usr/bin/env bash
# S4ft_R36750 chain on node acp (coordinator 05:35 PT, user: fine-tune S4 for pair R 36,750 on the idle GPU node). setsid, no tmux.
# collect shards tiles + nist here (acpc runs the wedges shard, started from the desktop) -> fine-tune S4 (wait for acpc up to 30 min after
# start, then go without it) -> package (post_pkg_s6.sh) -> A1 parity on node (x2p_eval, same deploy core md5 as the worktree) ->
# robot-mode NIST 150 gate fixed / vary / padall in parallel (gate_split.sh, GPU) -> markers. Progress every minute in status_fb.txt.
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; K6=$K/s6; R=$T/students/student_S; NP=$T/eval/pair_slab19R_8gpu_036750
N=S4ft_R36750; OUT=$R/$N; PKG=$R/pkg_${N}; X=$HOME/x2p_eval; NV=$X/eval/out/nist_v4_app_20261206
st() { echo "$(date -u +%F_%T) $*" >> $R/status_fb.txt; }
t0=$(date +%s)
prog() {  # one line: courses per shard, fine-tune epoch, gate trials
  local s="" sh n tot
  for sh in tiles nist wedges; do tot=$(grep -om1 "^[0-9]* courses" $R/data_fb_$sh.log 2>/dev/null | cut -d' ' -f1); n=$(grep -o "^\[[0-9]*/" $R/data_fb_$sh.log 2>/dev/null | tail -1 | tr -d '[/'); s="$s $sh ${n:-0}/${tot:-?}$( [ -f $R/data_fb_$sh.DONE ] && echo ' DONE')"; done
  local ep=$(grep -oE "^epoch +[0-9]+" $R/$N.train.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
  local g=""; for v in fixed vary padall; do g="$g $v $(grep -h '^trial' $NV/${N}_$v/part_*.log 2>/dev/null | wc -l)/50"; done
  st "PROGRESS ($(( ($(date +%s) - t0) / 60 )) min): collect$s | fine-tune epoch ${ep:-0}/20 | gate$g"
}
( while sleep 60; do prog; [ -f $R/$N.CHAIN_END ] && break; done ) &
st "chain start: shards tiles + nist on node acp, wedges on acpc"
setsid bash $K6/fb_collect.sh tiles 10 gpu & p1=$!
setsid bash $K6/fb_collect.sh nist 13 gpu & p2=$!
wait $p1 $p2
until [ -f $R/data_fb_wedges.DONE ] || [ $(( $(date +%s) - t0 )) -gt 1800 ]; do sleep 30; done
SETS=""; for sh in tiles nist wedges; do [ -f $R/data_fb_$sh.DONE ] && SETS="$SETS $R/data_fb_$sh/data" || st "shard $sh not done: left out"; done
cd $K/repo; PY=$HOME/acp_env/bin/python
D=($SETS $R/data_s6r/data $R/data_s5p/data $R/data_s4d/data $R/data_s4n/data $R/data_s3d/data $R/data_s3n/data)
mkdir -p $OUT; st "fine-tune $N from S4/last_state.pt: lr 1e-4, 20 epochs, max 20 GB, ${#D[@]} sets"
nice -n 5 $PY models/acp_depth/train_fine.py --data "${D[@]}" --out $OUT --epochs 20 --lr 1e-4 --init $R/S4/last_state.pt --max-gb 20 \
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4 --cam-dr 1,1.5,1 --cam-window=-2.0,0.0,3,2 \
  --track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample bilinear --stair-oversample 3 --select edge > $R/$N.train.log 2>&1 \
  || { st "FAILED fine-tune: $(tail -2 $R/$N.train.log | cut -c1-200)"; touch $R/$N.FAILED $R/$N.CHAIN_END; exit 1; }
st "$N trained: $(tr -d '\n ' < $OUT/best.json | cut -c1-220)"; touch $OUT/TRAINED
mkdir -p $R/pkgsrc_$N && cp $OUT/student.pt $R/pkgsrc_$N/student_last.pt && cp $OUT/last_state.pt $OUT/best.json $OUT/last.json $R/pkgsrc_$N/
bash $K6/post_pkg_s6.sh $R/pkgsrc_$N $NP $PKG > $R/pkg_$N.log 2>&1; st "package: $(grep -h 'PARITY\|PASS\|FAIL' $PKG/checks.txt | tr '\n' ' ' | cut -c1-250)"
# gate (GPU) and A1 (CPU) in parallel
GP=""; for v in fixed vary padall; do PYG=$HOME/acpd_cpu/bin/python setsid bash $K6/gate_split.sh $X $N $OUT/student.pt $NP $v gpu > /dev/null 2>&1 & GP="$GP $!"; done
mkdir -p $X/models/acp_depth/kit_S && cp $K6/../a1_parity_v4.py $X/models/acp_depth/kit_S/ 2>/dev/null
( cd $X && . $NV/tools/env.sh && cd $X && ACP_HANDOVER_DIR=$PKG/pair ACPD_STUDENT=$PKG/student.pt ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
  timeout 1800 nice -n 5 $HOME/acpd_cpu/bin/python models/acp_depth/kit_S/a1_parity_v4.py 20 ) > $PKG/a1_parity_v4.txt 2>&1
echo "== deploy core parity (A1, ours_v4, node acp x2p_eval)" >> $PKG/checks.txt; grep -v Warning $PKG/a1_parity_v4.txt | tail -3 >> $PKG/checks.txt
st "A1: $(grep -v Warning $PKG/a1_parity_v4.txt | tail -2 | tr '\n' ' ' | cut -c1-220)"; touch $PKG/A1_DONE
wait $GP
for v in fixed vary padall; do st "gate $v: $(cat $NV/${N}_$v/DONE $NV/${N}_$v/FAILED 2>/dev/null)"; done
prog; touch $R/$N.GATE_DONE $R/$N.CHAIN_END; st "CHAIN DONE"
