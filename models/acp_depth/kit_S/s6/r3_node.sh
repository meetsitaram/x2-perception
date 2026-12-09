#!/usr/bin/env bash
# S4 + pair slab19R3_8gpu 37,750 on node acp (coordinator 2026-12-08 07:45 PT; copy of r2_node.sh, vary fully on the node to keep the desktop light): (1) full hand-over -> obs_full/obs_check.npz with
# dev/slab19R/export_code + the R3 run's flags (as the R 36,750 obs_full/run.sh); (2) gate fixed + vary (10 x 5 each) on
# the GPU, in parallel; (3) package S4 + pair (post_pkg_s6.sh) and A1 parity (x2p_eval). Progress every minute in student_S/status_r3.txt.
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K6=$T/students/kit_S/s6; R=$T/students/student_S; P=$T/eval/pair_slab19R3_8gpu_037750; X=$HOME/x2p_eval
NV=$X/eval/out/nist_v4_app_20261206; TG=S4_R3_37750; PKG=$R/pkg_$TG; S4=$R/S4/student.pt; t0=$(date +%s)
st() { echo "$(date -u +%F_%T) $*" >> $R/status_r3.txt; }
prog() { local g=""; for d in ${TG}_fixed ${TG}_vary; do g="$g $d $(grep -h '^trial' $NV/$d/part_*.log 2>/dev/null | wc -l)"; done
  st "PROGRESS ($(( ($(date +%s) - t0) / 60 )) min): hand-over $( [ -f $P/obs_full/obs_check.npz ] && echo done || echo running) | node gate trials:$g (of 50, 50) | package $( [ -f $PKG/PKG_DONE ] && echo done || echo waiting) | A1 $( [ -f $PKG/A1_DONE ] && grep -h 'A1 PARITY' $PKG/a1_parity_v4.txt || echo waiting)"; }
( while sleep 60; do prog; [ -f $R/$TG.NODE_DONE ] && break; done ) &
st "start: hand-over + gate fixed / vary"
mkdir -p $P/obs_full
( set -a; . <(grep -v "^#" $T/runs/slab19R3_8gpu/flags_slab19R.env); set +a
  export CUDA_VISIBLE_DEVICES= ACP_PLANT=mc_20261024 ACP_CODE=$T/dev/slab19R/export_code ACP_ROUTE_SEEN_CACHE=1
  cd $T/dev/slab19R/export_code; export X2_EXCLUDE_PAIRS=$($HOME/acp_env/bin/python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('x2_exclude_pairs') or '')" $P/tracker_ckpt_037750.pt 2>/dev/null | tail -1)
  /usr/bin/time -f "elapsed %e s" $HOME/acp_env/bin/python tools/handover.py $P/tracker_ckpt_037750.pt $P/obs_full > $P/obs_full/handover.out 2>&1; echo "rc $?" > $P/obs_full/run.log ) &
HP=$!
PYG=$HOME/acpd_cpu/bin/python setsid bash $K6/gate_split.sh $X $TG $S4 $P fixed gpu > /dev/null 2>&1 & G1=$!
PYG=$HOME/acpd_cpu/bin/python setsid bash $K6/gate_split.sh $X $TG $S4 $P vary gpu > /dev/null 2>&1 & G2=$!
wait $HP; st "hand-over: $(cat $P/obs_full/run.log) $(grep elapsed $P/obs_full/handover.out); files: $(ls $P/obs_full | tr '\n' ' ')"
if [ -f $P/obs_full/obs_check.npz ]; then
  bash $K6/post_pkg_s6.sh $R/pkgsrc_S4 $P $PKG > $R/pkg_$TG.log 2>&1; st "package: $(grep -h 'PARITY\|PASS\|FAIL' $PKG/checks.txt | tr '\n' ' ' | cut -c1-250)"
  ( cd $X && . $NV/tools/env.sh && cd $X && ACP_HANDOVER_DIR=$PKG/pair ACPD_STUDENT=$PKG/student.pt ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
    timeout 1800 nice -n 5 $HOME/acpd_cpu/bin/python models/acp_depth/kit_S/a1_parity_v4.py 20 ) > $PKG/a1_parity_v4.txt 2>&1
  echo "== deploy core parity (A1, ours_v4, node acp x2p_eval)" >> $PKG/checks.txt; grep -v Warn $PKG/a1_parity_v4.txt | grep -v warn | tail -3 >> $PKG/checks.txt
  st "A1: $(grep -v Warn $PKG/a1_parity_v4.txt | grep -v warn | tail -2 | tr '\n' ' ' | cut -c1-220)"; touch $PKG/A1_DONE
else st "FAILED: no obs_check.npz from the hand-over (see $P/obs_full/handover.out)"; touch $R/$TG.PKG_FAILED; fi
wait $G1 $G2; st "gate fixed: $(cat $NV/${TG}_fixed/DONE $NV/${TG}_fixed/FAILED 2>/dev/null); vary: $(cat $NV/${TG}_vary/DONE $NV/${TG}_vary/FAILED 2>/dev/null)"
prog; touch $R/$TG.NODE_DONE; st "NODE DONE"
