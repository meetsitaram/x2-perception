#!/usr/bin/env bash
# s5/post_pkg_acp.sh for S6 (2026-12-08): the R 36,750 pair was exported without obs_check.npz (OBS_CHECK_LATER); the coordinator's full
# hand-over writes it to $P/obs_full/obs_check.npz. Wait for it (up to 2 h), never fake it; meta/adapter_card stay the pair's.
#   bash post_pkg_s6.sh RUN_DIR PAIR_DIR OUT_DIR
set -uo pipefail
RUN=$1; P=$2; O=$3; mkdir -p $O/pair
cd /mnt/filesystem-g4/tracks/acp/students/kit_C/repo; PY=$HOME/acp_env/bin/python
export OMP_NUM_THREADS=1 EVAL_REGRESSION=0 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=/mnt/filesystem-g4/tracks/acp/evalkit/assets/robot_description
OC=$P/obs_check.npz; [ -f $OC ] || OC=$P/obs_full/obs_check.npz
for i in $(seq 240); do [ -f $OC ] && break; [ $i = 1 ] && echo "$(date -u +%F_%T) waiting for $OC" >> $O/wait.log; sleep 30; done
[ -f $OC ] || { echo "no obs_check.npz after 2 h ($P/obs_full)" > $O/PKG_FAILED; exit 1; }
sleep 20   # let the writer finish
cp $RUN/student_last.pt $O/student.pt; cp $RUN/last_state.pt $O/last_state.pt; cp $RUN/last.json $RUN/best.json $O/ 2>/dev/null
cp $P/actor.npz $P/planner_attn.onnx $P/adapter_card.json $P/meta.json $O/pair/; cp $OC $O/pair/obs_check.npz
{
echo "== obs_check.npz from $OC"
echo "== student ONNX export"; nice -n 10 $PY models/acp_depth/export_onnx.py $O/student.pt $O/student.onnx 2>&1 | grep -v Warning | tail -3
echo "== tracker ONNX export"; nice -n 10 $PY models/acp_depth/export_tracker_onnx.py $O/pair/actor.npz $O/pair/tracker.onnx 2>&1 | tail -3
echo "== pair obs check (obs_check.npz)"; nice -n 10 $HOME/acpd_cpu/bin/python eval/tools/acp_handover_check.py $O/pair 2>&1 | tail -8
echo "== sha256"; (cd $O && sha256sum student.onnx student.pt pair/*)
} > $O/checks.txt 2>&1
echo "$(date -u +%F_%T) packaged $RUN -> $O" >> $O/checks.txt; touch $O/PKG_DONE
