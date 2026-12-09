#!/usr/bin/env bash
# kit_C/post_pkg.sh for node acp (2026-12-07, S5): same steps, node acp's envs instead of acp2's /var/tmp/acp2home overlay.
# The A1 deploy-core parity is run on the desktop (kit_S/a1_parity_v4.py on ours_v4), as for S2 / S4.
#   bash post_pkg_acp.sh RUN_DIR PAIR_DIR OUT_DIR
set -uo pipefail
RUN=$1; P=$2; O=$3; mkdir -p $O/pair
cd /mnt/filesystem-g4/tracks/acp/students/kit_C/repo; PY=$HOME/acp_env/bin/python
export OMP_NUM_THREADS=1 EVAL_REGRESSION=0 X2_EXCLUDE_PAIRS=hip PA_ROBOT_DIR=/mnt/filesystem-g4/tracks/acp/evalkit/assets/robot_description
cp $RUN/student_last.pt $O/student.pt; cp $RUN/last_state.pt $O/last_state.pt; cp $RUN/last.json $RUN/best.json $O/ 2>/dev/null
cp $P/actor.npz $P/planner_attn.onnx $P/adapter_card.json $P/meta.json $P/obs_check.npz $O/pair/
{
echo "== student ONNX export"; nice -n 10 $PY models/acp_depth/export_onnx.py $O/student.pt $O/student.onnx 2>&1 | grep -v Warning | tail -3
echo "== tracker ONNX export"; nice -n 10 $PY models/acp_depth/export_tracker_onnx.py $O/pair/actor.npz $O/pair/tracker.onnx 2>&1 | tail -3
echo "== pair obs check (obs_check.npz)"; nice -n 10 $HOME/acpd_cpu/bin/python eval/tools/acp_handover_check.py $O/pair 2>&1 | tail -8
echo "== sha256"; (cd $O && sha256sum student.onnx student.pt pair/*)
} > $O/checks.txt 2>&1
echo "$(date -u +%F_%T) packaged $RUN -> $O" >> $O/checks.txt; touch $O/PKG_DONE
