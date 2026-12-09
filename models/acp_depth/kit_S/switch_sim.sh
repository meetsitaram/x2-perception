#!/usr/bin/env bash
# Package a gated student with a pair on acp2 (kit_C/post_pkg.sh, CPU), pull it, build the deploy bundle (build_bundle_S.sh), run the
# A1 deploy parity on ours_v4, and (SWITCH=1) restart the nist-pad-sim unit on it. 2026-12-07, for the morning sim.
#   bash switch_sim.sh S4b 35750        -> ~/acp_deploy_bundles/student_S4b_pair35750_20261207
set -euo pipefail
S=$1; IT=$2; NAME=student_${S}_pair${IT}_20261207
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
A=$(bash agentic/scripts/node_addr.sh acp2); KEY=$(bash agentic/scripts/node_addr.sh acp2 --key); SSH="ssh -i $KEY -o BatchMode=yes"
T=/mnt/filesystem-g4/tracks/acp; R=$T/students/student_S; PD=$T/eval/pair_slab19D_8gpu_0$IT
[ $IT = 32500 ] && PD=$T/eval/pair_gaitall_1gpu_032500
$SSH $A "set -e; mkdir -p $R/pkgsrc_$S; cp $R/$S/student.pt $R/pkgsrc_$S/student_last.pt; cp $R/$S/best_state.pt $R/pkgsrc_$S/last_state.pt; cp $R/$S/best.json $R/pkgsrc_$S/; cp $R/$S/best.json $R/pkgsrc_$S/last.json
  [ -f $R/pkg_${S}_p$IT/PKG_DONE ] || nice -n 10 bash $T/students/kit_C/post_pkg.sh $R/pkgsrc_$S $PD $R/pkg_${S}_p$IT > /dev/null 2>&1
  grep -E 'PARITY|tracker.onnx: max' $R/pkg_${S}_p$IT/checks.txt"
rsync -a -e "$SSH" $A:$R/pkg_${S}_p$IT ~/acp_robot_candidates/
cmp ~/acp_robot_candidates/pkg_${S}_p$IT/student.pt $HOME/acp_local/student_S/$S/student.pt   # the gated student
bash models/acp_depth/kit_S/build_bundle_S.sh $S ~/acp_robot_candidates/pkg_${S}_p$IT $NAME
P=~/acp_robot_candidates/pkg_${S}_p$IT
systemd-run --user --scope -q -p MemoryMax=6G env OMP_NUM_THREADS=1 EVAL_REGRESSION=0 COURSE_SLOPE_GATE=strict X2_EXCLUDE_PAIRS=hip \
  PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description ACP_HANDOVER_DIR=$P/pair ACPD_STUDENT=$P/student.pt \
  ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=0,0 ACPD_CAM_DR=0,0,0 ACPD_CAM_DELAY_MS=0 X2P_CAM_MOUNT=waist \
  CUDA_VISIBLE_DEVICES= nice -n 10 $HOME/Projects/gwbc-x2/.venv/bin/python models/acp_depth/kit_S/a1_parity_v4.py 20 2>&1 | grep -E 'A1' \
  | tee -a ~/acp_deploy_bundles/$NAME/reference/checks.txt
grep -q 'A1 PARITY: PASS' ~/acp_deploy_bundles/$NAME/reference/checks.txt || { echo "A1 parity failed: not switching"; exit 1; }
if [ "${SWITCH:-0}" = 1 ]; then
  systemctl --user stop nist-pad-sim || true; bash deploy/hiking/sim/run_sim.sh --stop || true; systemctl --user reset-failed nist-pad-sim 2>/dev/null || true
  systemd-run --user --unit nist-pad-sim -q -p MemoryMax=6G -p WorkingDirectory=$REPO --setenv=DISPLAY=:1 \
    --setenv=XAUTHORITY=/run/user/1000/gdm/Xauthority --setenv=BUNDLE=$HOME/acp_deploy_bundles/$NAME bash $REPO/deploy/hiking/sim/run_nist_practice.sh
  echo "sim switched to $NAME"
fi
