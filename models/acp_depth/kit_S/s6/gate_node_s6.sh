#!/usr/bin/env bash
# Node-acp half of the S6 robot-mode NIST gate (2026-12-08): waits for S6/TRAINED (the GPU is then free), runs S6 + R 36,750 vary and
# pad (S4's gate protocol: 10 of 50 pad-driven) with tools/run.sh's stu() settings in ~/x2p_eval (same eval code as the desktop, md5
# checked 12:22 UTC). Desktop runs fixed + padall. Output ~/x2p_eval/eval/out/nist_v4_app_20261206/S6_R36750_<v>; status in gate_node.txt.
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; R=$T/students/student_S; P=$T/eval/pair_slab19R_8gpu_036750
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/S6_gate_node.txt; }
until [ -f $R/S6/TRAINED ]; do [ -f $R/S6.FAILED ] && { st "S6 failed, gate not run"; exit 1; }; sleep 60; done
cd $HOME/x2p_eval; O=eval/out/nist_v4_app_20261206; . $O/tools/env.sh; cd $HOME/x2p_eval; PY=$HOME/acpd_cpu/bin/python
source <(awk '/^merge\(\)/,/^}$/' $O/tools/run.sh; awk '/^stu\(\)/,/^}$/' $O/tools/run.sh)
STU_ENV="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=$R/S6/student.pt ACP_HANDOVER_DIR=$P"
REPO=$HOME/x2p_eval; export O REPO PY STU_ENV
for v in ${VARIANTS:-vary pad}; do
  [ -f $O/S6_R36750_$v/DONE ] && continue
  st "S6 $v start"; stu S6_R36750 student $v
  n=$(python3 -c "import json;R=json.load(open('$O/S6_R36750_$v/run/results.json'));print(sum(r['headline_success'] for r in R),'/',len(R))" 2>/dev/null)
  st "S6 $v end: $n $(cat $O/S6_R36750_$v/FAILED 2>/dev/null)"
done
st "GATE_NODE_DONE"; touch $R/S6_GATE_NODE_DONE
