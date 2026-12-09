#!/usr/bin/env bash
# S3 + pair 35,750, ours_v4 fixed only (50 seeds, robot mode): is S3's high toe share S3 itself or S3 x 36,000? (coordinator 2026-12-07)
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
. $REPO/eval/out/nist_v4_app_20261206/tools/env.sh
L=$HOME/acp_local/student_S; D=$L/S3/x35750_fixed; P=$HOME/acp_robot_candidates/slab19D_35750; mkdir -p $D
STU_ENV="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=$L/S3/student.pt ACP_HANDOVER_DIR=$P"
exec 9>>$REPO/eval/out/cpu_eval.lock; echo "$(date -u +%FT%TZ) waiting for lock" > $D/STATUS; flock 9; echo "$(date -u +%FT%TZ) lock held" >> $D/STATUS
systemd-run --user --scope -q -p MemoryMax=36G -p MemorySwapMax=0 -p CPUQuota=1000% bash -c "
for p in 2000:9 2009:9 2018:8 2026:8 2034:8 2042:8; do s0=\${p%:*}; n=\${p#*:}
  env $STU_ENV ACPD_MODE=student timeout 10800 nice -n 10 $PY eval/harness.py --adapter acp_depth:ACPDepth --apparatus ours_v4 --trials \$n --seed0 \$s0 --keep-traj all --out $D/part_\$s0 --label 'S3 x 35750 fixed' > $D/part_\$s0.log 2>&1 &
done; wait"
flock -u 9; exec 9>&-
$PY $REPO/models/acp_depth/kit_S/stairs_toe.py --json $D/toe.json $D > $D/toe.txt 2>&1
python3 -c "
import json,glob;R=[r for f in glob.glob('$D/part_*/results.json') for r in json.load(open(f))]
print('to the end %d/%d, stairs up %d/%d' % (sum(bool(r.get('headline_success')) for r in R), len(R), sum(r['waypoints']>=30 for r in R), sum(r['waypoints']>=29 for r in R)))" >> $D/STATUS
cat $D/toe.txt >> $D/STATUS; echo DONE >> $D/STATUS
