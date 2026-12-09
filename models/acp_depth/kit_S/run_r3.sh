#!/usr/bin/env bash
# Desktop driver of student round 3 (copy of run_r2.sh, coordinator 2026-12-07 ~07:50 UTC) (coordinator 2026-12-07: train on acp2; the NIST r3 geometry stays on the desktop).
#   1. NIST r3 DAgger episodes with S2 (all 120 training routes x 2 seeds, seed 67), CPU ray-cast depth (the desktop GPU stays
#      free for the round-1 gate's depth render), 8 workers -> copied to acp2 $R/data_s3n/data, marker data_s3n.DONE
#   2. wait for acp2's S3/TRAINED (kit_S/node/run_S3_node.sh in tmux studS3), pull S3 to ~/acp_local/student_S/S3
#   3. gate_S.sh S3 with the same pair (CPU eval lock) -> S3/gate/VERDICT
# Status: ~/acp_local/student_S/status_r3.txt
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO; K=$REPO/models/acp_depth/kit_S
L=$HOME/acp_local/student_S; IT=${IT:-36000}; P=$HOME/acp_robot_candidates/slab19D_$IT
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_r3.txt; }
fail() { st "FAILED: $*"; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip COURSE_SLOPE_GATE=strict ACP_HOLD_LATCH=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5 \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 \
       ACPD_RENDER=ray MUJOCO_GL=disable CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ACPD_TYPES=stairs \
       ACP_HANDOVER_DIR=$P
out=$L/data_s3n
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  rm -rf $out; st "NIST collect data_s3n: DAgger S2, pair slab19D_$IT, 120 routes x 2 seeds, CPU ray, 8 workers"
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=800% env ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 \
    ACPD_STUDENT=$L/S2/student.pt ACPD_NIST_ROUTES=$K/nist_routes_r1.json nice -n 10 $HOME/Projects/gwbc-x2/.venv/bin/python \
    models/acp_depth/collect.py --out $out --per-type 0 --seed 67 --workers 8 > $out.log 2>&1
  grep -q "^DONE" $out.log || fail "NIST collect: $(tail -2 $out.log | cut -c1-200)"
  grep -h -o "ACP [A-Za-z0-9_]*, iteration [0-9]*" $out/nist/*/summary.json 2>/dev/null | sort | uniq -c | head -2 >> $L/status_r3.txt
fi
st "data_s3n: $(grep '^DONE' $out.log); failed $(grep -c ' fail:' $out.log)"
rsync -a -e "$SSH" $out/data $A:$R/data_s3n/ || fail "copy data_s3n to acp2"
$SSH $A "touch $R/data_s3n.DONE" && st "data_s3n on acp2 ($($SSH $A "ls $R/data_s3n/data | wc -l") files), DONE marker written"
until $SSH $A "test -f $R/S3/TRAINED" 2>/dev/null; do
  $SSH $A "test -f $R/S3.FAILED" 2>/dev/null && fail "acp2 round 3: $($SSH $A "cat $R/S3.FAILED")"
  sleep 120
done
mkdir -p $L/S3; rsync -a -e "$SSH" $A:$R/S3/ $L/S3/ || fail "pull S3"
st "S3 pulled: $(tr -d '\n ' < $L/S3/best.json | cut -c1-200)"
st "gate S3 (pair $IT) start"
bash $K/gate_S.sh $L/S3 $P $IT > $L/S3.gate.log 2>&1
st "gate S3: $(head -2 $L/S3/gate/VERDICT 2>/dev/null | tr '\n' ' ')"
st DONE
