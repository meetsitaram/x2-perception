#!/usr/bin/env bash
# Desktop driver of student round 4 (copy of run_r3.sh, coordinator 2026-12-07 ~09:15 UTC; stops if acp2 yields) (coordinator 2026-12-07: train on acp2; the NIST r3 geometry stays on the desktop).
#   1. NIST r3 DAgger episodes with S3 (all 120 training routes x 2 seeds, seed 69), CPU ray-cast depth (the desktop GPU stays
#      free for the round-1 gate's depth render), 8 workers -> copied to acp2 $R/data_s4n/data, marker data_s4n.DONE
#   2. wait for acp2's S4/TRAINED (kit_S/node/run_S4_node.sh in tmux studS4), pull S4 to ~/acp_local/student_S/S4
#   3. gate_S.sh S4 with the same pair (CPU eval lock) -> S4/gate/VERDICT
# Status: ~/acp_local/student_S/status_r4.txt
set -uo pipefail
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO; K=$REPO/models/acp_depth/kit_S
L=$HOME/acp_local/student_S; IT=${IT:-36000}; P=$HOME/acp_robot_candidates/slab19D_$IT
A=$(bash $REPO/agentic/scripts/node_addr.sh acp2); KEY=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key)
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"; R=/mnt/filesystem-g4/tracks/acp/students/student_S
st() { echo "$(date -u +%F_%T) $*" | tee -a $L/status_r4.txt; }
fail() { st "FAILED: $*"; exit 1; }
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE
export EVAL_REGRESSION=0 ACP_GOAL_R=0.2 ACP_LOOKAHEAD=0.3 X2_EXCLUDE_PAIRS=hip COURSE_SLOPE_GATE=strict ACP_HOLD_LATCH=1 \
       PA_ROBOT_DIR=$HOME/Projects/gwbc-x2/gear_sonic/data/assets/robot_description PA_TERRAIN_DIR=$HOME/Projects/terrain-park/terrains/extended_v5 \
       ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_CAM_DELAY_MS=60-120 \
       ACPD_RENDER=ray MUJOCO_GL=disable CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ACPD_TYPES=stairs \
       ACP_HANDOVER_DIR=$P
out=$L/data_s4n
if ! grep -q "^DONE" $out.log 2>/dev/null; then
  [ -e $out ] && mv $out $out.partial_$(date -u +%H%M%S); st "NIST collect data_s4n: DAgger S3, pair slab19D_$IT, 120 routes x 2 seeds, CPU ray, 8 workers"
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=800% env ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 \
    ACPD_STUDENT=$L/S3/student.pt ACPD_NIST_ROUTES=$K/nist_routes_r1.json nice -n 10 $HOME/Projects/gwbc-x2/.venv/bin/python \
    models/acp_depth/collect.py --out $out --per-type 0 --seed 69 --workers 8 > $out.log 2>&1
  grep -q "^DONE" $out.log || fail "NIST collect: $(tail -2 $out.log | cut -c1-200)"
  grep -h -o "ACP [A-Za-z0-9_]*, iteration [0-9]*" $out/nist/*/summary.json 2>/dev/null | sort | uniq -c | head -2 >> $L/status_r4.txt
fi
st "data_s4n: $(grep '^DONE' $out.log); failed $(grep -c ' fail:' $out.log)"
rsync -a -e "$SSH" $out/data $A:$R/data_s4n/ || fail "copy data_s4n to acp2"
$SSH $A "touch $R/data_s4n.DONE" && st "data_s4n on acp2 ($($SSH $A "ls $R/data_s4n/data | wc -l") files), DONE marker written"
until $SSH $A "test -f $R/S4/TRAINED" 2>/dev/null; do
  $SSH $A "test -f $R/S4.YIELDED" 2>/dev/null && { st "acp2 yielded to slab19W (S4.YIELDED): round 4 stopped before S4 was trained; no gate"; exit 0; }
  $SSH $A "test -f $R/S4.FAILED" 2>/dev/null && fail "acp2 round 4: $($SSH $A "cat $R/S4.FAILED")"
  sleep 120
done
mkdir -p $L/S4; rsync -a -e "$SSH" $A:$R/S4/ $L/S4/ || fail "pull S4"
st "S4 pulled: $(tr -d '\n ' < $L/S4/best.json | cut -c1-200)"
st "gate S4 (pair $IT) start"
bash $K/gate_S.sh $L/S4 $P $IT > $L/S4.gate.log 2>&1
st "gate S4: $(head -2 $L/S4/gate/VERDICT 2>/dev/null | tr '\n' ' ')"
st DONE
