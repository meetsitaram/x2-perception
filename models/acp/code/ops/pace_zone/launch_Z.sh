#!/bin/bash
# Z runs (2026-12-04; docs/findings/PACE_ZONE_20261204.md): does fixing pace_near_obstacle remove the need for the anchor? Same family as
# dev/t_ctrl/launch_T_ctrl.sh (T_ctrl / T_anchor): flags = runs/M_gait2_1gpu/flags_M_gait2.env + ONE block, start = the 31,000 baseline
# (backups/s3_ft1_20261201, sha d43e079a0fca), 12,000 envs on ONE GPU, END 31,600, the baseline's approach multipliers carried (not frozen).
# ONLY code difference to the T runs: dev/pace_zone/code (= tree bcea253ca4f0014b + acp/pace_zone.py and its hooks; flags-off hash
# identical, dev/pace_zone/tests_pz.txt). Refuses unless dev/pace_zone/TESTS_GREEN names the tree it copies.
#   Z_pace        : the failing recipe (T_ctrl's, no anchor) + ACP_PACE_ZONE=1 ACP_PACE_OPEN=1      <- the real test
#   Z_zone        : no anchor + ACP_PACE_ZONE=1 only
#   Z_open        : no anchor + ACP_PACE_OPEN=1 only
#   Z_ctrl2       : no change (a second control, for run-to-run spread; new tree, flags off)
#   Z_anchor_pace : the main run's recipe (T_anchor: anchor 0.1 to init_ckpt_023000) + both flags
# Usage: bash launch_Z.sh NAME            (1-GPU node: refuses on a busy GPU or a live acp.train)
#        GPU=3 bash launch_Z.sh NAME      (8-GPU node, one run per GPU: pins CUDA_VISIBLE_DEVICES=3, refuses only if GPU 3 is busy)
#        DRY=1 = checks only.
set -u
for h in /var/tmp/acp2home /var/tmp/acp3home /opt/acp_home; do [ -x $h/acp_env/bin/python ] && export HOME=$h; done
B=/mnt/filesystem-g4/tracks/acp; PZ=$B/dev/pace_zone; M2=$B/runs/M_gait2_1gpu; LG=$B/runs/L_gait_1gpu
NAME=$1; N=$B/runs/${NAME}_1gpu; END=${ST_END:-31600}; GPU=${GPU:-}
CK=ckpt_031000.pt; START_IT=31000; BK=$B/backups/s3_ft1_20261201/ckpt; SHA=d43e079a0fca
ANCH="ACP_FT_ANCHOR_CKPT=$B/runs/finetune_ft1/init_ckpt_023000.pt ACP_FT_ANCHOR_W=0.1"
case $NAME in
  Z_pace)  WHAT="ACP_PACE_ZONE=1 ACP_PACE_OPEN=1 (no anchor)"; BLOCK="ACP_PACE_ZONE=1 ACP_PACE_OPEN=1" ;;
  Z_zone)  WHAT="ACP_PACE_ZONE=1 only (no anchor)"; BLOCK="ACP_PACE_ZONE=1" ;;
  Z_open)  WHAT="ACP_PACE_OPEN=1 only (no anchor)"; BLOCK="ACP_PACE_OPEN=1" ;;
  Z_ctrl2) WHAT="NO change (second control; pace-zone tree with both flags off)"; BLOCK="" ;;
  Z_anchor_pace) WHAT="the anchor (0.1 to init_ckpt_023000, as T_anchor) + ACP_PACE_ZONE=1 ACP_PACE_OPEN=1"; BLOCK="$ANCH
ACP_PACE_ZONE=1 ACP_PACE_OPEN=1" ;;
  *) echo "usage: [GPU=n] launch_Z.sh Z_pace|Z_zone|Z_open|Z_ctrl2|Z_anchor_pace"; exit 1 ;;
esac
say(){ echo "$(date -u +%FT%TZ) $*"; [ "${DRY:-0}" != 1 ] && [ -d $N ] && echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ -x $HOME/acp_env/bin/python ] || { say "refused: no venv"; exit 2; }
[ -f $PZ/TESTS_GREEN ] && [ ! -f $PZ/TESTS_RED ] || { say "refused: dev/pace_zone tests are not green"; exit 3; }
TREE=$(cut -d" " -f1 $PZ/TESTS_GREEN)
[ "$(treeh $PZ/code)" = "$TREE" ] || { say "refused: dev/pace_zone/code is not the tested tree $TREE"; exit 3; }
[ -f $B/runs/finetune_ft1/init_ckpt_023000.pt ] || { say "refused: no anchor checkpoint"; exit 3; }
gpubusy(){ if [ -n "$GPU" ]; then [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 500 ]; else nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; fi; }
if [ "${DRY:-0}" != 1 ]; then
  gpubusy && { say "refused: GPU ${GPU:-} busy"; exit 2; }
  [ -z "$GPU" ] && ps -eo cmd | grep -qE "python -m [a]cp\.train" && { say "refused: acp.train alive"; exit 2; }
fi
for s in train export gait100 gs100; do tmux has-session -t ${NAME}_$s 2>/dev/null && { say "refused: tmux ${NAME}_$s exists"; exit 2; }; done
[ -e $N ] && { say "refused: $N exists"; exit 4; }
[ "$(sha256sum $BK/$CK | cut -c1-12)" = $SHA ] || { say "refused: $CK sha"; exit 5; }
FW=$(grep "^ACP_GOAL_FAM_W=" $M2/flags_used.txt | cut -d= -f2)
[ "${DRY:-0}" = 1 ] && { say "DRY: all checks passed; would launch $N from $CK, END $END, code $TREE, GPU '${GPU:-all}': $WHAT"; exit 0; }
mkdir -p $N/pool_archive $N/probe
cp -a $PZ/code $N/code; find $N/code -name __pycache__ -prune -exec rm -rf {} +; cp -a $M2/cfg $N/cfg
{ echo "# $NAME flags $(date -u +%FT%TZ): M_gait2_1gpu/flags_M_gait2.env with this run's walk log / probe paths + ONE block at the end: $WHAT"
  sed -e "s#M_gait2_1gpu#${NAME}_1gpu#g" $M2/flags_M_gait2.env; echo; echo "# $NAME block (later lines win)"; echo "$BLOCK"; } > $N/flags_$NAME.env
sed -e "s#M_gait2_1gpu#${NAME}_1gpu#g" -e "s#flags_M_gait2.env#flags_$NAME.env#g" $M2/run.sh > $N/run.sh
if [ -n "$GPU" ]; then      # one run per GPU: the run's own busy check looks at its GPU only
  sed -i -e "s#if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then#if [ \"\$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')\" -gt 500 ]; then#" $N/run.sh
  grep -q "nvidia-smi -i $GPU " $N/run.sh || { say "run.sh GPU check not retargeted"; exit 6; }
fi
sed -e "s#M_gait2_1gpu#${NAME}_1gpu#g" -e 's#ckpt_\*\.pt#ckpt_[0-9]*.pt#g' -e 's#% 500#% 250#g' $M2/export_watch.sh > $N/export_watch.sh
cp $M2/gait100_watch.py $N/
sed -e "s#L_gait_1gpu#${NAME}_1gpu#g" -e 's#lam_stance_gap=m("approach/lambda_stance_gap"))#lam_stance_gap=m("approach/lambda_stance_gap"), **{k_.split("/")[1]: m(k_) for k_ in PZK})#' $LG/gs100_watch.py > $N/gs100_watch.py
sed -i '1a PZK = ["pace_zone/" + x for x in ("zone_share", "old_near_share", "speed_in_zone", "speed_outside", "open_pay", "pace_raw_per_goal_step", "stride_after_zone_lt1s", "stride_after_zone_1_3s", "stride_after_zone_3_6s", "stride_after_zone_gt6s")]' $N/gs100_watch.py
python3 -c "import ast,sys; s=open(sys.argv[1]).read(); ast.parse(s); assert 'for k_ in PZK' in s" $N/gs100_watch.py || { say "gs100_watch.py edit failed"; exit 6; }
cp $BK/$CK $N/latest.pt; cp $BK/$CK $N/$CK
cp $LG/approach_state_seed.json $N/approach_state.json; cp $LG/approach_state_seed.json $N/approach_state_seed.json
echo $START_IT > $N/START_IT; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -c1-12 $N/START_SHA)" = $SHA ] || { say "start copy differs; aborted"; rm -f $N/latest.pt; exit 6; }
grep -q "${NAME}_1gpu" $N/run.sh && ! grep -q "M_gait\|_app.json\|C_app_1gpu" $N/run.sh $N/export_watch.sh || { say "run.sh / export_watch.sh not retargeted"; exit 6; }
grep -q "% 250" $N/export_watch.sh || { say "export_watch.sh not set to every 250"; exit 6; }
grep -v "^#" $N/flags_$NAME.env | grep -q "M_gait\|ACP_APPROACH_FREEZE" && { say "flags not retargeted / freeze present"; exit 6; }
diff -r $M2/cfg $N/cfg > /dev/null || { say "cfg copy differs"; exit 6; }
[ "$(treeh $N/code)" = "$TREE" ] || { say "code copy differs; aborted"; exit 6; }
cp $0 $N/launch_Z.sh
CV=""; [ -n "$GPU" ] && CV="CUDA_VISIBLE_DEVICES=$GPU"
tmux new-session -d -s ${NAME}_train "HOME=$HOME $CV FLAGS=$N/flags_$NAME.env FIX_END=$END bash $N/run.sh"
sleep 5
tmux new-session -d -s ${NAME}_export "HOME=$HOME CUDA_VISIBLE_DEVICES= bash $N/export_watch.sh"
tmux new-session -d -s ${NAME}_gait100 "python3 $N/gait100_watch.py $N $M2"
tmux new-session -d -s ${NAME}_gs100 "python3 $N/gs100_watch.py $N $START_IT"
say "LAUNCH ${NAME}_1gpu from the 31,000 baseline (sha $SHA); code $TREE (= bcea253ca4f0014b + pace zone, flags-off identical), flags = M_gait2's + $WHAT; approach multipliers carried (not frozen); 12,000 envs, GPU '${GPU:-0}', END $END, fams $FW; tmux ${NAME}_train / _export / _gait100 / _gs100"
