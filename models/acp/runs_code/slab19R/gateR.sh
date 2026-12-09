#!/bin/bash
# slab19R gates on acp8 (uid 1001, tmux slab19R_gate): realism gate (solid audit + seen audit, with the run's flags) and the 8-rank
# 20-iteration smoke from slab19D_8gpu ckpt_036000 (ACP_DIST_DEBUG=1; smoke_check8.py: no NaN / traceback, ranks 0/3/7 equal, planner
# sum unchanged) run in parallel. Code = slab19D's tree (3ddce3516c45c76a, no change). Status: $R/gateR.status, markers GATER_OK / SMOKER_OK.
set -u
B=/mnt/filesystem-g4/tracks/acp; R=$B/dev/slab19R; D=$B/dev/slab19D; E=$B/dev/slab19D8; PY=$HOME/acp_env/bin/python; ST=$R/gateR.status
CFG=$R/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19R.json; CK=$B/runs/slab19D_8gpu/ckpt_036000.pt; C=$R/code
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
[ "$(id -u)" = 1001 ] || { echo "run as uid 1001"; exit 2; }
TH=$(cd $C && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
[ "$TH" = "$(cat $D/CODE_TREE)" ] || { say "FAILED: code tree $TH != D"; exit 6; }
rflags(){ cat $B/runs/slab19D_8gpu/flags_slab19D8.env; echo; cat $R/flags_${2:-R}_over.env; echo; echo "ACP_POOL_WALKLOG=$1/walks.jsonl"; echo "ACP_POOL_PROBE_DIR=$1/probe"; }
say "gateR start (code $TH, goal $(cat $R/GOAL_MD5))"
OVR="v_max_cap_mps=0,training_enabled=true,training_release=true"
mkdir -p $R/gate/probe; rflags $R/gate > $R/gate/flags.env
( ( set -a; . <(grep -v '^#' $R/gate/flags.env); set +a; export SIM_REALISM_OVERRIDE=$OVR; cd $C; CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $CFG --run $R/gate > $R/gate/gate.log 2>&1 ) \
  && { touch $R/GATER_OK; say "realism gate ok: $(grep -h "solid audit\|seen" $R/gate/gate.log | tail -2 | tr '\n' ' ' | cut -c1-600)"; } || say "FAILED: realism gate ($R/gate/gate.log)" ) &
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
SM=$R/smoke8; [ -e $SM ] && mv $SM $R/_smoke8_old_$(date +%s); mkdir -p $SM/probe $SM/pool_archive; cp $CK $SM/latest.pt; cp $CK $SM/ckpt_start.pt; rflags $SM > $SM/flags.env
for f in approach_state.json zone_state.json; do cp $B/runs/slab19D_8gpu/$f $SM/ 2>/dev/null; done
TA="--data $CFG --run $SM --envs 96000 --iters 36020 --njmax 450 --resume --stage 3 --init $SM/latest.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 8000000 --rec-envs 12000 --probe-envs 720 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $SM/hb.json --freeze-planner $SM/ckpt_start.pt"
say "smoke8 start (20 iterations, 8 ranks, 96,000 envs, from $CK)"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "FAILED: GPU busy"; wait; exit 2; }
( set -a; . <(grep -v '^#' $SM/flags.env); set +a; export SIM_REALISM_OVERRIDE=$OVR OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_DIST_DEBUG=1
  cd $C; ACP_RANK_LOG_DIR=$SM ACP_TRAIN_ARGS="$TA" timeout 5400 $HOME/acp_env/bin/torchrun --standalone --nproc_per_node 8 --no-python bash $C/ops/dist_rank.sh $PY > $SM/train.out 2>&1 ); rc=$?
say "smoke8 rc $rc"
$PY $E/smoke_check8.py $SM $CK > $SM/smoke_check8.txt 2>&1 && bash $E/centre_check.sh $SM >> $SM/smoke_check8.txt 2>&1 && { touch $R/SMOKER_OK; say "SMOKE8 OK: $(tail -3 $SM/smoke_check8.txt | tr '\n' ' ')"; } || say "FAILED smoke8: $(tail -3 $SM/smoke_check8.txt | tr '\n' ' ')"
fi
wait; say "gateR end"
