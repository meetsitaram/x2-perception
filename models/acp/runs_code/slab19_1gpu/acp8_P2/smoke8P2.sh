#!/bin/bash
# slab19P2 8-rank node smoke (called by armP2.sh once slab19D_8gpu is DONE and the GPUs are free): torchrun 8 ranks, 96,000 envs, replay
# 8,000,000, rec 12,000, probe 720, ITERS (40) iterations from slab19D_8gpu's latest.pt with the P2 flags, planner TRAINED (no
# --freeze-planner), ACP_DIST_DEBUG=1 -> smoke_check_P2.py RUN CK 0,3,7: no NaN / traceback, actor + planner sums ('wac' / 'wpl') equal on
# ranks 0 / 3 / 7 at every iteration, the planner sum changes, the final checkpoint's planner differs from the start, p2/* metrics logged
# -> SMOKE8P2_OK.
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; P=$B/dev/slab19P2; DR=$B/runs/slab19D_8gpu; PY=$HOME/acp_env/bin/python; ST=$P/chain.status
CFG=$D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json; ITERS=${ITERS:-40}
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
. $P/flagsP2.sh
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { say "smoke8P2 FAILED: GPU busy"; exit 2; }
R=$P/smoke8; rm -rf $R; mkdir -p $R/probe $R/pool_archive; cp $DR/latest.pt $R/latest.pt; cp $DR/latest.pt $R/ckpt_start.pt
for f in approach_state.json zone_state.json; do [ -f $DR/$f ] && cp $DR/$f $R/; done
CK=$R/ckpt_start.pt; IT0=$($PY -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('it', -1)))" $CK 2>/dev/null)
flagsP2 $R > $R/flags.env
TA="$(sed -E -e "s#--freeze-planner [^ ]+##" -e "s#$DR/cfg/#$D/cfg/#" -e "s#$DR#$R#g" -e "s#--iters [0-9]+#--iters $((IT0 + ITERS))#" $DR/train_args.txt)"
echo "$TA" > $R/train_args.txt
say "smoke8P2 start ($ITERS iterations from $IT0, 8 ranks, 96,000 envs, planner trained)"
( set -a; . <(grep -v '^#' $R/flags.env); set +a; export SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true" OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 ACP_DIST_DEBUG=1
  cd $P/code; ACP_RANK_LOG_DIR=$R ACP_TRAIN_ARGS="$TA" timeout 4200 $HOME/acp_env/bin/torchrun --standalone --nproc_per_node 8 --no-python bash $P/code/ops/dist_rank.sh $PY > $R/train.out 2>&1 ); rc=$?
say "smoke8P2 rc $rc"
[ $rc = 0 ] || { say "smoke8P2 FAILED (rc $rc, $R/train.out)"; exit 1; }
$PY $P/smoke_check_P2.py $R $CK 0,3,7 > $R/smoke_check_P2.txt 2>&1 && { touch $P/SMOKE8P2_OK; say "SMOKE8P2 OK: $(tail -6 $R/smoke_check_P2.txt | tr '\n' ' ' | cut -c1-600)"; } \
  || { say "smoke8P2 FAILED: $(tail -4 $R/smoke_check_P2.txt | tr '\n' ' ')"; exit 1; }
