#!/usr/bin/env bash
# Closed-loop check of the stair-start routes on the node GPU (eval only). Pair: D 36,000 (runs/slab19D_8gpu), its code and flags.
#   run_eval.sh [CKPT] [TAG]   status EVAL_STATUS_<TAG>; marker EVAL_DONE_<TAG> / EVAL_FAILED_<TAG>
B=/mnt/filesystem-g4/tracks/acp; W=$B/dev/stair_starts; R=$B/runs/slab19D_8gpu
CK=${1:-$R/ckpt_036000.pt}; TAG=${2:-D36000}; O=$W/eval_$TAG; mkdir -p $O; rm -f $W/EVAL_DONE_$TAG $W/EVAL_FAILED_$TAG
set -a; while IFS= read -r l; do case "$l" in ACP_*=*|NJMAX=*) export "$l";; esac; done < $R/flags_used.txt; set +a
export ACP_CODE=$R/code OMP_NUM_THREADS=4
# the first run on a new cfg labels all clips on one core (~35 min); the cache is reused from eval_D36000/ when the cfg is unchanged
[ -f $W/eval_D36000/labels_ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json.pt ] && [ ! -f $O/labels_ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json.pt ] && cp $W/eval_D36000/labels_ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json.pt $O/
echo "$(date -u +%FT%TZ) eval running $CK" > $W/EVAL_STATUS_$TAG
cd $R/code
timeout 10800 nice -n 5 $HOME/acp_env/bin/python $W/code/ss_eval.py $CK $W/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json $W/ss_routes.json $O/ss_eval.json 24 > $O/eval.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> $W/EVAL_STATUS_$TAG
[ $rc = 0 ] && touch $W/EVAL_DONE_$TAG || touch $W/EVAL_FAILED_$TAG
