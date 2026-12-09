#!/usr/bin/env bash
# slab19SD: ss_trace.py (garage_down stair-start routes, D 36,000, its code and flags) on node acp's GPU; one job. Marker TRACE_DONE / TRACE_FAILED.
B=/mnt/filesystem-g4/tracks/acp; W=$B/dev/slab19SD; SS=$B/dev/stair_starts; R=$B/runs/slab19D_8gpu
CK=${1:-$R/ckpt_036000.pt}; TAG=${2:-D36000}; O=$W/ss_trace_$TAG; mkdir -p $O; rm -f $W/TRACE_DONE_$TAG $W/TRACE_FAILED_$TAG
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy" > $W/TRACE_STATUS_$TAG; touch $W/TRACE_FAILED_$TAG; exit 3; }
set -a; while IFS= read -r l; do case "$l" in ACP_*=*|NJMAX=*) export "$l";; esac; done < $R/flags_used.txt; set +a
export ACP_CODE=$R/code OMP_NUM_THREADS=4 SS_FAMS=${SS_FAMS:-garage_down}
cp -n $SS/eval_D36000/labels_ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json.pt $O/ 2>/dev/null
echo "$(date -u +%FT%TZ) trace running $CK" > $W/TRACE_STATUS_$TAG
cd $R/code
timeout 7200 nice -n 5 $HOME/acp_env/bin/python $W/ss_trace.py $CK $SS/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json $SS/ss_routes.json $O/ss_trace.json 24 > $O/trace.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> $W/TRACE_STATUS_$TAG
[ $rc = 0 ] && touch $W/TRACE_DONE_$TAG || touch $W/TRACE_FAILED_$TAG
