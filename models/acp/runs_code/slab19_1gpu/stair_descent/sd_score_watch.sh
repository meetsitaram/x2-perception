#!/bin/bash
# slab19SD scoring on node acp's CPU (coordinator 2026-12-08: not acp8, not acp's GPU). For each iteration in ITS and each run in RUNS:
# wait for runs/<run>/ckpt_<it>.pt, run ss_trace.py on CPU (stair-start routes garage_down + nist_stairs, the run's own code and flags),
# then sd_ss_analyze.py (stall / refusal / support per family x start level). Out: dev/slab19SD/score/<run>_<it>/{ss_trace.json,npz,sd_ss.log}.
# Usage (acp): tmux new -d -s sd_score "bash /mnt/filesystem-g4/tracks/acp/dev/slab19SD/sd_score_watch.sh"
B=/mnt/filesystem-g4/tracks/acp; E=$B/dev/slab19SD; SS=$B/dev/stair_starts; ST=$E/score.status
ITS=${ITS:-"39000 39250 39500 39750 40000 40250 40500"}; RUNS=${RUNS:-"slab19SD_1gpu slab19P2w2_8gpu"}
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
say "score watcher start: $ITS / $RUNS"
for it in $ITS; do for r in $RUNS; do
  R=$B/runs/$r; CK=$R/ckpt_$(printf %06d $it).pt; O=$E/score/${r}_$it; [ -f $O/SCORE_DONE ] && continue
  until [ -f $CK ]; do [ -f $R/DONE ] || [ -f $R/FAILED ] && { say "$r ended before $it"; continue 2; }; sleep 120; done
  sleep 60; mkdir -p $O; cp -n $SS/eval_D36000/labels_ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json.pt $O/ 2>/dev/null
  say "$r $it start"
  ( set -a; while IFS= read -r l; do case "$l" in ACP_*=*|NJMAX=*) export "$l";; esac; done < $R/flags_used.txt; set +a
    export ACP_CODE=$R/code SS_DEV=cpu SS_THREADS=8 SS_FAMS=garage_down,nist_stairs CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
    cd $R/code && timeout 14400 nice -n 5 $HOME/acp_env/bin/python $E/ss_trace.py $CK $SS/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json $SS/ss_routes.json $O/ss_trace.json 24 > $O/trace.log 2>&1 )
  rc=$?
  [ $rc = 0 ] && ( cd $E && ACP_STAIR_ALIGN=1 ACP_SD_SUP=1 ACP_SD_STALL=1 nice -n 5 $HOME/acp_env/bin/python sd_ss_analyze.py code $SS/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json $O/ss_trace.npz $SS/ss_routes.json $O/sd_ss.json > $O/sd_ss.log 2>&1 ) && touch $O/SCORE_DONE
  say "$r $it end rc=$rc $(grep -c SD_SS_ANALYZE_OK $O/sd_ss.log 2>/dev/null)"
done; done
say "score watcher end"
