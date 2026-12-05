#!/bin/bash
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/m_main_1gpu; S=$B/runs/T_anchor_1gpu; export HOME=/var/tmp/acp2home
cd $S/code; rm -f $D/PRE_DONE $D/PRE_FAILED
( set -a; . <(grep -v "^#" $S/flags_T_anchor.env); set +a
  export ACP_GOAL_FAM_W="$(grep -v "^#" $S/flags_T_anchor.env | grep -o "ACP_GOAL_FAM_W=[^ ]*" | tail -1 | cut -d= -f2 | sed "s/:1/:2/g"),ext_app_ours:8,ext_app_nist:8,ext_rs_slopes:2,ext_rs_wedges:2"
  export ACP_POOL_WALKLOG=$D/walks.jsonl ACP_POOL_PROBE_DIR=$D/probe CUDA_VISIBLE_DEVICES= SIM_REALISM_OVERRIDE=v_max_cap_mps=0
  PYTHONPATH=$S/code nice -n 19 $HOME/acp_env/bin/python $D/preflight.py $D/cfg/ft_s3_df_v5zb_app_rs.json $S/latest.pt > $D/preflight.out 2>&1 && touch $D/PRE_DONE || touch $D/PRE_FAILED )
