#!/bin/bash
# realism gate on the wall_b1 kit (WP code + wall_b1.patch) with the WP flags + flags_wall_b1.env, data = slab19WP's cfg. CPU only, nice 15.
K=/mnt/filesystem-g4/tracks/acp/dev/slab19WALL; R=$K/out/realism_run; mkdir -p $R; rm -f $R/DONE $R/FAILED $R/launch_flags.txt
CFG=/mnt/filesystem-g4/tracks/acp/dev/slab19WALL/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json
echo "start $(date -u +%FT%TZ)" > $R/status
( set -a; . <(grep -v '^#' $K/flags_main_P2b.env); . <(grep -v '^#' $K/flags_slab19WALL.env); set +a
  export SIM_REALISM_OVERRIDE=v_max_cap_mps=0,training_enabled=true,training_release=true
  env | grep -E "^ACP_SEEN|^ACP_SLAB_WALL|^ACP_ARM_WALL" | sort > $R/flags_check.txt
  cd $K/code && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 timeout 14400 nice -n 15 $HOME/acp_env/bin/python -m acp.realism_gate --data $CFG --run $R > $R/gate.log 2>&1 )
rc=$?; echo "end $(date -u +%FT%TZ) rc $rc" >> $R/status; [ $rc = 0 ] && touch $R/DONE || touch $R/FAILED
