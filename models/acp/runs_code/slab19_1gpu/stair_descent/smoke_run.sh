#!/bin/bash
# slab19SD sim smoke (CPU): P2b flags + ACP_SD_SUP/STALL + EDGE_P 1.0, descent families only, 64 envs, 600 steps
W=$HOME/acp_local/slab19SD; CFG=$HOME/acp_local/slab19D/data/goals/src_cfg_v3c_slab19D.json; CK=$HOME/acp_local/slab19D/start/ckpt_034500.pt
set -a; . <(cat $W/hash/flags_P2b.env | grep -v "^#"); ACP_SD_SUP=1; ACP_SD_STALL=1; ACP_SD_EDGE_P=1.0; ACP_SD_DEBUG=1; ACP_SD_DUMP=$W/smoke/landings.npy; set +a
cd $W/code; echo "$(date -u +%FT%TZ) start" > $W/smoke/STATUS
PYTHONPATH=$W/code:$W/code/tools CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 timeout 10800 nice -n 5 $HOME/acp_local/env/bin/python -m acp.sd_sim_smoke $CFG $CK 600 > $W/smoke/smoke.log 2>&1
echo "$(date -u +%FT%TZ) end rc=$?" >> $W/smoke/STATUS
