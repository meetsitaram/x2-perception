#!/bin/bash
# slab19SD parity / effect: the live P2b flags on the P2b tree (ea900a005c684136) and on the slab19SD tree (new flags unset) must give
# the same rollout hash; with the new flags on the hash must differ. pq3_alt_sim_smoke hash: 64 envs, 60 steps, CPU.
H=$HOME/acp_local/slab19SD/hash; CFG=$HOME/acp_local/slab19D/data/goals/src_cfg_v3c_slab19D.json; CK=$HOME/acp_local/slab19D/start/ckpt_034500.pt
BASE=$HOME/acp_local/slab19SA/code_P2b_run; SD=$HOME/acp_local/slab19SD/code
job() { ( set -a; . <(cat $2 ${4:-/dev/null} | grep -v "^#"); set +a; cd $3
    PYTHONPATH=$3:$3/tools CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 7200 nice -n 5 $HOME/acp_local/env/bin/python -m acp.pq3_alt_sim_smoke hash $CFG $CK 60 > $H/$1.log 2>&1
    echo "exit $?" >> $H/$1.log ) & }
rm -f $H/SUMMARY $H/HASH_*
echo "$(date -u +%FT%TZ) start" > $H/STATUS
job P2b_on_base $H/flags_P2b.env $BASE
job P2b_on_SD $H/flags_P2b.env $SD
job SDall_on_SD $H/flags_P2b.env $SD $H/sd_all.env
job SDnoedge_on_SD $H/flags_P2b.env $SD $H/sd_noedge.env
wait
h() { grep -o "HASH [0-9a-f]*" $H/$1.log | tail -1 | cut -d" " -f2; }
{ for j in P2b_on_base P2b_on_SD SDall_on_SD SDnoedge_on_SD; do echo "$j $(h $j) $(tail -n1 $H/$j.log)"; done; } > $H/SUMMARY
B=$(h P2b_on_base)
if [ -n "$B" ] && [ "$B" = "$(h P2b_on_SD)" ] && [ -n "$(h SDall_on_SD)" ] && [ "$(h SDall_on_SD)" != "$B" ]; then
  echo HASH_SD_OK >> $H/SUMMARY; touch $H/HASH_SD_OK; else echo HASH_SD_FAILED >> $H/SUMMARY; touch $H/HASH_SD_FAILED; fi
echo "$(date -u +%FT%TZ) done" >> $H/STATUS
