#!/bin/bash
# 2026-12-03: does the stride + short-step block change the rollout? 600-step CPU hash, cfg v5z (same data both), ckpt 31,000, final gait2 code:
# parity flags vs flags_gait2.env. Run on acp2 (HOME=/var/tmp/acp2home). -> build/hash600_gait2.txt (DIFFERS=yes required by launch_gait2.sh)
export HOME=/var/tmp/acp2home; B=/mnt/filesystem-g4/tracks/acp; G=$B/runs/gait2_1gpu; GB=$G/build; C=$G/code; PY=$HOME/acp_env/bin/python
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; CK=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; O=$GB/hash600_gait2.txt; rm -f $O
h(){ ( set -a; . <(grep -v "^#" $1); set +a; cd $C; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= timeout 10800 nice -n 10 $PY -m acp.pq3_alt_sim_smoke hash $CFG $CK 600 > $2 2>&1 ); }
h $G/flags_parity.env $GB/tlog/hash600_parity.log & h $G/flags_gait2.env $GB/tlog/hash600_gait2on.log & wait
a=$(grep ^HASH $GB/tlog/hash600_parity.log); b=$(grep ^HASH $GB/tlog/hash600_gait2on.log)
echo "$(date -u +%FT%TZ) hash600 parity=${a:5:12} gait2on=${b:5:12} DIFFERS=$([ -n "$a" ] && [ -n "$b" ] && [ "$a" != "$b" ] && echo yes || echo NO)" > $O
