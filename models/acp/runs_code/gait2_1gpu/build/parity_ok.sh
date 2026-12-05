#!/bin/bash
# acp2 parity gate for gait2 (2026-12-03): manifest (all groups, parity code) + pip freeze identical + CPU flags-off hash of the FINAL gait2 code
# with flags_parity.env on acp2 == 0f9d91db4362 (node acp) -> build/PARITY_OK, else build/PARITY_FAIL. GPU smoke (fps) result in smoke_acp2_summary.txt.
export HOME=/var/tmp/acp2home
B=/mnt/filesystem-g4/tracks/acp; G=$B/runs/gait2_1gpu; GB=$G/build; C=$G/code; PY=$HOME/acp_env/bin/python; rm -f $GB/PARITY_OK $GB/PARITY_FAIL
python3 $GB/check_manifest.py $G/PARITY_MANIFEST.sha256 --code $B/runs/fix31ol_1gpu/code > $GB/manifest_check_acp2.txt 2>&1; m=$?
$PY -m pip freeze > $GB/pip_freeze_acp2.txt; diff -q $G/pip_freeze_acp.txt $GB/pip_freeze_acp2.txt > /dev/null; p=$?
( set -a; . <(grep -v "^#" $G/flags_parity.env); set +a; cd $C; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= \
  timeout 7200 nice -n 10 $PY -m acp.pq3_alt_sim_smoke hash $B/runs/finetune_ft1/cfg/ft_s3_df.json $B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt 60 > $GB/hash_parity_acp2_final.log 2>&1 )
h=$(grep ^HASH $GB/hash_parity_acp2_final.log)
L="$(date -u +%FT%TZ) manifest rc=$m ($(tail -1 $GB/manifest_check_acp2.txt)); pip identical rc=$p; flags-off hash final code on acp2 ${h:5:12} (want 0f9d91db4362); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader) (node acp 580.173.02)"
if [ $m = 0 ] && [ $p = 0 ] && [ "${h:5:12}" = 0f9d91db4362 ]; then echo "$L" > $GB/PARITY_OK; else echo "$L" > $GB/PARITY_FAIL; fi
