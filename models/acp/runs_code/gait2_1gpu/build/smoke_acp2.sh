#!/bin/bash
# gait2 parity smoke on node acp2 (2026-12-03). HOME=/var/tmp/acp2home (the real home is root-owned on acp2; the venv lives there,
# pip freeze identical to node acp). (1) CPU flags-off hash: flags_parity.env, gait2 code, cfg v5z, ckpt_031000, 60 steps == 0f9d91db4362
# (node acp, fix31ol tests); (2) GPU: 50 iterations of the parity set-up (flags_parity.env, cfg v5z, same train arguments as run.sh) from
# ckpt_031000 in smoke_parity/ (walk log / probe / heartbeat there), then stop; fps vs fix31_1gpu's first 50 iterations.
# Writes build/smoke_acp2_summary.txt, build/DONE_smoke_acp2. Never touches fix31_1gpu / fix31ol_1gpu.
export HOME=/var/tmp/acp2home
B=/mnt/filesystem-g4/tracks/acp; G=$B/runs/gait2_1gpu; GB=$G/build; S=$G/smoke_parity; PY=$HOME/acp_env/bin/python; C=$G/code; FT=$B/runs/finetune_ft1
CFG=$FT/cfg/ft_s3_df.json; CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; O=$GB/smoke_acp2_summary.txt; : > $O; rm -f $GB/DONE_smoke_acp2
say(){ echo "$*" >> $O; }
say "acp2 smoke $(date -u +%FT%TZ); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
( set -a; . <(grep -v "^#" $G/flags_parity.env); set +a; cd $C; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= \
  timeout 7200 nice -n 10 $PY -m acp.pq3_alt_sim_smoke hash $CFG $CK31 60 > $GB/hash_parity_acp2.log 2>&1 )
h=$(grep ^HASH $GB/hash_parity_acp2.log); say "CPU flags-off hash on acp2 = ${h:5:12} (node acp 0f9d91db4362) match=$([ "${h:5:12}" = 0f9d91db4362 ] && echo yes || echo NO)"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then say "GPU busy: smoke refused"; touch $GB/DONE_smoke_acp2; exit 2; fi
mkdir -p $S; [ -f $S/latest.pt ] && { say "smoke_parity/latest.pt exists: refused (remove smoke_parity first)"; touch $GB/DONE_smoke_acp2; exit 2; }
cp $CK31 $S/latest.pt; cp $B/runs/s3_ft1/approach_state.json $S/
( set -a; . <(grep -v "^#" $G/flags_parity.env); set +a
  export ACP_POOL_WALKLOG=$S/walks.jsonl ACP_POOL_PROBE_DIR=$S/probe
  env | grep -E "^ACP_|^X2_" | sort > $S/flags_used.txt
  cd $C; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$C timeout 3600 $PY -m acp.train --data $CFG --run $S --envs 12000 --iters 31050 --njmax 450 --resume --stage 3 --init $FT/init_ckpt_023000.pt --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --replay 1000000 --rec-envs 1500 --probe-envs 90 --gate-signal probe --ramp-gate 0 --seed 0 --ckpt-every 250 --nconmax 64 --heartbeat $S/hb.json >> $S/train.out 2>&1 )
say "GPU smoke train exit $?"
fps(){ grep -E "^it 310[0-4][0-9] fps|^it 31050 fps" $1 | sed 's/.* fps \([0-9]*\).*/\1/' | tr "\n" " "; }
say "fps acp2 (it 31010-31050): $(fps $S/train.out)"
say "fps node acp fix31_1gpu (same its): $(fps $B/runs/fix31_1gpu/train.out)"
say "first log line acp2: $(grep -m1 '^it 310' $S/train.out | cut -c1-200)"
say "first log line acp : $(grep -m1 '^it 310' $B/runs/fix31_1gpu/train.out | cut -c1-200)"
grep -n "Traceback\|Error" $S/train.out | head -3 >> $O
say "DONE $(date -u +%FT%TZ)"; touch $GB/DONE_smoke_acp2
