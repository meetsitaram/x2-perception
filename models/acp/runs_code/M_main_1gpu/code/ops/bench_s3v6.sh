#!/usr/bin/env bash
# Speed and memory of the new terrain (physics raster + 41 per-world wall boxes) at the run's size (user, 2026-11-27: "Speed and
# memory - check them"): 4 iterations of stage 3 from s3_v2/latest.pt with 36,000 envs on data/cfg/stage3v5_sets.json, terrain +
# DR2, no arm command. Out: runs/s3v6_bench/{train.out, metrics.jsonl}; compare iter_s and gpu_mem_gb with s3_v2 / s3_v5.
set -u
T=/mnt/filesystem-g4/tracks/acp; PY=$HOME/acp_env/bin/python; O=$T/runs/s3v6_bench; CK=$T/runs/s3_v2/latest.pt
rm -rf $O; mkdir -p $O; cp $CK $O/latest.pt
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$CK" | tail -1)
cd $T/code && env X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 PYTHONUNBUFFERED=1 timeout 5400 "$PY" -m acp.train \
  --data $T/data/cfg/stage3v5_sets.json --run $O --envs 36000 --iters $((IT0 + 4)) --njmax 450 --resume --heartbeat $O/hb.json \
  --stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
  --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 > $O/train.out 2>&1
echo "rc $?" > $O/DONE
