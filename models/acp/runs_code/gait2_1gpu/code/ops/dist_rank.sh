#!/bin/bash
# One rank of a multi-GPU ACP run (acp/dist.py), started by torchrun (supervise.sh does it when ACP_NGPU > 1):
#   ACP_TRAIN_ARGS="--data ... --run ... --envs <TOTAL> ..." torchrun --standalone --nproc_per_node 4 --no-python bash ops/dist_rank.sh $PY
# ACP_GPUS: the node's GPU ids for ranks 0..n-1 (default 0..n-1). Each rank sees only its GPU (device stays "cuda", so warp and
# the CUDA graph need no change) and is pinned to that GPU's NUMA node (on the 8-GPU node: GPUs 0-3 -> node 0 = CPUs 0-95,
# GPUs 4-7 -> node 1 = CPUs 96-191). Rank > 0 output goes to $ACP_RANK_LOG_DIR/rank<r>.out when set (rank 0 to the usual log).
set -u
PY=$1; shift
IFS=, read -r -a GPUS <<< "${ACP_GPUS:-$(seq -s, 0 $((LOCAL_WORLD_SIZE - 1)))}"
GPU=${GPUS[$LOCAL_RANK]}
NODE=$((GPU / ${ACP_GPUS_PER_NUMA:-4}))
export CUDA_VISIBLE_DEVICES=$GPU ACP_DIST=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# training arguments come in ACP_TRAIN_ARGS (word-split) when set: torchrun's own parser rejects training flags that are prefixes of
# its options (2026-11-30: "--run" is ambiguous with --run-path), so they cannot follow the script on torchrun's command line
if [ -n "${ACP_TRAIN_ARGS:-}" ]; then CMD=("$PY" -m acp.train $ACP_TRAIN_ARGS); else CMD=("$PY" "$@"); fi
if command -v numactl >/dev/null && numactl --hardware 2>/dev/null | grep -q "^node $NODE cpus"; then
  CMD=(numactl --cpunodebind="$NODE" --membind="$NODE" "${CMD[@]}")
fi
if [ "$RANK" -gt 0 ] && [ -n "${ACP_RANK_LOG_DIR:-}" ]; then
  exec "${CMD[@]}" >> "$ACP_RANK_LOG_DIR/rank$RANK.out" 2>&1
fi
exec "${CMD[@]}"
