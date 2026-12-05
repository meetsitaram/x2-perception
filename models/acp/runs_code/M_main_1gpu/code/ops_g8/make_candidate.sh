#!/usr/bin/env bash
# A robot candidate folder from an exported pair (2026-11-30, morning deliverable): the files deploy/acp/acp_deploy/core.py loads
# (actor.npz, tracker.onnx, planner_attn.onnx) plus adapter_card.json, meta.json, obs_check.npz, the scorecard and sha256 sums.
#   bash make_candidate.sh <pair_dir> <name>      -> /mnt/filesystem-g4/tracks/acp/robot_candidates/<name>/
set -eu
P=$1; N=$2; T=/mnt/filesystem-g4/tracks/acp; C=$T/robot_candidates/$N; PY=/opt/acp_home/acp_env/bin/python
mkdir -p $C
for f in actor.npz planner_attn.onnx adapter_card.json meta.json obs_check.npz; do cp -p $P/$f $C/; done
[ -f $P/tracker.onnx ] && cp -p $P/tracker.onnx $C/ || true    # tracker.onnx is exported on the desktop (needs deploy/acp for its check)
[ -f $T/eval_g8/$N/scorecard.md ] && cp $T/eval_g8/$N/scorecard.md $C/
cd $C && sha256sum $(ls actor.npz tracker.onnx planner_attn.onnx adapter_card.json meta.json obs_check.npz 2>/dev/null) > SHA256SUMS
echo "$C"; cat SHA256SUMS
