#!/usr/bin/env bash
# Pair export on the desktop (2026-11-30; the steps of ops/export_pair.sh with desktop paths): planner ONNX, tools/handover.py
# (obs_check.npz, adapter card), actor.npz (eval/tools/export_actor.py), card_planner, tracker.onnx (system python3 with onnx).
#   bash desk_export.sh <pair dir holding tracker_ckpt_<it>.pt> <code dir>
set -e
D=$1; C=$2; W=$(cd "$(dirname "$0")/../../../.." && pwd); PY=$HOME/acp_local/env/bin/python
CK=$D/$(ls "$D" | grep tracker_ckpt_ | head -1)
# ACP_FLAGS_FILE (fresh run, 2026-11-30): the run's env flags file (e.g. <run>/flags.env); sourced so the hand-over check (obs_check)
# is recorded on the body / contact model the run trained with (ACP_FOOT_RING, ACP_BOX_SOLREF, ...). Unset: unchanged.
[ -n "${ACP_FLAGS_FILE:-}" ] && { set -a; . <(grep -v "^#" "$ACP_FLAGS_FILE"); set +a; }
export CUDA_VISIBLE_DEVICES= ACP_PLANT=mc_20261024 ACP_TOOLS_DIR=$HOME/acp_local/tools PYTHONPATH=$C
export X2_EXCLUDE_PAIRS=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('x2_exclude_pairs') or '')" "$CK" | tail -1)
cd "$C"
"$PY" - "$CK" "$D/planner_attn.pt" <<'PY'
import sys, torch
from acp import planner as P
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
arch = ck.get("planner_arch") or "attn"; hd = 5 * 99
net = P.build(arch, hd); net.load_state_dict(ck["planner"])
torch.save(dict(net=net.state_dict(), arch=arch, hist_dim=hd, parameters=sum(p.numel() for p in net.parameters()), stats={"note": "desktop export"}, data=ck.get("data"), tracker_iteration=ck["it"]), sys.argv[2])
PY
"$PY" -m acp.planner export "$D/planner_attn.pt" "$D/planner_attn.onnx"
"$PY" tools/handover.py "$CK" "$D" > "$D/handover.out" 2>&1
"$PY" "$W/eval/tools/export_actor.py" "$CK" "$D/actor.npz" --meta "$D/meta.json" --goal-r 0.2 > "$D/export_actor.out" 2>&1
"$PY" tools/card_planner.py "$D" "$D/planner_attn.pt" "$D/planner_attn.onnx" > "$D/card_planner.out" 2>&1
cd "$W" && PYTHONPATH=deploy/acp ${SYS_PY:-$HOME/miniconda3/bin/python3} models/acp_depth/export_tracker_onnx.py "$D/actor.npz" "$D/tracker.onnx" > "$D/tracker_onnx.out" 2>&1
ls "$D/tracker.onnx" "$D/planner_attn.onnx" "$D/actor.npz" > /dev/null && echo "$(date +%FT%T) exported $D"
