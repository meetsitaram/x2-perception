#!/usr/bin/env bash
# TensorBoard on the desktop (2026-11-30; user: "log them"): port 6006, on the home LAN (user, 2026-11-30: "give the web url with the pc ip address"), the desktop straight-4x4 run and the node run's
# synced tb folder; plus the node sync (read-only rsync every 3 min of <node run>/tb and its deploy scores).
#   NODE=<login@address> NODE_RUN=<node run dir> bash tb_serve.sh        (NODE / NODE_RUN empty: desktop run only; addresses never in files)
set -u
NODE=${NODE:-$(bash "$(dirname "$(readlink -f "$0")")/../../../../agentic/scripts/node_addr.sh" "${NODE_NAME:-acp8}" 2>/dev/null)}   # address: agentic/config/nodes.local.json (node_addr.sh)
DESK=${DESK_TB:-$HOME/acp_local_runs/s4x4/tb}; NTB=$HOME/acp_node_tb; mkdir -p "$NTB" "$DESK"
systemctl --user is-active --quiet acp-tb || systemd-run --user --unit acp-tb -p MemoryMax=4G \
  "$HOME/miniconda3/bin/tensorboard" --logdir_spec "desk_s4x4:$DESK,node:$NTB" --host 0.0.0.0 --port 6006 --reload_interval 30
if [ -n "${NODE:-}" ] && [ -n "${NODE_RUN:-}" ]; then
  systemctl --user is-active --quiet acp-tb-sync || systemd-run --user --unit acp-tb-sync -p MemoryMax=1G bash -c \
    "while true; do rsync -a -e 'ssh -o BatchMode=yes -o ConnectTimeout=20' '$NODE:$NODE_RUN/tb/' '$NTB/'; sleep 180; done"
fi
echo "TensorBoard: http://<public-ip>:6006"
