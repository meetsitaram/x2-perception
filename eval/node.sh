#!/bin/bash
# Run a read-only command on a node, or rsync to/from the shared filesystem, without an address in the repo.
#   bash eval/node.sh run acp 'ls /mnt/filesystem-g4/status'
#   bash eval/node.sh target acp          -> prints login@address (for rsync)
# The address and login come from agentic/config/nodes.local.json (git-ignored).
cd "$(dirname "$0")/.."
T=$(bash agentic/scripts/node_addr.sh "$2" | tr -d '\r')          # per-node login (acp8: its own) from nodes.local.json
K=$(python -c "import json;n=json.load(open('agentic/config/nodes.local.json'));print((n.get('ssh_keys') or {}).get('$2', ''))" | tr -d '\r'); K=${K/#\~/$HOME}
SSH="ssh -i ${K:-$HOME/.ssh/nebius_corpus} -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15"
case "$1" in
  target) echo "$T" ;;
  run) $SSH "$T" "$3" 2> >(grep -v -E "WARNING|vulnerable|upgraded" >&2) ;;
esac
