#!/usr/bin/env bash
# The ONE place scripts get a node's address from (2026-11-30, LAUNCH agent; the 8-GPU node's public address changes at every start).
#   agentic/scripts/node_addr.sh <node>          -> login@address      (e.g. node_addr.sh acp8)
#   agentic/scripts/node_addr.sh <node> --ip     -> address only
#   agentic/scripts/node_addr.sh <node> --key    -> ssh key path
# Source: agentic/config/nodes.local.json (git-ignored; never commit addresses or logins): "nodes": {name: address},
# "logins": {name: login} (default "ssh_user"), "ssh_keys": {name: path} (default "ssh_key"). An environment variable
# NODE_ADDR_<NAME> (e.g. NODE_ADDR_ACP8=login@address) overrides the file for one call.
# After a start of the 8-GPU node: agentic/scripts/set_node_ip.sh acp8 (reads the new address from the cloud CLI, writes the file).
set -eu
N=${1:?node name}; MODE=${2:-}
V="NODE_ADDR_$(echo "$N" | tr '[:lower:]' '[:upper:]')"
if [ -n "${!V:-}" ] && [ -z "$MODE" ]; then echo "${!V}"; exit 0; fi
C=${NODES_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../config" && pwd)/nodes.local.json}
[ -f "$C" ] || { echo "node_addr: $C not found" >&2; exit 2; }
python3 - "$C" "$N" "$MODE" <<'EOF'
import json, os, sys
c, n, mode = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
ip = (c.get("nodes") or {}).get(n)
if not ip:
    sys.exit("node_addr: no address for %r in nodes.local.json" % n)
login = (c.get("logins") or {}).get(n) or c.get("ssh_user")
key = os.path.expanduser((c.get("ssh_keys") or {}).get(n) or c.get("ssh_key") or "~/.ssh/id_ed25519")
print(ip if mode == "--ip" else key if mode == "--key" else "%s@%s" % (login, ip))
EOF
