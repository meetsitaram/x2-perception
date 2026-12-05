#!/usr/bin/env bash
# Refresh a node's public address in agentic/config/nodes.local.json after the node was (re)started (2026-11-30, LAUNCH agent).
#   agentic/scripts/set_node_ip.sh acp8                 read the address from the cloud CLI (instance name in nodes.local.json
#                                                       "instance_names": {"acp8": ...}, project in "provider_project")
#   agentic/scripts/set_node_ip.sh acp8 <address>       set it by hand (when the CLI needs an interactive login)
# Read-only towards the cloud: it never starts, stops or changes an instance. Prints only "updated <node>", never the address.
# Also copies the file to the shared filesystem copy when that is mounted (/mnt/filesystem-g4/perception-agents/config/).
set -eu
N=${1:?node name}; IP=${2:-}
C=${NODES_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../config" && pwd)/nodes.local.json}
if [ -z "$IP" ]; then
  read -r PROJ INST < <(python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['provider_project'], (c.get('instance_names') or {}).get(sys.argv[2], ''))" "$C" "$N")
  [ -n "$INST" ] || { echo "set_node_ip: add \"instance_names\": {\"$N\": \"<instance name>\"} to nodes.local.json, or pass the address" >&2; exit 2; }
  J=$(timeout 90 nebius compute instance get-by-name --parent-id "$PROJ" --name "$INST" --format json) \
    || { echo "set_node_ip: cloud CLI failed or timed out (interactive login needed?); pass the address by hand" >&2; exit 3; }
  IP=$(printf '%s' "$J" | python3 -c "
import json, sys
d = json.load(sys.stdin); st = d.get('status', {})
assert st.get('state') in ('RUNNING', 'running', None), 'instance state %s' % st.get('state')
for nic in st.get('network_interfaces', []):
    a = (nic.get('public_ip_address') or {}).get('address', '')
    if a: print(a.split('/')[0]); break
")
  [ -n "$IP" ] || { echo "set_node_ip: no public address yet (instance still starting?)" >&2; exit 4; }
fi
python3 - "$C" "$N" "$IP" <<'EOF'
import json, sys
p, n, ip = sys.argv[1:]
c = json.load(open(p)); c.setdefault("nodes", {})[n] = ip
json.dump(c, open(p, "w"), indent=1)
EOF
S=/mnt/filesystem-g4/perception-agents/config
[ -d "$S" ] && cp "$C" "$S/nodes.local.json" 2>/dev/null || true
echo "updated $N"
