#!/usr/bin/env bash
# install_pair.sh: copy an ACP pair (planner + tracker) to PC2's models/acp/, keeping the current one as a backup (2026-11-30).
# Run ONLY on the user's word ("install"), with the robot limp / powered for a dry run afterwards (RULES.md 2 and 4).
# Copies files only: starts and stops nothing on the robot.
#   bash install_pair.sh PAIR_DIR ROBOT_IP            e.g. ~/acp_robot_candidates/s4x4_025250 <ROBOT_IP>
#   challenge model (2026-12-09): bash install_pair.sh ~/acp_deploy_bundles/nist_challenge/models/acp <ROBOT_IP>
#   bash install_pair.sh --restore BACKUP_NAME ROBOT_IP   puts a backup back (models/acp_bak_<name>)
# ROBOT_IP: scan the Wi-Fi first and match the host key (memory: x2-pc2-realsense-access).
# Needs ROBOT_USER (PC2 login) and ROBOT_HOSTKEY_ALIAS (the address the host key is stored under) in the environment.
set -euo pipefail
: "${ROBOT_USER:?set ROBOT_USER}" "${ROBOT_HOSTKEY_ALIAS:?set ROBOT_HOSTKEY_ALIAS}"
SSH_OPTS=(-i "$HOME/.ssh/id_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=$ROBOT_HOSTKEY_ALIAS)
X2P=/home/$ROBOT_USER/x2-perception
FILES=(actor.npz planner_attn.onnx tracker.onnx adapter_card.json meta.json)
if [ "${1:-}" = "--restore" ]; then
  B=$2; H=$ROBOT_USER@$3
  ssh "${SSH_OPTS[@]}" "$H" "test -d $X2P/models/acp_bak_$B && cp -a $X2P/models/acp_bak_$B/. $X2P/models/acp/ && cd $X2P/models/acp && sha256sum ${FILES[*]} 2>/dev/null"
  exit 0
fi
P=$1; H=$ROBOT_USER@$2
for f in "${FILES[@]}"; do [ -f "$P/$f" ] || { echo "missing $P/$f"; exit 1; }; done
TAG=$(date +%Y%m%d_%H%M%S)
ssh "${SSH_OPTS[@]}" "$H" "cp -a $X2P/models/acp $X2P/models/acp_bak_$TAG && echo backup models/acp_bak_$TAG"
scp -q "${SSH_OPTS[@]}" "${FILES[@]/#/$P/}" "$H:$X2P/models/acp/"
LOCAL=$(cd "$P" && sha256sum "${FILES[@]}")
REMOTE=$(ssh "${SSH_OPTS[@]}" "$H" "cd $X2P/models/acp && sha256sum ${FILES[*]}")
if [ "$LOCAL" = "$REMOTE" ]; then echo "installed $(basename "$P"), sha256 match:"; echo "$REMOTE"; else echo "SHA MISMATCH"; diff <(echo "$LOCAL") <(echo "$REMOTE"); exit 1; fi
echo "restore with: bash $0 --restore $TAG <ROBOT_IP>"
