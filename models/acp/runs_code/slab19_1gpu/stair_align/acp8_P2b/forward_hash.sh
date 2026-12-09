#!/bin/bash
# desktop: forward ~/acp_local/slab19SA/hash HASH_SA_OK / HASH_SA_FAILED (+ SUMMARY) to acp8 dev/slab19P2b (uid 1001). One shot.
REPO=$(cd "$(dirname "$(readlink -f "$0")")"/../../../../../.. && pwd); H=$HOME/acp_local/slab19SA/hash
until [ -f $H/HASH_SA_OK ] || [ -f $H/HASH_SA_FAILED ]; do sleep 30; done
M=HASH_SA_OK; [ -f $H/HASH_SA_FAILED ] && M=HASH_SA_FAILED
A=$(bash $REPO/agentic/scripts/node_addr.sh acp8); K=$(bash $REPO/agentic/scripts/node_addr.sh acp8 --key)
for i in 1 2 3 4 5; do
  ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 $A "cd /tmp && sudo -n setpriv --reuid=1001 --regid=1001 --clear-groups tee /mnt/filesystem-g4/tracks/acp/dev/slab19P2b/$M > /dev/null" < $H/SUMMARY && { echo "$(date -u +%FT%TZ) forwarded $M" >> $H/forward.log; exit 0; }
  sleep 60
done
echo "$(date -u +%FT%TZ) forward $M FAILED" >> $H/forward.log; exit 1
