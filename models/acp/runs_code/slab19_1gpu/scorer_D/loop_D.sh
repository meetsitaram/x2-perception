#!/usr/bin/env bash
# 2026-12-06 22:30 UTC: slab19D runs on acp8 (8 GPUs, runs/slab19D_8gpu): pairs pair_slab19D_8gpu_<it> on the shared filesystem, read through acp2 (same mount).
# slab19D desktop scorer loop (systemd --user service slab19D-scorer; install_D.sh). Every 10 min: list pair_slab19D_8gpu_<it> with a DONE
# marker on acp2 (read-only ssh), pull new ones to ~/acp_robot_candidates/slab19D_<it>/ (rsync from the node, nothing written there; keeps
# tracker_ckpt_*.pt for the noisy mode), score each once with primary_D.sh (oldest first) -> eval/out/slab19D/primary_<it>.md.
# Also pulls the NIST apparatus data once (read-only) to ~/acp_local/apparatus_D/nist. STATUS = last scored iteration + time.
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
OD=$REPO/eval/out/slab19D; O=$OD/broad; mkdir -p $O
SRC=/mnt/filesystem-g4/tracks/acp/eval
log() { echo "$(date -u +%FT%TZ) loop $*" >> $OD/scorer.log; }
status() { local last; last=$(ls $O/BROADD_DONE_D* 2>/dev/null | sed 's/.*BROADD_DONE_D//' | sort -n | tail -1)
  printf "last scored: %s (%s)\npoll: %s UTC, %s\n" "${last:-none}" "$( [ -n "$last" ] && cat $O/BROADD_DONE_D$last || echo -)" "$(date -u +%FT%TZ)" "$1" > $OD/STATUS; }
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"
  if [ ! -f $HOME/acp_local/apparatus_D/nist/route.json ]; then
    mkdir -p $HOME/acp_local/apparatus_D
    timeout 300 rsync -a -e "$SSH" $A:/mnt/filesystem-g4/data/apparatus/nist $HOME/acp_local/apparatus_D/ >> $OD/scorer.log 2>&1 || log "NIST data pull failed, retry next poll"
  fi
  L=$(timeout 60 $SSH $A "for d in $SRC/pair_slab19D_8gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null)
  rc=$?
  [ $rc -ne 0 ] && [ -z "$L" ] && status "acp2 not reachable or no D pairs yet (rc $rc)"
  for n in $(echo "$L" | sed -n 's/^pair_slab19D_8gpu_0*\([0-9][0-9]*\)$/\1/p' | sort -n); do
    { [ -f $O/BROADD_DONE_D$n ] || [ -f $O/BROADD_FAILED_D$n ]; } && continue
    D=$HOME/acp_robot_candidates/slab19D_$n
    status "pulling D $n"
    if ! timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/pair_slab19D_8gpu_$(printf %06d $n)/ $D/ >> $OD/scorer.log 2>&1; then log "pull D $n failed, retry next poll"; continue; fi
    status "scoring D $n"; log "scoring D $n"
    BROAD_CAPPED=1 bash $S/primary_D.sh $n $D || log "primary D $n FAILED"
    mkdir -p $REPO/eval/out/slab19D/arcs                                  # per-obstacle arc plots (coordinator 2026-12-06), ~2 min
    bash $REPO/models/acp/runs_code/slab19_1gpu/arcs_D/run_arcs.sh $REPO/eval/out/slab19D/broad D$n "D $n" $REPO/eval/out/slab19D/arcs/arcs_$n.png >> $OD/scorer.log 2>&1 || log "arcs D $n FAILED"
  done
  status "idle, next poll in 10 min"
  sleep 600
done
