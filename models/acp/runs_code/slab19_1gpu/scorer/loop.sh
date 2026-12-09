#!/usr/bin/env bash
# slab19 desktop scorer loop (runs as the systemd --user service slab19-scorer; install.sh). Every 10 min: list pair_slab19_1gpu_r2_<it>
# with a DONE marker on acp2 (read-only ssh), pull new ones to ~/acp_robot_candidates/slab19_<it>/ (rsync from the node, nothing written
# there), score each once (score_one.sh; DONE_<it> / FAILED_<it> in eval/out/slab19), oldest first. STATUS = last scored iteration + time.
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=$REPO/eval/out/slab19; mkdir -p $O
SRC=/mnt/filesystem-g4/tracks/acp/eval
log() { echo "$(date -u +%FT%TZ) loop $*" >> $O/scorer.log; }
status() { local last; last=$(ls $O/DONE_* 2>/dev/null | sed 's/.*DONE_//' | sort -n | tail -1)
  printf "last scored: %s (%s)\npoll: %s UTC, %s\n" "${last:-none}" "$( [ -n "$last" ] && cut -d' ' -f2- $O/DONE_$last || echo -)" "$(date -u +%FT%TZ)" "$1" > $O/STATUS; }
log "start (pid $$)"
while true; do
  A=$(bash $REPO/agentic/scripts/node_addr.sh acp2 2>/dev/null); K=$(bash $REPO/agentic/scripts/node_addr.sh acp2 --key 2>/dev/null)
  SSH="ssh -i $K -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"
  L=$(timeout 60 $SSH $A "for d in $SRC/pair_slab19_1gpu_r2_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null)
  rc=$?
  if [ $rc -ne 0 ] && [ -z "$L" ]; then status "acp2 not reachable or no pairs yet (rc $rc)"; L=""; fi
  todo=0
  for n in $(echo "$L" | sed -n 's/^pair_slab19_1gpu_r2_0*\([0-9][0-9]*\)$/\1/p' | sort -n); do
    [ -f $O/DONE_$n ] || [ -f $O/FAILED_$n ] && continue
    todo=1; D=$HOME/acp_robot_candidates/slab19_$n
    status "pulling $n"
    if ! timeout 900 rsync -a --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/pair_slab19_1gpu_r2_$(printf %06d $n)/ $D/ >> $O/scorer.log 2>&1; then log "pull $n failed, retry next poll"; continue; fi
    status "scoring $n"; log "scoring $n"
    SLAB19_CAPPED=1 bash $S/score_one.sh $n $D || log "score $n FAILED"
  done
  # arm B (desktop 5090, slab19B_1gpu): pairs exported locally to ~/acp_local/slab19B/eval/pair_slab19B_<it>/ (DONE); outputs eval/out/slab19B
  OB=$REPO/eval/out/slab19B; mkdir -p $OB
  for d in $HOME/acp_local/slab19B/eval/pair_slab19B_[0-9]*; do
    [ -f $d/DONE ] || continue; n=$((10#$(basename $d | sed 's/pair_slab19B_//')))
    [ -f $OB/DONE_$n ] || [ -f $OB/FAILED_$n ] && continue
    status "scoring B $n"; log "scoring B $n"
    SLAB19_CAPPED=1 SLAB19_OUT=$OB SLAB19_ARM=B SLAB19_BASE=$O/runs/32500/analysis bash $S/score_one.sh $n $d || log "score B $n FAILED"
  done
  # arm C (slab19C_1gpu on acp2 since 2026-12-06, coordinator: run it there): pairs pair_slab19C_1gpu_<it> pulled read-only like arm A's
  # to ~/acp_robot_candidates/slab19C_<it>/; outputs eval/out/slab19C
  OC=$REPO/eval/out/slab19C; mkdir -p $OC
  LC=$(timeout 60 $SSH $A "for d in $SRC/pair_slab19C_1gpu_[0-9]*; do [ -f \$d/DONE ] && basename \$d; done" 2>/dev/null)
  # 2026-12-06 (eval monitor, coordinator: "wire the broad eval into the slab19C scorer as the primary score"): every C pair also gets
  # broad_C.sh (100 random approaches, deterministic + noisy) -> eval/out/slab19C/primary_<it>.md (broad first, narrow table second).
  # The pull keeps tracker_ckpt_*.pt (23 MB, the policy's log_std for the noisy run); other .pt files stay excluded.
  for n in $(echo "$LC" | sed -n 's/^pair_slab19C_1gpu_0*\([0-9][0-9]*\)$/\1/p' | sort -n); do
    narrow=1; broad=1
    { [ -f $OC/DONE_$n ] || [ -f $OC/FAILED_$n ]; } && narrow=0
    { [ -f $OC/broad/BROAD_DONE_C$n ] || [ -f $OC/broad/BROAD_FAILED_C$n ]; } && broad=0
    [ $narrow = 0 ] && [ $broad = 0 ] && continue
    D=$HOME/acp_robot_candidates/slab19C_$n
    status "pulling C $n"
    if ! timeout 900 rsync -a --include="tracker_ckpt_*.pt" --exclude="*.pt" --exclude="pair_eval_*" -e "$SSH" $A:$SRC/pair_slab19C_1gpu_$(printf %06d $n)/ $D/ >> $O/scorer.log 2>&1; then log "pull C $n failed, retry next poll"; continue; fi
    if [ $narrow = 1 ]; then
      status "scoring C $n"; log "scoring C $n"
      SLAB19_CAPPED=1 SLAB19_OUT=$OC SLAB19_ARM=C SLAB19_BASE=$O/runs/32500/analysis bash $S/score_one.sh $n $D || log "score C $n FAILED"
    fi
    if [ $broad = 1 ]; then
      status "broad eval C $n"; log "broad eval C $n"
      BROAD_CAPPED=1 bash $S/broad_C.sh $n $D || log "broad C $n FAILED"
    fi
  done
  status "idle, next poll in 10 min"
  sleep 600
done
