#!/bin/bash
# Z queue waiter (2026-12-04, docs/findings/PACE_ZONE_20261204.md). One per 1-GPU node (acp, acp2); never stops anything; never uses acp8.
# Usage: zq_wait.sh LABEL GATE_RUN     LABEL = acp | acp2; GATE_RUN = the run this node must first see end ON ITS OWN (H_lean_1gpu on acp),
#   or - for none (acp2: the main run T_anchor_1gpu is there; only the FREE_acp2 marker opens the gate).
# First gate: runs/GATE_RUN has DONE or FAILED, or dev/pace_zone/FREE_<LABEL> exists (the coordinator touches it after moving the
#   main run off this node; the main run is never judged "over" from a quiet GPU alone).
# Then, each time the node is free (no "python -m acp.train" by ps, never pgrep -f; no GPU compute app; 3 checks 20 s apart) it claims the
#   next unclaimed run of ORDER (mkdir dev/pace_zone/claims/<name> on the shared filesystem: one node per run), launches it with
#   launch_Z.sh, waits for its DONE / FAILED, and repeats until ORDER is used up.
# Cancel: touch dev/pace_zone/WAITER_CANCEL (both nodes), or tmux kill-session -t zq_wait on one node.
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/pace_zone; H=$1; L=$D/zq_$H.log; GATE=$B/runs/$2
ORDER="Z_pace Z_ctrl2 Z_zone Z_open Z_anchor_pace"
mkdir -p $D/claims
log(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
cancel(){ [ -f $D/WAITER_CANCEL ] && { log "cancelled (WAITER_CANCEL)"; exit 0; }; }
free3(){ ok=0; while [ $ok -lt 3 ]; do cancel
    if ! ps -eo cmd | grep -qE "python -m [a]cp\.train" && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then ok=$((ok+1)); sleep 20; else ok=0; sleep 30; fi; done; }
log "waiter on $H: first gate $2 DONE / FAILED or $D/FREE_$H; order $ORDER"
until { [ "$2" != - ] && { [ -f $GATE/DONE ] || [ -f $GATE/FAILED ]; }; } || [ -f $D/FREE_$H ]; do cancel; sleep 30; done
log "first gate passed ($(ls $GATE 2>/dev/null | grep -E '^(DONE|FAILED)$' | tr '\n' ' ')$([ -f $D/FREE_$H ] && echo FREE_$H))"
while :; do
  free3
  [ -f $D/TESTS_GREEN ] || { log "no TESTS_GREEN: nothing launched; waiter ends"; exit 3; }
  R=""; for n in $ORDER; do [ -e $B/runs/${n}_1gpu ] && continue; mkdir $D/claims/$n 2>/dev/null && { R=$n; break; }; done
  [ -z "$R" ] && { log "queue used up; waiter ends"; exit 0; }
  echo "$H $(date -u +%FT%TZ)" > $D/claims/$R/by
  log "node free; launching $R"
  bash $D/launch_Z.sh $R >> $L 2>&1; rc=$?; log "launcher $R rc=$rc"
  [ $rc = 0 ] || { log "launch of $R failed; waiter ends (claim kept: remove claims/$R to retry)"; exit 4; }
  until [ -f $B/runs/${R}_1gpu/DONE ] || [ -f $B/runs/${R}_1gpu/FAILED ]; do cancel; sleep 60; done
  log "$R ended ($(ls $B/runs/${R}_1gpu | grep -E '^(DONE|FAILED)$' | tr '\n' ' '))"
done
