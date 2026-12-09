#!/bin/bash
# acp8: start slab19D_8gpu within ~10 s of the desktop SMOKE_OK (dev/slab19D8/SMOKE_OK_DESKTOP, copied by the desktop forwarder);
# refuses on DESKTOP_FAILED or a missing node gate (HASH_OK, GATE8_OK, SMOKE8_OK, PARITY_OK). Runs launch8.sh DRY=1 first, then for real.
# Usage (acp8, uid 1001, tmux): sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home tmux new -d -s slab19D8_arm "bash arm8.sh"
set -u
E8=/mnt/filesystem-g4/tracks/acp/dev/slab19D8; ST=$E8/chain.status
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
# 2026-12-06 23:00 UTC (coordinator, user "Holding up too long"): launch on the node gates only (GATE8_OK = cfg md5s r3 + realism gate,
# SMOKE8_OK = 8-rank smoke, PARITY_OK); the desktop smoke3 and the flags-off hashes run in parallel as checks (a failure stops the run)
say "arm8: waiting for the node gates GATE8_OK SMOKE8_OK PARITY_OK"
while :; do ok=1; for f in GATE8_OK SMOKE8_OK PARITY_OK; do [ -f $E8/$f ] || ok=0; done; [ $ok = 1 ] && break
  grep -q FAILED $E8/gate8.status && { say "REFUSED: node gate failed: $(grep FAILED $E8/gate8.status | tail -1)"; exit 7; }
  [ -f $E8/DESKTOP_FAILED ] && { say "REFUSED: desktop smoke failed"; exit 1; }; sleep 10; done
DRY=1 DRY_MARKERS=1 bash $E8/launch8.sh >> $ST 2>&1 || { say "REFUSED: launch8 dry run failed"; exit 5; }
bash $E8/launch8.sh >> $ST 2>&1 && say "launched" || say "FAILED: launch8"
