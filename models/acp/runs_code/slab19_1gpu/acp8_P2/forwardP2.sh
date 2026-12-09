#!/bin/bash
# slab19P2 desktop forwarder (unit slab19P2-forward): every 2 min copies the desktop check results to acp8 dev/slab19P2 (as uid 1001) and,
# once slab19D_8gpu is DONE, the start pick:
#   ~/acp_local/slab19P2/hash/HASH_OK          -> HASH_OK            (flags-off hash of the P2 code = slab19D's desktop hash)
#   STATUS "SMOKE_P2 OK" + SMOKE_DONE           -> DESKTOP_SMOKE_OK   (desktop smoke: planner trained, p2 metrics)
#   LABELS_OK                                    -> LABELS_OK          (label path on a recorded episode)
#   HASH_FAILED / a FAILED smoke / label test    -> DESKTOP_FAILED     (armP2 refuses)
#   eval/out/slab19D/BEST "best pair <it>: ...; pairs [..]": complete = every pair_slab19D_8gpu_<it> with DONE (none .fail-only missing)
#   is in the list and the list holds the run's last checkpoint (37,500) -> START_PICK "<it> complete ..."; before that BEST_PARTIAL.
# Stops after START_PICK is written. Log ~/acp_local/slab19P2/forward.log.
set -u
H=$HOME/acp_local/slab19P2; N8=$HOME/acp_local/slab19D/n8.sh; REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../../../.." && pwd)
P=/mnt/filesystem-g4/tracks/acp/dev/slab19P2; DR=/mnt/filesystem-g4/tracks/acp/runs/slab19D_8gpu; EV=/mnt/filesystem-g4/tracks/acp/eval
END=${END_IT:-37500}
log(){ echo "$(date -u +%FT%TZ) $*" >> $H/forward.log; }
put(){ printf '%s\n' "$2" | timeout 60 $N8 "sudo setpriv --reuid=1001 --regid=1001 --clear-groups tee $P/$1 > /dev/null" && log "put $1: $2"; }
sent(){ [ -f $H/.sent_$1 ]; }; mark(){ touch $H/.sent_$1; }
log "forwarder start"
while :; do
  if [ -f $H/hash/HASH_OK ] && ! sent HASH_OK; then put HASH_OK "$(cat $H/hash/HASH_OK)" && mark HASH_OK; fi
  if [ -f $H/hash/HASH_FAILED ] && ! sent DESKTOP_FAILED; then put DESKTOP_FAILED "hash: $(cat $H/hash/HASH_FAILED)" && mark DESKTOP_FAILED; fi
  if [ -f $H/SMOKE_DONE ] && grep -q "SMOKE_P2 OK" $H/STATUS && ! sent DESKTOP_SMOKE_OK; then put DESKTOP_SMOKE_OK "$(grep 'SMOKE_P2 OK' $H/STATUS | tail -1)" && mark DESKTOP_SMOKE_OK; fi
  if grep -q "FAILED" $H/STATUS 2>/dev/null && ! sent DESKTOP_FAILED; then put DESKTOP_FAILED "desktop smoke: $(grep FAILED $H/STATUS | tail -1)" && mark DESKTOP_FAILED; fi
  if [ -f $H/LABELS_OK ] && ! sent LABELS_OK; then put LABELS_OK "$(tail -2 $H/test_labels.out | tr '\n' ' ')" && mark LABELS_OK; fi
  if [ -f $REPO/eval/out/slab19D/BEST ]; then
    S=$(timeout 60 $N8 "sudo setpriv --reuid=1001 --regid=1001 --clear-groups bash -c '[ -f $DR/DONE ] && echo DONE; for d in $EV/pair_slab19D_8gpu_[0-9]*; do [ -f \$d/DONE ] && echo P \${d##*_}; [ -f \$d/.fail ] && echo F \${d##*_}; done'" 2>/dev/null)
    R=$(python3 - "$REPO/eval/out/slab19D/BEST" "$END" <<'PY' "$S"
import ast, re, sys
best = open(sys.argv[1]).read().strip(); end = int(sys.argv[2]); s = sys.argv[3].split("\n")
m = re.match(r"best pair (\d+): (.*); pairs (\[.*\])", best)
if not m:
    print("NONE bad BEST format"); sys.exit()
it, pairs = int(m.group(1)), set(ast.literal_eval(m.group(3)))
done = "DONE" in s
node = sorted(int(x.split()[1]) for x in s if x.startswith("P "))
fail = sorted(int(x.split()[1]) for x in s if x.startswith("F "))
miss = [p for p in node if p not in pairs]
kind = "complete" if (done and end in node and not miss) else "partial"
print(kind, it, "%s | scored %s | node pairs %s | not scored %s | export failed %s | run %s" % (m.group(2), sorted(pairs), node, miss, fail, "DONE" if done else "running"))
PY
)
    k=${R%% *}; rest=${R#* }
    if [ "$k" = complete ]; then put START_PICK "$rest" && { log "start pick forwarded; exit"; exit 0; }
    elif [ "$k" = partial ] && [ "$rest" != "$(cat $H/.last_partial 2>/dev/null)" ]; then put BEST_PARTIAL "$rest" && echo "$rest" > $H/.last_partial; fi
  fi
  sleep 120
done
