#!/bin/bash
# slab19WALL_wall_1gpu: ACP_SLAB_FH_MIX back to slab19D's clean:0.6,raw:0.3,script:0.1 (coordinator 2026-12-08, docs/FINDINGS.md X34: clean:1.0
# pairs fall in the deploy loop). The gate was already running with the old flags; FH_MIX is not read by the gate (cache keys: data files +
# code + trained families + ACP_SEEN_TALL_WALLS), so: wait for "realism gate ok", stop the training it starts, set the flag, restart run.sh
# (the gate re-runs from its caches) and the smoke watcher.
B=/mnt/filesystem-g4/tracks/acp; N=$B/runs/slab19WALL_wall_1gpu; E=$B/dev/slab19WALL2; L=$E/switch_fhmix.log; FL=$N/flags_slab19WALL_wall.env
log(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
log "waiting for the gate"
until grep -q "realism gate ok" $N/progress.log; do grep -q "REALISM GATE REFUSED" $N/progress.log && { log "gate refused: nothing switched"; exit 3; }; sleep 20; done
tmux kill-session -t slab19WALL_wall_smoke 2>/dev/null
tmux kill-session -t slab19WALL_wall_train 2>/dev/null; sleep 3
for p in $(pgrep -f "[a]cp.train --data $N/"); do kill -TERM $p; done; sleep 20
for p in $(pgrep -f "[a]cp.train --data $N/"); do kill -KILL $p; done; sleep 5
ls $N/ckpt_0[0-9]*.pt 2>/dev/null | grep -v ckpt_start && { log "a checkpoint was written before the switch: stopping here"; exit 4; }
[ "$(sha256sum $N/latest.pt | cut -d' ' -f1)" = "$(cut -d' ' -f1 $N/START_SHA)" ] || { log "latest.pt changed: stopping here"; exit 4; }
mkdir -p $N/_pre_fhmix; mv $N/train.out $N/metrics.jsonl $N/log.jsonl $N/_pre_fhmix/ 2>/dev/null
printf '\n# 2026-12-08 (coordinator, docs/FINDINGS.md X34): foothold mix back to slab19D (P2w2 flags carry clean:1.0; such pairs fall in the deploy loop)\nACP_SLAB_FH_MIX=clean:0.6,raw:0.3,script:0.1\n' >> $FL
grep -q "^ACP_SLAB_FH_MIX=clean:0.6" $E/flags_slab19WALL.env || printf '\n# 2026-12-08 (coordinator, docs/FINDINGS.md X34): foothold mix back to slab19D for this experiment\nACP_SLAB_FH_MIX=clean:0.6,raw:0.3,script:0.1\n' >> $E/flags_slab19WALL.env
echo "$(date -u +%FT%TZ) FH_MIX switch: flags + ACP_SLAB_FH_MIX=clean:0.6,raw:0.3,script:0.1; restart (gate from cache)" >> $N/progress.log
rm -f $N/FAILED $N/DONE
tmux new-session -d -s slab19WALL_wall_train "HOME=$HOME bash $N/run.sh"
tmux new-session -d -s slab19WALL_wall_smoke "HOME=$HOME bash $E/smoke_watch_WALL.sh $N wall"
log "restarted with clean:0.6,raw:0.3,script:0.1"
