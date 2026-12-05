#!/bin/bash
# gaitall_tg_1gpu launch, node acp3 (2026-12-03). Run C continued with the turn-station gate (ACP_TURN_GATE=1).
# Usage:  START_IT=32500 bash launch_tg.sh     (or START_IT=34250; required, no default: the start is decided with the user)
# C was stopped by its stop rule at 14:38 UTC (coordinator); this script only refuses if a C trainer is still alive.
# Refuses unless: tg tests all green (build/tests_summary_tg.txt), the backup of C (backups/gaitall_1gpu_20261203/SHA256SUMS) holds
# ckpt_<START_IT>.pt and verifies, GPU free, no acp.train alive, no gaitall_tg_* tmux, no latest.pt here.
# Then: latest.pt + ckpt_<START_IT>.pt = verified copy of the backup (START_IT, START_SHA), C's approach_state.json / zone_state.json;
# tmux gaitall_tg_train (run.sh), gaitall_tg_export, gaitall_tg_watch (F31_BASE_SELF=1, fallback flags_gaitall_tg_gentle.env).
export HOME=/var/tmp/acp3home
B=/mnt/filesystem-g4/tracks/acp; C=$B/runs/gaitall_1gpu; N=$B/runs/gaitall_tg_1gpu; S=$N/build/tests_summary_tg.txt
BK=$B/backups/gaitall_1gpu_20261203
FL=$N/flags_gaitall_tg.env; FBK=$N/flags_gaitall_tg_gentle.env; END=${TG_END:-40000}
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
[ -n "${START_IT:-}" ] || { echo "START_IT not set (32500 or 34250)"; exit 1; }
CK=ckpt_$(printf %06d $START_IT).pt
[ -x $HOME/acp_env/bin/python ] || { log "launch refused: no venv"; exit 2; }
[ -f $N/build/DONE_tests ] && grep -q "^DONE" $S || { log "launch refused: tg tests not finished"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|runs=NO|^FAIL|STAGE3_SETTINGS NO" $S && { log "launch refused: a test failed ($S)"; exit 3; }
grep -q "^realism_gate rc=0" $S || { log "launch refused: realism gate not green"; exit 3; }
grep -q "^turn_gate_sim_smoke gate on rc=0" $S || { log "launch refused: turn-gate smoke not green"; exit 3; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
for s in gaitall_tg_train gaitall_tg_export gaitall_tg_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -e $N/latest.pt ] && { log "launch refused: latest.pt exists here"; exit 4; }
[ -f $BK/$CK ] && grep -q " $CK\$" $BK/SHA256SUMS || { log "launch refused: $CK not in the backup $BK"; exit 6; }
( cd $BK && grep -E " ($CK|approach_state.json|zone_state.json)\$" SHA256SUMS | sha256sum -c - > /dev/null ) || { log "launch refused: backup checksum failed"; exit 6; }
cp $BK/$CK $N/latest.pt; cp $BK/$CK $N/$CK; cp $BK/approach_state.json $N/; [ -f $BK/zone_state.json ] && cp $BK/zone_state.json $N/
echo $START_IT > $N/START_IT; sha256sum $N/latest.pt > $N/START_SHA
[ "$(cut -d' ' -f1 $N/START_SHA)" = "$(grep " $CK\$" $BK/SHA256SUMS | cut -d' ' -f1)" ] || { log "start copy differs from backup; aborted"; rm -f $N/latest.pt; exit 6; }
tmux new-session -d -s gaitall_tg_train "HOME=$HOME FLAGS=$FL FIX_END=$END bash $N/run.sh"
sleep 5
tmux new-session -d -s gaitall_tg_export "HOME=$HOME bash $N/export_watch.sh"
tmux new-session -d -s gaitall_tg_watch "HOME=$HOME F31_FALLBACK=$FBK F31_BASE_SELF=1 bash $N/fix31_watch.sh"
log "LAUNCH gaitall_tg_1gpu from C $CK (sha $(cut -c1-12 $N/START_SHA)) with $(basename $FL) (C flags + ACP_TURN_GATE=1 DEG 15 TMAX 8), END $END; tmux gaitall_tg_train / gaitall_tg_export / gaitall_tg_watch"
