#!/bin/bash
# fix31ol_1gpu launch (2026-12-03). Refuses when: a GPU process exists, any acp.train is alive, the fix31ol tests are not all green
# (fix31_1gpu/fix31_build/tests_summary_flags_fix31_ring_ol.txt + DONE_flags_fix31_ring_ol), latest.pt exists here (not a fresh start), or a
# fix31ol tmux session exists. run.sh copies backups/s3_ft1_20261201/ckpt/ckpt_031000.pt to latest.pt and checks its sha256.
N=/mnt/filesystem-g4/tracks/acp/runs/fix31ol_1gpu; FB_=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu/fix31_build
FL=$N/flags_fix31_ring_ol.env; FBK=$N/flags_fix31_ring_ol_gentle.env; S=$FB_/tests_summary_flags_fix31_ring_ol.txt
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
for s in fix31ol_train fix31ol_export fix31ol_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -f $FB_/DONE_flags_fix31_ring_ol ] && grep -q "^DONE" $S || { log "launch refused: fix31ol tests not finished"; exit 3; }
# 2026-12-03 (coordinator): the 60-step on-flags hash equals the ring hash when no swing tops 10 cm within 1.2 s of reset; that one line
# is accepted only when the 600-step rerun (fix31_build/hash600.sh -> hash600_summary.txt) differs from the ring hash. Everything else as before.
H6=$FB_/hash600_summary.txt
grep -E "rc=[1-9]|match=NO|identical=NO|FAIL" $S && { log "launch refused: a test failed ($S)"; exit 3; }
if grep -q "differs_from_ring=NO" $S; then
  [ -f $FB_/DONE_hash600 ] && grep -q "differs_from_ring=yes" $H6 || { log "launch refused: on-flags hash equals the ring hash (60 steps) and no 600-step rerun differs ($H6)"; exit 3; }
fi
[ -e $N/latest.pt ] && { log "launch refused: latest.pt exists (not a fresh start)"; exit 4; }
tmux new-session -d -s fix31ol_train "FLAGS=$FL bash $N/run.sh"
sleep 5
tmux new-session -d -s fix31ol_export "bash $N/export_watch.sh"
tmux new-session -d -s fix31ol_watch "F31_FALLBACK=$FBK bash $N/fix31_watch.sh"
log "LAUNCH fix31ol_1gpu from ckpt_031000 with $(basename $FL) (fallback $(basename $FBK); tmux fix31ol_train / fix31ol_export / fix31ol_watch)"
