#!/bin/bash
# fix31 launch (2026-12-02). NOT started by the build. Run only after the user's / coordinator's go AND after smpf_1gpu r10 has been
# stopped by its owner (one GPU job per node). Usage: bash launch.sh [FLAGS_FILE]   default flags_fix31_ring.env (padded ring, no
# perturbation; fallback flags_fix31_ring_gentle.env); flags_fix31.env = the earlier fix31 set (fallback flags_fix31_gentle.env).
# Refuses when: a GPU process exists, an acp.train of any run is alive, the tests of THAT flags file are not all green
# (fix31_build/tests_summary_<flags name>.txt + DONE_<flags name>, from run_tests.sh FLAGS_FILE), latest.pt is not ckpt_031000, or a
# fix31 tmux session already exists. Starts tmux sessions: fix31_train (run.sh), fix31_export (export_watch.sh), fix31_watch.
N=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu
FL=${1:-$N/flags_fix31_ring.env}; [ -f "$FL" ] || FL=$N/$FL; TAG=$(basename $FL .env); S=$N/fix31_build/tests_summary_$TAG.txt
case $TAG in flags_fix31_ring) FBK=$N/flags_fix31_ring_gentle.env; CB= ;; *) FBK=$N/flags_fix31_gentle.env; CB= ;; esac
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
[ -f "$FL" ] || { log "launch refused: no flags file $FL"; exit 3; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
for s in fix31_train fix31_export fix31_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -f $N/fix31_build/DONE_$TAG ] && grep -q "^DONE" $S || { log "launch refused: tests for $TAG not finished (bash fix31_build/run_tests.sh $FL)"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_off=NO|FAIL" $S && { log "launch refused: a test failed ($S)"; exit 3; }
[ "$(sha256sum $N/latest.pt | cut -d' ' -f1)" = d43e079a0fcaed571cfa7811f2cfacafcbe2fc437e0b444629afa6347bf2bd30 ] || { log "launch refused: latest.pt is not ckpt_031000"; exit 4; }
rm -f $N/.started $N/.f31w_rb $N/STOPPED_BY_WATCHER
tmux new-session -d -s fix31_train "FLAGS=$FL bash $N/run.sh"
sleep 5
tmux new-session -d -s fix31_export "bash $N/export_watch.sh"
tmux new-session -d -s fix31_watch "F31_FALLBACK=$FBK F31_CLEAN_BASE=$CB bash $N/fix31_watch.sh"
log "LAUNCH fix31_1gpu from ckpt_031000 with $(basename $FL) (fallback $(basename $FBK); tmux fix31_train / fix31_export / fix31_watch)"
