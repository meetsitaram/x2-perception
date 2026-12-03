#!/bin/bash
# gait2_1gpu launch (2026-12-03). Refuses when: a GPU process exists, any acp.train is alive, the gait2 tests are not all green
# (build/tests_summary_gait2.txt + build/DONE_tests), the parity check is missing / failed (build/PARITY_OK), latest.pt exists here, or a
# gait2 tmux session exists. run.sh copies backups/s3_ft1_20261201/ckpt/ckpt_031000.pt to latest.pt and checks its sha256.
N=/mnt/filesystem-g4/tracks/acp/runs/gait2_1gpu; S=$N/build/tests_summary_gait2.txt
FL=$N/flags_gait2.env; FBK=$N/flags_gait2_gentle.env
# acp2 (2026-12-03): the login home is root-owned there, so the venv (pip freeze identical to node acp) lives in /var/tmp/acp2home;
# every job gets HOME=$H explicitly (tmux sessions do not inherit the client environment when a server already runs).
H=$HOME; [ -x $H/acp_env/bin/python ] || H=/var/tmp/acp2home; [ -x $H/acp_env/bin/python ] || { echo "no acp_env"; exit 5; }
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
for s in gait2_train gait2_export gait2_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -f $N/build/DONE_tests ] && grep -q "^DONE" $S || { log "launch refused: gait2 tests not finished"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_parity=NO|runs=NO|FAIL" $S && { log "launch refused: a test failed ($S)"; exit 3; }
grep -q "DIFFERS=yes" $N/build/hash600_gait2.txt 2>/dev/null || { log "launch refused: 600-step on-flags hash missing or equal to parity (build/hash600_gait2.txt)"; exit 3; }
[ -f $N/build/PARITY_OK ] || { log "launch refused: no build/PARITY_OK (manifest check + smoke hash on this node)"; exit 3; }
[ -e $N/latest.pt ] && { log "launch refused: latest.pt exists (not a fresh start)"; exit 4; }
tmux new-session -d -s gait2_train "HOME=$H FLAGS=$FL bash $N/run.sh"
sleep 5
tmux new-session -d -s gait2_export "HOME=$H bash $N/export_watch.sh"
tmux new-session -d -s gait2_watch "HOME=$H F31_FALLBACK=$FBK bash $N/fix31_watch.sh"
log "LAUNCH gait2_1gpu from ckpt_031000 with $(basename $FL), data cfg/ft_s3_df_v5z_nh.json (fallback $(basename $FBK); tmux gait2_train / gait2_export / gait2_watch)"
