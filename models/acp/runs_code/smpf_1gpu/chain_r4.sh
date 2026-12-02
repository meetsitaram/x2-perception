#!/bin/bash
# 2026-12-02: at the end of r3 (DONE/FAILED at 33,000): if R4_READY exists (all r4 tests passed) run r4_switch.sh (flags-only restart from
# ckpt_033000 with REF_MARKS + CLOSE_W0); otherwise restart the same r3 flags to 36,000 (run.sh END default) and restart the watchers.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
while [ ! -f $N/DONE ] && [ ! -f $N/FAILED ]; do sleep 20; done
sleep 15
if pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " >/dev/null; then echo "$(date -u +%FT%TZ) chain_r4: train still alive, no action" >> $N/progress.log; exit 0; fi
[ -f $N/FAILED ] && { echo "$(date -u +%FT%TZ) chain_r4: run FAILED, not restarting (look at train.out)" >> $N/progress.log; exit 1; }
if [ -f $N/R4_READY ]; then echo "$(date -u +%FT%TZ) chain_r4: r3 DONE, R4_READY -> r4_switch.sh" >> $N/progress.log; CHAINED=1 bash $N/r4_switch.sh >> $N/progress.log 2>&1; exit 0; fi
echo "$(date -u +%FT%TZ) chain_r4: r3 DONE, r4 not ready -> restart r3 flags to 36000" >> $N/progress.log
tmux kill-session -t smpf_train 2>/dev/null; rm -f $N/DONE
tmux new-session -d -s smpf_train "bash $N/run.sh"
tmux has-session -t smpf_export 2>/dev/null || tmux new-session -d -s smpf_export "bash $N/export_watch.sh"
sleep 5; tmux has-session -t smpf_ckpt 2>/dev/null || tmux new-session -d -s smpf_ckpt "bash $N/ckpt_watch.sh"
