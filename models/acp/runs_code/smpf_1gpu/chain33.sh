#!/bin/bash
# 2026-12-02: keep the GPU busy past 33,000: when the r3 run ends (DONE or FAILED marker) and no train process lives, restart smpf_train
# (run.sh resumes from latest.pt = ckpt_033000; END default now 36000; same flags_smpf.env = flags_band.env). Runs once, then exits.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu
while [ ! -f $N/DONE ] && [ ! -f $N/FAILED ]; do sleep 30; done
sleep 20
if pgrep -u $(id -u) -f "^$HOME/acp_env/bin/python -m acp.train --data .* --run $N " >/dev/null; then echo "$(date -u +%FT%TZ) chain33: train still alive, no action" >> $N/progress.log; exit 0; fi
[ -f $N/FAILED ] && { echo "$(date -u +%FT%TZ) chain33: run FAILED, not restarting (look at train.out)" >> $N/progress.log; exit 1; }
it=$(python3 -c "import json;print(json.load(open(\"$N/hb.json\"))[\"iteration\"])" 2>/dev/null)
echo "$(date -u +%FT%TZ) chain33: r3 DONE at $it -> restart smpf_train to 36000 (same flags, from latest.pt)" >> $N/progress.log
tmux kill-session -t smpf_train 2>/dev/null
tmux new-session -d -s smpf_train "bash $N/run.sh"
