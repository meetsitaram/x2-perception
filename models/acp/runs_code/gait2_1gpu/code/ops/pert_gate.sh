#!/usr/bin/env bash
# One-shot gate (2026-11-30, coordinator: switch the strike perturbation on in s3_v6z4 at the next stage boundary, ONE restart from the
# latest checkpoint with zone_state.json kept). Waits until the controller is in stage >= 2 AND a checkpoint at or after that stage's
# start exists (latest.pt), then: STOP the trainer, restart run_s3v6z4.sh with Z4ENV="ACP_STRIKE_PERT=1". If the new trainer logs a
# Traceback or no metrics row within 40 minutes, it falls back: restart without the perturbation and write PERT_FALLBACK in the run.
#     tmux new -d -s acp-pertgate "bash /mnt/filesystem-g4/tracks/acp/code/ops/pert_gate.sh"
set -u
T=/mnt/filesystem-g4/tracks/acp; R=$T/runs/s3_v6z4; PY=$HOME/acp_env/bin/python; L=$R/pert_gate.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
restart() {   # $1 = extra env
  touch $R/STOP; for i in $(seq 1 60); do tmux has-session -t =acp 2>/dev/null || break; sleep 5; done
  rm -f $R/STOP; cd $T && Z4ENV="$1" bash code/ops/run_s3v6z4.sh runs/s3_v6f/ckpt_034500.pt 3000 >> $L 2>&1
}
say "gate armed"
while true; do
  st=$(python3 -c "import json; print(json.load(open('$R/zone_state.json'))['stage'], json.load(open('$R/zone_state.json'))['stage_start'])" 2>/dev/null || echo "0 0")
  set -- $st; stage=$1; sstart=$2
  if [ "$stage" -ge 2 ]; then
    lit=$($PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" $R/latest.pt 2>/dev/null | tail -1)
    if [ -n "$lit" ] && [ "$lit" -ge "$sstart" ]; then break; fi
  fi
  sleep 120
done
say "stage $stage since $sstart, latest.pt at $lit: restarting with ACP_STRIKE_PERT=1"
n0=$(wc -l < $R/metrics.jsonl); restart "ACP_STRIKE_PERT=1"
for i in $(seq 1 80); do
  sleep 30
  if grep -q Traceback <(tail -n 200 $R/train.out); then say "Traceback after the restart: falling back"; break; fi
  n=$(wc -l < $R/metrics.jsonl); [ "$n" -gt $((n0 + 3)) ] && { say "running with the perturbation ($n rows)"; exit 0; }
done
echo "strike perturbation restart failed at $(date -u +%FT%TZ); see train.out" > $R/PERT_FALLBACK
restart ""
say "fell back to the run without the perturbation"
