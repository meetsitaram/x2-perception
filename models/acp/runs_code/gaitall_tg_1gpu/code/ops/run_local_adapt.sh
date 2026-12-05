#!/usr/bin/env bash
# Local RTX 5090 experiment s3_v6a: failure-weighted route picks (user, 2026-11-28: "give priority (some percent of routes using the
# adaptive sampling) to routes that are failing a lot rather than picking up already successful routes again and again"; "may be 30%"
# uniform; no bins, routes are not cut). Same flags as the node's s3_v6f plus ACP_ROUTE_ADAPT (models/acp/SWITCHES.md).
# Not a second job on a Nebius node: this runs on the desktop, memory capped (one cgroup), from a copy of the fork's checkpoint.
#   bash ops/run_local_adapt.sh <checkpoint.pt> [ENVS=12000] [ITERS_MORE=1500]
set -u
L=$HOME/acp_local; SRC=$(cd "$(dirname "$0")/.." && pwd); CODE=$L/code; PY=$L/env/bin/python; RUN=$L/runs/${RUN_NAME:-s3_v6a}
FROM=${1:?checkpoint}; ENVS=${2:-12000}; MORE=${3:-1500}
systemctl --user is-active -q acp-local-adapt && { echo "acp-local-adapt is already running"; exit 1; }
mkdir -p $RUN $CODE
# the repo has no robot meshes: run from a local copy of the code that keeps the node's gear_sonic/data (synced once by hand)
rsync -a --exclude __pycache__ --exclude scratch --exclude staged --exclude gear_sonic/data "$SRC/" "$CODE/"
[ -f $RUN/latest.pt ] || { cp -p "$FROM" $RUN/forked_from_$(basename "$FROM"); cp -p "$FROM" $RUN/latest.pt; }
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" $RUN/forked_from_* | tail -1)
ITERS=$((IT0 + MORE))
# local copy of the data config with local paths
sed -e "s|/mnt/filesystem-g4/tracks/acp/data|$L/data|g" -e "s|/mnt/filesystem-g4/tracks/acp/code/cfg|$L/codecfg|g" $L/data/cfg/stage3v5_sets.json > $L/data/cfg/stage3v5_sets_local.json
ENVV="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1 ACP_DR2=1 ACP_GOAL_RESET_Q=0.05 ACP_TURN_LOOK=1 ACP_GOAL_TURN_REPEAT=4 ACP_SET_W_MULT=pico1128:3,turn_place:3 ACP_GOAL_T_FAMS=all ACP_REC_MAXT=auto ACP_ROUTE_ADAPT=${ACP_ROUTE_ADAPT:-0.7} ACP_ROUTE_ADAPT_CAP=${ACP_ROUTE_ADAPT_CAP:-3} ACP_ROUTE_ADAPT_GIVEUP=${ACP_ROUTE_ADAPT_GIVEUP:-20} ACP_TOOLS_DIR=$L/tools ACP_PROFILE=${ACP_PROFILE:-25}"
EX="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --probe-envs 720 --gate-signal probe --ramp-gate 0 --init $RUN/latest.pt --heartbeat $RUN/heartbeat.json"
printf '%s\nEXTRA=%s\nfrom %s; iteration %s to %s (%s envs); started %s\n' "$ENVV" "$EX" "$FROM" "$IT0" "$ITERS" "$ENVS" "$(date -u +%FT%TZ)" >> $RUN/launch_flags.txt
systemd-run --user --unit acp-local-adapt -p MemoryMax=${MEM:-40G} -p MemorySwapMax=0 --working-directory=$CODE \
  env $ENVV OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 bash -c "exec $PY -m acp.train --data $L/data/cfg/stage3v5_sets_local.json --run $RUN --envs $ENVS --iters $ITERS --njmax 450 --resume $EX >> $RUN/train.out 2>&1"
echo "s3_v6a local: $IT0 -> $ITERS, $ENVS envs; log $RUN/train.out; stop: systemctl --user stop acp-local-adapt"
