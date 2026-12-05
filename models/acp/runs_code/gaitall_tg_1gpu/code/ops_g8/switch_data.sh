#!/usr/bin/env bash
# Move one run to another data config at its next checkpoint (2026-11-30: 4x4 tiles as solid boxes, data v5s). Waits for the next
# ckpt_<it>.pt, then STOP, restart from that latest.pt with its zone_state.json, frozen code and settings, DATA_CFG=<cfg>.
#   sudo bash switch_data.sh <run> <data cfg>      (as root; logs to runs/pbt_log.md)
set -u
RUN=$1; CFG=$2; T=/mnt/filesystem-g4/tracks/acp; R=$T/runs/$RUN; U="setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
[ "${FIRST:-0}" = 1 ] || while [ ! -f $(dirname $CFG)/labels_$(basename $CFG).pt ]; do sleep 30; done   # the first switched trainer builds the label cache (GPU); the others wait for it
last=$(ls $R/ckpt_*.pt 2>/dev/null | sort | tail -1)
while [ "$(ls $R/ckpt_*.pt 2>/dev/null | sort | tail -1)" = "$last" ]; do sleep 30; done
sleep 60                                                       # latest.pt is written with the numbered checkpoint
$U touch $R/STOP
for i in $(seq 1 90); do systemctl is-active --quiet acp-$RUN || break; sleep 5; done
$U rm -f $R/STOP
source <(sed 's/^/export /' $R/profile.env)
cd /tmp && GPU=$GPU RUN_NAME=$RUN FAMW="$FAMW" PROFILE_ENV="$PROFILE_ENV" SEED=$SEED DATA_CFG=$CFG LABEL="data switch to $(basename $CFG) at $(basename $(ls $R/ckpt_*.pt | sort | tail -1))" \
  bash $T/ops_g8/run_g8.sh $T/runs/s3_v6f/ckpt_034500.pt 3000 > /tmp/switch_$RUN.out 2>&1
printf '| %s | DATA | %s restarted on %s from %s (zone_state.json, frozen code, settings kept) | %s |\n' "$(date -u +'%Y-%m-%d %H:%M UTC')" "$RUN" "$(basename $CFG)" "$(basename $(ls $R/ckpt_*.pt | sort | tail -1))" "$(tail -1 /tmp/switch_$RUN.out)" | $U tee -a $T/runs/pbt_log.md > /dev/null
