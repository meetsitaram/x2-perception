#!/bin/bash
# run_v3.sh (restart_v3.sh, v3c): run_v2b.sh with the v3c cfg, flags_M_main_v3.env and --iters 39000. M_main_1gpu: continuation of T_anchor_1gpu from iteration 33376 with the apparatus tiles and ramp-stand routes added (launch_M_main_1gpu.sh, 2026-12-04T15:27:11Z).
# One start, no auto-restart (like the main run's run.sh); a second start resumes from latest.pt.
set -u
export SIM_REALISM_OVERRIDE=${SIM_REALISM_OVERRIDE:-v_max_cap_mps=0}
T=/mnt/filesystem-g4/tracks/acp/runs/M_main_1gpu; CODE=$T/code; PY=$HOME/acp_env/bin/python; FLAGS=${FLAGS:-$T/flags_M_main_v3.env}
log() { echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
if [ ! -f $T/.started ]; then
  [ "$(sha256sum $T/latest.pt | cut -d" " -f1)" = "$(cut -d" " -f1 $T/START_SHA)" ] || { log "latest.pt sha256 != START_SHA: refused"; touch $T/FAILED; exit 4; }
  date -u +%FT%TZ > $T/.started
fi
rm -f $T/DONE $T/FAILED
( set -a; . <(grep -v '^#' $FLAGS); set +a
  env | grep -E "^ACP_|^X2_" | sort > $T/flags_used.txt; echo "$FLAGS" > $T/flags_file_used.txt
  cd $CODE
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then log "GPU busy: refused"; touch $T/FAILED; exit 2; fi
  $PY -m acp.realism_gate --data $T/cfg/ft_s3_df_v5zb_app_rs_v3c.json --run $T >> $T/gate.log 2>&1 || { log "REALISM GATE REFUSED (gate.log)"; touch $T/FAILED; exit 3; }
  log "realism gate ok; train -> 39000 (v3c tiles) (flags $(basename $FLAGS))"
  $PY -m acp.train $(cat $T/train_args_v3.txt) >> $T/train.out 2>&1
  rc=$?; log "train exit $rc"; [ $rc = 0 ] && touch $T/DONE || touch $T/FAILED )
