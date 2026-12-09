#!/usr/bin/env bash
# s3_all8 restart/brush_off (2026-11-30, LEDGER row 35): with swing_brush on (rows 33, 34) goal falls rose steadily in every family
# (goal/fall 0.16 before -> 0.25 at 25,050 -> 0.38 at 25,160 -> 0.50 at 25,330; ext_single_beams 0.06 -> 0.64). Roll back to
# ckpt_024750 (the last checkpoint before the brush; restart/pace code behaviour), keep the logs_sq family, swing_brush OFF.
# The frozen code stays (1330f4c9: brush switch off = the pace code's brush path). The brush-era latest.pt is kept as
# latest_brush_<it>.pt. Markers RESTART_BOFF_DONE / _FAILED, log <run>/restart_boff.log. Run as ubuntu.
set -u
T=/mnt/filesystem-g4/tracks/acp; R=$T/runs/s3_all8; LOG=$R/restart_boff.log
U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"; PY=/opt/acp_home/acp_env/bin/python
FAMW_NEW=ext_single_beams:12,ext_beam_fields:12,ext_beam_pile:12,ext_log_corridors:12,logs:12,ext_stairs:3,stairs_up:3,stairs_down:3,ext_real_stairs:3,ext_nosed_stairs:3,logs_sq:12
FROM=$R/ckpt_024750.pt
say() { echo "$(date -u +%FT%TZ) $*" | sudo tee -a $LOG > /dev/null; }
wait_down() { for i in $(seq 1 60); do systemctl is-active --quiet acp-s3_all8 || return 0; sleep 5; done; return 1; }
wait_gpu() { for i in $(seq 1 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || return 0; sleep 5; done; return 1; }
sudo rm -f $R/RESTART_BOFF_DONE $R/RESTART_BOFF_FAILED
[ -f $FROM ] || { say "no $FROM"; sudo touch $R/RESTART_BOFF_FAILED; exit 1; }
say "restart/brush_off: stopping trainer"
$U touch $R/STOP
wait_down || { say "unit did not stop in 5 min"; sudo touch $R/RESTART_BOFF_FAILED; exit 1; }
wait_gpu || { say "GPUs still busy after 5 min"; sudo touch $R/RESTART_BOFF_FAILED; exit 1; }
$U rm -f $R/STOP
ITB=$($U CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" $R/latest.pt | tail -1)
$U mv $R/latest.pt $R/latest_brush_$ITB.pt; $U cp -p $FROM $R/latest.pt
$U cp -p $R/approach_state.json $R/approach_state_brush_$ITB.json
IT0=$($U CUDA_VISIBLE_DEVICES= $PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" $R/latest.pt | tail -1)
say "brush-era latest.pt ($ITB) kept as latest_brush_$ITB.pt; latest.pt = ckpt_024750 (it $IT0); code stays $(sudo tail -1 $R/code_hash.txt | awk '{print $2}')"
$U CUDA_VISIBLE_DEVICES= $PY -c "import sys; sys.path.insert(0, '$R/code_frozen'); from acp import tblog; w = tblog.TB('$R/tb'); w.scalars($IT0, {'restart/brush_off': 1.0}); w.close()" \
  || say "TB marker failed (not fatal)"
NL=$(sudo wc -l < $R/supervisor.log); NM=$(sudo wc -l < $R/metrics.jsonl)
sudo env RUN_NAME=s3_all8 DATA_CFG=$T/data/cfg/stage3v5s_lsq_sets.json FAMW=$FAMW_NEW EXTRA_ENV="ACP_SWING_BRUSH=0" \
  LABEL="restart/brush_off from ckpt_024750 (it $IT0): logs_sq kept (weight 12), swing_brush off after the fall rise of rows 33-34" \
  bash $T/ops_g8/run_all8.sh $R/latest.pt 2>&1 | sudo tee -a $LOG > /dev/null
ok=0
for i in $(seq 1 180); do
  sleep 10
  if sudo tail -n +$((NL + 1)) $R/supervisor.log | grep -q "trainer exited"; then say "new trainer exited"; break; fi
  [ $(( $(sudo wc -l < $R/metrics.jsonl) - NM )) -ge 15 ] && { ok=1; break; }
done
if [ $ok = 1 ]; then say "restart/brush_off OK"; sudo touch $R/RESTART_BOFF_DONE; exit 0; fi
say "restart/brush_off FAILED (trainer exited or < 15 iterations in 30 min); no automatic fallback, resume by hand"
sudo touch $R/RESTART_BOFF_FAILED
