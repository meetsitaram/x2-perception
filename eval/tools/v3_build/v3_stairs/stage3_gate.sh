#!/bin/bash
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205
PY=/home/stickbot/Projects/gwbc-x2/.venv/bin/python
M=$HOME/acp_gate_mirror
ST=$O/tools/STAGE2_STATUS; rm -f $O/STAGE2.DONE $O/STAGE2.FAILED
rm -f $O/STAGE2.DONE $O/STAGE2.FAILED
say() { echo "$(date -u +%H:%M:%S) $*" >> $ST; }
fail() { say "FAILED: $*"; touch $O/STAGE2.FAILED; exit 1; }
F=$O/build/final
rm -f $M/dev/v3stairs_gate/DONE
timeout 14400 bash $M/dev/v3stairs_gate/run.sh
say "gate $(tail -1 $M/dev/v3stairs_gate/gate.log)"
grep -q "^EXIT 0" $M/dev/v3stairs_gate/gate.log || fail "gate refused (see $M/dev/v3stairs_gate/gate.log)"
cd $F && sha256sum goal_tiles_v5zb_app_rs_v3.json goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json hmap_ext_v5zb_app_v3_40mm.npz \
  hmap_ext_v5zb_app_v3_phys_40mm.npz ft_s3_df_v5zb_app_rs_v3.json > $F/SHA256SUMS
cp -p $M/data_v3s/goals/goal_tiles_v5zb_app_rs_v3.json.objaudit_s3_ws768_*.json $F/ 2>/dev/null && sha256sum goal_tiles_v5zb_app_rs_v3.json.objaudit_* >> $F/SHA256SUMS
say "DONE"; touch $O/STAGE2.DONE
