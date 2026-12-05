#!/bin/bash
# v3b (exact cylinders on the captured-stairs tiles) stage 2, copy of ../v3_stairs_20261205/tools/stage2.sh with v3b names:
# station audit --tread -> final goal; apparatus solid-audit stamp; cfg; object audit (fixed cylinder axis); desktop realism gate.
# The physics raster is unchanged (byte-identical to v3), so the cfg keeps hmap_ext_v5zb_app_v3_phys_40mm.npz.
# Markers: tools/STAGE2B_STATUS (one line per step), STAGE2B.DONE / STAGE2B.FAILED.
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3b_cyl_20261205
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
PY=/home/stickbot/Projects/gwbc-x2/.venv/bin/python
M=$HOME/acp_gate_mirror
ST=$O/tools/STAGE2B_STATUS; rm -f $O/STAGE2B.DONE $O/STAGE2B.FAILED
say() { echo "$(date -u +%H:%M:%S) $*" >> $ST; }
fail() { say "FAILED: $*"; touch $O/STAGE2B.FAILED; exit 1; }
B=$O/build; F=$B/final; S=$B/stamp; mkdir -p $F $S
GOAL=goal_tiles_v5zb_app_rs_v3b.json; SCAN=hmap_ext_v5zb_app_v3b_40mm.npz; PHYS=hmap_ext_v5zb_app_v3_phys_40mm.npz; CFG=ft_s3_df_v5zb_app_rs_v3b.json
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
cmp -s $B/hmap_ext_v5zb_app_v3_phys_40mm.npz $O/../v3_stairs_20261205/build/final/$PHYS || fail "phys raster differs from v3: would need a v3b name"
say "station audit (train, --tread) on the pre goal"
cd $REPO && timeout 7200 nice -n 10 $PY eval/tools/station_audit.py train $B/goal_tiles_v5zb_app_rs_v3s_pre.json \
  $B/hmap_ext_v5zb_app_v3_phys_40mm.npz $B/hmap_ext_v5zb_app_v3_40mm.npz $O/station_audit --fix $F/$GOAL --tread \
  > $O/logs/station_audit.log 2>&1 || fail "station audit rc $?"
cp -p $B/hmap_ext_v5zb_app_v3_40mm.npz $F/$SCAN; cp -p $B/hmap_ext_v5zb_app_v3_phys_40mm.npz $F/$PHYS
say "stamp (audit_app_tiles.py)"
ln -f $F/$GOAL $S/goal_tiles_v5zb_app_rs_v3.json
ln -f $F/$PHYS $S/hmap_ext_v5zb_app_phys_40mm.npz
ln -f $F/$SCAN $S/hmap_ext_v5zb_app_40mm.npz
cp -p $O/../station_audit_20261204/stage_v3/build_report.json $S/
cd $REPO && APP_GOAL_FILE=goal_tiles_v5zb_app_rs_v3.json timeout 3600 nice -n 10 $PY eval/tools/audit_app_tiles.py $S > $O/logs/stamp.log 2>&1 || fail "stamp rc $?"
$PY - <<EOF || fail "stamp rename / cfg"
import json
s = json.load(open("$S/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json"))
s["hmap_phys_file"] = "$PHYS"; s["hmap_scan_file"] = "$SCAN"; s["goal_file"] = "$GOAL"   # the gate finds the goal by this name
s["note"] = "audit_app_tiles.py ran on build/stamp with the v3b rasters linked under the tool's fixed names; file names set to the staged ones (same content)"
json.dump(s, open("$F/$GOAL.app_solid_audit.json", "w"), indent=1)
bad = {k: s[k] for k in ("hf_only_faces", "hf_only_tiles", "dropped_solids", "waypoints_in_box") if s[k]}
assert not bad, bad
c = json.load(open("$O/../v3_stairs_20261205/build/final/ft_s3_df_v5zb_app_rs_v3.json"))
c["hmap"] = "$SCAN"; c["hmap_phys"] = "$PHYS"
c["goal_tiles"] = dict(c["goal_tiles"], file="/mnt/filesystem-g4/tracks/acp/data/goals/$GOAL")
json.dump(c, open("$F/$CFG", "w"), indent=1)
cl = dict(c); cl["dir"] = "$M/data/clips"; cl["armfix"] = "$M/code/cfg/armfix_stage2h_sets.pt"
cl["goal_tiles"] = dict(file="$M/data_v3b/goals/$GOAL"); cl["props_goal_tiles"] = "$M/data/goals/goal_tiles_v5zb.json"
json.dump(cl, open("$F/ft_s3_df_v5zb_app_rs_v3b_local.json", "w"), indent=1)
EOF
say "object audit of the captured + nosed tiles (fixed cylinder axis)"
cd $O && ACP_APP_AUDIT_DIR=$M/data_v3b/goals EXT5_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5 EXT5_TRAIN_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5_train \
  timeout 3600 nice -n 10 $PY tools/objaudit_captured.py $F/$GOAL > $O/logs/objaudit_captured.log 2>&1 || fail "captured object audit rc $?"
say "gate: mirror data_v3b + objaudit cache + run"
mkdir -p $M/data_v3b/goals $M/data_v3b/clips $M/dev/v3b_gate
cp -p $F/$GOAL $F/$GOAL.app_solid_audit.json $M/data_v3b/goals/
cp -p $F/$SCAN $M/data/clips/$SCAN
[ -e $M/data/clips/$PHYS ] || cp -p $F/$PHYS $M/data/clips/$PHYS
ln -sfn $M/data/clips/$SCAN $M/data_v3b/clips/$SCAN; ln -sfn $M/data/clips/$PHYS $M/data_v3b/clips/$PHYS
cd $O && ACP_APP_AUDIT_DIR=$M/data_v3b/goals EXT5_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5 EXT5_TRAIN_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5_train \
  timeout 3600 nice -n 10 $PY tools/objaudit_cache.py $M/data_v3b/goals/$GOAL > $O/logs/objaudit_cache.log 2>&1 || fail "objaudit cache rc $?"
grep -q "families with drops: {}" $O/logs/objaudit_cache.log || fail "objaudit cache has drops ($O/logs/objaudit_cache.log)"
cp -p $F/ft_s3_df_v5zb_app_rs_v3b_local.json $M/data/cfg/ft_s3_df_v5zb_app_rs_v3b_local.json
sed -e "s#data_v3s#data_v3b#g" -e "s#ft_s3_df_v5zb_app_rs_v3s_local.json#ft_s3_df_v5zb_app_rs_v3b_local.json#" \
    -e "s#dev/v3stairs_gate#dev/v3b_gate#g" $M/dev/v3stairs_gate/run.sh > $M/dev/v3b_gate/run.sh
grep -q v3b_local $M/dev/v3b_gate/run.sh && grep -q data_v3b $M/dev/v3b_gate/run.sh && grep -q ext_captured_stairs $M/dev/v3b_gate/run.sh || fail "gate run.sh not patched"
rm -f $M/dev/v3b_gate/DONE
timeout 14400 bash $M/dev/v3b_gate/run.sh
say "gate $(tail -1 $M/dev/v3b_gate/gate.log)"
grep -q "^EXIT 0" $M/dev/v3b_gate/gate.log || fail "gate refused (see $M/dev/v3b_gate/gate.log)"
cp -p $M/data_v3b/goals/$GOAL.objaudit_s3_ws768_*.json $F/
cd $F && sha256sum $GOAL $GOAL.app_solid_audit.json $GOAL.objaudit_s3_ws768_* $SCAN $PHYS $CFG > $F/SHA256SUMS
say "DONE"; touch $O/STAGE2B.DONE
