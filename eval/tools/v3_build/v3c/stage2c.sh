#!/bin/bash
# v3c stage 2, copy of ../v3b_cyl_20261205/tools/stage2b.sh with v3c names. v3c = v3b final goal minus 12 empty-route pieces
# (tools/build_v3c.py), so no station audit here (v3b's audited goal is the input). Rasters unchanged: scan = v3b's
# hmap_ext_v5zb_app_v3b_40mm.npz, phys = v3's hmap_ext_v5zb_app_v3_phys_40mm.npz, by name in the cfg.
# Steps: load test (run's acp.data _goals) -> stamp -> cfg -> captured object audit -> mirror data_v3c + objaudit cache -> desktop gate.
# Markers: tools/STAGE2C_STATUS, STAGE2C.DONE / STAGE2C.FAILED.
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3c_20261205
OB=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3b_cyl_20261205
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
PY=/home/stickbot/Projects/gwbc-x2/.venv/bin/python
M=$HOME/acp_gate_mirror
ST=$O/tools/STAGE2C_STATUS; rm -f $O/STAGE2C.DONE $O/STAGE2C.FAILED
say() { echo "$(date -u +%H:%M:%S) $*" >> $ST; }
fail() { say "FAILED: $*"; touch $O/STAGE2C.FAILED; exit 1; }
B=$O/build; F=$B/final; S=$B/stamp; mkdir -p $F $S $O/logs
GOAL=goal_tiles_v5zb_app_rs_v3c.json; SCAN=hmap_ext_v5zb_app_v3b_40mm.npz; PHYS=hmap_ext_v5zb_app_v3_phys_40mm.npz; CFG=ft_s3_df_v5zb_app_rs_v3c.json
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
[ -s $F/$GOAL ] || fail "no v3c goal (run tools/build_v3c.py)"
grep -q "^RC 0" $O/logs/loadtest_v3c.log || fail "load test not passed"
ln -f $OB/build/final/$SCAN $F/$SCAN; ln -f $OB/build/final/$PHYS $F/$PHYS
say "stamp (audit_app_tiles.py)"
ln -f $F/$GOAL $S/goal_tiles_v5zb_app_rs_v3.json
ln -f $F/$PHYS $S/hmap_ext_v5zb_app_phys_40mm.npz
ln -f $F/$SCAN $S/hmap_ext_v5zb_app_40mm.npz
cp -p $O/../station_audit_20261204/stage_v3/build_report.json $S/
cd $REPO && APP_GOAL_FILE=goal_tiles_v5zb_app_rs_v3.json timeout 3600 nice -n 10 $PY eval/tools/audit_app_tiles.py $S > $O/logs/stamp.log 2>&1 || fail "stamp rc $?"
$PY - <<EOF || fail "stamp rename / cfg"
import json
s = json.load(open("$S/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json"))
s["hmap_phys_file"] = "$PHYS"; s["hmap_scan_file"] = "$SCAN"; s["goal_file"] = "$GOAL"
s["note"] = "audit_app_tiles.py ran on build/stamp with the v3c goal and the v3b/v3 rasters linked under the tool's fixed names; file names set to the staged ones (same content)"
json.dump(s, open("$F/$GOAL.app_solid_audit.json", "w"), indent=1)
bad = {k: s[k] for k in ("hf_only_faces", "hf_only_tiles", "dropped_solids", "waypoints_in_box") if s[k]}
assert not bad, bad
c = json.load(open("$OB/build/final/ft_s3_df_v5zb_app_rs_v3b.json"))
assert (c["hmap"], c["hmap_phys"]) == ("$SCAN", "$PHYS"), (c["hmap"], c["hmap_phys"])
c["goal_tiles"] = dict(c["goal_tiles"], file="/mnt/filesystem-g4/tracks/acp/data/goals/$GOAL")
json.dump(c, open("$F/$CFG", "w"), indent=1)
cl = json.load(open("$OB/build/final/ft_s3_df_v5zb_app_rs_v3b_local.json"))
cl["goal_tiles"] = dict(file="$M/data_v3c/goals/$GOAL")
json.dump(cl, open("$F/ft_s3_df_v5zb_app_rs_v3c_local.json", "w"), indent=1)
EOF
say "object audit of the captured + nosed tiles"
cd $O && ACP_APP_AUDIT_DIR=$M/data_v3c/goals EXT5_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5 EXT5_TRAIN_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5_train \
  timeout 3600 nice -n 10 $PY tools/objaudit_captured.py $F/$GOAL > $O/logs/objaudit_captured.log 2>&1 || fail "captured object audit rc $?"
say "gate: mirror data_v3c + objaudit cache + run"
mkdir -p $M/data_v3c/goals $M/data_v3c/clips $M/dev/v3c_gate
cp -p $F/$GOAL $F/$GOAL.app_solid_audit.json $M/data_v3c/goals/
cmp -s $M/data/clips/$SCAN $F/$SCAN || fail "mirror scan raster differs from v3b's"
cmp -s $M/data/clips/$PHYS $F/$PHYS || fail "mirror phys raster differs from v3's"
ln -sfn $M/data/clips/$SCAN $M/data_v3c/clips/$SCAN; ln -sfn $M/data/clips/$PHYS $M/data_v3c/clips/$PHYS
cd $O && ACP_APP_AUDIT_DIR=$M/data_v3c/goals EXT5_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5 EXT5_TRAIN_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5_train \
  timeout 3600 nice -n 10 $PY tools/objaudit_cache.py $M/data_v3c/goals/$GOAL > $O/logs/objaudit_cache.log 2>&1 || fail "objaudit cache rc $?"
grep -q "families with drops: {}" $O/logs/objaudit_cache.log || fail "objaudit cache has drops ($O/logs/objaudit_cache.log)"
cp -p $F/ft_s3_df_v5zb_app_rs_v3c_local.json $M/data/cfg/ft_s3_df_v5zb_app_rs_v3c_local.json
sed -e "s#data_v3b#data_v3c#g" -e "s#ft_s3_df_v5zb_app_rs_v3b_local.json#ft_s3_df_v5zb_app_rs_v3c_local.json#" \
    -e "s#dev/v3b_gate#dev/v3c_gate#g" $M/dev/v3b_gate/run.sh > $M/dev/v3c_gate/run.sh
grep -q v3c_local $M/dev/v3c_gate/run.sh && grep -q data_v3c $M/dev/v3c_gate/run.sh && grep -q ext_captured_stairs $M/dev/v3c_gate/run.sh && ! grep -q v3b $M/dev/v3c_gate/run.sh || fail "gate run.sh not patched"
rm -f $M/dev/v3c_gate/DONE
timeout 14400 bash $M/dev/v3c_gate/run.sh
say "gate $(tail -1 $M/dev/v3c_gate/gate.log)"
grep -q "^EXIT 0" $M/dev/v3c_gate/gate.log || fail "gate refused (see $M/dev/v3c_gate/gate.log)"
cp -p $M/data_v3c/goals/$GOAL.objaudit_s3_ws768_*.json $F/
cd $F && sha256sum $GOAL $GOAL.app_solid_audit.json $GOAL.objaudit_s3_ws768_* $SCAN $PHYS $CFG > $F/SHA256SUMS
say "DONE"; touch $O/STAGE2C.DONE
