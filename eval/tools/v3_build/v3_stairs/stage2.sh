#!/bin/bash
# v3 stairs stage 2 (eval monitor 2026-12-05): station audit --tread -> final goal; apparatus solid-audit stamp; cfg; object audit
# incl. the captured tiles; desktop realism gate (mirror). Markers: tools/STAGE2_STATUS (one line per step), STAGE2.DONE / STAGE2.FAILED.
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
PY=/home/stickbot/Projects/gwbc-x2/.venv/bin/python
M=$HOME/acp_gate_mirror
ST=$O/tools/STAGE2_STATUS; rm -f $O/STAGE2.DONE $O/STAGE2.FAILED
say() { echo "$(date -u +%H:%M:%S) $*" >> $ST; }
fail() { say "FAILED: $*"; touch $O/STAGE2.FAILED; exit 1; }
B=$O/build; F=$B/final; S=$B/stamp; mkdir -p $F $S
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
say "station audit (train, --tread) on the pre goal"
cd $REPO && timeout 7200 nice -n 10 $PY eval/tools/station_audit.py train $B/goal_tiles_v5zb_app_rs_v3s_pre.json \
  $B/hmap_ext_v5zb_app_v3_phys_40mm.npz $B/hmap_ext_v5zb_app_v3_40mm.npz $O/station_audit --fix $F/goal_tiles_v5zb_app_rs_v3.json --tread \
  > $O/logs/station_audit.log 2>&1 || fail "station audit rc $?"
cp -p $B/hmap_ext_v5zb_app_v3_40mm.npz $B/hmap_ext_v5zb_app_v3_phys_40mm.npz $F/
say "stamp (audit_app_tiles.py)"
ln -f $F/goal_tiles_v5zb_app_rs_v3.json $S/goal_tiles_v5zb_app_rs_v3.json
ln -f $F/hmap_ext_v5zb_app_v3_phys_40mm.npz $S/hmap_ext_v5zb_app_phys_40mm.npz
ln -f $F/hmap_ext_v5zb_app_v3_40mm.npz $S/hmap_ext_v5zb_app_40mm.npz
cp -p $O/../station_audit_20261204/stage_v3/build_report.json $S/
cd $REPO && APP_GOAL_FILE=goal_tiles_v5zb_app_rs_v3.json timeout 3600 nice -n 10 $PY eval/tools/audit_app_tiles.py $S > $O/logs/stamp.log 2>&1 || fail "stamp rc $?"
$PY - <<EOF || fail "stamp rename / cfg"
import json
s = json.load(open("$S/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json"))
s["hmap_phys_file"] = "hmap_ext_v5zb_app_v3_phys_40mm.npz"; s["hmap_scan_file"] = "hmap_ext_v5zb_app_v3_40mm.npz"
s["note"] = "audit_app_tiles.py ran on build/stamp with the v3 rasters linked under the tool's fixed names; file names set to the staged ones (same content)"
json.dump(s, open("$F/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json", "w"), indent=1)
bad = {k: s[k] for k in ("hf_only_faces", "hf_only_tiles", "dropped_solids", "waypoints_in_box") if s[k]}
assert not bad, bad
c = json.load(open("$O/../station_audit_20261204/stage_v3/ft_s3_df_v5zb_app_rs_v3.json"))
c["hmap"] = "hmap_ext_v5zb_app_v3_40mm.npz"; c["hmap_phys"] = "hmap_ext_v5zb_app_v3_phys_40mm.npz"
c["goal_tiles"] = dict(c["goal_tiles"], file="/mnt/filesystem-g4/tracks/acp/data/goals/goal_tiles_v5zb_app_rs_v3.json")
json.dump(c, open("$F/ft_s3_df_v5zb_app_rs_v3.json", "w"), indent=1)
cl = dict(c); cl["dir"] = "$M/data/clips"; cl["armfix"] = "$M/code/cfg/armfix_stage2h_sets.pt"
cl["goal_tiles"] = dict(file="$M/data_v3s/goals/goal_tiles_v5zb_app_rs_v3.json"); cl["props_goal_tiles"] = "$M/data/goals/goal_tiles_v5zb.json"
json.dump(cl, open("$F/ft_s3_df_v5zb_app_rs_v3_local.json", "w"), indent=1)
EOF
say "object audit of the captured tiles (Source patched for tile ids without _L)"
cd $O && EXT5_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5 EXT5_TRAIN_DIR=/home/stickbot/Projects/terrain-park/terrains/extended_v5_train \
  timeout 3600 nice -n 10 $PY tools/objaudit_captured.py $F/goal_tiles_v5zb_app_rs_v3.json > $O/logs/objaudit_captured.log 2>&1 || fail "captured object audit rc $?"
say "gate: mirror data_v3s + run"
mkdir -p $M/data_v3s/goals $M/data_v3s/clips $M/dev/v3stairs_gate
cp -p $F/goal_tiles_v5zb_app_rs_v3.json $F/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json $M/data_v3s/goals/
for f in hmap_ext_v5zb_app_v3_40mm.npz hmap_ext_v5zb_app_v3_phys_40mm.npz; do
  [ -e $M/data/clips/$f ] || cp -p $F/$f $M/data/clips/$f
  ln -sfn $M/data/clips/$f $M/data_v3s/clips/$f
done
cp -p $F/ft_s3_df_v5zb_app_rs_v3_local.json $M/data/cfg/ft_s3_df_v5zb_app_rs_v3s_local.json
sed -e "s#ACP_APP_AUDIT_DIR=.*#ACP_APP_AUDIT_DIR=$M/data_v3s/goals#" \
    -e "s#ft_s3_df_v5zb_app_rs_v3_local.json#ft_s3_df_v5zb_app_rs_v3s_local.json#" \
    -e "s#dev/station_v3_gate#dev/v3stairs_gate#g" \
    -e "s#ext_rs_wedges:1\"#ext_rs_wedges:1,ext_captured_stairs:1\"#" $M/dev/station_v3_gate/run.sh > $M/dev/v3stairs_gate/run.sh
grep -q ext_captured_stairs $M/dev/v3stairs_gate/run.sh || fail "gate run.sh family list not patched"
grep -q v3s_local $M/dev/v3stairs_gate/run.sh || fail "gate run.sh cfg not patched"
rm -f $M/dev/v3stairs_gate/DONE
timeout 14400 bash $M/dev/v3stairs_gate/run.sh
say "gate $(tail -1 $M/dev/v3stairs_gate/gate.log)"
grep -q "^EXIT 0" $M/dev/v3stairs_gate/gate.log || fail "gate refused (see $M/dev/v3stairs_gate/gate.log)"
cd $F && sha256sum goal_tiles_v5zb_app_rs_v3.json goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json hmap_ext_v5zb_app_v3_40mm.npz \
  hmap_ext_v5zb_app_v3_phys_40mm.npz ft_s3_df_v5zb_app_rs_v3.json > $F/SHA256SUMS
cp -p $M/data_v3s/goals/goal_tiles_v5zb_app_rs_v3.json.objaudit_s3_ws768_*.json $F/ 2>/dev/null && sha256sum goal_tiles_v5zb_app_rs_v3.json.objaudit_* >> $F/SHA256SUMS
say "DONE"; touch $O/STAGE2.DONE
