#!/usr/bin/env bash
# ft1 restart package (2026-12-01): data v5w = the v5u import (same importer code runs/props_quat_20261130/code = harvest
# code_snapshot_v5u, same settings: SOLID_ALL=1, STRICT_SOLID default on) with two differences only:
#   - tools/solid_prims.py with the riser tilt fix (MAX_TILT 30 deg; docs/FINDINGS.md "Phantom obstacle at button 3")
#   - SKIP_FAMILIES without ext_beam_pile (user: "i like the beam pile")
# TAG=v5x SKIP=<the four v5u skips>: the v5u family set with the riser fix only (the data-fix switch).
# Run in a scratch track dir (inputs symlinked); the outputs are then copied to NEW files data/goals/goal_tiles_v5w.json,
# data/clips/hmap_ext_v5w{,_phys}_40mm.npz (old data untouched). CPU only, nice 19, CPUs 64-95. Markers $MD.DONE / IMPORTW_FAILED.
set -u
P=/mnt/filesystem-g4/tracks/acp/runs/ft1_r2_prep; T=/mnt/filesystem-g4/tracks/acp; SRC=$T/runs/props_quat_20261130/code
FIX=${FIX:?FIX=<fixed tools/solid_prims.py>}
PY=${PY:-/opt/acp_home/acp_env/bin/python}; U="sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
TAG=${TAG:-v5w}; SKIP=${SKIP:-ext_stepping_stones,ext_loose_debris,ext_gauntlet}
W=$P/track_$TAG; IC=$P/imp_code_$TAG
MD=$P/IMPORT_${TAG}; rm -f $MD.DONE $MD.FAILED
mkdir -p $W/data/clips $W/data/goals $W/code/cfg
ln -sfn $T/data/clips/hmap_ext_v2h_40mm.npz $W/data/clips/hmap_ext_v2h_40mm.npz
ln -sfn $T/data/goals/goal_tiles_v2c.json $W/data/goals/goal_tiles_v2c.json
ln -sfn $T/data/goals/goal_tiles_v2.json $W/data/goals/goal_tiles_v2.json
cp -p $T/code/cfg/stage3v2i_sets.json $W/code/cfg/
mkdir -p $IC/tools && rsync -a --delete --exclude=__pycache__ $SRC/tools/ $IC/tools/ && cp $FIX $IC/tools/solid_prims.py || { echo "code copy failed" > $MD.FAILED; exit 1; }
# exact reach check of every riser box (solid_prims stats: "riser boxes past source > 3 cm", "max_riser_past_source_m"): the one
# line enabling it in this scratch copy of the importer
sed -i "s/        rp, hp = SP.raster_risers(hp, stats=st,/        st['_riser_past_check'] = 1; rp, hp = SP.raster_risers(hp, stats=st,/" $IC/tools/import_extended_v5.py
grep -q "_riser_past_check" $IC/tools/import_extended_v5.py || { echo "riser check not enabled" > $MD.FAILED; exit 1; }
diff -q $SRC/tools/solid_prims.py $IC/tools/solid_prims.py > /dev/null && { echo "fix not applied" > $MD.FAILED; exit 1; }
cd $IC || { echo "no $IC" > $MD.FAILED; exit 1; }
t0=$(date +%s)
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ACP_TRACK_DIR=$W OUT_TAG=$TAG SOLID_ALL=1 WALL_SLOTS_MAX=512 \
  SKIP_FAMILIES=$SKIP
if nice -n 19 taskset -c 64-95 $PY tools/import_extended_v5.py > $P/import_$TAG.log 2>&1; then
  echo "import $(( $(date +%s) - t0 )) s" > $P/import_$TAG.time
  [ "${NO_PUBLISH:-0}" = 1 ] && { echo ok > $MD.DONE; exit 0; }      # check run: outputs stay in $W
  for f in goals/goal_tiles_$TAG.json clips/hmap_ext_${TAG}_40mm.npz clips/hmap_ext_${TAG}_phys_40mm.npz; do
    [ -e $T/data/$f ] && { echo "$T/data/$f exists: not overwritten" > $MD.FAILED; exit 1; }
  done
  for f in goals/goal_tiles_$TAG.json clips/hmap_ext_${TAG}_40mm.npz clips/hmap_ext_${TAG}_phys_40mm.npz; do
    $U cp -p $W/data/$f $T/data/$f.tmp && $U mv $T/data/$f.tmp $T/data/$f
  done
  $U cp -p $W/data/solid_audit_$TAG.json $T/data/solid_audit_$TAG.json 2>/dev/null
  echo ok > $MD.DONE
else echo "rc $?" > $MD.FAILED; fi
