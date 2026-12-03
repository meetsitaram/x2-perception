#!/usr/bin/env bash
# ft1 restart prep (2026-12-01): data v5v = v5u + ext_beam_pile (user: "i like the beam pile"). Same importer code as v5u
# (runs/props_quat_20261130/code = harvest code_snapshot_v5u), same defaults, SKIP_FAMILIES without ext_beam_pile, written into a
# scratch track dir (inputs symlinked) so nothing in data/ is touched; compare_v5v.py then checks v5v against v5u.
# CPU only, nice 19, CPUs 64-95 (aux range). Markers $P/IMPORT_DONE / IMPORT_FAILED.
set -u
P=/mnt/filesystem-g4/tracks/acp/runs/ft1_r2_prep; T=/mnt/filesystem-g4/tracks/acp; S=$T/runs/props_quat_20261130/code
PY=${PY:-/opt/acp_home/acp_env/bin/python}
rm -f $P/IMPORT_DONE $P/IMPORT_FAILED
ln -sfn $T/data/clips/hmap_ext_v2h_40mm.npz $P/track/data/clips/hmap_ext_v2h_40mm.npz
ln -sfn $T/data/goals/goal_tiles_v2c.json $P/track/data/goals/goal_tiles_v2c.json
ln -sfn $T/data/goals/goal_tiles_v2.json $P/track/data/goals/goal_tiles_v2.json
mkdir -p $P/track/code/cfg
cp -p $T/code/cfg/stage3v2i_sets.json $P/track/code/cfg/
cd $S
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 ACP_TRACK_DIR=$P/track OUT_TAG=v5v SOLID_ALL=1 WALL_SLOTS_MAX=512 \
  SKIP_FAMILIES=ext_stepping_stones,ext_loose_debris,ext_gauntlet
if nice -n 19 taskset -c 64-95 $PY tools/import_extended_v5.py > $P/import_v5v.log 2>&1; then echo ok > $P/IMPORT_DONE; else echo "rc $?" > $P/IMPORT_FAILED; fi
