#!/bin/bash
# wall-cover reverse check over every goal family of a data cfg (one process per family, 6 at a time, nice 15, CPU only)
CFG=${1:?cfg}; OUT=${2:?out}; K=/mnt/filesystem-g4/tracks/acp/dev/slab19WALL/code
mkdir -p $OUT; rm -f $OUT/DONE $OUT/FAILED
FAMS=$($HOME/acp_env/bin/python -c "
import json,sys; c=json.load(open('$CFG')); g=c['goal_tiles']; f=g['file'] if isinstance(g,dict) else g
import os; f=f if os.path.isabs(f) else os.path.join(c['dir'],f)
print(' '.join(sorted(set(t['family'] for t in json.load(open(f))['tiles']))))")
echo "$FAMS" > $OUT/families.txt
cd $K
printf "%s\n" $FAMS | xargs -P 6 -I{} sh -c "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 15 $HOME/acp_env/bin/python tools/wall_cover_check.py --data $CFG --out $OUT/{} --fams {} > $OUT/{}.log 2>&1"
n_ok=$(ls $OUT/*/DONE 2>/dev/null | wc -l); n=$(echo $FAMS | wc -w)
[ "$n_ok" = "$n" ] && echo "$n families" > $OUT/DONE || echo "$n_ok of $n families done" > $OUT/FAILED
