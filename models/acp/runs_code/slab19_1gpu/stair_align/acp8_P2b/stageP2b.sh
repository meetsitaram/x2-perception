#!/bin/bash
# stage dev/slab19P2b on acp8 (uid 1001): code = dev/slab19P2/code + the slab19SA files from $1 (an unpacked kit dir: stair alignment,
# landing overhang, closed-tread cleanup); proves the only differences are those files, writes CODE_TREE, runs acp.stair_align_test on the
# run's own cfg (node data) -> STAGE_OK. Clears old STAGE_OK / HASH markers first.
set -u
B=/mnt/filesystem-g4/tracks/acp; P=$B/dev/slab19P2b; P2=$B/dev/slab19P2; S=$1; PY=$HOME/acp_env/bin/python
[ "$(id -u)" = 1001 ] || { echo "run as uid 1001"; exit 2; }
cd /tmp
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
mkdir -p $P; rm -f $P/STAGE_OK $P/HASH_SA_OK $P/HASH_SA_FAILED; rm -rf $P/code; cp -a $P2/code $P/code; find $P/code -name __pycache__ -prune -exec rm -rf {} +
[ "$(treeh $P2/code)" = "$(cat $P2/CODE_TREE)" ] || { echo "P2 code tree changed"; exit 6; }
F="acp/stair_align.py acp/stair_align_test.py acp/env.py acp/pad_routes.py acp/slab19.py acp/phase2.py acp/foothold_clean.py tools/build_stair_flights.py"
for f in $F; do cp $S/code/$f $P/code/$f; done
for f in launchP2b.sh switchP2b.sh smoke_check_SA.py; do cp $S/acp8_P2b/$f $P/; done; cp $S/flags_slab19SA.env $P/
D=$(diff -rq -x __pycache__ $P2/code $P/code | sort); echo "$D" > $P/code_diff.txt
EXP=$(for f in $F; do if [ -f $P2/code/$f ]; then echo "Files $P2/code/$f and $P/code/$f differ"; else echo "Only in $P/code/$(dirname $f): $(basename $f)"; fi; done | sort)
[ "$D" = "$EXP" ] || { echo "unexpected code diff:"; echo "$D"; exit 6; }
treeh $P/code > $P/CODE_TREE
cd $P/code && ACP_STAIR_ALIGN=1 ACP_STAIR_OVER=1 CUDA_VISIBLE_DEVICES= nice -n 10 timeout 1800 $PY -m acp.stair_align_test $B/runs/slab19P2_8gpu/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json > $P/stair_align_test.log 2>&1
grep -q STAIR_ALIGN_TEST_OK $P/stair_align_test.log || { echo "unit test failed on node data"; tail -5 $P/stair_align_test.log; exit 7; }
echo "$(date -u +%FT%TZ) staged: code $(cat $P/CODE_TREE) = P2 $(cat $P2/CODE_TREE) + $(echo $F | wc -w) SA / overhang files; unit test OK on node data" | tee $P/STAGE_OK
