#!/bin/bash
# 2026-12-03 (coordinator): the 60-step on-flags hash equalled the ring hash (no swing over 10 cm within 1.2 s of reset). Rerun both hashes
# with 600 steps on the same code (fix31_1gpu/code = fix31ol_1gpu/code, identical), CPU, nice 19. Writes hash600_summary.txt + DONE_hash600.
B=/mnt/filesystem-g4/tracks/acp; N=$B/runs/fix31_1gpu; FB=$N/fix31_build; PY=$HOME/acp_env/bin/python; C=$N/code
CFG=$B/runs/finetune_ft1/cfg/ft_s3_df.json; CK31=$B/backups/s3_ft1_20261201/ckpt/ckpt_031000.pt; TL=$FB/tlog_flags_fix31_ring_ol; S=$FB/hash600_summary.txt
STEPS=${STEPS:-600}; rm -f $FB/DONE_hash600; : > $S
withflags(){ ( set -a; . <(grep -v "^#" $F); set +a; cd $C; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= timeout 7200 nice -n 19 $PY -m acp.pq3_alt_sim_smoke hash $CFG $CK31 $STEPS ); }
F=$N/flags_fix31_ring.env withflags > $TL/hash600_ring.log 2>&1 &
F=$N/flags_fix31_ring_ol.env withflags > $TL/hash600_on.log 2>&1 &
wait
a=$(grep ^HASH $TL/hash600_ring.log); b=$(grep ^HASH $TL/hash600_on.log)
echo "hash600(ring)=${a:5:12} hash600(flags_fix31_ring_ol on)=${b:5:12} differs_from_ring=$([ -n "$a" ] && [ -n "$b" ] && [ "$a" != "$b" ] && echo yes || echo NO) ($STEPS steps, $(date -u +%FT%TZ))" >> $S
touch $FB/DONE_hash600
