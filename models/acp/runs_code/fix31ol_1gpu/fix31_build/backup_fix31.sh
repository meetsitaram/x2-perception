#!/bin/bash
# backup of every fix31_1gpu checkpoint (31,250 .. newest) + latest.pt + flags / state (2026-12-03, coordinator: before the 31,000 restart)
T=/mnt/filesystem-g4/tracks/acp; N=$T/runs/fix31_1gpu; D=$T/backups/fix31_1gpu_20261203
mkdir -p $D/ckpt
for c in $N/ckpt_*.pt $N/latest.pt; do cp -n --preserve=timestamps $c $D/ckpt/; done
cp --preserve=timestamps $N/flags_*.env $N/flags_used.txt $N/approach_state.json $N/zone_state.json $N/progress.log $D/ 2>/dev/null
( cd $D/ckpt && sha256sum *.pt > ../SHA256SUMS )
( cd $N && sha256sum ckpt_*.pt latest.pt ) > $D/SOURCE_SHA256SUMS
diff <(sed "s#  .*/#  #" $D/SHA256SUMS | sort -k2) <(sort -k2 $D/SOURCE_SHA256SUMS) > $D/verify.diff && echo "VERIFIED $(ls $D/ckpt | wc -l) files" > $D/DONE || echo "MISMATCH" > $D/FAILED
