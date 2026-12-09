#!/usr/bin/env bash
# One-off (2026-12-06): broad eval of arm B 33,500 / 34,000 / 34,500 / 35,000 and the 32,500 baseline, then the comparison table and plot.
# Run detached:  systemd-run --user --unit=slab19-broad -p MemoryMax=40G -p MemorySwapMax=0 -p Nice=10 --setenv=HOME=$HOME \
#                  --setenv=PATH=/usr/local/bin:/usr/bin:/bin --setenv=BROAD_CAPPED=1 bash broad_batch_B.sh
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=$REPO/eval/out/slab19_broad; mkdir -p $O
PB=$HOME/acp_local/slab19B/eval
bash $S/broad_one.sh 32500 $HOME/acp_robot_candidates/gaitall_032500 $HOME/acp_local/slab19B/ckpt_032500.pt $O 100 16
for it in 33500 34000 34500 35000; do
  bash $S/broad_one.sh B$it $PB/pair_slab19B_0$it $PB/pair_slab19B_0$it/tracker_ckpt_0$it.pt $O 100 16
done
$HOME/Projects/gwbc-x2/.venv/bin/python $S/broad_analyze.py --compare $O/compare_B.md $O/toe_rule_B.png \
  32,500=$O/32500 B33,500=$O/B33500 B34,000=$O/B34000 B34,500=$O/B34500 B35,000=$O/B35000 > $O/compare_B.log 2>&1
touch $O/BATCH_B_DONE
