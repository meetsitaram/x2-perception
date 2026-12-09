#!/usr/bin/env bash
# reference rows for the slab19D primary score (run once, detached): B 34,000, C 34,500 and C 35,000 (if its pair is local), then
# eval/out/slab19D/primary_ref.md. Start: systemd-run --user --unit=slab19D-ref -p MemoryMax=40G -p MemorySwapMax=0 -p CPUQuota=800% \
#   -p Nice=10 --setenv=BROAD_CAPPED=1 bash <this file>
set -uo pipefail
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); REPO=$(cd $S/../../../../.. && pwd)
O=$REPO/eval/out/slab19D/broad; mkdir -p $O
for r in B34000=$HOME/acp_local/slab19B/eval/pair_slab19B_034000 C34500=$HOME/acp_robot_candidates/slab19C_34500 C35000=$HOME/acp_robot_candidates/slab19C_35000; do
  T=${r%%=*}; P=${r#*=}
  [ -f $O/BROADD_DONE_$T ] && continue
  [ -f $P/actor.npz ] || { echo "$(date -u +%FT%TZ) ref $T: no pair at $P, skipped" >> $O/broad_D.log; continue; }
  bash $S/broad_D.sh $P $O $T ${BROAD_WORKERS:-8}
done
bash $S/report_all.sh ref
touch $O/REF_DONE
