#!/usr/bin/env bash
cd $(dirname $0)
grep -E "^nosed_stairs_(L3_v1_r3|L4_v2_r6|L7_v2_r0|L8_v2_r10)\|" queue.txt | xargs -P 2 -d '\n' -I{} bash -c 'IFS="|" read -r n s t r w <<< "{}"; SKIP_SIM=1 systemd-run --user --scope -q -p MemoryMax=8G '$PWD'/fr.sh "$n" "$s" "$t" "$r" "$w"'
echo DONE > NOSED_NOW_STATUS
