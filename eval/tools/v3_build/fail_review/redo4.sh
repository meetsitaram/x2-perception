#!/usr/bin/env bash
# re-render (no re-sim) the first 4 jobs, whose caption and outcome check were cut by the xargs quote bug; runs after the queue
cd $(dirname $0); for n in $(head -4 queue.txt | cut -d"|" -f1); do while ! grep -q DONE ../$n/STATUS 2>/dev/null; do sleep 30; done; done
head -4 queue.txt | while IFS='|' read -r n s t r w; do SKIP_SIM=1 systemd-run --user --scope -q -p MemoryMax=8G $PWD/fr.sh "$n" "$s" "$t" "$r" "$w"; done
echo DONE > REDO_STATUS
