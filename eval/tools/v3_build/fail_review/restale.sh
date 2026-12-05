#!/usr/bin/env bash
# after queue + redo4: re-render (sims reused) every route whose render started before the dress.py texture change
# (coordinator 2026-12-04: training tiles textured like the gamepad sim, not the blue checker)
cd $(dirname $0); DR=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/dress.py
while [ ! -f QUEUE_STATUS ] || [ ! -f REDO_STATUS ]; do sleep 60; done
while IFS='|' read -r n s t r w; do
  if [ ! -f ../$n/render_start ] || [ ../$n/render_start -ot $DR ] || [ ! -f ../$n/_sheet.png ]; then echo "$n"; fi
done < queue.txt > stale.txt
grep -F -f stale.txt queue.txt | while IFS='|' read -r n s t r w; do echo "$n|$s|$t|$r|$w"; done | \
  xargs -P 3 -d '\n' -I{} bash -c 'IFS="|" read -r n s t r w <<< "{}"; SKIP_SIM=1 systemd-run --user --scope -q -p MemoryMax=8G '$PWD'/fr.sh "$n" "$s" "$t" "$r" "$w"'
echo DONE > RESTALE_STATUS
