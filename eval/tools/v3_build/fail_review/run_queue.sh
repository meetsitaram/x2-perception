#!/usr/bin/env bash
# runs queue.txt 4 at a time in queue order, each job in its own 8 GB memory cgroup
cd $(dirname $0)
while IFS='|' read -r n s t r w; do
  echo "systemd-run --user --scope -q -p MemoryMax=8G $PWD/fr.sh '$n' '$s' '$t' '$r' '$w'"
done < queue.txt | xargs -P 4 -I{} bash -c "{}"
echo DONE > QUEUE_STATUS
