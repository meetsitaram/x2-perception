#!/usr/bin/env bash
# Disk guard for the student chain (coordinator 2026-12-07 04:20 UTC: root disk at 100 %). Every 30 s: if / has < 3 GB free, freeze the
# cgroup(s) running collect.py / train_fine.py / the gate harness runs of this chain (systemctl --user freeze) and log it to the chain's
# status.txt; thaw when >= 3.5 GB free again. Deletes nothing.
R=$HOME/acp_local/student_S; frozen=""
st() { echo "$(date -u +%F_%T) $*" | tee -a $R/status.txt; }
while true; do
  free=$(df --output=avail -B1M / | tail -1 | tr -d ' ')
  units=$(for p in $(pgrep -f "kit_S/|student_S|collect.py --out $R" ); do sed -n 's#.*/\(run-[^/]*\.scope\)$#\1#p' /proc/$p/cgroup 2>/dev/null; done | sort -u)
  if [ $free -lt 3072 ] && [ -z "$frozen" ] && [ -n "$units" ]; then
    for u in $units; do systemctl --user freeze $u && frozen="$frozen $u"; done
    st "DISK GUARD: $((free / 1024)) GB free < 3 GB: paused (frozen) $frozen; resumes at >= 3.5 GB free"
  elif [ -n "$frozen" ] && [ $free -ge 3584 ]; then
    for u in $frozen; do systemctl --user thaw $u; done
    st "DISK GUARD: $((free / 1024)) GB free: resumed $frozen"; frozen=""
  fi
  sleep 30
done
