#!/usr/bin/env bash
# Start slab19 arm B on the desktop 5090 as a transient systemd --user unit (survives logout via linger; not a reboot), one cgroup
# MemoryMax 40G for the whole arm (training + its CPU exports). Stop: systemctl --user stop slab19B. Status: ~/acp_local/slab19B/STATUS
set -eu
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
systemctl --user is-active -q slab19B && { echo "slab19B already running"; exit 1; }
systemctl --user reset-failed slab19B 2>/dev/null || true
systemd-run --user --unit=slab19B --description="slab19 arm B (ACP tracker, desktop 5090, gate miss = cost only)" \
  -p MemoryMax=40G -p MemorySwapMax=0 -p Nice=5 --setenv=HOME=$HOME --setenv=PATH=/usr/local/bin:/usr/bin:/bin \
  --setenv=NE=${NE:-6000} --setenv=END=${END:-35000} bash $S/run_B.sh
systemctl --user --no-pager status slab19B | head -4
