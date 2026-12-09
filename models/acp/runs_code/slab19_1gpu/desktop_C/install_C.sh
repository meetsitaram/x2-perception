#!/usr/bin/env bash
# Start slab19 arm C on the desktop 5090 as a transient systemd --user unit (survives logout via linger; not a reboot), one cgroup
# MemoryMax 40G for the whole arm (training + its CPU exports). The unit first waits for slab19B to exit (it never touches it).
# Stop: systemctl --user stop slab19C. Status: ~/acp_local/slab19C/STATUS
set -eu
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
systemctl --user is-active -q slab19C && { echo "slab19C already running"; exit 1; }
systemctl --user reset-failed slab19C 2>/dev/null || true
systemd-run --user --unit=slab19C --description="slab19 arm C (ACP tracker, desktop 5090: B + slab step-down terms + top_support)" \
  -p MemoryMax=40G -p MemorySwapMax=0 -p Nice=5 --setenv=HOME=$HOME --setenv=PATH=/usr/local/bin:/usr/bin:/bin \
  --setenv=NE=${NE:-6000} --setenv=LEN=${LEN:-2000} --setenv=W_TS=${W_TS:-100} bash $S/run_C.sh
systemctl --user --no-pager status slab19C | head -4
