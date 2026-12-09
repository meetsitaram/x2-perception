#!/usr/bin/env bash
# Install / restart the slab19 desktop scorer as a transient systemd --user service (user manager, linger is on so it survives a logout;
# no unit file, no system setting changed). Memory and CPU capped on the unit (one cgroup for the whole scorer).
#   stop:   systemctl --user stop slab19-scorer        status: systemctl --user status slab19-scorer; cat eval/out/slab19/STATUS
set -eu
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
systemctl --user stop slab19-scorer 2>/dev/null || true
systemctl --user reset-failed slab19-scorer 2>/dev/null || true
systemd-run --user --unit=slab19-scorer --description="slab19 desktop scorer (ACP block course, CPU)" \
  -p MemoryMax=20G -p MemorySwapMax=0 -p CPUQuota=800% -p Restart=on-failure -p RestartSec=60 -p Nice=10 \
  --setenv=HOME=$HOME --setenv=PATH=/usr/local/bin:/usr/bin:/bin bash $S/loop.sh
systemctl --user --no-pager status slab19-scorer | head -5
