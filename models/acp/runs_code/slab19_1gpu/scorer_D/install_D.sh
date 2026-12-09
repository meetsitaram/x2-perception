#!/usr/bin/env bash
# Install / restart the slab19D desktop scorer as a transient systemd --user service (no unit file, no system setting changed). One cgroup
# for the whole scorer: 40 GB memory, 8 CPUs, nice 10, CPU only.
#   stop:   systemctl --user stop slab19D-scorer        status: systemctl --user status slab19D-scorer; cat eval/out/slab19D/STATUS
set -eu
S=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
systemctl --user stop slab19D-scorer 2>/dev/null || true
systemctl --user reset-failed slab19D-scorer 2>/dev/null || true
systemd-run --user --unit=slab19D-scorer --description="slab19D desktop scorer (ACP broad eval a-e, CPU)" \
  -p MemoryMax=40G -p MemorySwapMax=0 -p CPUQuota=800% -p Restart=on-failure -p RestartSec=60 -p Nice=10 \
  --setenv=HOME=$HOME --setenv=PATH=/usr/local/bin:/usr/bin:/bin --setenv=CUDA_VISIBLE_DEVICES= bash $S/loop_D.sh
systemctl --user --no-pager status slab19D-scorer | head -5
