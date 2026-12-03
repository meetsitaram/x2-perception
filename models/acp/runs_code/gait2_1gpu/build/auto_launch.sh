#!/bin/bash
# 2026-12-03 gait2: wait (max 8 h) for tests DONE + PARITY_OK/FAIL + hash600, then run launch_gait2.sh (which refuses on any red result).
N=/mnt/filesystem-g4/tracks/acp/runs/gait2_1gpu; GB=$N/build
for i in $(seq 1 960); do
  [ -f $GB/DONE_tests ] && { [ -f $GB/PARITY_OK ] || [ -f $GB/PARITY_FAIL ]; } && [ -f $GB/hash600_gait2.txt ] && break; sleep 30; done
echo "$(date -u +%FT%TZ) auto_launch: inputs ready (or timeout i=$i)" >> $N/progress.log
HOME=/var/tmp/acp2home bash $N/launch_gait2.sh > $GB/auto_launch.out 2>&1; echo "rc=$?" >> $GB/auto_launch.out; touch $GB/AUTO_LAUNCH_DONE
