#!/usr/bin/env bash
# New-data realism audit of the stair-start cfg (acp.realism_gate: settings, solid audit, riser reach, NIST r3, objects, seen vs physics),
# P2b's code tree, P2's run flags. Status: AUDIT_STATUS; marker AUDIT_DONE / AUDIT_FAILED.
B=/mnt/filesystem-g4/tracks/acp; W=$B/dev/stair_starts; O=$W/audit; mkdir -p $O; rm -f $W/AUDIT_DONE $W/AUDIT_FAILED
set -a; while IFS= read -r l; do case "$l" in ACP_*=*|SIM_*=*|NIST_*=*) export "$l";; esac; done < $B/runs/slab19P2_8gpu/flags_used.txt; set +a
for l in $(grep -E '^ACP_' $B/dev/slab19P2b/flags_slab19SA.env); do export "$l"; done
export SIM_REALISM_OVERRIDE=v_max_cap_mps=0,training_enabled=true,training_release=true   # as runs/slab19P2_8gpu/run.sh
# 2026-12-07 run 1 (CPU only, 4 threads, node shared with a 22-core job) hit the 2 h limit in the seen-vs-physics step; run 2: the GPU (idle
# after the stair-start eval; the seen audit uses it when visible), 16 threads, 4 h
export OMP_NUM_THREADS=16
echo "$(date -u +%FT%TZ) audit running" > $W/AUDIT_STATUS
cd $B/dev/slab19P2b/code
timeout 14400 nice -n 10 $HOME/acp_env/bin/python -m acp.realism_gate --data $W/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D_ss.json --run $O > $O/gate.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) exit $rc" >> $W/AUDIT_STATUS
[ $rc = 0 ] && touch $W/AUDIT_DONE || touch $W/AUDIT_FAILED
