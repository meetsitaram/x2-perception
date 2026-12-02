#!/bin/bash
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; C=$N/code; PY=$HOME/acp_env/bin/python; S=$N/ut_r2_summary.txt; : > $S; cd $C
( set -a; . <(grep -v "^#" $N/flags_smpf.env); set +a; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= $PY -m acp.smpf_test > $N/ut/smpf_test_flags.log 2>&1 ); echo "smpf_test(flags) rc=$? $(tail -1 $N/ut/smpf_test_flags.log)" >> $S
timeout 1800 bash tests/pq3_sim_smoke.sh $N/flags_smpf.env > $N/ut/pq3_sim_smoke_r2.log 2>&1; echo "pq3_sim_smoke rc=$? $(tail -1 $N/ut/pq3_sim_smoke_r2.log|cut -c1-150)" >> $S
( set -a; . <(grep -v "^#" $N/flags_smpf.env); set +a; CUDA_VISIBLE_DEVICES= timeout 900 $PY -m acp.realism_gate --data /mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/cfg/ft_s3_df.json --run $N > $N/ut/realism_gate_r2.log 2>&1 ); echo "realism_gate rc=$? nonzero: $(tr "," "\n" < $N/ut/realism_gate_r2.log | grep -v ": 0$\|: 0}$\|risers" | grep ":" | cut -c1-120 | tr "\n" " ")" >> $S
echo DONE >> $S
