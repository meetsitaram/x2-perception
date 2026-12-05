#!/bin/bash
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; C=$N/code; PY=$HOME/acp_env/bin/python; S=$N/ut_band_summary.txt; : > $S; cd $C; F=$N/flags_band.env
( set -a; . <(grep -v "^#" $F); set +a; env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= $PY -m acp.pq3_test > $N/ut/pq3_test_band.log 2>&1 ); echo "pq3_test(band flags) rc=$? $(tail -1 $N/ut/pq3_test_band.log)" >> $S
env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= $PY -m acp.pq3_test > $N/ut/pq3_test_plain.log 2>&1; echo "pq3_test(plain) rc=$? $(tail -1 $N/ut/pq3_test_plain.log)" >> $S
timeout 1800 nice -n 10 bash tests/pq3_sim_smoke.sh $F > $N/ut/pq3_sim_smoke_band.log 2>&1; echo "pq3_sim_smoke(band) rc=$? $(tail -1 $N/ut/pq3_sim_smoke_band.log|cut -c1-150)" >> $S
( set -a; . <(grep -v "^#" $F); set +a; CUDA_VISIBLE_DEVICES= timeout 900 $PY -m acp.realism_gate --data /mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/cfg/ft_s3_df.json --run $N/ut > $N/ut/realism_gate_band.log 2>&1 ); echo "realism_gate(band) rc=$? nonzero: $(tr "," "\n" < $N/ut/realism_gate_band.log | grep -v ": 0$\|: 0}$\|risers" | grep ":" | cut -c1-120 | tr "\n" " ")" >> $S
echo DONE >> $S
