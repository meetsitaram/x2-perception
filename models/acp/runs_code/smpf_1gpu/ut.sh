#!/bin/bash
# smpf_1gpu: every CPU unit test of $N/code (env -u ACP_GOAL_FAM_W), then the simulator smoke with flags_smpf.env, then the realism gate. One log per test; summary ut_summary.txt; DONE at the end.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; C=$N/code; PY=$HOME/acp_env/bin/python
mkdir -p $N/ut; cd $C; : > $N/ut_summary.txt
for f in acp/*_test.py; do t=$(basename $f .py); [ $t = s3_rules_test ] && continue
  env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= timeout 900 nice -n 10 $PY -m acp.$t > $N/ut/$t.log 2>&1
  echo "$t rc=$? $(tail -1 $N/ut/$t.log | cut -c1-150)" >> $N/ut_summary.txt
done
env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= timeout 900 $PY -m pytest -q tests/test_pool.py > $N/ut/test_pool.log 2>&1; echo "tests/test_pool rc=$? $(tail -1 $N/ut/test_pool.log|cut -c1-150)" >> $N/ut_summary.txt
timeout 1800 bash tests/pq3_sim_smoke.sh $N/flags_smpf.env > $N/ut/pq3_sim_smoke.log 2>&1; echo "pq3_sim_smoke rc=$? $(grep -c "^ok\|PASS" $N/ut/pq3_sim_smoke.log) $(tail -1 $N/ut/pq3_sim_smoke.log|cut -c1-150)" >> $N/ut_summary.txt
( set -a; . <(grep -v "^#" $N/flags_smpf.env); set +a; CUDA_VISIBLE_DEVICES= timeout 900 $PY -m acp.realism_gate --data /mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/cfg/ft_s3_df.json --run $N > $N/ut/realism_gate.log 2>&1 ); echo "realism_gate rc=$? $(tail -1 $N/ut/realism_gate.log|cut -c1-200)" >> $N/ut_summary.txt
echo DONE >> $N/ut_summary.txt
