#!/bin/bash
# smpf r4 tests (CPU only): code_r4 staging copy, flags_r4.env. Summary -> ut_r4_summary.txt, ends with DONE.
N=/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu; C=$N/code_r4; PY=$HOME/acp_env/bin/python; S=$N/ut_r4_summary.txt; : > $S; F=$N/flags_r4.env
CFG=/mnt/filesystem-g4/tracks/acp/runs/finetune_ft1/cfg/ft_s3_df.json; CK=$N/ckpt_032500.pt; mkdir -p $N/ut; cd $C
E="env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= nice -n 10"
fl() { ( set -a; . <(grep -v "^#" $F); set +a; $E "$@" ); }
for m in smpf_test pq3_test pad_routes_test pool_feedback_test crash_fix_test; do fl $PY -m acp.$m > $N/ut/r4_$m.log 2>&1; echo "$m(r4 flags) rc=$? $(tail -1 $N/ut/r4_$m.log|cut -c1-150)" >> $S; done
$E $PY -m acp.pq3_test > $N/ut/r4_pq3_plain.log 2>&1; echo "pq3_test(plain) rc=$? $(tail -1 $N/ut/r4_pq3_plain.log)" >> $S
$E $PY -m acp.smpf_test > $N/ut/r4_smpf_plain.log 2>&1; echo "smpf_test(plain) rc=$? $(tail -1 $N/ut/r4_smpf_plain.log)" >> $S
fl $PY tests/test_pool.py > $N/ut/r4_test_pool.log 2>&1; echo "test_pool rc=$? $(tail -1 $N/ut/r4_test_pool.log|cut -c1-120)" >> $S
( set -a; . <(grep -v "^#" $F); set +a; cd $C; timeout 2400 env -u ACP_GOAL_FAM_W PYTHONPATH=/mnt/filesystem-g4/tools:$C CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m acp.ref_marks_test $CFG $CK 300 > $N/ut/r4_ref_marks.log 2>&1 ); echo "ref_marks_test rc=$? $(tail -1 $N/ut/r4_ref_marks.log|cut -c1-150)" >> $S
timeout 2400 nice -n 10 bash tests/pq3_sim_smoke.sh $F $CFG $CK > $N/ut/r4_pq3_sim_smoke.log 2>&1; echo "pq3_sim_smoke(r4) rc=$? $(tail -1 $N/ut/r4_pq3_sim_smoke.log|cut -c1-150)" >> $S
( set -a; . <(grep -v "^#" $F); set +a; cd $C; CUDA_VISIBLE_DEVICES= timeout 900 $PY -m acp.realism_gate --data $CFG --run $N/ut > $N/ut/r4_realism_gate.log 2>&1 ); echo "realism_gate(r4) rc=$? $(tail -2 $N/ut/r4_realism_gate.log|tr "\n" " "|cut -c1-200)" >> $S
echo DONE >> $S
