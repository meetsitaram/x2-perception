#!/bin/bash
# rebuild gait2 code from the pre-patch copy and run the gait unit tests (CPU)
G=/mnt/filesystem-g4/tracks/acp/runs/gait2_1gpu
mv -f $G/build/tests_summary_gait2.txt $G/build/tests_summary_gait2_run2_aborted.txt 2>/dev/null
rm -rf $G/code && cp -a $G/build/code_pre_gait2 $G/code && python3 $G/build/patch/patch_gait2.py $G/code | tail -1
cd $G/code
for t in gait_test gait2_extra_test gait2_slope_test pad_routes_test; do
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/filesystem-g4/tools:$G/code CUDA_VISIBLE_DEVICES= nice -n 19 timeout 1500 $HOME/acp_env/bin/python -m acp.$t > $G/build/$t.log 2>&1
  echo "$t rc=$?"; grep -E "^FAIL|FAILED|Traceback|passed" $G/build/$t.log | cut -c1-220
done
