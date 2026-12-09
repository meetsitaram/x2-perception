#!/bin/bash
# slab19SD reward table data: P2 36,750 teacher (true maps), the eval monitor's stepdown families, det + noisy. Under the CPU eval lock.
REPO=$HOME/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2
PY=$HOME/Projects/gwbc-x2/.venv/bin/python
PAIR=$HOME/acp_local/slab19P2/eval/pair_slab19P2_036750; STD=$PAIR/tracker_ckpt_036750.pt
T=$REPO/eval/out/slab19D/stepdown/tools/stepdown.py
W=$HOME/acp_local/slab19SD/stepdown_P36750; L=$REPO/eval/out/cpu_eval.lock
F=block_down,garage_route,garage_pad,nist_route,nist_pad
st() { echo "$(date -u +%FT%TZ) $*" >> $W/STATUS; }
cd $REPO; exec 9>>$L; st "waiting for the CPU eval lock"; flock 9; st "lock held"
for md in det noisy; do
  st "teacher $md start"
  SD_WHO=teacher timeout 5400 nice -n 10 $PY $T --family $F --pair $PAIR --std-ckpt $STD --mode $md --out $W/run/teacher_$md --episodes 20 --workers 6 > $W/run_teacher_$md.log 2>&1
  st "teacher $md end rc=$? jobs=$(ls $W/run/teacher_$md/jobs 2>/dev/null | wc -l)"
done
flock -u 9; exec 9>&-
st DONE; touch $W/DONE
