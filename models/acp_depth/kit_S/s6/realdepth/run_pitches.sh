#!/usr/bin/env bash
# Real-depth student replay at several camera pitches (walk 1, ~7,800 frames each), in parallel; desktop, nice 10.
cd "$(dirname "$0")"; PY=$HOME/Projects/gwbc-x2/.venv/bin/python
for p in -2.0 -4.0 -6.0 0.0; do nice -n 10 $PY replay_student.py $p > $HOME/acp_local/student_S/realdepth/replay_p$p.log 2>&1 & done; wait
echo DONE > $HOME/acp_local/student_S/realdepth/PITCH_DONE
