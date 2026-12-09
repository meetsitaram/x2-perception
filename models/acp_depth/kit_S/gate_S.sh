#!/usr/bin/env bash
# Gates of the student stairs plan (section 4) on ours_v4 (NIST r3), desktop CPU, shared CPU eval lock (eval/out/cpu_eval.lock, the
# scorers' lock), one capped scope per stage. Same harness settings as eval/out/nist_v4_app_20261206/tools/run.sh (X19 table):
# 50 seeds 2000-2049 x fixed / vary / pad, latch v1, slope gate strict, --keep-traj all; student in robot mode (waist pitch -2.0,
# D435 noise, 60-120 ms delay, hidden mount error 1 / 1.5 / 1); EGL depth render on the GPU (the chain's only GPU user at that time).
#   T<it>   = the pair on the true maps (cached per pair in $HOME/acp_local/student_S/teacher_<it>, reused by later rounds)
#   S       = student + pair, fixed / vary / pad;  St = student to the tracker only (fixed)  (G4)
# Then gate_S.py -> STUDENT/gate/{gates.md, VERDICT}.
#   bash gate_S.sh STUDENT_DIR PAIR_DIR PAIR_IT
set -uo pipefail
S=$1; P=$2; IT=$3
REPO=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2; cd $REPO
. $REPO/eval/out/nist_v4_app_20261206/tools/env.sh            # PY, eval env (latch v1, slope gate strict), unsets overrides
O=$S/gate; TD=$HOME/acp_local/student_S/teacher_$IT; mkdir -p $O $TD
STU=$S/student.pt                                            # best by the stair-val edge p90 (--select edge)
STU_ENV="MUJOCO_GL=egl ACPD_RENDER=gpu ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120 ACPD_STUDENT=$STU ACP_HANDOVER_DIR=$P"
st() { echo "$(date -u +%FT%TZ) $*" >> $O/STATUS; }
CPU_LOCK=$REPO/eval/out/cpu_eval.lock
merge() { python3 - $1 $2 <<'MG'
import json, glob, os, sys
d, n = sys.argv[1], int(sys.argv[2]); fs = sorted(glob.glob(d + "/part_*/results.json"))
if len(fs) == n:
    os.makedirs(d + "/run", exist_ok=True)
    json.dump([r for f in fs for r in json.load(open(f))], open(d + "/run/results.json", "w"))
    open(d + "/DONE", "w").write("%d parts\n" % n)
else:
    open(d + "/FAILED", "w").write("%d of %d parts\n" % (len(fs), n))
MG
}
stu() {  # tag mode variant
  local D=$O/$1_$3 V=""; mkdir -p $D; rm -f $D/FAILED
  [ $3 != fixed ] && V="APP_VARY=1"; [ $3 = pad ] && V="APP_VARY=1 APP_PAD=1"
  for p in 2000:9 2009:9 2018:8 2026:8 2034:8 2042:8; do s0=${p%:*}; n=${p#*:}
    [ -f $D/part_$s0/results.json ] && continue
    local X=""; [ $1 = S ] && [ $3 = fixed ] && X="ACPD_EXTRA=$D/maps_$s0"     # maps (~1.1 GB per variant) only for S fixed: disk (2026-12-07)
    env $V $STU_ENV ACPD_MODE=$2 $X timeout 10800 nice -n 10 "$PY" eval/harness.py --adapter acp_depth:ACPDepth \
      --apparatus ours_v4 --trials $n --seed0 $s0 --keep-traj all --out $D/part_$s0 --label "$1 $2 robot-mode ours_v4 $3 latch v1 (slab19D_8gpu $IT + $(basename $S))" > $D/part_$s0.log 2>&1 &
  done; wait; merge $D 6
}
tea() {  # variant
  local v=$1 D=$TD/T_$1 V=""; mkdir -p $D; rm -f $D/FAILED
  [ $v != fixed ] && V="APP_VARY=1"; [ $v = pad ] && V="APP_VARY=1 APP_PAD=1"
  for p in 2000:17 2017:17 2034:16; do s0=${p%:*}; n=${p#*:}
    [ -f $D/part_$s0/results.json ] && continue
    env $V MUJOCO_GL=disable CUDA_VISIBLE_DEVICES= ACP_HANDOVER_DIR=$P timeout 10800 nice -n 10 "$PY" eval/harness.py --adapter acp:ACPHandover \
      --apparatus ours_v4 --trials $n --seed0 $s0 --keep-traj all --out $D/part_$s0 --label "T slab19D_8gpu $IT perfect maps ours_v4 $v latch v1" > $D/part_$s0.log 2>&1 &
  done; wait; merge $D 3
}
export -f stu tea merge; export O TD PY REPO STU_ENV S IT P
stage() {  # name done-marker command...
  local name=$1 mk=$2; shift 2
  [ -f $mk ] && { st "$name already done"; return; }
  exec 9>>$CPU_LOCK; st "$name waiting for the CPU eval lock"; flock 9; st "$name start (lock held)"
  systemd-run --user --scope -q -p MemoryMax=36G -p MemorySwapMax=0 -p CPUQuota=1000% bash -c "$*"
  flock -u 9; exec 9>&-; st "$name end"
}
free=$(df --output=avail -B1G / | tail -1 | tr -d ' '); [ "$free" -lt 3 ] && { st "disk ${free} GB free < 3: gate not started"; echo "FAIL: disk full, gate not run" > $O/VERDICT; exit 1; }
for v in fixed vary pad; do stage T_$v $TD/T_$v/DONE "tea $v"; done
for v in fixed vary pad; do stage S_$v $O/S_$v/DONE "stu S student $v"; done
stage St_fixed $O/St_fixed/DONE "stu St student_track fixed"
st "analysis"
nice -n 10 "$PY" $REPO/models/acp_depth/kit_S/gate_S.py $S $TD > $O/analysis.log 2>&1 || st "analysis FAILED"
st "end: $(head -1 $O/VERDICT 2>/dev/null)"
