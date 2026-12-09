#!/usr/bin/env bash
# Robot-mode NIST r3 50 for one variant, 10 parts x 5 trials in parallel (coordinator 2026-12-08 04:40 PT: S4 + new pair, split over
# acp / acpc / desktop as the teacher evals). Settings = nist_v4_app_20261206/tools/run.sh stu() (waist cam, D435 noise, 60-120 ms delay,
# hidden mount error), without the per-frame map dump. RENDER=gpu (EGL) or ray (CPU ray cast, for acpc without GPU).
#   bash gate_split.sh REPO TAG STUDENT_PT PAIR_DIR VARIANT RENDER
set -uo pipefail
REPO=$1; TAG=$2; STU=$3; P=$4; v=$5; RD=$6
cd $REPO; O=eval/out/nist_v4_app_20261206; . $O/tools/env.sh; cd $REPO
[ -x "${PYG:-}" ] && PY=$PYG
D=$O/${TAG}_$v${SFX:-}; mkdir -p $D; ST=$D/PROGRESS
st() { echo "$(date -u +%FT%TZ) $(hostname -s | cut -c1-4) $TAG $v $*" | tee -a $ST; }
V=""; [ $v != fixed ] && V="APP_VARY=1"; [ $v = padall ] && V="APP_VARY=1 APP_PAD=1 APP_PAD_EVERY=1"; [ $v = pad ] && V="APP_VARY=1 APP_PAD=1"
CAM="ACPD_CAM_MOUNT=waist ACPD_CAM_PITCH=-2.0 ACPD_CAM_ROLL=0.0 ACPD_CAM_SPREAD=2,1 ACPD_CAM_DR=1,1.5,1 ACPD_DEPTH_NOISE=1 ACPD_CAM_DELAY_MS=60-120"
[ $RD = gpu ] && CAM="MUJOCO_GL=egl ACPD_RENDER=gpu $CAM" || CAM="MUJOCO_GL=disable ACPD_RENDER=ray $CAM"
st "start: student $STU, pair $P, render $RD, python $PY"
part() { local s=$1
  [ -f $D/part_$s/results.json ] && return 0
  env $V $CAM ACPD_STUDENT=$STU ACP_HANDOVER_DIR=$P ACPD_MODE=student timeout 5400 nice -n 5 "$PY" eval/harness.py --adapter acp_depth:ACPDepth \
    --apparatus ours_v4 --trials ${TR:-5} --seed0 $s --keep-traj all --out $D/part_$s --label "$TAG student robot-mode ours_v4 $v latch v1 ($RD)" > $D/part_$s.log 2>&1
  st "part $s end rc=$?: $(python3 -c "import json,sys;R=json.load(open(sys.argv[1]));print(sum(r['headline_success'] for r in R),'/',len(R))" $D/part_$s/results.json 2>&1 | tail -1)"
}
for s in ${PARTS:-2000 2005 2010 2015 2020 2025 2030 2035 2040 2045}; do part $s & done; wait
python3 - $D <<'MG'
import json, glob, os, sys
d = sys.argv[1]; fs = sorted(glob.glob(d + "/part_*/results.json"))
if len(fs) == int(os.environ.get("NPARTS", "10")):
    os.makedirs(d + "/run", exist_ok=True); R = [r for f in fs for r in json.load(open(f))]
    json.dump(R, open(d + "/run/results.json", "w")); open(d + "/DONE", "w").write("10 parts: %d / %d\n" % (sum(r["headline_success"] for r in R), len(R)))
else:
    open(d + "/FAILED", "w").write("%d of 10 parts\n" % len(fs))
MG
st "END: $(cat $D/DONE $D/FAILED 2>/dev/null)"
