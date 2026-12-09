#!/usr/bin/env bash
# S4 fine-tune fallback (coordinator 2026-12-08 04:40 PT), DAgger collect shard: student S4 drives, teacher pair R 36,750 (labels = sim
# truth). Shards: acp = tiles stairs/nosed/real/home stairs + blocks (30 courses, GPU render); acpc = wedges, wedge_field, slopes (22, CPU
# ray cast); acp = 48 NIST routes (fb_nist48.json: wedges 20, B1/B2 ramp stations 20, stairs 6, curbs 2; coordinator 05:35 PT:
# weight toward the wedges where S4 + R 36,750 falls). Code + env = run_S6_node.sh (kit_S/repo, flags_S5_acp.env, seed 74).
#   bash fb_collect.sh SHARD(tiles|wedges|nist) WORKERS RENDER(gpu|ray)
set -uo pipefail
T=/mnt/filesystem-g4/tracks/acp; K=$T/students/kit_S; R=$T/students/student_S; cd $K/repo
PYC=${ACPD_PY:-$HOME/acpd_cpu/bin/python};   # set ACPD_PY when run as another user than the node login SH=$1; NW=$2; RD=$3; R=$T/students/student_S/fb_acpc   # acpc (uid 1000): own writable dir, symlinked as student_S/data_fb_<shard>
unset SIM_REALISM_OVERRIDE STRIKE_PERT EVAL_ALLOW_SEEN_MISMATCH NIST_NONCANONICAL_REASON APP_VARY APP_PAD SOLID_COURSE_CACHE ACPD_NIST_ROUTES
set -a; source $K/flags_S5_acp.env; set +a
[ $RD = ray ] && export ACPD_RENDER=ray MUJOCO_GL=disable
export ACP_HANDOVER_DIR=$T/eval/pair_slab19R_8gpu_036750
case $SH in
  tiles)  EXTRA="stairs:6,nosed_stairs:5,real_stairs:6,home_stairs:4,blocks:6";;
  wedges) EXTRA="wedges:8,wedge_field:8,slopes:4";;
  nist)   EXTRA=""; export ACPD_NIST_ROUTES=$K/s6/fb_nist48.json ACPD_TYPES=stairs;;
esac
out=$R/data_fb_$SH; [ -e $out ] && { mkdir -p $R/_trash; mv $out $R/_trash/$(basename $out).old_$(date -u +%H%M%S); }
echo "$(date -u +%F_%T) fb collect $SH: $NW workers, render $RD" >> $R/status_fb.txt
ACPD_MODE=dagger ACPD_DEPTH_NOISE=1 ACPD_STUDENT=$T/students/student_S/S4/student.pt nice -n 5 $PYC models/acp_depth/collect.py --out $out --per-type 0 \
  --levels 0-8 ${EXTRA:+--extra $EXTRA} --seed 74 --workers $NW > $out.log 2>&1
echo "$(date -u +%F_%T) fb collect $SH: $(grep '^DONE' $out.log || tail -1 $out.log | cut -c1-150); fails $(grep -c ' fail:' $out.log)" >> $R/status_fb.txt
grep -q "^DONE" $out.log && touch $out.DONE
