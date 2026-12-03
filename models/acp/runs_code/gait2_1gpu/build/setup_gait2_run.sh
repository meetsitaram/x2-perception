#!/bin/bash
# gait2_1gpu run scripts (2026-12-03). From fix31ol_1gpu's (read-only source) with every "fix31ol_" renamed "gait2_" (run path, pair
# prefix, tmux names), run.sh reading the no-harvest cfg (cfg/ft_s3_df_v5z_nh.json) and flags_gait2.env, the window tool reporting the
# level-ground stride / cadence / arm proxies and the watcher logging them plus the 31,500 early gates (report only).
set -e
R=/mnt/filesystem-g4/tracks/acp/runs; O=$R/fix31ol_1gpu; N=$R/gait2_1gpu
[ -e $N/latest.pt ] && { echo "refused: $N/latest.pt exists"; exit 2; }
for f in run.sh export_watch.sh fix31_watch.sh fix31_window.py seg_report.py r10_extra.py clean_report.py ckpt_report.py; do
  sed -e "s#fix31ol_#gait2_#g" $O/$f > $N/$f; done
cp $O/base_frozen_031000.json $N/
sed -i -e "5s#data ft_s3_df.json (v5z sets)#data cfg/ft_s3_df_v5z_nh.json (v5z minus the harvest sets; gait2)#" -e 's#--data $FT/cfg/ft_s3_df.json#--data $T/cfg/ft_s3_df_v5z_nh.json#g' -e 's#FLAGS=${FLAGS:-$T/flags_fix31.env}#FLAGS=${FLAGS:-$T/flags_gait2.env}#' $N/run.sh
grep -q 'ft_s3_df_v5z_nh.json --run $T >> $T/gate.log' $N/run.sh && [ $(grep -v "^#" $N/run.sh | grep -c "ft_s3_df_v5z_nh.json") = 2 ] || { echo "run.sh data edit failed"; exit 3; }
grep -v "^#" $N/run.sh | grep -q "ft_s3_df.json" && { echo "run.sh still names ft_s3_df.json"; exit 3; } || true
{ sed "s#runs/fix31ol_1gpu/#runs/gait2_1gpu/#g" $O/flags_fix31_ring_ol_gentle.env; cat $N/build/gait2_block.env; } > $N/flags_gait2_gentle.env
python3 - $N/fix31_window.py <<'Y'
import sys
p = sys.argv[1]; s = open(p).read()
a = 'out["liftbin"] = lb\n'
assert s.count(a) == 1
s = s.replace(a, a + '''# gait2: level-ground gait from the training metrics (raw/goal/dbg_gait_*: per-step means over goal envs) and the arm / leg std
def _sum(k):
    return sum(r.get("raw/goal/" + k, 0.0) or 0.0 for r in M)
td_, st_, wk_ = _sum("dbg_gait_td"), _sum("dbg_gait_stride"), _sum("dbg_gait_walk")
if wk_ > 0:
    out["flat_stride"] = round(st_ / td_, 3) if td_ > 0 else None
    out["flat_cadence"] = round(td_ / (wk_ * 0.02), 2)
    out["arm_dev"] = round(_sum("dbg_arm_dev") / wk_, 4)
    out["short_share"] = round(_sum("dbg_gait_short") / td_, 3) if td_ > 0 else None
    out["gait_stride_raw"] = round(_sum("gait_stride") / len(M), 4) if M else None
    out["arm_swing_raw"] = round(_sum("arm_swing") / len(M), 4) if M else None
    out["arm_style_raw"] = round(_sum("arm_style") / len(M), 4) if M else None
    out["arm_pose_raw"] = round(_sum("arm_pose") / len(M), 4) if M else None
sa_ = [r["ppo/action_std_arm"] for r in M if "ppo/action_std_arm" in r]; sl_ = [r["ppo/action_std_leg"] for r in M if "ppo/action_std_leg" in r]
if sa_:
    out["std_arm"] = round(sa_[-1], 4); out["std_leg"] = round(sl_[-1], 4)
''')
open(p, "w").write(s)
Y
python3 - $N/fix31_watch.sh <<'Y'
import sys
p = sys.argv[1]; s = open(p).read()
a = '  LB=$(J $W "d.get(\'liftbin\')");'
assert s.count(a) == 1, s.count(a)
s = s.replace(a, '''  log "window $E gait (level ground, training): stride $(J $W "d.get('flat_stride')") m cadence $(J $W "d.get('flat_cadence')") /s short share $(J $W "d.get('short_share')") arm dev $(J $W "d.get('arm_dev')") rad; raw gait_stride $(J $W "d.get('gait_stride_raw')") arm_swing $(J $W "d.get('arm_swing_raw')") arm_style $(J $W "d.get('arm_style_raw')") arm_pose $(J $W "d.get('arm_pose_raw')"); std arm $(J $W "d.get('std_arm')") leg $(J $W "d.get('std_leg')")"
  [ $E = 31500 ] && log "EARLY GATES 31,500 (report only; training proxies, the eval decides): flat stride $(J $W "d.get('flat_stride')") (>= 0.28) cadence $(J $W "d.get('flat_cadence')") (<= 3) overlift share $(J $W "d.get('ol_share')") (<= 0.15); arm swing >= 0.15 rad and routes >= 133/156 come from the desktop eval of pair_gait2_1gpu_031500"
''' + a)
open(p, "w").write(s)
Y
cat > $N/launch_gait2.sh <<'Y'
#!/bin/bash
# gait2_1gpu launch (2026-12-03). Refuses when: a GPU process exists, any acp.train is alive, the gait2 tests are not all green
# (build/tests_summary_gait2.txt + build/DONE_tests), the parity check is missing / failed (build/PARITY_OK), latest.pt exists here, or a
# gait2 tmux session exists. run.sh copies backups/s3_ft1_20261201/ckpt/ckpt_031000.pt to latest.pt and checks its sha256.
N=/mnt/filesystem-g4/tracks/acp/runs/gait2_1gpu; S=$N/build/tests_summary_gait2.txt
FL=$N/flags_gait2.env; FBK=$N/flags_gait2_gentle.env
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
for s in gait2_train gait2_export gait2_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -f $N/build/DONE_tests ] && grep -q "^DONE" $S || { log "launch refused: gait2 tests not finished"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_parity=NO|runs=NO|FAIL" $S && { log "launch refused: a test failed ($S)"; exit 3; }
[ -f $N/build/PARITY_OK ] || { log "launch refused: no build/PARITY_OK (manifest check + smoke hash on this node)"; exit 3; }
[ -e $N/latest.pt ] && { log "launch refused: latest.pt exists (not a fresh start)"; exit 4; }
tmux new-session -d -s gait2_train "FLAGS=$FL bash $N/run.sh"
sleep 5
tmux new-session -d -s gait2_export "bash $N/export_watch.sh"
tmux new-session -d -s gait2_watch "F31_FALLBACK=$FBK bash $N/fix31_watch.sh"
log "LAUNCH gait2_1gpu from ckpt_031000 with $(basename $FL), data cfg/ft_s3_df_v5z_nh.json (fallback $(basename $FBK); tmux gait2_train / gait2_export / gait2_watch)"
Y
echo "setup ok"; grep -n "data\|FLAGS=" $N/run.sh | cut -c1-200
