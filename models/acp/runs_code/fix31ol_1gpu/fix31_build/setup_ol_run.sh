#!/bin/bash
# fix31ol_1gpu set-up (2026-12-03; user: "add the mild overlift penalty - add it and restart", restart point "Use 31,000"). A NEW run
# folder so the fix31_1gpu checkpoints, pairs, metrics and pool archive stay untouched (also backed up in backups/fix31_1gpu_20261203).
# code/ = copy of fix31_1gpu/code (fix31 + fix31b + fix31r + fix31m + fix31ol patches, all switches default off); flags = fix31_1gpu's
# ring / ring_gentle sets + the overlift block, run paths renamed; scripts = fix31_1gpu's with the run name, tmux names (fix31ol_*) and
# pair prefix (pair_fix31ol_1gpu_<it>) renamed; watcher base = frozen 31,000 (success 0.533, fall 0.378; other keys of base_r1);
# window lines carry the overlift share. Start: bash launch_ol.sh (refuses unless the fix31ol tests are green and the GPU is free).
set -e
R=/mnt/filesystem-g4/tracks/acp/runs; O=$R/fix31_1gpu; N=$R/fix31ol_1gpu
[ -e $N/latest.pt ] && { echo "refused: $N/latest.pt exists"; exit 2; }
mkdir -p $N
rsync -a --exclude __pycache__ $O/code/ $N/code/
for f in flags_fix31_ring.env flags_fix31_ring_gentle.env flags_fix31_ring_ol.env; do sed "s#runs/fix31_1gpu/#runs/fix31ol_1gpu/#g" $O/$f > $N/$f; done
{ cat $N/flags_fix31_ring_gentle.env; grep -A99 "^# ===== flags_fix31_ring_ol.env" $N/flags_fix31_ring_ol.env | sed "s/flags_fix31_ring_ol.env (2026-12-03)/flags_fix31_ring_ol_gentle.env (2026-12-03, watcher fallback = ring_gentle + overlift)/"; } > $N/flags_fix31_ring_ol_gentle.env
for f in run.sh export_watch.sh fix31_watch.sh fix31_window.py seg_report.py r10_extra.py clean_report.py ckpt_report.py; do
  sed -e "s#runs/fix31_1gpu#runs/fix31ol_1gpu#g" -e "s#\$R/fix31_1gpu;#\$R/fix31ol_1gpu;#" -e "s#pair_fix31_1gpu_#pair_fix31ol_1gpu_#g" -e "s#fix31_train#fix31ol_train#g" $O/$f > $N/$f; done
sed -i -e "s#BASE=/mnt/filesystem-g4/tracks/acp/runs/fix31ol_1gpu/base_r1_31000_31500.json#BASE=\${F31_BASE:-/mnt/filesystem-g4/tracks/acp/runs/fix31ol_1gpu/base_frozen_031000.json}#" $N/fix31_watch.sh
python3 - $O/base_r1_31000_31500.json $N/base_frozen_031000.json <<'Y'
import json, sys
d = json.load(open(sys.argv[1])); d.update(success=0.533, fall=0.378, note="frozen ckpt_031000, perturbation off, desktop 5090 (handoff 2026-12-03 table); other keys = base_r1 window 31,000-31,500")
json.dump(d, open(sys.argv[2], "w"))
Y
# overlift in the window json and the watcher lines
cat >> $N/fix31_window.py.add <<'Y'
Y
python3 - $N/fix31_window.py <<'Y'
import sys
p = sys.argv[1]; s = open(p).read()
a = 'out["liftbin"] = lb\n'
assert s.count(a) == 1
s = s.replace(a, a + '''# fix31ol: overlift (true sole) share / mean excess / cost per swing, overall and per family, weighted by graded swings
on_ = sum(r.get("overlift/swings", 0) for r in M)
if on_ > 0:
    out["ol_share"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) for r in M) / on_, 4)
    out["ol_cost_per_swing"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/cost_per_swing", 0) for r in M) / on_, 4)
    nol_ = sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) for r in M)
    out["ol_excess"] = round(sum(r.get("overlift/swings", 0) * r.get("overlift/share", 0) * r.get("overlift/excess_mean", 0) for r in M) / nol_, 4) if nol_ > 0 else 0.0
    fo_ = {}
    for r in M:
        for k, v in r.items():
            if k.startswith("overlift/swings_"):
                f_ = k[len("overlift/swings_"):]; e_ = fo_.setdefault(f_, [0, 0.0])
                e_[0] += v; e_[1] += v * r.get("overlift/share_" + f_, 0)
    out["ol_fam"] = {f_: round(e_[1] / e_[0], 3) for f_, e_ in fo_.items() if e_[0] > 0}
''')
open(p, "w").write(s)
Y
rm -f $N/fix31_window.py.add
python3 - $N/fix31_watch.sh <<'Y'
import sys
p = sys.argv[1]; s = open(p).read()
a = '  LB=$(J $W "d.get(\'liftbin\')");'
assert s.count(a) == 1, s.count(a)
s = s.replace(a, '  log "window $E overlift (true sole): share $(J $W "d.get(\'ol_share\')") excess $(J $W "d.get(\'ol_excess\')") cost/swing $(J $W "d.get(\'ol_cost_per_swing\')") per family $(J $W "d.get(\'ol_fam\')") (eval baseline 31,000: 12 %; early gate 31,500 eval <= 15 %)"\n' + a)
open(p, "w").write(s)
Y
sed "s#fix31_1gpu#fix31ol_1gpu#g" $O/launch.sh > /dev/null   # not reused: launch_ol.sh below
cat > $N/launch_ol.sh <<'Y'
#!/bin/bash
# fix31ol_1gpu launch (2026-12-03). Refuses when: a GPU process exists, any acp.train is alive, the fix31ol tests are not all green
# (fix31_1gpu/fix31_build/tests_summary_flags_fix31_ring_ol.txt + DONE_flags_fix31_ring_ol), latest.pt exists here (not a fresh start), or a
# fix31ol tmux session exists. run.sh copies backups/s3_ft1_20261201/ckpt/ckpt_031000.pt to latest.pt and checks its sha256.
N=/mnt/filesystem-g4/tracks/acp/runs/fix31ol_1gpu; FB_=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu/fix31_build
FL=$N/flags_fix31_ring_ol.env; FBK=$N/flags_fix31_ring_ol_gentle.env; S=$FB_/tests_summary_flags_fix31_ring_ol.txt
log(){ echo "$(date -u +%FT%TZ) $*" >> $N/progress.log; echo "$*"; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { log "launch refused: GPU busy"; exit 2; }
pgrep -u $(id -u) -f "acp_env/bin/python -m acp.train" > /dev/null && { log "launch refused: an acp.train process is alive"; exit 2; }
for s in fix31ol_train fix31ol_export fix31ol_watch; do tmux has-session -t $s 2>/dev/null && { log "launch refused: tmux $s exists"; exit 2; }; done
[ -f $FB_/DONE_flags_fix31_ring_ol ] && grep -q "^DONE" $S || { log "launch refused: fix31ol tests not finished"; exit 3; }
grep -E "rc=[1-9]|match=NO|identical=NO|differs_from_ring=NO|FAIL" $S && { log "launch refused: a test failed ($S)"; exit 3; }
[ -e $N/latest.pt ] && { log "launch refused: latest.pt exists (not a fresh start)"; exit 4; }
tmux new-session -d -s fix31ol_train "FLAGS=$FL bash $N/run.sh"
sleep 5
tmux new-session -d -s fix31ol_export "bash $N/export_watch.sh"
tmux new-session -d -s fix31ol_watch "F31_FALLBACK=$FBK bash $N/fix31_watch.sh"
log "LAUNCH fix31ol_1gpu from ckpt_031000 with $(basename $FL) (fallback $(basename $FBK); tmux fix31ol_train / fix31ol_export / fix31ol_watch)"
Y
echo "setup done: $N"; ls $N
