#!/bin/bash
# slab19P2 node gates on acp8, CPU only (runs while slab19D_8gpu trains; no GPU job): as uid 1001 in tmux
#   sudo setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home tmux new -d -s slab19P2_gate "bash $P/gateP2.sh"
# 1. code tree = CODE_TREE (P2 = slab19E code c905183b + acp/phase2.py + hooks in slab19.py / planner.py / env.py / train.py)
# 2. cfg md5s = the r3 manifest + GOAL_MD5 (the cfg slab19D_8gpu trains on; the realism-gate caches beside its goal tiles are sha-keyed)
# 3. flags: P2 composition vs slab19D_8gpu's flags_used.txt differ only in the E / P2 keys (list below)
# 4. realism gate with the P2 flags (acp.realism_gate, CPU)
# 5. probe_P2.py (landing grades on synthetic stairs / slab / 4x4) and test_p2_labels.py (synthetic label path), CPU
# 6. reward tables: reward_table_E.py with the P2 flags; the D rows and the E stairs rows must pass. The 4x4 face-line rows FAIL at
#    ACP_SLAB_W_FACELINE=0 (the 4x4 fix is parked, coordinator 2026-12-07); recorded as such, not as a pass.
# -> GATEP2_OK; status $P/gateP2.status
set -u
B=/mnt/filesystem-g4/tracks/acp; D=$B/dev/slab19D; E=$B/dev/slab19E; P=$B/dev/slab19P2; PY=$HOME/acp_env/bin/python; ST=$P/gateP2.status
CFG=$D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19D.json; MM=$B/runs/M_main_1gpu; DR=$B/runs/slab19D_8gpu
say(){ echo "$(date -u +%FT%TZ) $*" >> $ST; }
treeh(){ (cd $1 && find . -type f ! -path "*__pycache__*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16); }
[ "$(id -u)" = 1001 ] || { echo "run as uid 1001"; exit 2; }
rm -f $P/GATEP2_OK; say "gateP2 start"
C=$P/code; TH=$(treeh $C); [ "$TH" = "$(cat $P/CODE_TREE)" ] || { say "FAILED: code tree $TH != $(cat $P/CODE_TREE)"; exit 6; }
. $P/flagsP2.sh
# 2. md5s
mkdir -p $P/gate/probe
$PY -c "import json,hashlib;c=json.load(open('$CFG'));m=lambda p:hashlib.md5(open(p,'rb').read()).hexdigest();G=json.load(open(c['goal_tiles']['file']))
print('cfg loads: hmap',m(c['hmap']),'hmap_phys',m(c['hmap_phys']),'app_nist walls',len(G['tile_walls']['app_nist']),hashlib.md5(json.dumps(G['tile_walls']['app_nist']).encode()).hexdigest(),'goal',m(c['goal_tiles']['file']))" > $P/gate/md5.txt
M=$(python3 -c "import json;print(' '.join(json.load(open('$D/nist_r3/r3/nist_fix_manifest_r3.json'))['out_md5'].values()))")
for h in $M; do grep -q $h $P/gate/md5.txt || { say "FAILED: cfg md5s not the r3 manifest ($h missing)"; exit 7; }; done
grep -q "goal $(cat $D/GOAL_MD5)" $P/gate/md5.txt || { say "FAILED: goal md5 != GOAL_MD5"; exit 7; }
[ "$(md5sum < $CFG)" = "$(md5sum < $DR/cfg/$(basename $CFG))" ] || { say "FAILED: cfg != slab19D_8gpu's cfg copy"; exit 7; }
say "$(cat $P/gate/md5.txt) = r3 manifest + GOAL_MD5 = slab19D_8gpu's cfg"
# 3. flags vs slab19D_8gpu
flagsP2 $P/gate > $P/gate/flags.env
( set -a; . <(grep -v '^#' $P/gate/flags.env); set +a; env | grep -E "^ACP_|^X2_" | sort ) > $P/gate/flags_used.txt
python3 - $DR/flags_used.txt $P/gate/flags_used.txt > $P/gate/flags_diff.txt <<'PY' || { say "FAILED: flags differ beyond the E / P2 keys ($P/gate/flags_diff.txt)"; exit 7; }
import sys
rd = lambda f: dict(l.rstrip("\n").split("=", 1) for l in open(f) if "=" in l)
a, b = rd(sys.argv[1]), rd(sys.argv[2])
ok = {"ACP_SLAB_E", "ACP_SLAB_W_NOSE", "ACP_SLAB_OPEN_FAMS", "ACP_SLAB_NOSE_BACK", "ACP_SLAB_NOSE_FULL", "ACP_SLAB_NOSE_RISE", "ACP_SLAB_NOSE_HMAX",
      "ACP_SLAB_W_FACELINE", "ACP_FC_OPEN", "ACP_FC_OPEN_BACK", "ACP_FC_OPEN_MARGIN", "ACP_LEVEL_PIN", "ACP_LEVEL_PIN_P", "ACP_SLAB_FH_MIX", "ACP_SLAB_FREEZE", "ACP_GOAL_FAM_W", "ACP_POOL_WALKLOG", "ACP_POOL_PROBE_DIR"}
bad = 0
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k):
        allowed = k in ok or k.startswith("ACP_P2")
        print(("ok   " if allowed else "BAD  ") + k, "D8:", a.get(k), "P2:", b.get(k))
        bad += not allowed
sys.exit(1 if bad else 0)
PY
say "flags vs slab19D_8gpu: $(grep -c '^ok' $P/gate/flags_diff.txt) expected keys differ, 0 others"
# 4. realism gate
( set -a; . <(grep -v '^#' $P/gate/flags.env); set +a; export SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
  cd $C; CUDA_VISIBLE_DEVICES= $PY -m acp.realism_gate --data $CFG --run $P/gate > $P/gate/gate.log 2>&1 ) && say "realism gate ok: $(grep -o 'settings ok; solid audit.*' $P/gate/gate.log | cut -c1-200)" || { say "FAILED: realism gate ($P/gate/gate.log)"; exit 3; }
# 5. probe + label unit test (CPU)
( set -a; . <(grep -v '^#' $P/gate/flags.env); set +a; cd $C; PYTHONPATH=$C CUDA_VISIBLE_DEVICES= $PY $P/probe_P2.py > $P/gate/probe_P2.log 2>&1 \
  && PYTHONPATH=$C CUDA_VISIBLE_DEVICES= $PY $P/test_p2_labels.py > $P/gate/test_labels.log 2>&1 ) && say "probe: $(tail -1 $P/gate/probe_P2.log); labels: $(tail -1 $P/gate/test_labels.log)" \
  || { say "FAILED: probe / label test ($P/gate/probe_P2.log, test_labels.log)"; exit 7; }
# 5b. slab19E probe (P2 copy: nose / cleanup criteria from the flags, heel over nose) (unit test U, cleanup F on the r3 treads with ACP_FC_OPEN, routes R, beams B) on the P2 code and flags
( set -a; . <(grep -v '^#' $P/gate/flags.env); set +a; cd $C; PYTHONPATH=$C CUDA_VISIBLE_DEVICES= $PY $P/probe_slab19E_P2.py $CFG $P/gate/probe_E.json > $P/gate/probe_E.log 2>&1 ) \
  && grep -q "^PROBE_E_OK" $P/gate/probe_E.log && say "probe_slab19E (FC_OPEN $(grep -o 'ACP_FC_OPEN=[0-9]' $P/gate/flags.env | tail -1)): PROBE_E_OK" \
  || { say "FAILED: probe_slab19E ($P/gate/probe_E.log: $(tail -1 $P/gate/probe_E.log))"; exit 7; }
# 5c. mix probe (coverage mix, coordinator 2026-12-07): every weighted family has routes; shares
python3 $P/mix_probe_P2.py $P/gate/flags.env $CFG > $P/gate/mix_P2.txt 2>&1 && say "mix: $(tail -2 $P/gate/mix_P2.txt | tr '\n' ' ')" || { say "FAILED: mix probe ($P/gate/mix_P2.txt)"; exit 7; }
# 6. reward tables
$PY $E/reward_table_E.py $P/gate/flags.env > $P/gate/reward_table_P2.txt 2>&1; rc=$?
grep -q "OK: every gaming path pays less than its clean reference" $P/gate/reward_table_P2.txt || { say "FAILED: reward table D rows"; exit 7; }
python3 - $P/gate/reward_table_P2.txt <<'PY' || { say "FAILED: reward table E stairs rows ($P/gate/reward_table_P2.txt)"; exit 7; }
import re, sys
t = open(sys.argv[1]).read()
sec = t.split("## E rows: NIST open-riser stairs up")[1].split("## E rows: 4x4")[0]
rows = re.findall(r"^\| (.+?) \| ([+-]\d+) \| (.+?) \| (.+?) \|$", sec, re.M)
v = {n: int(x) for n, x, _, _ in rows}
# user 2026-12-07 "heel over nose" (ACP_SLAB_NOSE_BACK=0): the toe AT the next nose is the intended placement, no longer a gaming row
atn = [n for n in v if n.startswith("toe exactly at the nose")][0]
assert len(rows) >= 7 and all(o in ("-", "yes") for n, _, _, o in rows if n != atn), "a stairs gaming row pays more than its reference"
assert v[[n for n in v if n.startswith("toe 3 cm under on ONE")][0]] < max(v[atn], v[[n for n in v if n.startswith("clean climb")][0]]), "toe under one landing pays"
clean = v[[n for n in v if n.startswith("clean climb")][0]]; under = v[[n for n in v if n.startswith("toe 3 cm under the next tread on every")][0]]
assert clean > under > max(v[[n for n in v if n.startswith("step in place")][0]], v[[n for n in v if n.startswith("climb two treads")][0]]), "order"
print("E stairs rows ok:", len(rows))
PY
if [ $rc != 0 ]; then
  tail -1 $P/gate/reward_table_P2.txt | grep -q '4x4 face-line rows fail' || { say "FAILED: reward table ($(tail -1 $P/gate/reward_table_P2.txt))"; exit 7; }
  say "reward table: D rows OK, E stairs rows OK (toe at the nose = clean under heel-over-nose, NOSE_BACK 0); 4x4 face-line rows FAIL at W_FACELINE 0 (4x4 fix parked; scrape pays as a clean step, as in D)"
fi
touch $P/GATEP2_OK; say "GATEP2_OK"
