#!/bin/bash
# acp2 copy of desktop_C/parity_C.sh (2026-12-06: the desktop run put MuJoCo Warp on the 5090 beside arm B and was stopped; here CUDA is
# hidden). Old = arm B's frozen run code (dev/slab19C/parity_old_code, rsynced from the desktop), flags = M_main v3 + block + GATE_FAIL=0.
# slab19C gate 1, flags-off parity (CPU, MuJoCo Warp on the CPU): arm B's frozen run code with B's flags vs the slab19C code
# (kit code/, staged in ~/acp_local/slab19C/stage/code) with the SAME flags (the new switches ACP_SLAB_TOPSUP / ACP_DESC_FAMS unset), 32 envs,
# seed 0, 2 iterations from the same checkpoint. Pass = every numeric metric value of every row identical (NaN = NaN) and the trained
# weights hash-identical. Writes ~/acp_local/slab19C/parity/PARITY_OK or PARITY_FAILED (+ parity.txt). Run detached:
#   systemd-run --user --unit=slab19C-parity -p MemoryMax=20G -p Nice=10 --setenv=HOME=$HOME bash parity_C.sh CKPT
set -u
D=/mnt/filesystem-g4/tracks/acp/dev/slab19C; B=/mnt/filesystem-g4/tracks/acp
P=$D/parity; PY=$HOME/acp_env/bin/python
CK=${1:?checkpoint}; START=$((10#$(basename $CK .pt | sed 's/ckpt_//')))
OLD=$D/parity_old_code; NEW=$D/code
CFG=$D/cfg/ft_s3_df_v5zb_app_rs_v3c_slab19.json
rm -rf $P; mkdir -p $P
for side in old new; do
  N=$P/$side; mkdir -p $N/probe
  cp $CK $N/latest.pt; cp $CK $N/ckpt_start.pt; echo $START > $N/START_IT
  { cat $B/runs/M_main_1gpu/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"
    echo "ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_DIR=$N/probe"; } > $N/flags.env
  C=$OLD; [ $side = new ] && C=$NEW
  ( set -a; . <(grep -v '^#' $N/flags.env); set +a
    unset ACP_DESC_FAMS ACP_SLAB_TOPSUP ACP_SLAB_W_TOPSUP ACP_SLAB_GATE_PLANNED
    export PYTHONPATH=$C SIM_REALISM_OVERRIDE="v_max_cap_mps=0,training_enabled=true,training_release=true"
    export CUDA_VISIBLE_DEVICES=   # MuJoCo Warp and torch on the CPU: deterministic, and the GPU stays free
    cd $C
    $PY -m acp.train --data $CFG --run $N --envs 32 --iters $((START + 2)) --njmax 450 --resume --stage 3 --init $N/latest.pt --s3-paper 1 \
      --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 \
      --s3-warmup 500 --replay 500000 --rec-envs 4 --probe-envs 1 --gate-signal probe --ramp-gate 0 --seed 0 \
      --ckpt-every 250 --nconmax 64 --device cpu --freeze-planner $N/ckpt_start.pt > $N/train.out 2>&1 ); echo "$side rc $?" >> $P/parity.txt
done
CUDA_VISIBLE_DEVICES= $PY - $P <<'EOF' >> $P/parity.txt 2>&1
import hashlib, json, math, sys, torch
P = sys.argv[1]
rows = {s: [json.loads(l) for l in open(f"{P}/{s}/metrics.jsonl")] for s in ("old", "new")}
ok = len(rows["old"]) == len(rows["new"]) >= 2
nv = nd = nn = 0
for a, b in zip(rows["old"], rows["new"]):
    for k, v in a.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("time", "iter_s", "fps", "wall", "t") and "time" not in k and "_s" != k[-2:]:
            w = b.get(k)
            if w is None or not isinstance(w, (int, float)):
                ok = False; nd += 1; print("missing in new:", k); continue
            if math.isnan(v) and math.isnan(w):
                nn += 1; continue
            nv += 1
            if v != w:
                ok = False; nd += 1; print("differs:", k, v, w)
def h(p):
    sd = torch.load(p, map_location="cpu", weights_only=False); m = hashlib.sha256()
    def walk(x, pre=""):
        if isinstance(x, dict):
            for k in sorted(x, key=str): walk(x[k], pre + "/" + str(k))
        elif torch.is_tensor(x) and pre.split("/")[1] in ("model", "planner", "vfs", "vfs_norm"):
            m.update(pre.encode()); m.update(x.detach().cpu().contiguous().numpy().tobytes())
    walk(sd); return m.hexdigest()[:16]
ho, hn = h(f"{P}/old/latest.pt"), h(f"{P}/new/latest.pt")
print(f"rows {len(rows['old'])} / {len(rows['new'])}; numeric values compared {nv}, NaN on both {nn}, differences {nd}; weights hash old {ho} new {hn}")
ok = ok and ho == hn
open(f"{P}/PARITY_OK" if ok else f"{P}/PARITY_FAILED", "w").write("ok\n" if ok else "failed\n")
print("PARITY_OK" if ok else "PARITY_FAILED")
EOF
