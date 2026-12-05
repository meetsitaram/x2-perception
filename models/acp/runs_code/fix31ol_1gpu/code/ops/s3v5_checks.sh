#!/usr/bin/env bash
# Checks before the extended_v5 fine-tune (coordinator, 2026-11-27). Written in the repo, copied to the node (user rule: no code
# edits on the node). Run on the node:  bash /mnt/filesystem-g4/tracks/acp/code/ops/s3v5_checks.sh
#   1 regression (CPU, 64 envs, 3 iterations of stage 3 from s3_v2/latest.pt on its own cfg stage3v2i): the code before the arm
#     command / DR2 (kept in _trash/2026-11-27/code_before_arm_cmd) and the new code with both switches off must give identical
#     metrics -> the switches really are off by default
#   2 smoke (GPU, 512 envs, 3 iterations): the new code with ACP_ARM_CMD=1 ACP_DR2=1 on data/cfg/stage3v5_sets.json from the same
#     checkpoint (inputs widened on load); s3_smoke_check-style sanity: finite losses, goal metrics, track_arm present
# Out: runs/s3v5_checks/{regression.txt, smoke/, smoke.txt, DONE}
set -u
T=/mnt/filesystem-g4/tracks/acp; O=$T/runs/s3v5_checks; PY=$HOME/acp_env/bin/python
CK=$T/runs/s3_v2/latest.pt
OLD=$T/_trash/2026-11-27/code_before_arm_cmd
mkdir -p "$O"; rm -f "$O/DONE"
IT0=$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['it'])" "$CK" | tail -1)
S3="--stage 3 --s3-paper 1 --planner-arch attn --u-obs 200 --u-rew 1700 --n-ann 6000 --eta-anchor-it 19218 --eta-obs0 1 --eta-rew0 1 --goal-share 0.5 --s3-warmup 500 --gate-signal probe --ramp-gate 0"
BASE="X2_EXCLUDE_PAIRS=hip ACP_PLANT=mc_20261024 ACP_HF_FIX=1 ACP_PAPER_DR=1"
# 1 regression on the CPU: a copy of code/ with the old env.py / train.py (and no arms.py)
rm -rf "$O/oldcode"; mkdir -p "$O/oldcode"; cp -r $T/code/acp "$O/oldcode/acp"; rm -f "$O/oldcode/acp/arms.py" "$O/oldcode/acp/arms_test.py"
cp "$OLD/env.py" "$OLD/train.py" "$O/oldcode/acp/"; for d in cfg tools gear_sonic data_build; do ln -sfn $T/code/$d "$O/oldcode/$d"; done
for v in old new; do
  [ $v = old ] && D=$O/oldcode || D=$T/code
  rm -rf "$O/reg_$v"; mkdir -p "$O/reg_$v"; cp "$CK" "$O/reg_$v/latest.pt"
  ( cd "$D" && env $BASE CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 ACP_SMOKE_PREFILL=2000 PYTHONUNBUFFERED=1 timeout 5400 nice -n 15 \
      "$PY" -m acp.train --data cfg/stage3v2i_sets.json --run "$O/reg_$v" --envs 64 --iters $((IT0 + 3)) --njmax 450 --device cpu \
      --heartbeat "$O/hb_$v.json" --rec-envs 64 --replay 100000 --seed 0 --resume $S3 --probe-envs 8 > "$O/reg_$v.out" 2>&1 ) &
done
# 2 smoke on the GPU, meanwhile
rm -rf "$O/smoke"; mkdir -p "$O/smoke"
( cd $T/code && env $BASE ACP_ARM_CMD=1 ACP_DR2=1 ACP_SMOKE_PREFILL=2000 PYTHONUNBUFFERED=1 timeout 3600 "$PY" -m acp.train \
    --data $T/data/cfg/stage3v5_sets.json --run "$O/smoke" --envs 512 --iters $((IT0 + 3)) --njmax 450 --heartbeat "$O/hb_smoke.json" \
    --rec-envs 256 --replay 100000 --seed 0 --init "$CK" $S3 --probe-envs 32 > "$O/smoke.out" 2>&1 ); echo "smoke rc=$?" > "$O/smoke.rc"
wait
"$PY" - "$O" > "$O/regression.txt" 2>&1 <<'EOF'
import json, sys, os
O = sys.argv[1]; rd = lambda v: [json.loads(l) for l in open(os.path.join(O, "reg_" + v, "metrics.jsonl"))] if os.path.exists(os.path.join(O, "reg_" + v, "metrics.jsonl")) else []
a, b = rd("old"), rd("new")
skip = ("time", "iter_s", "env_steps_per_s", "gpu_util_pct", "gpu_mem_gb")
diff = [(x["it"], k, x.get(k), y.get(k)) for x, y in zip(a, b) for k in set(x) | set(y) if k not in skip and x.get(k) != y.get(k)]
print("rows", len(a), len(b), "differences", len(diff)); [print(d) for d in diff[:20]]
print("REGRESSION", "PASS" if a and len(a) == len(b) and not diff else "FAIL")
EOF
"$PY" - "$O/smoke/metrics.jsonl" > "$O/smoke.txt" 2>&1 <<'EOF'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
fails = []
if len(rows) != 3: fails.append("rows %d != 3" % len(rows))
for x in rows:
    if x.get("stage") != 3: fails.append("it %s stage %s" % (x.get("it"), x.get("stage")))
    for k in ("ppo/value_loss", "ppo/value_loss_goal", "reward_per_step", "raw/goal/track_arm"):
        v = x.get(k)
        if v is None or not math.isfinite(v): fails.append("it %s %s = %s" % (x.get("it"), k, v))
print("last row:", {k: rows[-1][k] for k in sorted(rows[-1]) if k.startswith(("raw/goal/", "ppo/", "reward", "stage3/"))} if rows else None)
print("SMOKE", "PASS" if not fails else "FAIL", fails[:10])
EOF
touch "$O/DONE"
