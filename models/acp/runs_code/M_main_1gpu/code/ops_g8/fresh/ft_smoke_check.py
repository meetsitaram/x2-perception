"""Checks of the fine-tune smoke (fresh_run.sh MODE=finetune smoke): throughput, overflow / traceback / rank drift / NaN, the [ft] /
[pool] / [pad] / [resume] start lines, the FT ramp and PPO numbers, and whether pad walks entered the planner replay.
    ENVS=96000 python3 ft_smoke_check.py <smoke run dir>"""
import json, os, re, sys

d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if l.strip()]
txt = open(os.path.join(d, "train.out"), errors="ignore").read()
eps = [r["env_steps_per_s"] for r in rows[5:] if r.get("env_steps_per_s")]
envs = int(os.environ.get("ENVS", "96000"))
last = rows[-1] if rows else {}


def pick(pat):
    return {k: v for k, v in last.items() if re.search(pat, k)}


print("finetune rows", len(rows), "first it", rows[0].get("it") if rows else None, "last it", last.get("it"),
      "s/it", round(envs * 24 / (sum(eps) / len(eps)), 2) if eps else "n/a",
      "gpu_mem_gb(rank0) max", max([r.get("gpu_mem_gb") or 0 for r in rows] or [0]),
      "overflow lines", len(re.findall(r"(?i)overflow|nconmax|njmax", txt)), "tracebacks", txt.count("Traceback"),
      "dist mismatch", len(re.findall(r"(?i)drifted|mismatch", txt)), "NaN", txt.count("nan,") + txt.count(" nan "))
print("start lines:")
for l in [l for l in txt.splitlines() if re.match(r"\[(ft|pool|pad|resume|stage 3)\]", l)][:14]:
    print("  " + l[:160])
print("last row ft / ppo:", pick(r"^(ft/|ppo/(lr|kl|action_std))"))
print("last row pad / pool:", pick(r"pad_share|pad_added|recorded_pad|^pool/(arch|batch_routes)"))
ok = any((r.get("planner/replay_pad_share") or 0) > 0 or (r.get("planner/replay_pad_added") or 0) > 0 for r in rows)
print("PAD ADMITTED to the planner replay" if ok else "PAD NOT ADMITTED (planner/replay_pad_share and _added stayed 0)")
ramp = [r.get("ft/ramp") for r in rows if "ft/ramp" in r]
print("ft/ramp first / last:", (ramp[0], ramp[-1]) if ramp else "missing (ACP_FT_RAMP not seen)")
kl = [(r.get("it"), r.get("ppo/kl"), r.get("ft/anchor_kl"), r.get("ppo/lr")) for r in rows if "ppo/kl" in r]
print("ppo/kl max %.4f, ft/anchor_kl max %.4f, lr range %s" % (max(k[1] for k in kl), max(k[2] or 0 for k in kl), (min(k[3] for k in kl), max(k[3] for k in kl))) if kl else "no ppo rows")
print("kl / anchor_kl every 10th row:", [k[:3] for k in kl[::10]])
arch = os.path.join(d, "pool_archive")
print("pool archive files:", sorted(os.listdir(arch)) if os.path.isdir(arch) else "none", "| last pool/arch_walks", last.get("pool/arch_walks"))
