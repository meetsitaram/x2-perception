"""gaitall: effective PPO learning settings under the run flags (env), computed by executing acp/train.py's own lines (stage-3 Table S6
line + the FT> overrides), not a copy of them.  python -m acp.gaitall_ft_effective [--want-stage3]
Prints one line EFFECTIVE {json}; with --want-stage3 also checks them against the from-scratch stage-3 values (exit 1 on a mismatch)."""
import json
import os
import sys
import types

from acp import train as TR


def main():
    src = open(TR.__file__).read().splitlines()
    a = next(i for i, l in enumerate(src) if "target_kl, ent = {1: (TARGET_KL, ENT)" in l)
    b = next(i for i, l in enumerate(src) if i > a and "ft_std_cap = _fe(\"ACP_FT_STD_CAP\")" in l)
    code = "\n".join(l.strip() for l in src[a:b + 1] if not l.strip().startswith("#"))
    ns = dict(vars(TR)); ns["args"] = types.SimpleNamespace(stage=3); ns["os"] = os
    exec(code, ns)
    lr_max_eff = ns["ft_lr_max"] or 1e-2                      # train.py: lr = min(ft_lr_max or 1e-2, lr * 1.5)
    lr_min_eff = min(1e-5, ns["ft_lr_max"] or 1e-5)            # train.py: lr = max(min(1e-5, ft_lr_max or 1e-5), lr / 1.5)
    e = dict(target_kl=ns["target_kl"], ent=ns["ent"], clip=ns["clip"], CLIP_const=TR.CLIP if hasattr(TR, "CLIP") else None,
             lr_ceiling=lr_max_eff, lr_floor=lr_min_eff, initial_lr_clamp=bool(ns["ft_lr_max"]), std_cap=ns["ft_std_cap"],
             anchor_w=ns["ft_anchor_w"], anchor_ckpt=os.environ.get("ACP_FT_ANCHOR_CKPT") or None,
             std_mult={k: os.environ.get(k) or None for k in ("ACP_FT_STD_MULT", "ACP_FT_STD_MULT_ARM", "ACP_FT_STD_MULT_LEG")},
             actor_lr_start=(float(os.environ["ACP_FT_LR0"]) if os.environ.get("ACP_FT_LR0") else "ckpt lr"), actor_lr_start_it=os.environ.get("ACP_FT_LR0_IT"), planner_lr0=ns["ft_plr0"] or None, ft_ramp=os.environ.get("ACP_FT_RAMP"), ft_it0=os.environ.get("ACP_FT_IT0"),
             stage3_table=dict(target_kl=0.01, ent=0.002))
    print("EFFECTIVE " + json.dumps(e), flush=True)
    if "--want-stage3" in sys.argv:
        ok = (e["target_kl"] == 0.01 and e["ent"] == 0.002 and abs(e["clip"] - 0.2) < 1e-12 and e["lr_ceiling"] == 1e-2
              and e["lr_floor"] == 1e-5 and not e["initial_lr_clamp"] and not e["std_cap"] and e["anchor_w"] == 0 and not e["anchor_ckpt"] and e["actor_lr_start"] == 1e-4)
        print("STAGE3_SETTINGS " + ("yes" if ok else "NO"), flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
