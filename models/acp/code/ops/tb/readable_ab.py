"""Readable A/B gait and overlift numbers for TensorBoard (user, 2026-12-03: "these metrics - not at all clear what they mean").

Reads a run's metrics.jsonl (the desktop copy kept by acp-tb-<run>-tail) and writes divided, labelled scalars into
<tail logdir>/readable, shown as run "<NAME>_TAIL/readable". Control step 0.02 s. Raw gait terms are averages per goal env and step,
so the ratios below cancel the averaging.

  gait/level_walk_share          share of goal-env steps counted as walking on level / walkable ground
  gait/stride_per_touchdown_m    mean stride over level touchdowns (MEAN: one huge outlier moves it; see FINDINGS 2026-12-03)
  gait/short_step_share          share of level touchdowns with stride < 0.20 m
  gait/touchdowns_per_s_level    level touchdowns per second of level walking, both feet
  gait/stride_reward_score       stride reward per level-walking step before weight, 0..1 (speed x stride score)
  arms/swing_score_level         arm-swing reward per level-walking step before weight, 0..1
  overlift/share_all_swings      share of ALL graded swings over the 10 cm limit (flat steps included; the route eval counts crossings only)
  overlift/excess_per_swing_cm   mean excess over ALL swings (0 under the limit): falls when overlift improves
  overlift/peak_over_limit_cm    mean excess over over-limit swings ONLY (can rise while overlift improves)
  overlift/cost_per_swing_weighted   penalty actually paid per swing (logged cost x W 3)

usage: readable_ab.py METRICS.jsonl OUTDIR [--w-overlift 3]
"""
import json
import os
import sys

from torch.utils.tensorboard import SummaryWriter

DT = 0.02


def ratio(a, b):
    return a / b if (a is not None and b not in (None, 0)) else None


def rows(path):
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def main():
    src, out = sys.argv[1], sys.argv[2]
    w_ol = float(sys.argv[sys.argv.index("--w-overlift") + 1]) if "--w-overlift" in sys.argv else 3.0
    os.makedirs(out, exist_ok=True)
    done_f = os.path.join(out, ".last_it")
    last = int(open(done_f).read()) if os.path.exists(done_f) else -1
    w = SummaryWriter(out)
    it_max = last
    for d in rows(src):
        it = d.get("it") or d.get("iteration")
        if it is None or it <= last:
            continue
        g = lambda k: d.get(k)
        walk, td = g("raw/goal/dbg_gait_walk"), g("raw/goal/dbg_gait_td")
        vals = {
            "gait/level_walk_share": walk,
            "gait/stride_per_touchdown_m": ratio(g("raw/goal/dbg_gait_stride"), td),
            "gait/short_step_share": ratio(g("raw/goal/dbg_gait_short"), td),
            "gait/touchdowns_per_s_level": (ratio(td, walk) / DT) if ratio(td, walk) is not None else None,
            "gait/stride_reward_score": ratio(g("raw/goal/gait_stride"), walk),
            "arms/swing_score_level": ratio(g("raw/goal/arm_swing"), walk),
        }
        sh, ex = g("overlift/share"), g("overlift/excess_mean")
        if sh is not None:
            vals["overlift/share_all_swings"] = sh
            vals["overlift/excess_per_swing_cm"] = 100 * sh * (ex or 0.0)
            vals["overlift/peak_over_limit_cm"] = 100 * ex if ex is not None else None
            c = g("overlift/cost_per_swing")
            vals["overlift/cost_per_swing_weighted"] = w_ol * c if c is not None else None
        for k, v in vals.items():
            if v is not None:
                w.add_scalar(k, float(v), it)
        it_max = max(it_max, it)
    w.close()
    with open(done_f, "w") as f:
        f.write(str(it_max))


if __name__ == "__main__":
    main()
