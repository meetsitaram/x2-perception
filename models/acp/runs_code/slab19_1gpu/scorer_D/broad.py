"""slab19 broad eval, stage 1: randomised single-step episodes for one pair (eval monitor, 2026-12-06).

Why: the narrow course (6 fixed square starts x 5 near-identical seeds, deterministic policy) scored B 34,000 0/40 toe-rule
misses while training saw the same weights miss on 55 % of planned step-ups. This samples the approach instead:
  start distance (toe to the face) uniform 0.02-0.95 m, yaw uniform +-30 deg, step height uniform 17-21 cm (rounded to 5 mm so
  the solid-course cache is reused), episode k uses the same sample for every checkpoint and mode (paired comparison).
The robot is placed so that its heading line crosses the face at its centre (y = 0); the step is 2.4 m wide here (1.18 m in the
narrow course) so a 30 deg walk across the 1.0 m top cannot step off a side. Everything else is block_step_test's single-step job
unchanged (deploy PadGoal stick held forward, planner + foothold_clean + tracker via course.py "clean", harness physics, CPU).
Modes: det = mean action (as the robot runs); noisy = mean + exp(log_std) * N(0, 1) per 50 Hz policy step, then the +-20 clip,
as in training (log_std from the pair's tracker checkpoint), from goal-on (a noisy 1.5 s stand walked 0.4 m back in
the smoke test). Distances in the analysis use the measured toe distance at goal-on (toe0), not the sampled one.
Extra per job (in jobs/<name>.json): rise, yaw_deg, d_start, mode, std_mean; plan/<name>.npz = the cleaned planner targets per
policy step (t, 2 feet x (x, y, z, valid), world), for the planned-step-up test in broad_analyze.py.

    PY broad.py --pair DIR --std-ckpt PT --mode det|noisy --out DIR [--episodes 100 --workers 16]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import course as C  # noqa: E402  (sets sys.path, imports block_step_test as B)

B = C.B
WIDTH = 2.4
SPACE = dict(d=(0.02, 0.95), yaw=(-30.0, 30.0), rise=(0.17, 0.21))
_P = {}          # this worker's episode parameters
_STD = None


def sample(k):
    """Episode k's start (same for every checkpoint and mode)."""
    u = np.random.default_rng(90000).uniform(size=(4096, 3))[k]       # one table (nearby seeds gave near-equal first draws)
    lo = lambda key, v: SPACE[key][0] + v * (SPACE[key][1] - SPACE[key][0])
    d, yaw = float(lo("d", u[0])), float(lo("yaw", u[1]))
    rise = round(float(lo("rise", u[2])) / 0.005) * 0.005
    return dict(d=round(d, 3), yaw=round(yaw, 2), rise=round(rise, 3))


def patch(noisy):
    import harness as Hn
    Hn.NOMINAL = dict(Hn.NOMINAL, start_xy=0.0, start_yaw_deg=0.0)      # the sampled start exactly, no extra jitter
    orig_reset = Hn.Trial.reset

    def reset(self, seed, protocol):
        yaw = _P["yaw"]
        self.app.spawn = [-2.0, 0.0, yaw]
        orig_reset(self, seed, protocol)
        toe = max(float(self._sole_world(b)[:, 0].max()) for b in self.x.foot_ids)    # block_step_test's toe (front sole point)
        px = -_P["d"] - (toe - float(self.d.qpos[0]))
        self.app.spawn = [px, px * math.tan(math.radians(yaw)), yaw]                 # heading line through the face centre
        return orig_reset(self, seed, protocol)
    Hn.Trial.reset = reset
    load0 = Hn.load_adapter

    def load(name, checkpoint=None):
        a = load0(name, checkpoint)
        a._plan_t, a._plan, a._now = [], [], 0.0
        act0 = a.act

        def act(view, cmd):
            a._now = float(view.d.time)
            out = act0(view, cmd)
            a._plan_t.append(float(view.d.time))
            a._plan.append([list(map(float, e)) for e in a.plan_log[-1]] if a.plan_log else [[0, 0, 0, 0]] * 2)
            return out
        a.act = act
        if noisy:
            f = a.actor
            rng = np.random.default_rng(31000 + _P["k"])

            def actor(x):                                   # noise from goal-on (a noisy 1.5 s stand drifts up to 0.4 m)
                y = f(x)
                return y + _STD * rng.standard_normal(_STD.shape) if a._now >= B.T_ON else y
            a.actor = actor
        Hn._slab19_last = a
        return a
    Hn.load_adapter = load


def work(job):
    global _P
    k, mode = job[4], os.environ["BROAD_MODE"]
    _P = dict(sample(k), k=k)
    B.RISE, B.WIDTH = _P["rise"], WIDTH
    patch(mode == "noisy")
    name, why, wall = C.work(job)
    import harness as Hn
    a = Hn._slab19_last
    out = pathlib.Path(os.environ["BST_OUT"])
    (out / "plan").mkdir(exist_ok=True)
    np.savez_compressed(out / "plan" / (name + ".npz"), t=np.array(a._plan_t, np.float32), p=np.array(a._plan, np.float32))
    p = out / "jobs" / (name + ".json")
    r = json.load(open(p))
    r.update(rise=_P["rise"], yaw_deg=_P["yaw"], d_start=_P["d"], mode=mode, width=WIDTH,
             std_mean=float(_STD.mean()) if mode == "noisy" else 0.0)
    json.dump(r, open(p, "w"), default=float)
    return name, why, wall


def prebuild(rise):
    for k, v in B.COMMON.items():
        os.environ.setdefault(k, v)
    import x2 as X
    B.RISE, B.WIDTH = rise, WIDTH
    X.build(B.course("single", -2.0))
    return rise


def main():
    global _STD
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--std-ckpt", default=None, help="tracker checkpoint with model['log_std'] (noisy mode)")
    ap.add_argument("--mode", choices=("det", "noisy"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--set", default=os.environ.get("BROAD_FH", "clean"), choices=("clean", "raw"), help="clean = planner + foothold_clean (default), raw = planner as handed over")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache", default=str(C.REPO / "eval/out/slab19/solid_cache"))
    a = ap.parse_args()
    if a.mode == "noisy":
        import torch
        c = torch.load(a.std_ckpt, map_location="cpu", weights_only=False)
        _STD = c["model"]["log_std"].float().exp().numpy().astype(np.float64)
        z = np.load(pathlib.Path(a.pair) / "actor.npz", allow_pickle=True)          # the checkpoint must be the pair's own tracker
        assert np.allclose(c["model"]["actor.0.weight"].numpy(), z["actor_w0"]), "std checkpoint is not this pair's tracker"
        print("action std mean %.4f (min %.4f max %.4f)" % (_STD.mean(), _STD.min(), _STD.max()), flush=True)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.cache).mkdir(parents=True, exist_ok=True)
    os.environ["BST_OUT"] = str(out)
    os.environ["BROAD_MODE"] = a.mode
    os.environ.pop("BST_MAPS", None)
    os.environ.pop("BST_PHYS", None)
    C.setup(pathlib.Path(a.pair).resolve(), a.cache)
    jobs = [(a.set, "single", "r%.3f" % sample(k)["d"], "hold", k) for k in range(a.first, a.first + a.episodes)]
    jobs = [j for j in jobs if not ((out / "jobs" / (B.job_name(j) + ".json")).exists() and (out / "plan" / (B.job_name(j) + ".npz")).exists())]
    print("%d jobs" % len(jobs), flush=True)
    rises = sorted({sample(j[4])["rise"] for j in jobs})
    with Pool(1) as pool:                                   # build each height's solid course once, before workers race on the cache
        pool.map(prebuild, rises)
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n, why, w in pool.imap_unordered(work, jobs):
            print("%-50s %-30s %6.0f s" % (n, str(why)[:30], w), flush=True)


if __name__ == "__main__":
    main()
