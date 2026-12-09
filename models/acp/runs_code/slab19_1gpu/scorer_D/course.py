"""slab19 scorer, stage 1: run the block course for one pair (slab19 desktop scorer, 2026-12-05).

Reuses eval/tools/block_step_test.py's job unchanged (course, deploy PadGoal stick, harness rules, trajectory recording); only the set
names are new: "clean" = the pair's planner + foothold_clean + tracker (acp_clean.ACPHandoverClean, the way the robot will run),
"raw" = the pair as handed over (adapters.acp.ACPHandover). Teacher on perfect maps (the walk raster), CPU only.
Starts r0.02 / r0.05 / r0.95 work as is (block_step_test reads the toe distance from the start name).

    PY course.py --pair DIR --out RUN_DIR [--workers 8] [--modes clean,raw] [--single r0.02,...] [--solid r0.05,...] [--seeds 5 --seeds-solid 3]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from multiprocessing import Pool

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path[:0] = [str(HERE), str(REPO / "eval"), str(REPO / "eval/tools"), str(REPO / "deploy/hiking")]
import block_step_test as B  # noqa: E402

LAB = {"clean": "planner + foothold_clean", "raw": "raw planner"}


def setup(pair, cache):
    B.COMMON["SOLID_COURSE_CACHE"] = str(cache)
    B.COMMON["CUDA_VISIBLE_DEVICES"] = ""
    B.set_env = lambda name: dict(PROBE_ADAPTER="slab19:" + name, ACP_HANDOVER_DIR=str(pair))
    B.set_label = lambda name: "%s %s (perfect maps)" % (pathlib.Path(pair).name, LAB.get(name, name))
    import harness as Hn
    orig = Hn.load_adapter

    def load(name, checkpoint=None):
        if name == "slab19:clean":
            from acp_clean import ACPHandoverClean
            a = ACPHandoverClean()
        elif name == "slab19:raw":
            a = orig("acp:ACPHandover", None)
        else:
            return orig(name, checkpoint)
        Hn._slab19_last = a
        return a
    Hn.load_adapter = load


def work(job):
    name, why, wall = B.work(job)
    import harness as Hn
    a = getattr(Hn, "_slab19_last", None)
    p = pathlib.Path(os.environ["BST_OUT"]) / "jobs" / (name + ".json")
    r = json.load(open(p))
    r["clean_stats"] = getattr(a, "clean_stats", None)
    r["pair"] = os.environ.get("ACP_HANDOVER_DIR")
    json.dump(r, open(p, "w"), default=float)
    return name, why, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modes", default="clean,raw")
    ap.add_argument("--single", default="r0.02,r0.05,r0.2,r0.4,r0.7,r0.95")
    ap.add_argument("--solid", default="r0.05,r0.2,r0.4,r0.7")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seeds-solid", type=int, default=3)
    ap.add_argument("--cache", default=str(REPO / "eval/out/slab19/solid_cache"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.cache).mkdir(parents=True, exist_ok=True)
    os.environ["BST_OUT"] = str(out)
    os.environ.pop("BST_MAPS", None)
    os.environ.pop("BST_PHYS", None)
    setup(pathlib.Path(a.pair).resolve(), a.cache)
    jobs = []
    for md in a.modes.split(","):
        jobs += [(md, "single", st, "hold", k) for st in a.single.split(",") if st for k in range(a.seeds)]
        jobs += [(md, "solid", st, "hold", k) for st in a.solid.split(",") if st for k in range(a.seeds_solid)]
    jobs = [j for j in jobs if not (out / "jobs" / (B.job_name(j) + ".json")).exists()]
    print("%d jobs" % len(jobs), flush=True)
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n, why, w in pool.imap_unordered(work, jobs):
            print("%-60s %-30s %6.0f s" % (n, str(why)[:30], w), flush=True)


if __name__ == "__main__":
    main()
