"""Stage-1 -> stage-2 rule of the fresh run (LAUNCH agent, 2026-11-30; RECIPE 6a at 8-GPU scale, from training metrics, no GPU).

    python gate_s1.py <stage-1 run dir> <data cfg> <checkpoint iteration> [--min 1500 --plateau-min 2500 --max 4000]
    -> prints one JSON line {"switch": bool, "why": ..., "score": ..., "per_set": {...}}; exit 0

Tracker quality = per-set finish rate (metrics.jsonl "finish/<set>": episodes that reach the clip end / episodes ended), mean over
the 250 iterations up to the checkpoint, weighted by the cfg's set weights. Switch when (a) iteration >= --min and the weighted
finish >= 0.985 (the paper's bar for the stage-1 tracker) with no set of weight >= 0.01 under 0.95, or (b) iteration >=
--plateau-min and the weighted finish gained < 0.5 point over the last 750 iterations (plateau: the clips that fail are listed in
per_set for the state file), or (c) iteration >= --max (cap). The user rule "base first" (2026-11-12) is why (a) is preferred and
the plateau / cap cases are logged as WARN with the failing sets.
"""
from __future__ import annotations

import argparse
import json
import os


def window(rows, lo, hi, names):
    acc = {n: [] for n in names}
    for r in rows:
        if lo < r.get("it", -1) <= hi:
            for n in names:
                v = r.get("finish/" + n)
                if v is not None:
                    acc[n].append(v)
    return {n: (sum(v) / len(v) if v else None) for n, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("cfg"); ap.add_argument("it", type=int)
    ap.add_argument("--min", type=int, default=1500); ap.add_argument("--plateau-min", type=int, default=2500)
    ap.add_argument("--max", type=int, default=4000)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    names, w = [], {}
    for s in cfg["sets"]:
        n = s["pkl"].replace(".pkl", "") + ("@" + s["include_family"][0] if s.get("include_family") else "")
        names.append(n); w[n] = float(s["weight"])
    rows = []
    with open(os.path.join(a.run, "metrics.jsonl")) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    def score(lo, hi):
        ps = window(rows, lo, hi, names)
        num = sum(w[n] * v for n, v in ps.items() if v is not None); den = sum(w[n] for n, v in ps.items() if v is not None)
        return (num / den if den else 0.0), ps
    sc, ps = score(a.it - 250, a.it)
    prev, _ = score(a.it - 1000, a.it - 750)
    weak = {n: round(v, 3) for n, v in ps.items() if v is not None and w[n] >= 0.01 and v < 0.95}
    out = dict(it=a.it, score=round(sc, 4), gain_750=round(sc - prev, 4), weak_sets=weak,
               per_set={n: (round(v, 3) if v is not None else None) for n, v in ps.items()})
    if a.it >= a.min and sc >= 0.985 and not weak:
        out.update(switch=True, why="paper bar: weighted finish %.3f >= 0.985, no set under 0.95" % sc)
    elif a.it >= a.plateau_min and sc - prev < 0.005:
        out.update(switch=True, why="WARN plateau: weighted finish %.3f, gain %.4f over 750 iterations; weak sets %s" % (sc, sc - prev, sorted(weak)))
    elif a.it >= a.max:
        out.update(switch=True, why="WARN cap %d: weighted finish %.3f; weak sets %s" % (a.max, sc, sorted(weak)))
    else:
        out.update(switch=False, why="continue: weighted finish %.3f (gain %.4f / 750 it), %d weak sets" % (sc, sc - prev, len(weak)))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
