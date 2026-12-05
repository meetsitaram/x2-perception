"""Planner walk-cost ranking with the fixed gait score (replaces the AMP style part; as acp/pq_rank_test.py of the AMP package).
  python -m acp.pq_gstyle_rank_test A_DIR TLOG_DIR    flags: ACP_POOL_QV2=1 ACP_PQ_SHORT=1 ACP_PQ_GSTYLE=1 + weights
Per recorded corridor walk: mean gait score over ALL its recorded level windows (A_DIR/windows_compact.npz) and the short-step share
(TLOG_DIR/amp_collect_<k>.log). Requirements: the 21k-like walk ranks >= 2 buckets better than each shuffle walk; a clean short-step
walk ranks better than the 21k gait with one strike."""
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("ACP_POOL_QV2", "1")
from acp import gait_feats as GF  # noqa: E402
from acp import gait_style as GS  # noqa: E402
from acp import pool as P  # noqa: E402

A, TL = sys.argv[1], sys.argv[2]
fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        fails.append(name)


W = np.load(os.path.join(A, "windows_compact.npz"))
KEY = {"s3v2_21000": "good_21000", "release_s3v2_23000": "good_23000", "31000": "shuf_31000", "34000": "shuf_34000", "tg_34500": "shuf_tg34500"}
R = {}
for k, n in KEY.items():
    w = torch.tensor(W[[x for x in W.files if x.startswith(n + "|")][0]])
    s = [json.loads(ln[8:]) for ln in open(os.path.join(TL, "amp_collect_%s.log" % k)) if ln.startswith("SUMMARY ")][-1]
    R[k] = (float(GS.score(GF.summaries(w)).mean()), s["short_share"])
ix = {n: i for i, n in enumerate(P.PQ_PARTS)}


def walk(style, short_share, strikes=0, n_td=40, n_style=500):
    p2 = torch.zeros(1, len(P.PQ_PARTS))
    p2[0, ix["strike"]] = strikes
    p2[0, ix["short_n"]], p2[0, ix["short_td"]] = short_share * n_td, n_td
    p2[0, ix["gstyle_sum"]], p2[0, ix["gstyle_n"]] = style * n_style, n_style
    _, Q, parts = P.walk_quality_v2(p2, torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))
    return float(Q[0]), int(torch.floor(Q / P.BUCKET)[0]), {a: round(float(b[0]), 3) for a, b in parts.items() if float(b[0])}


check("gstyle and short parts on", "gstyle_n" in ix and "short_n" in ix)
print("source: recorded walks", A)
print("| walk | gait score (all level windows) | short share | strikes | Q | bucket | parts |\n|---|---|---|---|---|---|---|")
g = walk(*R["s3v2_21000"]); ls = walk(*R["s3v2_21000"], strikes=1)
for k in KEY:
    print("| %s | %.3f | %.3f | 0 | %.3f | %d | %s |" % ((k,) + R[k] + walk(*R[k])))
print("| 21k gait + 1 strike | %.3f | %.3f | 1 | %.3f | %d | %s |" % (R["s3v2_21000"] + ls))
for k in ("34000", "tg_34500"):
    s = walk(*R[k])
    check("21k-like ranks >= 2 buckets above shuffle %s" % k, s[1] - g[1] >= 2, "%d vs %d" % (g[1], s[1]))
    check("clean short-step walk (%s gait) ranks above long step + strike" % k, s[1] < ls[1], "%d vs %d" % (s[1], ls[1]))
check("23,000 ranks above each shuffle", all(walk(*R["release_s3v2_23000"])[1] < walk(*R[k])[1] for k in ("34000", "tg_34500")))
print("weights", {k: P.PQ_W[k] for k in ("contact", "strike", "short", "gstyle")}, "bucket", P.BUCKET)
print("ALL PASS" if not fails else "FAILED %d: %s" % (len(fails), fails))
sys.exit(1 if fails else 0)
