"""Goal-family pause check (2026-12-01): the goal-env family pattern exactly as acp/env.py builds it from ACP_GOAL_FAM_W -> goal envs per
family; paused families (argv[2:], weight 0) must get 0, the others equal shares (+-1).
    python tools/famw_check.py <goal tiles json> ext_homes ext_street_front ..."""
import collections
import json
import os
import sys

fams = json.load(open(sys.argv[1]))["families"]
paused = sys.argv[2:]
wts = {f: 1 for f in fams}
for kv in [x for x in os.environ.get("ACP_GOAL_FAM_W", "").split(",") if x]:
    f_, w_ = kv.split(":"); assert f_ in wts, f"ACP_GOAL_FAM_W: no family {f_}"; wts[f_] = int(w_)
pat = [f for r in range(max(wts.values())) for f in fams if wts[f] > r]
N = 48000                                                                   # goal envs of the 8-GPU run (96,000 x goal share 0.5)
c = collections.Counter(pat[k % len(pat)] for k in range(N))
print("goal envs per family (of 48000):", json.dumps({f: c.get(f, 0) for f in fams}))
assert all(c.get(f, 0) == 0 for f in paused), "a paused family has goal envs"
v = [c[f] for f in fams if wts[f] > 0]
assert max(v) - min(v) <= 1, v
print("ok: paused", paused, "0 envs;", len(v), "families at", min(v), "-", max(v))
