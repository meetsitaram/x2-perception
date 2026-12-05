"""M_main_1gpu preflight (CPU only). Usage (flags + new ACP_GOAL_FAM_W in the env): python preflight.py CFG CKPT
1. label cache under the new cfg name loads (or is built) for the clip sets; 2. family shares of goal envs at 12,000 envs;
3. episode time of the ramp-stand routes (ACP_GOAL_T_FAMS); 4. ACP_GOAL_TURN_REPEAT effect on the pools; 5. ramp-stand share."""
import json, os, sys, math, collections, io, contextlib
import torch
cfg, ckpt = sys.argv[1], sys.argv[2]
from acp.data import Dataset
cache = os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt")
had = os.path.exists(cache)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    data = Dataset(cfg, torch.device("cpu"), cache=cache)
out = buf.getvalue()
print("LABEL cache existed before:", had, "| relabelled:", "relabelling" in out, "| exists now:", os.path.exists(cache), "| frames", data.motion.num_frames if hasattr(data, "motion") else "?")
fams = list(data.goal_families)
print("T_FAMS", os.environ.get("ACP_GOAL_T_FAMS"), "TURN_REPEAT", os.environ.get("ACP_GOAL_TURN_REPEAT"), "families", len(fams))
wts = {f: 1 for f in fams}
for kv in [x for x in os.environ.get("ACP_GOAL_FAM_W", "").split(",") if x]:
    f_, w_ = kv.split(":"); assert f_ in wts, f_; wts[f_] = int(w_)
pat = [fi for r in range(max(wts.values())) for fi, f_ in enumerate(fams) if wts[f_] > r]
N, share = 12000, 0.5
i = torch.arange(N, dtype=torch.float64)
ge = torch.floor((i + 1) * share) > torch.floor(i * share)
k = torch.cumsum(ge.long(), 0) - 1
gf = torch.tensor(pat)[k.clamp(min=0) % len(pat)][ge]
cnt = collections.Counter(fams[int(x)] for x in gf)
ng = int(ge.sum())
print("goal envs", ng, "pattern turns", len(pat))
for f in fams:
    print("  fam %-20s w %d envs %5d = %.2f %%" % (f, wts[f], cnt[f], 100 * cnt[f] / ng))
tiles = json.load(open(json.load(open(cfg))["goal_tiles"]["file"]))
tiles = tiles["tiles"] if isinstance(tiles, dict) else tiles
rep = int(os.environ.get("ACP_GOAL_TURN_REPEAT", "1"))
st = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])   # routes, turn routes, ramp-stand routes, draws, ramp-stand draws
Ts = collections.defaultdict(list)
for t in tiles:
    rt = t["route"]; f = t["family"]
    is_turn = any(abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3 and b[4] > 0.5 for a, b in zip(rt[:-1], rt[1:]))
    rs = f.startswith("ext_rs_") or (t.get("info") or {}).get("kind") == "ramp_stand"
    w = rep if is_turn else 1
    s = st[f]; s[0] += 1; s[1] += is_turn; s[2] += rs; s[3] += w; s[4] += w * rs
    pts = [t["spawn"][:2]] + [w_[:2] for w_ in rt]
    L = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
    if rs: Ts[f].append(max(750, int(50 * (L / float(os.environ.get("ACP_GOAL_T_V", "0.3")) + 2.0 + sum(1 for w_ in rt if w_[4] > 0.5)))) / 50)
tot_rs = 0.0
for f in ("ext_app_ours", "ext_app_nist", "ext_rs_slopes", "ext_rs_wedges"):
    s = st[f]; fr = s[4] / s[3]; fr1 = s[2] / s[0]; e = 100 * cnt[f] / ng
    tot_rs += e * fr
    print("  %-14s routes %4d turn %4d ramp-stand %4d | ramp-stand draw share in family: %.1f %% (repeat %d; %.1f %% at repeat 1; pooled over levels) | episode s min/med/max %s" % (
        f, s[0], s[1], s[2], 100 * fr, rep, 100 * fr1, (min(Ts[f]), sorted(Ts[f])[len(Ts[f]) // 2], max(Ts[f])) if Ts[f] else None))
print("RAMP-STAND share of goal envs (families + ramp_stand routes inside the apparatus families, pooled over levels): %.1f %%" % tot_rs)
print("APPARATUS share of goal envs: %.1f %%" % (100 * (cnt["ext_app_ours"] + cnt["ext_app_nist"]) / ng))
# data-level check of the code's own values for the new families
import numpy as np
gT = data.goal_T; gfam = data.goal_family; isg = data.is_goal
for f in ("ext_rs_slopes", "ext_rs_wedges"):
    m = isg & (gfam == fams.index(f))
    print("  code goal_T %s: n %d min %.1f s max %.1f s; levels %s" % (f, int(m.sum()), float(gT[m].min()) / 50, float(gT[m].max()) / 50, sorted(set(data.goal_level[m].tolist()))))
print("PREFLIGHT DONE")
